"""Fit label-independent thermal candidates and calculate source FRP and heating."""

import argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from config import as_hwc, save_json, THERMAL_RESISTANCE_K_W
from thermal_fit import (
    fit_pixel_s_g_f_T_reflectance,
    integrate_exitance_over_wl_chunked,
)
from importlib import import_module

SLOPE_THRESHOLD = 0.0005


def candidate_slopes(raw, wl):
    shape = raw.shape[:2]
    x = raw.reshape(-1, len(wl))
    maximum = x.max(1)
    result = np.zeros(len(x), np.float32)
    groups = [(np.flatnonzero(maximum < 1.0), wl >= 2000.0)]
    bright = np.flatnonzero(maximum > 1.0)
    if len(bright):
        first_hit = np.argmax(x[bright] >= 1.0, axis=1)
        for index in np.unique(first_hit):
            groups.append(
                (
                    bright[first_hit == index],
                    (wl >= wl[index] - 500.0) & (wl <= wl[index]),
                )
            )
    for ids, band in groups:
        if len(ids) == 0 or band.sum() < 2:
            continue
        wave = wl[band]
        dx = wave - wave.mean()
        for start in range(0, len(ids), 40000):
            selected = ids[start : start + 40000]
            y = np.asarray(x[selected][:, band], float)
            result[selected] = ((y - y.mean(1, keepdims=True)) @ dx / (dx @ dx)).astype(
                np.float32
            )
    return result.reshape(shape)


_FIT_INPUT = None


def _initialize(ancillary, elevation):
    global _FIT_INPUT
    _FIT_INPUT = (ancillary, elevation)


def _fit(spectrum):
    a, elevation = _FIT_INPUT
    return fit_pixel_s_g_f_T_reflectance(
        spectrum,
        a["wavelength_nm"],
        a["smoke_reference"],
        a["vegetation_reference"],
        a["solar_global_tilt_W_m2_nm"],
        elevation,
    )


def radiative_maps(temperature, filling, ancillary, rth=THERMAL_RESISTANCE_K_W):
    active = filling > 0
    power = np.zeros(temperature.shape, np.float64)
    frp = np.zeros_like(power)
    if active.any():
        grid = ancillary["thermal_wavelength_um"] * 1000
        source = integrate_exitance_over_wl_chunked(
            grid, temperature[active].reshape(1, -1), None, chunk=10000
        ).ravel()
        transmitted = integrate_exitance_over_wl_chunked(
            grid,
            temperature[active].reshape(1, -1),
            ancillary["thermal_transmission"],
            chunk=10000,
        ).ravel()
        frp[active] = filling[active].astype(float) * 900 * source
        power[active] = (
            filling[active].astype(float)
            * 900
            * transmitted
            * (np.pi * (0.25 / 2) ** 2)
            / (np.pi * 653000.0**2)
        )
    return frp, power, power * rth


def run(reflectance, ancillary, elevation, output, workers=1):
    raw = as_hwc(reflectance, len(ancillary["wavelength_nm"]))
    shape = raw.shape[:2]
    slope = candidate_slopes(raw, ancillary["wavelength_nm"])
    mask = np.isfinite(slope) & (slope > SLOPE_THRESHOLD)
    rows, cols = np.where(mask)
    spectra = np.asarray(raw[rows, cols], float)
    if workers > 1:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_initialize,
            initargs=(ancillary, elevation),
        ) as pool:
            fits = list(pool.map(_fit, spectra, chunksize=64))
    else:
        _initialize(ancillary, elevation)
        fits = [_fit(s) for s in spectra]
    smoke = np.zeros(shape, np.float32)
    veg = smoke.copy()
    filling = smoke.copy()
    temp = np.full(shape, 298.15, np.float32)
    rmse = np.full(shape, np.nan, np.float32)
    if fits:
        values = np.asarray(fits, float)
        for array, column in [(smoke, 0), (veg, 1), (filling, 2), (temp, 3), (rmse, 4)]:
            array[rows, cols] = values[:, column]
    frp, power, delta = radiative_maps(temp, filling, ancillary)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for name, values in [
        ("thermal_fit_mask", mask),
        ("fit_slope_map", slope),
        ("smoke_scale", smoke),
        ("vegetation_scale", veg),
        ("fire_filling_factor", filling),
        ("fire_temperature_K", temp),
        ("fit_bb_rmse", rmse),
        ("FRP_W", frp),
        ("sensor_power_W", power),
        ("delta_temperature_K", delta),
    ]:
        np.save(output / (name + ".npy"), values)
    save_json(
        output / "thermal_metadata.json",
        dict(
            candidate_rule="Raw-spectrum adaptive slope > 0.0005; no reference-label input",
            failed_fit="f=0, T=298.15 K, RMSE=NaN",
            Rth_K_W=THERMAL_RESISTANCE_K_W,
            detector_absorptance=1.0,
            fire_emissivity=1.0,
            band_um=[2, 14],
            ambient_subtraction=False,
            approximation="high-temperature fire source; no background term in saved V6 power",
            fit_candidates=int(mask.sum()),
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reflectance_cube", type=Path)
    p.add_argument("ancillary", type=Path)
    p.add_argument("output_dir", type=Path)
    p.add_argument("--sun-elevation", type=float, required=True)
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    with np.load(a.ancillary) as z:
        anc = {k: z[k] for k in z.files}
    run(
        np.load(a.reflectance_cube, mmap_mode="r"),
        anc,
        a.sun_elevation,
        a.output_dir,
        a.workers,
    )


if __name__ == "__main__":
    main()
