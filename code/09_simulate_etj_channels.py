"""Generate current V6 ETJ features at 100/200/300 K from the response archive."""

import argparse
from pathlib import Path
import numpy as np
from scipy.interpolate import interp1d
from config import as_hwc, save_json
from model_io import normalize_cube


def integrate(spectra, delta, base, stack):
    td = base + np.round(np.asarray(delta, float), 2)
    if not np.isfinite(td).all():
        raise ValueError("Detector temperature map contains nonfinite values")
    temps = stack["temperature_K"]
    if td.min() < temps.min() or td.max() > temps.max():
        raise ValueError(
            "Detector temperatures are outside the measured response library"
        )
    upper = np.clip(np.searchsorted(temps, td, side="right"), 1, len(temps) - 1)
    low = upper - 1
    response = stack["response"]
    weights = stack["integration_weights"]
    values = np.empty((len(spectra), response.shape[1]))
    for i in np.unique(low):
        ix = np.flatnonzero(low == i)
        a = (td[ix] - temps[i]) / (temps[i + 1] - temps[i])
        v = spectra[ix] @ (response[i] * weights).T
        if np.any(a):
            v += a[:, None] * (
                spectra[ix] @ ((response[i + 1] - response[i]) * weights).T
            )
        values[ix] = v
    return values


def run(toa, wl, delta, stack, base, output, chunk=16384):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    raw = as_hwc(toa, len(wl))
    shape = raw.shape[:2]
    flat = raw.reshape(-1, len(wl))
    if delta.shape != shape:
        raise ValueError("Scene spectra and temperature maps are not aligned")
    dest = output / "features.npy"
    features = np.lib.format.open_memmap(
        dest, mode="w+", dtype=np.float32, shape=(*shape, 196)
    )
    z = features.reshape(-1, 196)
    for start in range(0, len(flat), chunk):
        spectra = interp1d(
            wl,
            np.asarray(flat[start : start + chunk], float),
            axis=1,
            bounds_error=False,
            fill_value=0.0,
        )(stack["wavelength_nm"])
        z[start : start + chunk] = integrate(
            spectra, delta.ravel()[start : start + chunk], base, stack
        ).astype(np.float32)
    features.flush()
    del z, features
    values = np.load(dest, mmap_mode="r")
    scale = normalize_cube(values, output / "normalized.npy")
    del values
    (output / "normalized.npy").replace(dest)
    np.save(output / "detector_temperature_K.npy", base + delta)
    np.save(output / "detector_temperature_used_K.npy", base + np.round(delta, 2))
    save_json(
        output / "forward_metadata.json",
        dict(
            base_temperature_K=base,
            candidate_channels=196,
            normalization_scale=scale,
            temperature_rounding_K=0.01,
            visible_collection_factor="common wavelength-independent factor omitted before normalization",
            response_scales=[1, 1],
            absolute_response=True,
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("toa_cube", type=Path)
    p.add_argument("wavelengths", type=Path)
    p.add_argument("delta_temperature", type=Path)
    p.add_argument("response_archive", type=Path)
    p.add_argument("output_dir", type=Path)
    p.add_argument(
        "--base-temperature", type=float, choices=[100, 200, 300], default=200
    )
    a = p.parse_args()
    with np.load(a.response_archive) as z:
        stack = {k: z[k] for k in z.files}
    run(
        np.load(a.toa_cube, mmap_mode="r"),
        np.load(a.wavelengths),
        np.load(a.delta_temperature),
        stack,
        a.base_temperature,
        a.output_dir,
    )


if __name__ == "__main__":
    main()
