"""Fit fire temperature/filling factor and compute FRP and ETJ temperature."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from config import (
    AMBIENT_TEMPERATURE_K,
    APERTURE_DIAMETER_M,
    SCENE_DISTANCE_M,
    SOURCE_EMISSIVITY,
    SOURCE_INTEGRATION_UM,
    SOURCE_PIXEL_AREA_M2,
    THERMAL_CONDUCTIVITY_W_MK,
    THERMAL_CROSS_SECTION_M2,
    THERMAL_LENGTH_M,
    as_hwc,
    load_vector,
    save_json,
)

H = 6.62607015e-34
C = 299792458.0
K_B = 1.380649e-23


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reflectance_cube", type=Path)
    parser.add_argument("wavelengths", type=Path)
    parser.add_argument("smoke_reference", type=Path)
    parser.add_argument("vegetation_reference", type=Path)
    parser.add_argument("solar_irradiance", type=Path, help="CSV containing wavelength_nm,E_ref or one value per EnMAP band.")
    parser.add_argument("thermal_transmission", type=Path, help="CSV containing wavelength_um,transmission.")
    parser.add_argument("fire_mask", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--solar-zenith-deg", type=float, required=True)
    parser.add_argument("--temperature-min", type=float, default=500.0)
    parser.add_argument("--temperature-max", type=float, default=3000.0)
    parser.add_argument("--temperature-step", type=float, default=10.0)
    parser.add_argument("--fit-min-nm", type=float, default=2000.0)
    parser.add_argument("--fit-max-nm", type=float, default=2400.0)
    parser.add_argument("--chunk-size", type=int, default=20_000)
    return parser.parse_args()


def planck_radiance(wavelength_m: np.ndarray, temperature_k: np.ndarray) -> np.ndarray:
    exponent = H * C / (wavelength_m * K_B * temperature_k)
    return 2 * H * C**2 / wavelength_m**5 / np.expm1(np.clip(exponent, 0, 700))


def spectrum(path: Path, target_wavelengths: np.ndarray, preferred_key: str = "reflectance") -> np.ndarray:
    if path.suffix.lower() == ".npz":
        archive = np.load(path)
        values = archive[preferred_key] if preferred_key in archive else archive[archive.files[-1]]
        source_wavelengths = archive["wavelength_nm"] if "wavelength_nm" in archive else target_wavelengths
    else:
        values = np.load(path)
        source_wavelengths = target_wavelengths
    return np.interp(target_wavelengths, np.asarray(source_wavelengths).squeeze(), np.asarray(values).squeeze())


def table_spectrum(path: Path, target: np.ndarray) -> np.ndarray:
    values = np.loadtxt(path, delimiter=",")
    return values if values.ndim == 1 and values.size == target.size else np.interp(target, values[:, 0], values[:, 1])


def nonnegative_scale(data: np.ndarray, reference: np.ndarray, mask: np.ndarray) -> np.ndarray:
    x = reference[mask]
    return np.maximum(data[:, mask] @ x / max(x @ x, 1e-20), 0.0)


def fit_fire(
    residual: np.ndarray,
    wavelengths_nm: np.ndarray,
    irradiance: np.ndarray,
    cosine_sza: float,
    temperatures: np.ndarray,
    fit_mask: np.ndarray,
    chunk_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    wavelength_m = wavelengths_nm[fit_mask] * 1e-9
    basis = np.pi * planck_radiance(wavelength_m[None, :], temperatures[:, None]) * 1e-9
    basis /= np.maximum(irradiance[fit_mask] * cosine_sza, 1e-20)[None, :]
    norm = np.einsum("tb,tb->t", basis, basis)
    fitted_t = np.empty(residual.shape[0], dtype=np.float32)
    fitted_f = np.empty(residual.shape[0], dtype=np.float32)
    for start in range(0, residual.shape[0], chunk_size):
        stop = min(start + chunk_size, residual.shape[0])
        y = np.maximum(residual[start:stop, fit_mask], 0.0)
        dot = y @ basis.T
        filling = np.clip(dot / np.maximum(norm, 1e-20), 0.0, 1.0)
        error = np.einsum("cb,cb->c", y, y)[:, None] - 2 * filling * dot + filling**2 * norm
        best = error.argmin(axis=1)
        fitted_t[start:stop] = temperatures[best]
        fitted_f[start:stop] = filling[np.arange(stop - start), best]
    return fitted_t, fitted_f


def integrated_excess(
    temperature: np.ndarray,
    filling: np.ndarray,
    wavelengths_um: np.ndarray,
    transmission: np.ndarray | None,
    chunk_size: int,
) -> np.ndarray:
    wavelength_m = wavelengths_um * 1e-6
    ambient = np.pi * planck_radiance(wavelength_m, np.array(AMBIENT_TEMPERATURE_K))
    result = np.empty(temperature.size, dtype=np.float64)
    weight = 1.0 if transmission is None else transmission
    for start in range(0, temperature.size, chunk_size):
        stop = min(start + chunk_size, temperature.size)
        emitted = np.pi * planck_radiance(wavelength_m[None, :], temperature[start:stop, None])
        result[start:stop] = filling[start:stop] * np.trapezoid((emitted - ambient) * weight, wavelength_m, axis=1)
    return result


def main() -> None:
    args = parse_args()
    wavelengths = load_vector(args.wavelengths)
    cube = as_hwc(np.load(args.reflectance_cube), wavelengths.size).astype(np.float64)
    fire = np.asarray(np.load(args.fire_mask), dtype=bool)
    if fire.shape != cube.shape[:2]:
        raise ValueError("Fire mask and reflectance cube have different spatial shapes.")
    smoke_ref = spectrum(args.smoke_reference, wavelengths)
    vegetation_ref = spectrum(args.vegetation_reference, wavelengths)
    irradiance = table_spectrum(args.solar_irradiance, wavelengths)
    pixels = cube[fire]
    smoke_band = wavelengths < 600.0
    vegetation_band = (wavelengths >= 600.0) & (wavelengths <= 800.0)
    smoke_scale = nonnegative_scale(pixels, smoke_ref, smoke_band)
    after_smoke = pixels - smoke_scale[:, None] * smoke_ref
    vegetation_scale = nonnegative_scale(after_smoke, vegetation_ref, vegetation_band)
    residual = after_smoke - vegetation_scale[:, None] * vegetation_ref
    fit_band = (wavelengths >= args.fit_min_nm) & (wavelengths <= args.fit_max_nm) & np.isfinite(irradiance)
    temperatures = np.arange(args.temperature_min, args.temperature_max + args.temperature_step / 2, args.temperature_step)
    fitted_t, fitted_f = fit_fire(
        residual,
        wavelengths,
        irradiance,
        np.cos(np.deg2rad(args.solar_zenith_deg)),
        temperatures,
        fit_band,
        args.chunk_size,
    )

    integration_wavelengths = np.linspace(*SOURCE_INTEGRATION_UM, 512)
    transmission_table = np.loadtxt(args.thermal_transmission, delimiter=",")
    transmission = np.interp(integration_wavelengths, transmission_table[:, 0], transmission_table[:, 1])
    excess = integrated_excess(fitted_t, fitted_f, integration_wavelengths, None, args.chunk_size)
    transmitted_excess = integrated_excess(fitted_t, fitted_f, integration_wavelengths, transmission, args.chunk_size)
    frp = SOURCE_EMISSIVITY * SOURCE_PIXEL_AREA_M2 * excess
    aperture_area = np.pi * (APERTURE_DIAMETER_M / 2) ** 2
    sensor_power = SOURCE_EMISSIVITY * SOURCE_PIXEL_AREA_M2 * transmitted_excess * aperture_area / (np.pi * SCENE_DISTANCE_M**2)
    thermal_resistance = THERMAL_LENGTH_M / (THERMAL_CONDUCTIVITY_W_MK * THERMAL_CROSS_SECTION_M2)
    detector_temperature = AMBIENT_TEMPERATURE_K + sensor_power * thermal_resistance

    maps = {
        "smoke_scale": np.zeros(fire.shape, np.float32),
        "vegetation_scale": np.zeros(fire.shape, np.float32),
        "fire_temperature_k": np.full(fire.shape, AMBIENT_TEMPERATURE_K, np.float32),
        "fire_filling_factor": np.zeros(fire.shape, np.float32),
        "frp_w": np.zeros(fire.shape, np.float32),
        "sensor_power_w": np.zeros(fire.shape, np.float32),
        "detector_temperature_k": np.full(fire.shape, AMBIENT_TEMPERATURE_K, np.float32),
    }
    for name, values in (
        ("smoke_scale", smoke_scale),
        ("vegetation_scale", vegetation_scale),
        ("fire_temperature_k", fitted_t),
        ("fire_filling_factor", fitted_f),
        ("frp_w", frp),
        ("sensor_power_w", sensor_power),
        ("detector_temperature_k", detector_temperature),
    ):
        maps[name][fire] = values
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, values in maps.items():
        np.save(args.output_dir / f"{name}.npy", values)
    save_json(
        args.output_dir / "thermal_model_metadata.json",
        {
            "sequential_fit_nm": {"smoke": [float(wavelengths.min()), 600.0], "vegetation": [600.0, 800.0], "thermal": [args.fit_min_nm, args.fit_max_nm]},
            "fire_temperature_bounds_k": [args.temperature_min, args.temperature_max],
            "integration_range_um": list(SOURCE_INTEGRATION_UM),
            "ambient_temperature_k": AMBIENT_TEMPERATURE_K,
            "pixel_area_m2": SOURCE_PIXEL_AREA_M2,
            "emissivity": SOURCE_EMISSIVITY,
            "scene_distance_m": SCENE_DISTANCE_M,
            "aperture_interpretation": "25 cm aperture diameter; collection area = pi*(D/2)^2",
            "aperture_diameter_m": APERTURE_DIAMETER_M,
            "thermal_length_m": THERMAL_LENGTH_M,
            "thermal_conductivity_w_mk": THERMAL_CONDUCTIVITY_W_MK,
            "thermal_cross_section_m2": THERMAL_CROSS_SECTION_M2,
        },
    )


if __name__ == "__main__":
    main()
