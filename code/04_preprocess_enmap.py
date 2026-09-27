"""Convert EnMAP reflectance to manuscript-defined TOA radiance."""

from __future__ import annotations

import argparse
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from config import as_hwc, load_vector, save_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reflectance_cube", type=Path)
    parser.add_argument("wavelengths", type=Path)
    parser.add_argument("direct_solar_irradiance", type=Path)
    parser.add_argument("upward_transmission", type=Path)
    parser.add_argument("metadata_xml", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--reflectance-scale", type=float, default=1.0)
    return parser.parse_args()


def sun_zenith_degrees(path: Path) -> float:
    root = ET.parse(path).getroot()
    values: dict[str, float] = {}
    for element in root.iter():
        name = element.tag.split("}")[-1].lower()
        if element.text:
            try:
                values[name] = float(element.text.strip())
            except ValueError:
                pass
    for key in ("sunzenithangle", "sun_zenith_angle", "solarzenithangle"):
        if key in values:
            return values[key]
    for key in ("sunelevationangle", "sun_elevation_angle", "solarelevationangle"):
        if key in values:
            return 90.0 - values[key]
    raise ValueError(f"Could not find solar zenith/elevation in {path}.")


def interpolate(values: np.ndarray, wavelengths: np.ndarray) -> np.ndarray:
    if values.ndim == 1 and values.size == wavelengths.size:
        return values
    if values.ndim == 2 and values.shape[1] >= 2:
        return np.interp(wavelengths, values[:, 0], values[:, 1])
    raise ValueError("Ancillary spectrum must match EnMAP bands or contain wavelength,value columns.")


def rgb_quicklook(cube: np.ndarray, wavelengths: np.ndarray) -> np.ndarray:
    indices = [int(np.argmin(abs(wavelengths - target))) for target in (665.0, 560.0, 490.0)]
    rgb = cube[..., indices]
    scale = np.nanpercentile(rgb, 99.5, axis=(0, 1))
    return np.clip(rgb / np.maximum(scale, 1e-12), 0, 1)


def main() -> None:
    args = parse_args()
    wavelengths = load_vector(args.wavelengths)
    reflectance = as_hwc(np.load(args.reflectance_cube), wavelengths.size).astype(np.float32)
    reflectance *= args.reflectance_scale
    irradiance = interpolate(np.loadtxt(args.direct_solar_irradiance, delimiter=","), wavelengths)
    transmission = interpolate(np.loadtxt(args.upward_transmission, delimiter=","), wavelengths)
    zenith = sun_zenith_degrees(args.metadata_xml)
    toa = reflectance * irradiance * np.cos(np.deg2rad(zenith)) / np.pi * transmission
    silicon = (wavelengths >= 400.0) & (wavelengths <= 1000.0)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.save(args.output_dir / "toa_radiance_full.npy", toa.astype(np.float32))
    np.save(args.output_dir / "toa_radiance_si.npy", toa[..., silicon].astype(np.float32))
    np.save(args.output_dir / "wavelength_full_nm.npy", wavelengths)
    np.save(args.output_dir / "wavelength_si_nm.npy", wavelengths[silicon])
    np.save(args.output_dir / "rgb.npy", rgb_quicklook(toa, wavelengths).astype(np.float32))
    save_json(
        args.output_dir / "preprocessing_metadata.json",
        {
            "equation": "L_TOA = reflectance * E_direct * cos(SZA) / pi * upward_transmission",
            "solar_zenith_deg": zenith,
            "path_radiance": 0.0,
            "silicon_range_nm": [400.0, 1000.0],
            "reflectance_scale": args.reflectance_scale,
        },
    )


if __name__ == "__main__":
    main()
