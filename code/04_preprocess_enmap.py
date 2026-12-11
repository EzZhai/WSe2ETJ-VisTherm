"""Convert a prepared, aligned EnMAP reflectance cube to TOA radiance.
Reuse archived TOA/RGB inputs when reproducing the saved V6 figures exactly.
"""

import argparse
from pathlib import Path
import numpy as np
from config import as_hwc, save_json


def sun_zenith_degrees(path):
    import xml.etree.ElementTree as ET

    root = ET.parse(path).getroot()
    for element in root.iter():
        name = element.tag.split("}")[-1].lower()
        if name in ["sunelevationangle", "solarelevationangle", "sun_elevation_angle"]:
            center = next(
                (
                    child
                    for child in element
                    if child.tag.split("}")[-1].lower() == "center"
                ),
                None,
            )
            text = center.text if center is not None else element.text
            try:
                return 90.0 - float(text)
            except (TypeError, ValueError):
                pass
    for element in root.iter():
        if element.tag.split("}")[-1].lower() in [
            "scenesza",
            "sunzenithangle",
            "sun_zenith_angle",
            "solarzenithangle",
        ]:
            try:
                return float(element.text)
            except (TypeError, ValueError):
                pass
    raise ValueError("No scene-center solar angle in metadata XML")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reflectance_cube", type=Path)
    p.add_argument("ancillary", type=Path)
    p.add_argument("metadata_xml", type=Path)
    p.add_argument("output_dir", type=Path)
    p.add_argument(
        "--solar-key",
        choices=[
            "solar_archived_W_m2_nm",
            "solar_direct_W_m2_nm",
            "solar_global_tilt_W_m2_nm",
        ],
        default="solar_archived_W_m2_nm",
        help="Record explicitly which irradiance definition is used",
    )
    a = p.parse_args()
    z = np.load(a.ancillary)
    wl = z["wavelength_nm"]
    cube = as_hwc(np.load(a.reflectance_cube), len(wl)).astype(np.float32)
    cube = np.clip(np.where(np.isfinite(cube), cube, 0), 0, 1.5)
    zenith = sun_zenith_degrees(a.metadata_xml)
    factor = (
        z[a.solar_key].astype(np.float32)
        * max(0.0, float(np.cos(np.deg2rad(zenith))))
        / np.pi
    ).astype(np.float32)
    toa = cube * factor * np.clip(z["transmission"].astype(np.float32), 0, 1)
    a.output_dir.mkdir(parents=True, exist_ok=True)
    np.save(a.output_dir / "toa.npy", np.moveaxis(toa, -1, 0))
    np.save(a.output_dir / "wavelength_nm.npy", wl)
    save_json(
        a.output_dir / "metadata.json",
        dict(
            solar_zenith_deg=zenith,
            solar_key=a.solar_key,
            formula="rho * E * cos(SZA) / pi * tau",
            path_radiance=0,
            layout="CHW",
        ),
    )


if __name__ == "__main__":
    main()
