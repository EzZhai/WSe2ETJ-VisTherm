"""Resample an EnMAP raster onto the retained spectral axis and saved scene grid.
Supply the acquisition's wavelength vector, reflectance scaling, and recorded
rotation/crop geometry explicitly. Manual smoke masks must use this same grid.
"""

import argparse
from pathlib import Path
import numpy as np
import rasterio
from affine import Affine
from scipy import ndimage
from scipy.interpolate import interp1d
from config import save_json


def rotate_with_transform(
    array: np.ndarray, transform: Affine, angle_deg: float
) -> tuple[np.ndarray, Affine]:
    """Rotate an array and update its affine transform."""
    rotated = ndimage.rotate(
        array,
        angle_deg,
        reshape=True,
        order=1,
        mode="constant",
        cval=0.0,
        prefilter=False,
    )
    angle_rad = np.deg2rad(angle_deg)
    cos_angle = np.cos(angle_rad)
    sin_angle = np.sin(angle_rad)
    rotation_rc = np.asarray(
        [[cos_angle, sin_angle], [-sin_angle, cos_angle]], dtype=np.float64
    )
    input_center_rc = (np.asarray(array.shape, dtype=np.float64) - 1.0) / 2.0
    output_center_rc = (np.asarray(rotated.shape, dtype=np.float64) - 1.0) / 2.0
    offset_rc = input_center_rc - rotation_rc @ output_center_rc
    swap_xy_rc = np.asarray([[0.0, 1.0], [1.0, 0.0]])
    rotation_xy = swap_xy_rc @ rotation_rc @ swap_xy_rc
    offset_xy = swap_xy_rc @ offset_rc
    half_pixel = np.asarray([0.5, 0.5])
    corner_offset_xy = rotation_xy @ half_pixel + offset_xy - half_pixel
    output_to_input = Affine(
        rotation_xy[0, 0],
        rotation_xy[0, 1],
        corner_offset_xy[0],
        rotation_xy[1, 0],
        rotation_xy[1, 1],
        corner_offset_xy[1],
    )
    rotated_transform = transform * output_to_input
    return (rotated, rotated_transform)


def crop_with_transform(
    array: np.ndarray, transform: Affine, row0: int, row1: int, col0: int, col1: int
) -> tuple[np.ndarray, Affine]:
    """Crop an array and update its affine transform."""
    if (
        row0 < 0
        or col0 < 0
        or row1 > array.shape[0]
        or (col1 > array.shape[1])
        or (row1 <= row0)
        or (col1 <= col0)
    ):
        raise ValueError(
            f"Invalid crop bounds {(row0, row1, col0, col1)} for array shape {array.shape}."
        )
    cropped = array[row0:row1, col0:col1]
    cropped_transform = transform * Affine.translation(col0, row0)
    return (cropped, cropped_transform)


def center_crop_with_transform(
    array: np.ndarray, transform: Affine, size: int
) -> tuple[np.ndarray, Affine]:
    """Center crop an array and update its affine transform."""
    height, width = array.shape
    if height < size or width < size:
        raise ValueError(
            f"Input shape {array.shape} is smaller than the requested crop size {size}."
        )
    row_start = (height - size) // 2
    col_start = (width - size) // 2
    cropped = array[row_start : row_start + size, col_start : col_start + size]
    cropped_transform = transform * Affine.translation(col_start, row_start)
    return (cropped, cropped_transform)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("spectral_raster", type=Path)
    p.add_argument("source_wavelengths", type=Path)
    p.add_argument("target_wavelengths", type=Path)
    p.add_argument(
        "geometry",
        type=Path,
        help="NPZ with best_angle_deg, bbox_r0r1c0c1 and center_size",
    )
    p.add_argument("output_dir", type=Path)
    p.add_argument("--reflectance-scale", type=float, required=True)
    a = p.parse_args()
    wl = np.load(a.source_wavelengths)
    target = np.load(a.target_wavelengths)
    geom = np.load(a.geometry)
    with rasterio.open(a.spectral_raster) as ds:
        data = ds.read().astype(np.float32) * a.reflectance_scale
        transform = ds.transform
        profile = ds.profile.copy()
    if len(wl) != data.shape[0]:
        raise ValueError("Source wavelength count does not match raster bands")
    order = np.argsort(wl)
    wl = wl[order]
    data = data[order]
    if not np.all(np.diff(wl) > 0):
        raise ValueError("Source wavelengths must be distinct")
    data = interp1d(wl, data, axis=0, bounds_error=True)(target).astype(np.float32)
    a.output_dir.mkdir(parents=True, exist_ok=True)
    output = None
    reference_transform = None
    for band in range(len(target)):
        rotated, tx = rotate_with_transform(
            data[band], transform, float(geom["best_angle_deg"])
        )
        cropped, tx = crop_with_transform(rotated, tx, *map(int, geom["bbox_r0r1c0c1"]))
        final, tx = center_crop_with_transform(cropped, tx, int(geom["center_size"]))
        if output is None:
            output = np.lib.format.open_memmap(
                a.output_dir / "reflectance.npy",
                mode="w+",
                dtype=np.float32,
                shape=(len(target), *final.shape),
            )
            reference_transform = tx
        output[band] = np.clip(
            np.nan_to_num(final, nan=0.0, posinf=0.0, neginf=0.0), 0, 1.5
        )
    output.flush()
    profile.update(
        driver="GTiff",
        count=1,
        height=output.shape[1],
        width=output.shape[2],
        transform=reference_transform,
        dtype="float32",
        nodata=None,
    )
    with rasterio.open(a.output_dir / "reference_grid.tif", "w", **profile) as ds:
        ds.write(output[0], 1)
    np.save(a.output_dir / "wavelength_nm.npy", target)
    save_json(
        a.output_dir / "grid_metadata.json",
        dict(
            rotation_deg=float(geom["best_angle_deg"]),
            bounding_box=list(map(int, geom["bbox_r0r1c0c1"])),
            center_size=int(geom["center_size"]),
            reflectance_scale=a.reflectance_scale,
            rotation_interpolation_order=1,
            layout="CHW",
            purpose="Explicit resampling helper; retain archived prepared cubes for identical historical pixel values",
        ),
    )


if __name__ == "__main__":
    main()
