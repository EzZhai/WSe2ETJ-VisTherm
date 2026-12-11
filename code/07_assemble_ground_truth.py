"""Align Dynamic World to EnMAP and assemble the five-class reference map."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.colors import BoundaryNorm, ListedColormap
from rasterio.warp import Resampling, reproject

from config import INVALID_LABEL, save_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dynamic_world", type=Path)
    parser.add_argument(
        "reference_raster",
        type=Path,
        help="EnMAP raster defining the 30 m output grid.",
    )
    parser.add_argument("fire_mask", type=Path)
    parser.add_argument("smoke_mask", type=Path)
    parser.add_argument("output_dir", type=Path)
    return parser.parse_args()


def align_dynamic_world(source_path: Path, reference) -> np.ndarray:
    destination = np.full(reference.shape, 255, dtype=np.uint8)
    with rasterio.open(source_path) as source:
        reproject(
            source=source.read(1),
            destination=destination,
            src_transform=source.transform,
            src_crs=source.crs,
            src_nodata=source.nodata,
            dst_transform=reference.transform,
            dst_crs=reference.crs,
            dst_nodata=255,
            resampling=Resampling.nearest,
        )
    return destination


def main() -> None:
    args = parse_args()
    with rasterio.open(args.reference_raster) as reference:
        dynamic_world = align_dynamic_world(args.dynamic_world, reference)
        profile = reference.profile.copy()
    fire = np.asarray(np.load(args.fire_mask), dtype=bool)
    smoke = np.asarray(np.load(args.smoke_mask), dtype=bool)
    if fire.shape != dynamic_world.shape or smoke.shape != dynamic_world.shape:
        raise ValueError(
            "Fire, smoke, and aligned Dynamic World maps must have identical shapes."
        )

    labels = np.full(dynamic_world.shape, INVALID_LABEL, dtype=np.int16)
    labels[np.isin(dynamic_world, [0, 3])] = 11
    labels[np.isin(dynamic_world, [1, 2, 4])] = 400
    labels[np.isin(dynamic_world, [5, 6, 7])] = 300
    labels[smoke & ~fire] = 1
    labels[fire] = 0

    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.save(args.output_dir / "ground_truth.npy", labels)
    profile.update(count=1, dtype="int16", nodata=INVALID_LABEL, compress="deflate")
    with rasterio.open(
        args.output_dir / "ground_truth.tif", "w", **profile
    ) as destination:
        destination.write(labels, 1)
    colors = ["#d7191c", "#bdbdbd", "#2c7bb6", "#d9a441", "#1a9641", "#ffffff"]
    display = np.full(labels.shape, 5, dtype=np.uint8)
    for index, value in enumerate([0, 1, 11, 300, 400]):
        display[labels == value] = index
    bounds = np.arange(7) - 0.5
    figure, axis = plt.subplots(figsize=(6, 6), constrained_layout=True)
    axis.imshow(
        display, cmap=ListedColormap(colors), norm=BoundaryNorm(bounds, len(colors))
    )
    axis.axis("off")
    figure.savefig(
        args.output_dir / "ground_truth.png", dpi=300, bbox_inches="tight", pad_inches=0
    )
    plt.close(figure)
    save_json(
        args.output_dir / "ground_truth_metadata.json",
        {
            "dynamic_world_mapping": {
                "waterbody_11": [0, 3],
                "vegetation_400": [1, 2, 4],
                "bare_land_300": [5, 6, 7],
            },
            "fire_label": 0,
            "smoke_label": 1,
            "invalid_label": INVALID_LABEL,
            "priority": "fire > smoke > Dynamic World background",
            "target_grid": "EnMAP 30 m",
        },
    )


if __name__ == "__main__":
    main()
