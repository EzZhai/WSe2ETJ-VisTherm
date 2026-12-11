"""Download, filter, and majority-vote Dynamic World labels for EnMAP scenes."""

from __future__ import annotations

import argparse
import io
import logging
import tempfile
import zipfile
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import requests

from config import (
    DYNAMIC_WORLD_MIN_VALID_FRACTION,
    DYNAMIC_WORLD_SCALE_M,
    DYNAMIC_WORLD_SNOW_CLASS,
    DYNAMIC_WORLD_WINDOW_DAYS,
    ensure_dir,
    save_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--ee-project", required=True)
    return parser.parse_args()


def download_geotiff(url: str, target: Path) -> None:
    response = requests.get(url, timeout=180)
    response.raise_for_status()
    payload = response.content
    if payload[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            tif_name = next(
                name
                for name in archive.namelist()
                if name.lower().endswith((".tif", ".tiff"))
            )
            target.write_bytes(archive.read(tif_name))
    else:
        target.write_bytes(payload)


def valid_fraction(image, region, scale: int) -> float:
    value = (
        image.select("label")
        .mask()
        .unmask(0)
        .reduceRegion(
            reducer=__import__("ee").Reducer.mean(),
            geometry=region,
            scale=scale,
            maxPixels=1_000_000_000,
            bestEffort=True,
        )
        .get("label")
    )
    result = value.getInfo()
    return float(result or 0.0)


def majority_vote(paths: list[Path], output: Path) -> None:
    arrays = []
    profile = None
    for path in paths:
        with rasterio.open(path) as source:
            if profile is None:
                profile = source.profile
                shape = source.shape
                transform = source.transform
                crs = source.crs
            elif (
                source.shape != shape
                or source.transform != transform
                or source.crs != crs
            ):
                raise ValueError(
                    "Dynamic World downloads do not share one common grid."
                )
            arrays.append(source.read(1))
    stack = np.stack(arrays)
    stack[(stack == DYNAMIC_WORLD_SNOW_CLASS) | (stack > 8)] = 255
    counts = np.stack([(stack == label).sum(axis=0) for label in range(8)])
    labels = counts.argmax(axis=0).astype(np.uint8)
    labels[counts.max(axis=0) == 0] = 255
    profile.update(count=1, dtype="uint8", nodata=255, compress="deflate")
    with rasterio.open(output, "w", **profile) as destination:
        destination.write(labels, 1)


def main() -> None:
    import ee

    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    ee.Initialize(project=args.ee_project)
    catalog = pd.read_csv(args.catalog)
    required = {"enmap_item_id", "enmap_datetime", "enmap_bbox"}
    if missing := required - set(catalog.columns):
        raise ValueError(f"Catalog is missing columns: {sorted(missing)}")
    for row in catalog.drop_duplicates("enmap_item_id").itertuples(index=False):
        scene_dir = ensure_dir(args.output_dir / row.enmap_item_id)
        bbox = [float(value) for value in str(row.enmap_bbox).split(",")]
        region = ee.Geometry.Rectangle(bbox, geodesic=False)
        acquired = pd.Timestamp(row.enmap_datetime).to_pydatetime()
        start = (
            (acquired - timedelta(days=DYNAMIC_WORLD_WINDOW_DAYS)).date().isoformat()
        )
        end = (
            (acquired + timedelta(days=DYNAMIC_WORLD_WINDOW_DAYS + 1))
            .date()
            .isoformat()
        )
        collection = (
            ee.ImageCollection("GOOGLE/DYNAMICWORLD/V1")
            .filterBounds(region)
            .filterDate(start, end)
        )
        retained: list[Path] = []
        fractions: list[float] = []
        image_list = collection.toList(collection.size())
        for index in range(int(collection.size().getInfo())):
            image = ee.Image(image_list.get(index))
            fraction = valid_fraction(image, region, DYNAMIC_WORLD_SCALE_M)
            if fraction < DYNAMIC_WORLD_MIN_VALID_FRACTION:
                continue
            target = scene_dir / f"dynamic_world_{index:03d}.tif"
            url = (
                image.select("label")
                .unmask(255)
                .toUint8()
                .getDownloadURL(
                    {
                        "region": region,
                        "scale": DYNAMIC_WORLD_SCALE_M,
                        "format": "GEO_TIFF",
                    }
                )
            )
            download_geotiff(url, target)
            retained.append(target)
            fractions.append(fraction)
        if not retained:
            logging.warning(
                "No Dynamic World observations retained for %s", row.enmap_item_id
            )
            continue
        majority_vote(retained, scene_dir / "dynamic_world_majority_10m.tif")
        save_json(
            scene_dir / "dynamic_world_metadata.json",
            {
                "temporal_window_days": [
                    -DYNAMIC_WORLD_WINDOW_DAYS,
                    DYNAMIC_WORLD_WINDOW_DAYS,
                ],
                "minimum_valid_fraction": DYNAMIC_WORLD_MIN_VALID_FRACTION,
                "scale_m": DYNAMIC_WORLD_SCALE_M,
                "snow_and_invalid_excluded": True,
                "retained_observations": len(retained),
                "valid_fractions": fractions,
            },
        )
        logging.info("%s: retained %d observations", row.enmap_item_id, len(retained))


if __name__ == "__main__":
    main()
