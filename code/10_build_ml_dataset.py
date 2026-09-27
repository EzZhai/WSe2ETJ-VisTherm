"""Build leak-free 18-scene training/validation datasets with 75/20/5 sampling."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt

from config import (
    BOUNDARY_DISTANCE_PIXELS,
    CLASS_NAMES,
    CLASS_VALUES,
    CORE_DISTANCE_PIXELS,
    NORMALIZATION_PERCENTILE,
    RANDOM_SEED,
    SPATIAL_SAMPLE_FRACTIONS,
    TEST_SCENE_IDS,
    TRAIN_SAMPLES_PER_CLASS,
    VALIDATION_SAMPLES_PER_CLASS,
    save_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene_manifest", type=Path, help="CSV with scene_id, label_path, and modality-path columns.")
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--modality", action="append", required=True, help="NAME=COLUMN, repeat for each input representation.")
    parser.add_argument("--allow-nonmanuscript-scene-count", action="store_true")
    return parser.parse_args()


def resolve(path_value: str, manifest: Path) -> Path:
    path = Path(path_value)
    return path if path.is_absolute() else manifest.parent / path


def hwc(cube: np.ndarray, spatial_shape: tuple[int, int]) -> np.ndarray:
    if cube.ndim == 2 and cube.shape == spatial_shape:
        return cube[..., None]
    if cube.ndim != 3:
        raise ValueError(f"Expected a 2-D/3-D modality cube, found {cube.shape}.")
    if cube.shape[:2] == spatial_shape:
        return cube
    if cube.shape[1:] == spatial_shape:
        return np.moveaxis(cube, 0, -1)
    raise ValueError(f"Cube {cube.shape} does not match label shape {spatial_shape}.")


def spatial_pool(mask: np.ndarray, pool: str) -> np.ndarray:
    distance = distance_transform_edt(mask)
    if pool == "core":
        selected = distance >= CORE_DISTANCE_PIXELS
    elif pool == "boundary":
        selected = (distance > 0) & (distance < BOUNDARY_DISTANCE_PIXELS)
    else:
        selected = (distance >= BOUNDARY_DISTANCE_PIXELS) & (distance < CORE_DISTANCE_PIXELS)
    return np.argwhere(selected)


def balanced_take(
    queues: dict[str, np.ndarray],
    offsets: dict[str, int],
    count: int,
) -> list[tuple[str, int, int]]:
    selected: list[tuple[str, int, int]] = []
    scene_ids = sorted(queues)
    while len(selected) < count:
        progress = False
        for scene_id in scene_ids:
            offset = offsets[scene_id]
            if offset < len(queues[scene_id]):
                row, column = queues[scene_id][offset]
                selected.append((scene_id, int(row), int(column)))
                offsets[scene_id] += 1
                progress = True
                if len(selected) == count:
                    break
        if not progress:
            raise ValueError(f"Only {len(selected)} of {count} balanced samples are available.")
    return selected


def pool_counts(total: int) -> dict[str, int]:
    return {
        "core": int(round(total * SPATIAL_SAMPLE_FRACTIONS["core"])),
        "intermediate": int(round(total * SPATIAL_SAMPLE_FRACTIONS["intermediate"])),
        "boundary": total - int(round(total * SPATIAL_SAMPLE_FRACTIONS["core"])) - int(round(total * SPATIAL_SAMPLE_FRACTIONS["intermediate"])),
    }


def main() -> None:
    args = parse_args()
    manifest = pd.read_csv(args.scene_manifest)
    required = {"scene_id", "label_path"}
    if missing := required - set(manifest.columns):
        raise ValueError(f"Manifest is missing columns: {sorted(missing)}")
    if manifest.scene_id.duplicated().any():
        raise ValueError("Scene manifest must contain exactly one row per scene_id.")
    modalities = dict(item.split("=", 1) for item in args.modality)
    if missing := set(modalities.values()) - set(manifest.columns):
        raise ValueError(f"Manifest is missing modality columns: {sorted(missing)}")
    scene_ids = set(manifest.scene_id)
    missing_test = set(TEST_SCENE_IDS) - scene_ids
    if missing_test:
        raise ValueError(f"The three manuscript test scenes must be present: {sorted(missing_test)}")
    if not args.allow_nonmanuscript_scene_count and len(scene_ids) != 21:
        raise ValueError(f"The manuscript dataset contains 21 scenes; manifest contains {len(scene_ids)}.")
    training_manifest = manifest.loc[~manifest.scene_id.isin(TEST_SCENE_IDS)].copy()
    if not args.allow_nonmanuscript_scene_count and training_manifest.scene_id.nunique() != 18:
        raise ValueError("Exactly 18 non-test scenes are required for manuscript training.")

    rng = np.random.default_rng(RANDOM_SEED)
    labels_by_scene = {
        row.scene_id: np.load(resolve(row.label_path, args.scene_manifest)) for row in training_manifest.itertuples(index=False)
    }
    records = {"train": [], "validation": []}
    train_counts = pool_counts(TRAIN_SAMPLES_PER_CLASS)
    validation_counts = pool_counts(VALIDATION_SAMPLES_PER_CLASS)
    for class_value, class_name in zip(CLASS_VALUES, CLASS_NAMES):
        for pool in ("core", "intermediate", "boundary"):
            queues: dict[str, np.ndarray] = {}
            for scene_id, labels in labels_by_scene.items():
                coordinates = spatial_pool(labels == class_value, pool)
                rng.shuffle(coordinates)
                queues[scene_id] = coordinates
            offsets = defaultdict(int)
            for split, count in (("train", train_counts[pool]), ("validation", validation_counts[pool])):
                selected = balanced_take(queues, offsets, count)
                records[split].extend(
                    {
                        "scene_id": scene_id,
                        "row": row,
                        "column": column,
                        "class_value": int(class_value),
                        "class_name": class_name,
                        "spatial_pool": pool,
                    }
                    for scene_id, row, column in selected
                )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    frames = {split: pd.DataFrame(rows) for split, rows in records.items()}
    for split, frame in frames.items():
        frame.to_csv(args.output_dir / f"{split}_coordinates.csv", index=False)
    manifest_index = training_manifest.set_index("scene_id")
    for modality, column in modalities.items():
        cubes: dict[str, np.ndarray] = {}
        scales: dict[str, float] = {}
        for scene_id, labels in labels_by_scene.items():
            cube = hwc(np.load(resolve(manifest_index.loc[scene_id, column], args.scene_manifest), mmap_mode="r"), labels.shape)
            scale = float(np.nanpercentile(np.abs(cube), NORMALIZATION_PERCENTILE))
            cubes[scene_id] = cube
            scales[scene_id] = scale if np.isfinite(scale) and scale > 0 else 1.0
        for split, frame in frames.items():
            features = np.stack(
                [cubes[row.scene_id][row.row, row.column] / scales[row.scene_id] for row in frame.itertuples(index=False)]
            ).astype(np.float32)
            np.savez_compressed(
                args.output_dir / f"{modality}_{split}.npz",
                X=features,
                y=frame.class_value.to_numpy(np.int16),
                scene_id=frame.scene_id.to_numpy(str),
                row=frame.row.to_numpy(np.int32),
                column=frame.column.to_numpy(np.int32),
            )
        save_json(args.output_dir / f"{modality}_normalization_scales.json", scales)
    save_json(
        args.output_dir / "dataset_metadata.json",
        {
            "scene_count": len(scene_ids),
            "training_scene_count": training_manifest.scene_id.nunique(),
            "held_out_test_scene_ids": list(TEST_SCENE_IDS),
            "training_samples_per_class": TRAIN_SAMPLES_PER_CLASS,
            "validation_samples_per_class": VALIDATION_SAMPLES_PER_CLASS,
            "spatial_sampling_fractions": SPATIAL_SAMPLE_FRACTIONS,
            "core_distance_pixels": CORE_DISTANCE_PIXELS,
            "boundary_distance_pixels": BOUNDARY_DISTANCE_PIXELS,
            "normalization": f"per-scene global absolute {NORMALIZATION_PERCENTILE}th percentile",
            "random_seed": RANDOM_SEED,
        },
    )


if __name__ == "__main__":
    main()
