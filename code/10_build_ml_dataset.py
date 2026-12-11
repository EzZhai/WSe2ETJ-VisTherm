"""Build common-pixel datasets using the executed V6 split and random GT sampling."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from config import CLASS_VALUES, SAMPLING_SEED, save_json
from model_io import PACKAGE, read_json, load_scene_manifest


def sample_coordinates(table, split):
    """Reproduce the original class-conditional SeedSequence draws exactly."""
    rows = []
    lookup = table.set_index("scene_id")
    for split_index, name in enumerate(["train", "val"]):
        scenes = sorted(
            split["train_scene_ids" if name == "train" else "validation_scene_ids"]
        )
        gt = {s: np.load(lookup.loc[s, "label_path"]) for s in scenes}
        for class_value in CLASS_VALUES:
            c = int(class_value)
            count = (
                500 if name == "train" and c == 0 else 1000 if name == "train" else 300
            )
            ids = [np.flatnonzero(gt[s].ravel() == c) for s in scenes]
            sizes = np.array([len(z) for z in ids])
            cum = np.r_[0, np.cumsum(sizes)]
            total = int(cum[-1])
            if total < count:
                raise ValueError(f"Not enough class {c} pixels in {name}")
            rng = np.random.default_rng(
                np.random.SeedSequence([SAMPLING_SEED, split_index, c])
            )
            ranks = rng.choice(total, size=count, replace=False)
            owner = np.searchsorted(cum[1:], ranks, side="right")
            for index, (rank, j) in enumerate(zip(ranks, owner)):
                flat = int(ids[j][int(rank - cum[j])])
                width = gt[scenes[j]].shape[1]
                rows.append(
                    dict(
                        split=name,
                        class_value=c,
                        class_sample_index=index,
                        scene_id=scenes[j],
                        row=flat // width,
                        column=flat % width,
                    )
                )
    return pd.DataFrame(rows)


def build(
    manifest, output, modalities, resample=False, coordinates=PACKAGE / "metadata"
):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    table = load_scene_manifest(manifest)
    lookup = table.set_index("scene_id")
    split = read_json(PACKAGE / "metadata/split_manifest.json")
    train = set(split["train_scene_ids"])
    val = set(split["validation_scene_ids"])
    test = set(split["test_scene_ids"])
    if train & val or (train | val) & test:
        raise ValueError("Overlapping split scene IDs")
    combined = sample_coordinates(table, split) if resample else None
    for name, allowed in [("train", train), ("val", val)]:
        z = (
            combined[combined.split == name].reset_index(drop=True)
            if resample
            else pd.read_csv(Path(coordinates) / f"{name}_coordinates.csv")
        )
        if (
            not set(z.scene_id) <= allowed
            or z.duplicated(["scene_id", "row", "column"]).any()
        ):
            raise ValueError("Invalid or duplicated sample coordinates")
        z.to_csv(output / f"{name}_coordinates.csv", index=False)
        labels = np.searchsorted(CLASS_VALUES, z.class_value.to_numpy()).astype(
            np.int32
        )
        np.save(output / f"{name}_labels.npy", labels)
        for tech in modalities:
            column = tech + "_path"
            if column not in table:
                raise ValueError(f"Missing normalized feature column {column}")
            values = None
            for scene, g in z.groupby("scene_id"):
                cube = np.load(lookup.loc[scene, column], mmap_mode="r")
                gt = np.load(lookup.loc[scene, "label_path"])
                r = g.row.to_numpy()
                c = g.column.to_numpy()
                if cube.shape[:2] != gt.shape or not np.array_equal(
                    gt[r, c], g.class_value
                ):
                    raise ValueError("Feature/reference grid or class mismatch")
                if values is None:
                    values = np.empty((len(z), cube.shape[-1]), np.float32)
                values[g.index] = cube[r, c]
            if not np.isfinite(values).all():
                raise ValueError("Nonfinite normalized features")
            folder = output / tech
            folder.mkdir(exist_ok=True)
            np.save(
                folder / ("train.npy" if name == "train" else "validation.npy"), values
            )
    save_json(output / "split_manifest.json", split)
    save_json(
        output / "dataset_metadata.json",
        dict(
            seed=SAMPLING_SEED,
            training_pixels=4500,
            validation_pixels=1500,
            modalities=modalities,
            normalization="Input feature cubes are already normalized once over the full candidate cube",
            sampling="Uniform within each reference class without replacement; no spatial or scene quotas",
            coordinate_source="resampled" if resample else "archived V6 coordinates",
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scene_manifest", type=Path)
    p.add_argument("output_dir", type=Path)
    p.add_argument("--modalities", nargs="+", required=True)
    p.add_argument("--resample", action="store_true")
    p.add_argument("--coordinates", type=Path, default=PACKAGE / "metadata")
    a = p.parse_args()
    build(a.scene_manifest, a.output_dir, a.modalities, a.resample, a.coordinates)


if __name__ == "__main__":
    main()
