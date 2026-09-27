"""Create data-derived Extended Data diagnostics used by the wildfire workflow."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import CLASS_NAMES, FIRE_SWIR_THRESHOLD, TEST_SCENE_IDS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--swir-intensity", type=Path)
    parser.add_argument("--rgb", type=Path)
    parser.add_argument("--thermal-dir", type=Path)
    parser.add_argument("--probability-cube", type=Path)
    parser.add_argument("--scene-manifest", type=Path)
    return parser.parse_args()


def swir_panels(path: Path, output_dir: Path) -> None:
    intensity = np.load(path)
    figure, axes = plt.subplots(1, 3, figsize=(10, 3), constrained_layout=True)
    finite = intensity[np.isfinite(intensity)]
    axes[0].hist(finite, bins=200, color="0.3")
    axes[0].axvline(FIRE_SWIR_THRESHOLD, color="red", ls="--")
    axes[0].set(xlabel="Integrated intensity above 2000 nm", ylabel="Pixel count")
    axes[1].imshow(intensity, cmap="inferno")
    axes[1].set_title("SWIR integrated intensity")
    axes[2].imshow(intensity > FIRE_SWIR_THRESHOLD, cmap="gray")
    axes[2].set_title(f"Fire mask: intensity > {FIRE_SWIR_THRESHOLD:g}")
    axes[1].axis("off")
    axes[2].axis("off")
    figure.savefig(output_dir / "extended_data_swir_fire_detection.pdf")
    figure.savefig(output_dir / "extended_data_swir_fire_detection.png", dpi=300)
    plt.close(figure)


def thermal_panels(folder: Path, rgb_path: Path | None, output_dir: Path) -> None:
    names = ["fire_temperature_k", "fire_filling_factor", "frp_w", "detector_temperature_k"]
    titles = ["Fire temperature (K)", "Effective filling factor", "FRP (W)", "Detector temperature (K)"]
    count = len(names) + int(rgb_path is not None)
    figure, axes = plt.subplots(1, count, figsize=(3 * count, 3), constrained_layout=True)
    axes = np.atleast_1d(axes)
    offset = 0
    if rgb_path:
        rgb = np.load(rgb_path)
        axes[0].imshow(np.clip(rgb / max(np.nanpercentile(rgb, 99.5), 1e-12), 0, 1))
        axes[0].set_title("RGB")
        axes[0].axis("off")
        offset = 1
    for axis, name, title in zip(axes[offset:], names, titles):
        image = axis.imshow(np.load(folder / f"{name}.npy"), cmap="inferno")
        axis.set_title(title)
        axis.axis("off")
        figure.colorbar(image, ax=axis, shrink=0.75)
    figure.savefig(output_dir / "extended_data_thermal_model.pdf")
    figure.savefig(output_dir / "extended_data_thermal_model.png", dpi=300)
    plt.close(figure)


def probability_panels(path: Path, output_dir: Path) -> None:
    probability = np.load(path)
    if probability.shape[-1] != len(CLASS_NAMES):
        raise ValueError("Probability cube must contain five classes on its final axis.")
    figure, axes = plt.subplots(1, 5, figsize=(13, 2.7), constrained_layout=True)
    for index, (axis, name) in enumerate(zip(axes, CLASS_NAMES)):
        image = axis.imshow(probability[..., index], vmin=0, vmax=1, cmap="viridis")
        axis.set_title(name.replace("_", " "))
        axis.axis("off")
    figure.colorbar(image, ax=axes, label="Softmax probability", shrink=0.8)
    figure.savefig(output_dir / "extended_data_probability_maps.pdf")
    figure.savefig(output_dir / "extended_data_probability_maps.png", dpi=300)
    plt.close(figure)


def dataset_table(path: Path, output_dir: Path) -> None:
    table = pd.read_csv(path)
    table["manuscript_split"] = np.where(table.scene_id.isin(TEST_SCENE_IDS), "held-out test", "training pool")
    table[["scene_id", "manuscript_split"]].drop_duplicates().sort_values("manuscript_split").to_csv(
        output_dir / "extended_data_scene_split.csv", index=False
    )


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.swir_intensity:
        swir_panels(args.swir_intensity, args.output_dir)
    if args.thermal_dir:
        thermal_panels(args.thermal_dir, args.rgb, args.output_dir)
    if args.probability_cube:
        probability_panels(args.probability_cube, args.output_dir)
    if args.scene_manifest:
        dataset_table(args.scene_manifest, args.output_dir)
    if not any((args.swir_intensity, args.thermal_dir, args.probability_cube, args.scene_manifest)):
        raise ValueError("Provide at least one Extended Data input.")


if __name__ == "__main__":
    main()
