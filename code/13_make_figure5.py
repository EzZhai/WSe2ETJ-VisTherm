"""Create Figure 5 confusion, IoU, and optional scene-product panels."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import CLASS_NAMES


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--results", action="append", required=True, help="NAME=RESULTS_DIR, repeat for each modality.")
    parser.add_argument("--etj-name", default="ETJ")
    parser.add_argument("--si-name", default="Si+spec.")
    parser.add_argument("--scene-panel-csv", type=Path, help="Optional CSV with panel,path,cmap columns for Figure 5a products.")
    return parser.parse_args()


def load_confusion(folder: Path) -> np.ndarray:
    candidates = [
        folder / "test_predictions" / "aggregate_test_confusion_column_normalized.npy",
        folder / "validation_confusion_column_normalized.npy",
    ]
    for path in candidates:
        if path.exists():
            return np.load(path)
    raise FileNotFoundError(f"No column-normalized confusion matrix found in {folder}.")


def plot_confusions(results: dict[str, Path], etj: str, si: str, output_dir: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(8.1, 3.6), constrained_layout=True)
    for axis, name in zip(axes, (etj, si)):
        matrix = 100 * load_confusion(results[name])
        image = axis.imshow(matrix, vmin=0, vmax=100, cmap="Blues")
        for row in range(matrix.shape[0]):
            for column in range(matrix.shape[1]):
                axis.text(column, row, f"{matrix[row, column]:.0f}", ha="center", va="center", fontsize=8)
        axis.set_xticks(range(5), CLASS_NAMES, rotation=45, ha="right")
        axis.set_yticks(range(5), CLASS_NAMES)
        axis.set(title=name, xlabel="Predicted class", ylabel="Reference class")
    figure.colorbar(image, ax=axes, label="Column-normalized fraction (%)")
    figure.savefig(output_dir / "figure5_confusion_matrices.pdf")
    figure.savefig(output_dir / "figure5_confusion_matrices.png", dpi=300)
    plt.close(figure)


def plot_iou(results: dict[str, Path], output_dir: Path) -> None:
    figure, axes = plt.subplots(1, 5, figsize=(14, 2.8), sharey=True, constrained_layout=True)
    for name, folder in results.items():
        history = pd.read_csv(folder / "channel_selection_history.csv")
        for axis, class_name in zip(axes, CLASS_NAMES):
            axis.plot(history.channel_count, history[f"iou_{class_name}"], marker="o", ms=2.5, label=name)
    for axis, class_name in zip(axes, CLASS_NAMES):
        axis.set(title=class_name.replace("_", " "), xlabel="Selected channels", ylim=(0, 1))
    axes[0].set_ylabel("IoU")
    axes[-1].legend(frameon=False, bbox_to_anchor=(1.02, 1), loc="upper left")
    figure.savefig(output_dir / "figure5_iou_curves.pdf")
    figure.savefig(output_dir / "figure5_iou_curves.png", dpi=300)
    plt.close(figure)


def plot_scene_products(table_path: Path, output_dir: Path) -> None:
    table = pd.read_csv(table_path)
    figure, axes = plt.subplots(1, len(table), figsize=(3 * len(table), 3), constrained_layout=True)
    axes = np.atleast_1d(axes)
    for axis, row in zip(axes, table.itertuples(index=False)):
        path = Path(row.path)
        data = np.load(path if path.is_absolute() else table_path.parent / path)
        axis.imshow(data, cmap=getattr(row, "cmap", None) or None)
        axis.set_title(row.panel)
        axis.axis("off")
    figure.savefig(output_dir / "figure5_scene_products.pdf")
    figure.savefig(output_dir / "figure5_scene_products.png", dpi=300)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    results = {name: Path(path) for name, path in (item.split("=", 1) for item in args.results)}
    if args.etj_name not in results or args.si_name not in results:
        raise ValueError("--etj-name and --si-name must match names supplied through --results.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot_confusions(results, args.etj_name, args.si_name, args.output_dir)
    plot_iou(results, args.output_dir)
    if args.scene_panel_csv:
        plot_scene_products(args.scene_panel_csv, args.output_dir)


if __name__ == "__main__":
    main()
