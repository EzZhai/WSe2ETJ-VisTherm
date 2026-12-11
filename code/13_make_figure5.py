"""Plot pooled confusion matrices and test IoU curves from core-model outputs."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import CLASS_NAMES
from model_io import read_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    p.add_argument("output_dir", type=Path)
    p.add_argument("--channels", type=int, default=10)
    a = p.parse_args()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    matrices = []
    for home in sorted(a.results.iterdir()):
        if not home.is_dir():
            continue
        for folder in sorted(home.glob("channels_*")):
            k = int(folder.name.split("_")[-1])
            path = folder / "test_predictions/aggregate_metrics.json"
            if not path.exists():
                continue
            m = read_json(path)
            row = dict(technology=home.name, channels=k, mean_iou=m["mean_iou"])
            for c, name in zip([0, 1, 11, 300, 400], CLASS_NAMES):
                row[name + "_iou"] = m["per_class"][str(c)]["iou"]
                row[name + "_precision"] = m["per_class"][str(c)]["precision"]
            rows.append(row)
            if (
                k == a.channels and home.name in ["ETJ_200K", "VNIR", "SWIR", "TOA"]
            ) or (k == 3 and home.name == "RGB"):
                matrices.append(
                    (
                        home.name,
                        np.load(
                            folder / "test_predictions/confusion_column_normalized.npy"
                        ),
                    )
                )
    if not rows:
        raise ValueError("No held-out test metrics; run inference first")
    table = pd.DataFrame(rows)
    table.to_csv(a.output_dir / "test_curve_data.csv", index=False)
    if matrices:
        fig, axes = plt.subplots(
            1,
            len(matrices),
            figsize=(3.1 * len(matrices), 3.4),
            squeeze=False,
            constrained_layout=True,
        )
        for ax, (name, cm) in zip(axes[0], matrices):
            ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
            for i in range(5):
                for j in range(5):
                    ax.text(
                        j,
                        i,
                        f"{cm[i,j]:.2f}" if np.isfinite(cm[i, j]) else "-",
                        ha="center",
                        va="center",
                        fontsize=8,
                        color="white" if cm[i, j] > 0.55 else "black",
                    )
            ax.set_xticks(range(5), CLASS_NAMES, rotation=45, ha="right")
            ax.set_yticks(range(5), CLASS_NAMES)
            ax.set(title=name, xlabel="Predicted class", ylabel="Reference class")
        for ext in ["png", "svg", "pdf"]:
            fig.savefig(a.output_dir / f"figure5_confusions.{ext}", dpi=300)
        plt.close(fig)
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.8), constrained_layout=True)
    for name, ax in zip(["mean"] + list(CLASS_NAMES), axes.ravel()):
        column = "mean_iou" if name == "mean" else name + "_iou"
        for tech, g in table.groupby("technology"):
            g = g.sort_values("channels")
            ax.plot(g.channels, g[column], marker="o", ms=3, label=tech)
        ax.set(title=name, xlabel="Channels", ylabel="IoU", ylim=(0, 1))
    axes.ravel()[-1].legend(fontsize=7)
    for ext in ["png", "svg", "pdf"]:
        fig.savefig(a.output_dir / f"figure5_iou.{ext}", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
