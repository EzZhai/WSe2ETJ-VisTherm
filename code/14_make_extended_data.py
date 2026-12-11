"""Export thermal maps or class-probability maps from saved model arrays."""

import argparse
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from config import CLASS_NAMES


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input_dir", type=Path)
    p.add_argument("output_dir", type=Path)
    p.add_argument("--kind", choices=["thermal", "probability"], required=True)
    a = p.parse_args()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    if a.kind == "thermal":
        fig, axes = plt.subplots(1, 2, figsize=(8, 4), constrained_layout=True)
        for ax, file, label in zip(
            axes,
            ["FRP_W.npy", "delta_temperature_K.npy"],
            ["FRP (W)", "Detector heating (K)"],
        ):
            z = np.load(a.input_dir / file)
            positive = z[z > 0]
            if not len(positive):
                ax.text(0.5, 0.5, "No positive values", ha="center")
                continue
            image = ax.imshow(
                np.ma.masked_less_equal(z, 0),
                norm=LogNorm(
                    max(positive.min(), 1e-12),
                    max(positive.max(), positive.min() * 1.01),
                ),
                cmap="inferno",
            )
            fig.colorbar(image, ax=ax, label=label)
            ax.set_axis_off()
    else:
        values = np.load(a.input_dir / "probabilities.npy", mmap_mode="r")
        fig, axes = plt.subplots(1, 5, figsize=(14, 3), constrained_layout=True)
        for i, (name, ax) in enumerate(zip(CLASS_NAMES, axes)):
            ax.imshow(values[..., i], vmin=0, vmax=1, cmap="viridis")
            ax.set_title(name)
            ax.set_axis_off()
    for ext in ["png", "svg", "pdf"]:
        fig.savefig(a.output_dir / f"extended_{a.kind}.{ext}", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
