"""Export logarithmic TCPR and full-grid fire-class LR weights for Figure 4."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from model_io import PACKAGE


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("response_archive", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("output_dir", type=Path)
    a = p.parse_args()
    z = np.load(a.response_archive)
    temps = z["temperature_K"]
    response = z["response"]
    wl = z["wavelength_nm"]
    channels = pd.read_csv(PACKAGE / "metadata/etj_channel_table.csv")
    if response.shape[1] != 196:
        raise ValueError("Expected the full 196-channel library")
    low = response[np.flatnonzero(temps == 200)[0]]
    high = response[np.flatnonzero(temps == 250)[0]]
    valid = (low != 0) & (high != 0) & np.isfinite(low) & np.isfinite(high)
    tcpr = np.full_like(low, np.nan)
    tcpr[valid] = np.log(np.abs(high[valid] / low[valid])) / 50.0
    selected_band = (wl >= 533) & (wl <= 739)
    mean = np.nanmean(tcpr[:, selected_band], axis=1)
    model = np.load(a.model)
    selected = model["selected_indices"]
    weight = np.full(196, np.nan)
    weight[selected] = model["weights"][0]
    weight /= max(np.nanmax(np.abs(weight)), 1e-12)
    a.output_dir.mkdir(parents=True, exist_ok=True)
    channels["mean_TCPR_K_inverse"] = mean
    channels["normalized_fire_LR_weight"] = weight
    channels.to_csv(a.output_dir / "figure4_channel_data.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), constrained_layout=True)
    for branch, ax in enumerate(axes):
        sl = slice(branch * 98, (branch + 1) * 98)
        ax.plot(channels.iloc[sl].vtg_V, mean[sl], color="#2166AC")
        twin = ax.twinx()
        twin.plot(channels.iloc[sl].vtg_V, weight[sl], color="#555555", ls="--")
        ax.set(
            xlabel="Top-gate voltage (V)",
            ylabel="Mean TCPR (K$^{-1}$)",
            title=f"Bottom gate {[-4,-.5][branch]} V",
        )
        twin.set_ylabel("Normalized fire-class LR weight")
    for ext in ["png", "svg", "pdf"]:
        fig.savefig(a.output_dir / f"figure4_weights_tcpr.{ext}", dpi=300)
    plt.close(fig)
    np.save(a.output_dir / "TCPR.npy", tcpr)


if __name__ == "__main__":
    main()
