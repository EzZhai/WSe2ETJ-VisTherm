"""Reproduce the data-derived TCPR and learned-weight panels of Figure 4."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.io import loadmat

from config import CHANNELS_PER_VBG, TOTAL_ETJ_CHANNELS, VBG_VALUES_V

PATTERN = re.compile(r"i1_norm_(.+?)K", re.IGNORECASE)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vbg_minus4_dir", type=Path)
    parser.add_argument("vbg_minus0p5_dir", type=Path)
    parser.add_argument("model", type=Path, help="model.joblib produced by 11_train_and_evaluate.py")
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--temperature-low", type=float, default=200.0)
    parser.add_argument("--temperature-high", type=float, default=250.0)
    return parser.parse_args()


def files_by_temperature(folder: Path) -> dict[float, Path]:
    result = {}
    for path in folder.glob("*.mat"):
        match = PATTERN.search(path.stem)
        if match:
            result[float(match.group(1).replace("o", "."))] = path
    return result


def load_response(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    data = loadmat(path)
    matrix = np.asarray(data["data_matrix"], dtype=float)
    energy = np.asarray(data["E_axis"], dtype=float).ravel()
    vtg = np.asarray(data["VTG_axis"], dtype=float).ravel()
    if matrix.shape == (energy.size, vtg.size):
        matrix = matrix.T
    wavelength = 1240.0 / energy
    order = np.argsort(wavelength)
    return matrix[:, order], wavelength[order], vtg


def tcpr_block(folder: Path, low: float, high: float, wavelength_grid: np.ndarray | None = None):
    files = files_by_temperature(folder)
    if len(files) < 2:
        raise ValueError(f"At least two response temperatures are required in {folder}.")
    low_key = min(files, key=lambda value: abs(value - low))
    high_key = min(files, key=lambda value: abs(value - high))
    low_matrix, low_wavelength, vtg = load_response(files[low_key])
    high_matrix, high_wavelength, high_vtg = load_response(files[high_key])
    if not np.allclose(vtg, high_vtg) or vtg.size != CHANNELS_PER_VBG:
        raise ValueError(f"Response axes are inconsistent in {folder}.")
    if wavelength_grid is None:
        wavelength_grid = np.linspace(max(low_wavelength.min(), high_wavelength.min()), min(low_wavelength.max(), high_wavelength.max()), 98)
    low_interp = np.vstack([np.interp(wavelength_grid, low_wavelength, row) for row in low_matrix])
    high_interp = np.vstack([np.interp(wavelength_grid, high_wavelength, row) for row in high_matrix])
    denominator = 0.5 * (low_interp + high_interp)
    floor = np.nanpercentile(np.abs(denominator), 5)
    tcpr = np.divide(
        high_interp - low_interp,
        (high_key - low_key) * denominator,
        out=np.full_like(denominator, np.nan),
        where=np.abs(denominator) > max(floor, 1e-15),
    )
    return tcpr, wavelength_grid, vtg, low_key, high_key


def main() -> None:
    args = parse_args()
    first = tcpr_block(args.vbg_minus4_dir, args.temperature_low, args.temperature_high)
    second = tcpr_block(args.vbg_minus0p5_dir, args.temperature_low, args.temperature_high, first[1])
    tcpr = np.vstack([first[0], second[0]])
    wavelength = first[1]
    mean_tcpr = np.nanmean(tcpr, axis=1)
    package = joblib.load(args.model)
    model = package["model"]
    selected = np.asarray(package["selected_channels"], dtype=int)
    fire_row = int(np.flatnonzero(model.classes_ == 0)[0])
    fire_weights = np.zeros(TOTAL_ETJ_CHANNELS)
    fire_weights[selected] = model.coef_[fire_row]
    fire_weights /= max(np.max(np.abs(fire_weights)), 1e-12)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(2, 1, figsize=(7.0, 6.0), constrained_layout=True, gridspec_kw={"height_ratios": [2.2, 1]})
    limit = np.nanpercentile(np.abs(tcpr), 98)
    image = axes[0].imshow(
        tcpr,
        aspect="auto",
        origin="lower",
        extent=[wavelength.min(), wavelength.max(), 0, TOTAL_ETJ_CHANNELS - 1],
        cmap="coolwarm",
        vmin=-limit,
        vmax=limit,
    )
    axes[0].axhline(CHANNELS_PER_VBG - 0.5, color="black", lw=0.8)
    axes[0].set(xlabel="Wavelength (nm)", ylabel="ETJ channel index", title="Temperature coefficient of photoresponsivity")
    figure.colorbar(image, ax=axes[0], label="TCPR (K$^{-1}$)")
    channel_axis = np.arange(TOTAL_ETJ_CHANNELS)
    axes[1].plot(channel_axis, mean_tcpr, color="black", label="Mean TCPR")
    twin = axes[1].twinx()
    twin.plot(channel_axis, fire_weights, color="#d73027", ls="--", label="Fire LR weight")
    axes[1].axvline(CHANNELS_PER_VBG - 0.5, color="0.5", lw=0.8)
    axes[1].set(xlabel="ETJ channel index", ylabel="Mean TCPR (K$^{-1}$)")
    twin.set_ylabel("Normalized fire weight")
    axes[1].legend(frameon=False, loc="upper left")
    twin.legend(frameon=False, loc="upper right")
    figure.savefig(args.output_dir / "figure4_data_panels.pdf")
    figure.savefig(args.output_dir / "figure4_data_panels.png", dpi=300)
    plt.close(figure)

    rows = []
    for index in range(TOTAL_ETJ_CHANNELS):
        block = 0 if index < CHANNELS_PER_VBG else 1
        source = first if block == 0 else second
        rows.append(
            {
                "channel_index": index,
                "vbg_v": VBG_VALUES_V[block],
                "vtg_v": source[2][index % CHANNELS_PER_VBG],
                "mean_tcpr_k_inverse": mean_tcpr[index],
                "normalized_fire_lr_weight": fire_weights[index],
                "selected": index in selected,
            }
        )
    pd.DataFrame(rows).to_csv(args.output_dir / "figure4_channel_data.csv", index=False)


if __name__ == "__main__":
    main()

