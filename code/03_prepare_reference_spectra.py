"""Extract or plot vegetation and smoke reference spectra."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import as_hwc, load_vector


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description=__doc__)
    sub = root.add_subparsers(dest="command", required=True)
    extract = sub.add_parser(
        "extract", help="Extract spectra at supplied or interactively selected pixels."
    )
    extract.add_argument("cube", type=Path)
    extract.add_argument("wavelengths", type=Path)
    extract.add_argument("output", type=Path)
    extract.add_argument(
        "--rgb",
        type=Path,
        help="Optional RGB .npy used for interactive point selection.",
    )
    extract.add_argument(
        "--coordinates", type=Path, help="CSV with zero-based x and y columns."
    )
    extract.add_argument("--count", type=int, default=10)
    plot = sub.add_parser("plot", help="Plot one or more reference-spectrum archives.")
    plot.add_argument("archives", nargs="+", type=Path)
    plot.add_argument("--output", type=Path, required=True)
    return root


def choose_coordinates(rgb: np.ndarray, count: int) -> np.ndarray:
    plt.imshow(np.clip(rgb / np.nanpercentile(rgb, 99.5), 0, 1))
    plt.title(f"Select {count} representative pixels")
    points = np.asarray(plt.ginput(count, timeout=0), dtype=int)
    plt.close()
    return points


def extract(args: argparse.Namespace) -> None:
    wavelengths = load_vector(args.wavelengths)
    cube = as_hwc(np.load(args.cube), wavelengths.size)
    if args.coordinates:
        table = pd.read_csv(args.coordinates)
        points = table[["x", "y"]].to_numpy(dtype=int)
    elif args.rgb:
        points = choose_coordinates(np.load(args.rgb), args.count)
    else:
        raise ValueError(
            "Provide --coordinates or --rgb for interactive point selection."
        )
    x, y = points[:, 0], points[:, 1]
    if (
        np.any(x < 0)
        or np.any(x >= cube.shape[1])
        or np.any(y < 0)
        or np.any(y >= cube.shape[0])
    ):
        raise IndexError("At least one selected coordinate lies outside the cube.")
    spectra = cube[y, x]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        wavelength_nm=wavelengths,
        reflectance=np.nanmean(spectra, axis=0),
        coordinates_xy=points,
        spectra=spectra,
    )


def plot(args: argparse.Namespace) -> None:
    figure, axis = plt.subplots(figsize=(5.2, 3.4), constrained_layout=True)
    for archive_path in args.archives:
        archive = np.load(archive_path)
        axis.plot(
            archive["wavelength_nm"], archive["reflectance"], label=archive_path.stem
        )
    axis.set(xlabel="Wavelength (nm)", ylabel="Reflectance")
    axis.legend(frameon=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=300)
    plt.close(figure)


def main() -> None:
    args = parser().parse_args()
    {"extract": extract, "plot": plot}[args.command](args)


if __name__ == "__main__":
    main()
