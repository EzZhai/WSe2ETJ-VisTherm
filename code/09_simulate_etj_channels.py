"""Generate all 196 ETJ voltage-channel outputs from TOA spectra and temperature."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

from config import CHANNELS_PER_VBG, TOTAL_ETJ_CHANNELS, VBG_VALUES_V, as_hwc, load_vector, save_json

TEMPERATURE_PATTERN = re.compile(r"i1_norm_(.+?)K", re.IGNORECASE)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("toa_cube", type=Path)
    parser.add_argument("wavelengths", type=Path)
    parser.add_argument("detector_temperature", type=Path)
    parser.add_argument("vbg_minus4_dir", type=Path)
    parser.add_argument("vbg_minus0p5_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--chunk-size", type=int, default=20_000)
    return parser.parse_args()


def temperature_from_name(path: Path) -> float | None:
    match = TEMPERATURE_PATTERN.search(path.stem)
    if not match:
        return None
    try:
        return float(match.group(1).replace("o", "."))
    except ValueError:
        return None


def load_response_block(folder: Path, target_wavelengths: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    records = [(temperature_from_name(path), path) for path in folder.glob("*.mat")]
    records = sorted((temperature, path) for temperature, path in records if temperature is not None)
    if len(records) < 2:
        raise ValueError(f"At least two temperature response files are required in {folder}.")
    responses = []
    common_vtg = None
    for temperature, path in records:
        data = loadmat(path)
        required = {"data_matrix", "E_axis", "VTG_axis"}
        if missing := required - set(data):
            raise KeyError(f"{path} is missing MAT variables: {sorted(missing)}")
        matrix = np.asarray(data["data_matrix"], dtype=float)
        energy = np.asarray(data["E_axis"], dtype=float).ravel()
        vtg = np.asarray(data["VTG_axis"], dtype=float).ravel()
        if matrix.shape == (energy.size, vtg.size):
            matrix = matrix.T
        elif matrix.shape != (vtg.size, energy.size):
            raise ValueError(f"Unexpected response shape {matrix.shape} in {path}.")
        if vtg.size != CHANNELS_PER_VBG:
            raise ValueError(f"Expected {CHANNELS_PER_VBG} VTG channels in {path}, found {vtg.size}.")
        wavelength = 1240.0 / energy
        order = np.argsort(wavelength)
        interpolated = np.vstack(
            [np.interp(target_wavelengths, wavelength[order], row[order], left=0.0, right=0.0) for row in matrix]
        )
        if common_vtg is None:
            common_vtg = vtg
        elif not np.allclose(vtg, common_vtg):
            raise ValueError(f"VTG axes are inconsistent within {folder}.")
        responses.append(interpolated)
    return np.asarray([record[0] for record in records]), np.stack(responses), common_vtg


def integration_weights(wavelengths_nm: np.ndarray) -> np.ndarray:
    order = np.argsort(wavelengths_nm)
    if not np.array_equal(order, np.arange(wavelengths_nm.size)):
        raise ValueError("Input wavelength axis must be increasing.")
    return np.gradient(wavelengths_nm)


def interpolate_currents(
    spectra: np.ndarray,
    temperatures: np.ndarray,
    response_temperatures: np.ndarray,
    responses: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    currents = np.einsum("pb,tvb,b->tpv", spectra, responses, weights, optimize=True)
    upper = np.searchsorted(response_temperatures, temperatures, side="right")
    upper = np.clip(upper, 1, response_temperatures.size - 1)
    lower = upper - 1
    fraction = (temperatures - response_temperatures[lower]) / np.maximum(
        response_temperatures[upper] - response_temperatures[lower], 1e-12
    )
    rows = np.arange(spectra.shape[0])
    low_values = currents[lower, rows]
    high_values = currents[upper, rows]
    return low_values + fraction[:, None] * (high_values - low_values)


def main() -> None:
    args = parse_args()
    wavelengths = load_vector(args.wavelengths)
    cube = as_hwc(np.load(args.toa_cube, mmap_mode="r"), wavelengths.size)
    detector_temperature = np.asarray(np.load(args.detector_temperature), dtype=float)
    if detector_temperature.shape != cube.shape[:2]:
        raise ValueError("Detector-temperature map and TOA cube have different spatial shapes.")
    blocks = [
        load_response_block(args.vbg_minus4_dir, wavelengths),
        load_response_block(args.vbg_minus0p5_dir, wavelengths),
    ]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / "etj_channels_196.npy"
    output = np.lib.format.open_memmap(output_path, mode="w+", dtype=np.float32, shape=(*cube.shape[:2], TOTAL_ETJ_CHANNELS))
    flat_spectra = cube.reshape(-1, wavelengths.size)
    flat_temperature = detector_temperature.ravel()
    flat_output = output.reshape(-1, TOTAL_ETJ_CHANNELS)
    weights = integration_weights(wavelengths)
    for start in range(0, flat_spectra.shape[0], args.chunk_size):
        stop = min(start + args.chunk_size, flat_spectra.shape[0])
        parts = [
            interpolate_currents(flat_spectra[start:stop], flat_temperature[start:stop], temperatures, responses, weights)
            for temperatures, responses, _ in blocks
        ]
        flat_output[start:stop] = np.concatenate(parts, axis=1).astype(np.float32)
    output.flush()
    channel_table = []
    index = 0
    for vbg, (_, _, vtg) in zip(VBG_VALUES_V, blocks):
        for voltage in vtg:
            channel_table.append({"channel_index": index, "vbg_v": vbg, "vtg_v": voltage})
            index += 1
    pd.DataFrame(channel_table).to_csv(args.output_dir / "etj_channel_table.csv", index=False)
    save_json(
        args.output_dir / "etj_simulation_metadata.json",
        {
            "equation": "I_i = integral P_vis(lambda) R(lambda,V_i,T_D) dlambda",
            "vbg_values_v": list(VBG_VALUES_V),
            "channels_per_vbg": CHANNELS_PER_VBG,
            "total_channels": TOTAL_ETJ_CHANNELS,
            "temperature_interpolation": "linear between measured response temperatures",
            "optical_collection_factor": "wavelength-independent and set to unity",
            "channel_cropping": False,
            "inter_block_scale_factors": [1.0, 1.0],
        },
    )


if __name__ == "__main__":
    main()

