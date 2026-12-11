"""Measured MAT response loading used by the full 196-channel forward model."""

from __future__ import annotations
import os, re
from typing import Dict, List, Optional, Tuple
import numpy as np
import scipy.io
from scipy.interpolate import interp1d

SOURCE_TEMP_MATCH_TOL_K = 1e-06
KEY_MATRIX = "data_matrix"
KEY_E_AXIS = "E_axis"
KEY_VTG_AXIS = "VTG_axis"
FILENAME_TEMP_REGEX = "i1_norm_(.+?)K"
EXPECTED_SHAPE = (98, 98)
COMMON_WL_POINTS = 98


def extract_temperature_from_filename(
    filename: str, filename_temp_regex: str = FILENAME_TEMP_REGEX
) -> float:
    """Extract temperature from filename."""
    match = re.search(filename_temp_regex, filename)
    if match is None:
        return -np.inf
    temp_str = match.group(1).replace("o", ".")
    try:
        return float(temp_str)
    except ValueError:
        return -np.inf


def load_one_mat(
    mat_path: str, expected_shape: Optional[Tuple[int, int]] = EXPECTED_SHAPE
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Load one MAT file and return:
    - matrix as (n_VTG, n_wl)
    - wavelength axis in nm
    - VTG axis
    """
    mat = scipy.io.loadmat(mat_path)
    if KEY_MATRIX not in mat or KEY_E_AXIS not in mat or KEY_VTG_AXIS not in mat:
        raise KeyError(f"Missing required keys in {mat_path}")
    matrix = np.asarray(mat[KEY_MATRIX], dtype=float)
    e_axis = np.asarray(mat[KEY_E_AXIS], dtype=float).ravel()
    vtg_axis = np.asarray(mat[KEY_VTG_AXIS], dtype=float).ravel()
    if expected_shape is not None and matrix.shape != expected_shape:
        raise ValueError(
            f"Unexpected shape in {mat_path}: {matrix.shape}, expected {expected_shape}"
        )
    if matrix.shape[0] != e_axis.size and matrix.shape[1] != e_axis.size:
        raise ValueError(
            f"E_axis length {e_axis.size} is incompatible with matrix shape {matrix.shape} in {mat_path}"
        )
    if matrix.shape[0] != vtg_axis.size and matrix.shape[1] != vtg_axis.size:
        raise ValueError(
            f"VTG_axis length {vtg_axis.size} is incompatible with matrix shape {matrix.shape} in {mat_path}"
        )
    matrix_vtg_wl = matrix.T
    if matrix_vtg_wl.shape[0] != vtg_axis.size or matrix_vtg_wl.shape[1] != e_axis.size:
        raise ValueError(
            f"After transpose, matrix shape {matrix_vtg_wl.shape} does not match (n_VTG, n_E)=({vtg_axis.size}, {e_axis.size}) in {mat_path}"
        )
    wl_axis = 1240.0 / e_axis
    if wl_axis.size >= 2 and wl_axis[0] > wl_axis[-1]:
        wl_axis = wl_axis[::-1]
        matrix_vtg_wl = matrix_vtg_wl[:, ::-1]
    return (matrix_vtg_wl, wl_axis, vtg_axis)


def list_temperature_files_in_folder(
    folder_path: str, filename_temp_regex: str = FILENAME_TEMP_REGEX
) -> Dict[float, str]:
    """Map available temperatures to MAT filenames."""
    if not os.path.isdir(folder_path):
        raise FileNotFoundError(f"Folder not found: {folder_path}")
    temp_to_file: Dict[float, str] = {}
    for filename in os.listdir(folder_path):
        if not filename.lower().endswith(".mat"):
            continue
        temperature = extract_temperature_from_filename(
            filename, filename_temp_regex=filename_temp_regex
        )
        if np.isfinite(temperature):
            temp_to_file[temperature] = filename
    return temp_to_file


def _find_matching_temp_key(
    available_temps: List[float],
    target_temp: float,
    tol: float = SOURCE_TEMP_MATCH_TOL_K,
) -> float:
    """Find a temperature key within the specified tolerance."""
    available_arr = np.asarray(available_temps, dtype=float)
    diff = np.abs(available_arr - float(target_temp))
    index = int(np.argmin(diff))
    if diff[index] > tol:
        raise KeyError(
            f"Target temperature {target_temp} K not found within tolerance {tol}. Available: {available_temps}"
        )
    return float(available_arr[index])


def get_selected_temperatures_across_folders(
    root_folder: str,
    folders_config: List[Dict],
    source_temps_k: List[float],
    filename_temp_regex: str = FILENAME_TEMP_REGEX,
    tol: float = SOURCE_TEMP_MATCH_TOL_K,
) -> List[float]:
    """Validate the requested temperatures across all folders."""
    selected = []
    for target_temp in source_temps_k:
        exists_in_all = True
        for folder_cfg in folders_config:
            folder_path = os.path.join(root_folder, folder_cfg["name"])
            temp_to_file = list_temperature_files_in_folder(
                folder_path, filename_temp_regex=filename_temp_regex
            )
            available_temps = sorted(temp_to_file.keys())
            try:
                _find_matching_temp_key(available_temps, target_temp, tol=tol)
            except KeyError:
                exists_in_all = False
                break
        if not exists_in_all:
            raise RuntimeError(
                f"Temperature {target_temp} K is not available in all folders."
            )
        selected.append(float(target_temp))
    return selected


def build_global_common_wl_axis_for_selected_temps(
    root_folder: str,
    folders_config: List[Dict],
    selected_temps: List[float],
    n_points: int = COMMON_WL_POINTS,
    filename_temp_regex: str = FILENAME_TEMP_REGEX,
    tol: float = SOURCE_TEMP_MATCH_TOL_K,
) -> np.ndarray:
    """Build a common wavelength grid using the overlapping range."""
    wl_min_list = []
    wl_max_list = []
    for folder_cfg in folders_config:
        folder_path = os.path.join(root_folder, folder_cfg["name"])
        temp_to_file = list_temperature_files_in_folder(
            folder_path, filename_temp_regex=filename_temp_regex
        )
        available_temps = sorted(temp_to_file.keys())
        for target_temp in selected_temps:
            matched_temp = _find_matching_temp_key(
                available_temps, target_temp, tol=tol
            )
            mat_path = os.path.join(folder_path, temp_to_file[matched_temp])
            _, wl_axis, _ = load_one_mat(mat_path, expected_shape=EXPECTED_SHAPE)
            wl_min_list.append(np.min(wl_axis))
            wl_max_list.append(np.max(wl_axis))
    wl_min = max(wl_min_list)
    wl_max = min(wl_max_list)
    if wl_max <= wl_min:
        raise ValueError(
            "No overlapping wavelength range found across the selected datasets."
        )
    return np.linspace(wl_min, wl_max, n_points, dtype=float)


def interpolate_matrix_to_wl(
    matrix_vtg_wl: np.ndarray, wl_src: np.ndarray, wl_dst: np.ndarray
) -> np.ndarray:
    """Interpolate a response matrix onto a common wavelength grid."""
    interpolator = interp1d(
        wl_src,
        matrix_vtg_wl,
        axis=1,
        kind="linear",
        bounds_error=False,
        fill_value="extrapolate",
        assume_sorted=True,
    )
    return interpolator(wl_dst)


def load_temperature_stack_merged_from_selected_temps(
    root_folder: str,
    folders_config: List[Dict],
    source_temps_k: List[float],
    n_points: int = COMMON_WL_POINTS,
    filename_temp_regex: str = FILENAME_TEMP_REGEX,
    tol: float = SOURCE_TEMP_MATCH_TOL_K,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Load and merge temperature-dependent device response matrices.
    """
    selected_temps = get_selected_temperatures_across_folders(
        root_folder=root_folder,
        folders_config=folders_config,
        source_temps_k=source_temps_k,
        filename_temp_regex=filename_temp_regex,
        tol=tol,
    )
    if len(selected_temps) < 2:
        raise RuntimeError(
            "At least two source temperatures are required for interpolation."
        )
    common_wl = build_global_common_wl_axis_for_selected_temps(
        root_folder=root_folder,
        folders_config=folders_config,
        selected_temps=selected_temps,
        n_points=n_points,
        filename_temp_regex=filename_temp_regex,
        tol=tol,
    )
    cube_list = []
    temps_list = []
    merged_vtg_ref = None
    folder_temp_maps = {}
    folder_available_temps = {}
    for folder_cfg in folders_config:
        folder_name = folder_cfg["name"]
        folder_path = os.path.join(root_folder, folder_name)
        temp_map = list_temperature_files_in_folder(
            folder_path, filename_temp_regex=filename_temp_regex
        )
        folder_temp_maps[folder_name] = temp_map
        folder_available_temps[folder_name] = sorted(temp_map.keys())
    for target_temp in selected_temps:
        matrix_parts = []
        vtg_parts = []
        for folder_cfg in folders_config:
            folder_name = folder_cfg["name"]
            scale_factor = float(folder_cfg["scale"])
            folder_path = os.path.join(root_folder, folder_name)
            available_temps = folder_available_temps[folder_name]
            matched_temp = _find_matching_temp_key(
                available_temps, target_temp, tol=tol
            )
            filename = folder_temp_maps[folder_name][matched_temp]
            mat_path = os.path.join(folder_path, filename)
            matrix_vtg_wl, wl_axis, vtg_axis = load_one_mat(
                mat_path, expected_shape=EXPECTED_SHAPE
            )
            matrix_vtg_wl, vtg_axis = (matrix_vtg_wl, vtg_axis)
            matrix_interp = interpolate_matrix_to_wl(
                matrix_vtg_wl=matrix_vtg_wl, wl_src=wl_axis, wl_dst=common_wl
            )
            matrix_scaled = matrix_interp * scale_factor
            matrix_parts.append(matrix_scaled)
            vtg_parts.append(vtg_axis.astype(float))
        merged_matrix = np.vstack(matrix_parts)
        merged_matrix = np.abs(merged_matrix)
        merged_vtg = np.concatenate(vtg_parts)
        if merged_vtg_ref is None:
            merged_vtg_ref = merged_vtg.copy()
        elif merged_vtg.shape != merged_vtg_ref.shape or not np.allclose(
            merged_vtg, merged_vtg_ref
        ):
            raise ValueError("Merged VTG axis is inconsistent across temperatures.")
        cube_list.append(merged_matrix)
        temps_list.append(float(target_temp))
    cube = np.asarray(cube_list, dtype=float)
    temps = np.asarray(temps_list, dtype=float)
    sort_idx = np.argsort(temps)
    cube = cube[sort_idx]
    temps = temps[sort_idx]
    return (cube, common_wl, merged_vtg_ref, temps)
