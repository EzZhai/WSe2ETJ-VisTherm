"""Manuscript-aligned constants shared by the ETJ-VisTherm workflow."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


RANDOM_SEED = 42

# Scene selection and Dynamic World
FIRMS_START_DATE = "2023-01-01"
FIRMS_CONFIDENCE_MIN = 90.0
FIRMS_FRP_QUANTILE = 0.60
SEARCH_RADIUS_KM = 50.0
DYNAMIC_WORLD_WINDOW_DAYS = 14
DYNAMIC_WORLD_MIN_VALID_FRACTION = 0.10
DYNAMIC_WORLD_SCALE_M = 10
DYNAMIC_WORLD_SNOW_CLASS = 8

# Ground-truth labels used throughout the manuscript analysis.
CLASS_VALUES = np.array([0, 1, 11, 300, 400], dtype=np.int16)
CLASS_NAMES = ("fire", "smoke", "water", "bare_land", "vegetation")
INVALID_LABEL = 250
FIRE_SWIR_THRESHOLD = 30.0

# Dataset construction
TRAIN_SAMPLES_PER_CLASS = 500
VALIDATION_SAMPLES_PER_CLASS = 300
SPATIAL_SAMPLE_FRACTIONS = {
    "core": 0.75,
    "intermediate": 0.20,
    "boundary": 0.05,
}
CORE_DISTANCE_PIXELS = 3.0
BOUNDARY_DISTANCE_PIXELS = 1.5
NORMALIZATION_PERCENTILE = 99.9
TEST_SCENE_IDS = (
    "ENMAP01-____L2A-DT0000065901_20240319T164239Z_001_V010402_20240321T073340Z",
    "ENMAP01-____L2A-DT0000154024_20250911T170723Z_007_V010502_20250914T114326Z",
    "ENMAP01-____L2A-DT0000161657_20251104T170735Z_006_V010505_20251106T213021Z",
)

# Thermal model (manuscript values).
AMBIENT_TEMPERATURE_K = 200.0
SOURCE_PIXEL_AREA_M2 = 900.0
SOURCE_EMISSIVITY = 1.0
SOURCE_INTEGRATION_UM = (2.0, 14.0)
SCENE_DISTANCE_M = 653_000.0
APERTURE_DIAMETER_M = 0.25
THERMAL_LENGTH_M = 10e-6
THERMAL_CONDUCTIVITY_W_MK = 32.0
THERMAL_CROSS_SECTION_M2 = 5e-14

# ETJ candidate space and final selection.
VBG_VALUES_V = (-4.0, -0.5)
CHANNELS_PER_VBG = 98
TOTAL_ETJ_CHANNELS = 196
SELECTED_CHANNEL_COUNT = 15


def ensure_dir(path: str | Path) -> Path:
    target = Path(path)
    target.mkdir(parents=True, exist_ok=True)
    return target


def save_json(path: str | Path, payload: dict[str, Any]) -> None:
    target = Path(path)
    ensure_dir(target.parent)
    target.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def load_vector(path: str | Path) -> np.ndarray:
    """Load a one-dimensional vector from .npy, .npz, .csv, or text."""
    source = Path(path)
    if source.suffix.lower() == ".npy":
        values = np.load(source)
    elif source.suffix.lower() == ".npz":
        archive = np.load(source)
        key = archive.files[0]
        values = archive[key]
    else:
        values = np.loadtxt(source, delimiter="," if source.suffix.lower() == ".csv" else None)
    return np.asarray(values, dtype=float).squeeze()


def as_hwc(cube: np.ndarray, band_count: int) -> np.ndarray:
    """Return a spectral cube in (row, column, band) order."""
    cube = np.asarray(cube)
    if cube.ndim != 3:
        raise ValueError(f"Expected a 3-D cube, got shape {cube.shape}.")
    if cube.shape[-1] == band_count:
        return cube
    if cube.shape[0] == band_count:
        return np.moveaxis(cube, 0, -1)
    raise ValueError(f"No cube axis matches the {band_count} wavelengths: {cube.shape}.")

