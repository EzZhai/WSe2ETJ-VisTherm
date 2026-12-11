"""Shared settings for the full-grid ETJ visible-thermal model."""

from pathlib import Path
import json
from typing import Any
import numpy as np

RANDOM_SEED = 42
SAMPLING_SEED = 20261117
FIRMS_START_DATE = "2023-01-01"
FIRMS_CONFIDENCE_MIN = 90.0
FIRMS_FRP_QUANTILE = 0.60
SEARCH_RADIUS_KM = 50.0
DYNAMIC_WORLD_WINDOW_DAYS = 14
DYNAMIC_WORLD_MIN_VALID_FRACTION = 0.10
DYNAMIC_WORLD_SCALE_M = 10
DYNAMIC_WORLD_SNOW_CLASS = 8
CLASS_VALUES = np.array([0, 1, 11, 300, 400], dtype=np.int16)
CLASS_NAMES = ("fire", "smoke", "water", "bare_land", "vegetation")
INVALID_LABEL = 250
FIRE_SWIR_THRESHOLD = 30.0
SOURCE_PIXEL_AREA_M2 = 900.0
SOURCE_EMISSIVITY = 1.0
SOURCE_INTEGRATION_UM = (2.0, 14.0)
SCENE_DISTANCE_M = 653000.0
APERTURE_DIAMETER_M = 0.25
THERMAL_LENGTH_M = 10e-6
THERMAL_CONDUCTIVITY_W_MK = 32.0
THERMAL_CROSS_SECTION_M2 = 5e-14
THERMAL_RESISTANCE_K_W = THERMAL_LENGTH_M / (
    THERMAL_CONDUCTIVITY_W_MK * THERMAL_CROSS_SECTION_M2
)
DETECTOR_IR_ABSORPTANCE = 1.0
VBG_VALUES_V = (-4.0, -0.5)
CHANNELS_PER_VBG = 98
TOTAL_ETJ_CHANNELS = 196
SELECTED_CHANNEL_COUNT = 10
RESPONSE_BRANCH_SCALES = (1.0, 1.0)
BASE_TEMPERATURES_K = (100.0, 200.0, 300.0)
RESPONSE_TEMPERATURES_K = (1.8, 50.0, 100.0, 150.0, 200.0, 250.0, 300.0, 350.0)
CHANNEL_COUNTS = (3, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 75, 95, 100, 150)
NORMALIZATION_PERCENTILE = 99.9
TEST_SCENE_IDS = (
    "ENMAP01-____L2A-DT0000065901_20240319T164239Z_001_V010402_20240321T073340Z",
    "ENMAP01-____L2A-DT0000154024_20250911T170723Z_007_V010502_20250914T114326Z",
    "ENMAP01-____L2A-DT0000161657_20251104T170735Z_006_V010505_20251106T213021Z",
)


def ensure_dir(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(path, payload):
    path = Path(path)
    ensure_dir(path.parent)
    path.write_text(
        json.dumps(
            payload,
            indent=2,
            ensure_ascii=False,
            default=lambda x: x.item() if isinstance(x, np.generic) else x.tolist(),
        ),
        encoding="utf-8",
    )


def load_vector(path):
    path = Path(path)
    if path.suffix.lower() == ".npy":
        values = np.load(path)
    elif path.suffix.lower() == ".npz":
        with np.load(path) as z:
            values = z[z.files[0]]
    else:
        values = np.loadtxt(
            path, delimiter="," if path.suffix.lower() == ".csv" else None
        )
    return np.asarray(values, float).squeeze()


def as_hwc(cube, band_count):
    if cube.ndim != 3:
        raise ValueError(f"Expected a 3-D spectral cube, found {cube.shape}")
    if cube.shape[-1] == band_count:
        return cube
    if cube.shape[0] == band_count:
        return np.moveaxis(cube, 0, -1)
    raise ValueError(f"No axis matches {band_count} bands: {cube.shape}")
