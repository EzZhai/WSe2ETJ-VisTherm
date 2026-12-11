"""Portable I/O and normalization conventions shared by all model stages."""

from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd
from config import CLASS_VALUES, save_json

PACKAGE = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def resolve(value, base):
    p = Path(value)
    return p if p.is_absolute() else Path(base) / p


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_scene_manifest(path):
    path = Path(path)
    table = pd.read_csv(path)
    if table.scene_id.duplicated().any():
        raise ValueError("Duplicate scene IDs")
    for column in table:
        if column.endswith("_path"):
            table[column] = table[column].map(
                lambda x: resolve(x, path.parent) if pd.notna(x) and str(x) else None
            )
    return table


def normalized_scale(cube):
    """Exact V5/V6 deterministic subsample and absolute p99.9 divisor."""
    flat = cube.reshape(-1)
    step = max(1, int(np.ceil(flat.size / 2_000_000)))
    values = np.asarray(flat[::step][:2_000_000], np.float32)
    values = np.abs(np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0))
    scale = float(np.percentile(values, 99.9))
    return scale if np.isfinite(scale) and scale > 0 else 1.0


def normalize_cube(raw, output_path, scale_source=None):
    """Apply one scene-wide divisor over all candidate channels, as in V6."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    values = np.asarray(raw, np.float32)
    scale = normalized_scale(values if scale_source is None else scale_source)
    out = np.lib.format.open_memmap(
        output_path, mode="w+", dtype=np.float32, shape=values.shape
    )
    flat = values.reshape(-1, values.shape[-1])
    dest = out.reshape(flat.shape)
    for start in range(0, len(flat), 32768):
        block = flat[start : start + 32768]
        dest[start : start + 32768] = (
            np.abs(np.nan_to_num(block, nan=0.0, posinf=0.0, neginf=0.0)) / scale
        )
    out.flush()
    save_json(
        output_path.parent / "normalization.json",
        dict(
            scale=scale,
            percentile=99.9,
            scope="all scene pixels and all candidate channels",
            absolute_value=True,
            clipping=False,
            already_normalized=True,
        ),
    )
    return scale


def confusion_counts(reference, predicted):
    truth = np.asarray(reference).ravel()
    pred = np.asarray(predicted).ravel()
    keep = np.isin(truth, CLASS_VALUES)
    yi = np.searchsorted(CLASS_VALUES, truth[keep])
    pi = np.searchsorted(CLASS_VALUES, pred[keep])
    if np.any(pi >= 5) or not np.array_equal(CLASS_VALUES[pi], pred[keep]):
        raise ValueError("Unknown predicted label")
    return np.bincount(yi * 5 + pi, minlength=25).reshape(5, 5)
