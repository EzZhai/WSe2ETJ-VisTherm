"""Generate synthetic spectra and run a small offline ETJ demonstration."""

import os

for key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[key] = "1"
os.environ["MPLBACKEND"] = "Agg"

import argparse
import importlib
import time
import sys
from pathlib import Path
import numpy as np
from scipy.special import softmax
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from config import CLASS_NAMES, CLASS_VALUES, save_json
from model_io import normalized_scale, confusion_counts
import channel_search as search

SEED = 4201
DEFAULT_INPUT = Path(__file__).with_name("synthetic_inputs.npz")


def generate(path):
    """Independent analytic spectra; no EnMAP or experimental pixel values."""
    rng = np.random.default_rng(SEED)
    wl = np.linspace(533.0, 818.0, 98)
    x = (wl - wl.min()) / np.ptp(wl)
    bump = lambda center, width: np.exp(-0.5 * ((wl - center) / width) ** 2)
    prototypes = np.array(
        [
            0.25 + 0.85 * x + 0.25 * bump(650, 30),
            0.8 - 0.5 * x,
            0.15 + 0.25 * bump(560, 25),
            0.45 + 0.2 * x + 0.15 * bump(680, 35),
            0.2 + 0.8 / (1 + np.exp(-(wl - 705) / 12)) + 0.15 * bump(550, 15),
        ]
    )
    temperatures = np.array([1.8, 50, 100, 150, 200, 250, 300, 350.0])
    gate = np.tile(np.linspace(-6, 8.55, 98), 2)
    branch = np.repeat([0, 1], 98)
    centers = np.tile(np.linspace(540, 805, 98), 2) + branch * 5
    widths = 12 + 8 * (1 + np.sin(gate / 2))
    weighting = np.exp(-0.5 * ((wl[None, :] - centers[:, None]) / widths[:, None]) ** 2)
    beta = 0.008 * np.sin(gate / 2) + branch * 0.002
    response = (
        1e-6
        * (1 - 0.3 * branch[None, :, None])
        * weighting[None, :, :]
        * np.exp((temperatures[:, None, None] - 200) * beta[None, :, None])
    )
    dw = np.diff(wl)
    weights = np.r_[dw[0] / 2, (dw[:-1] + dw[1:]) / 2, dw[-1] / 2]
    arrays = dict(
        wavelength_nm=wl,
        temperature_K=temperatures,
        response=response,
        integration_weights=weights,
        class_values=CLASS_VALUES,
        seed=np.array(SEED),
    )
    labels = {
        "train": np.repeat(np.arange(5), 30),
        "validation": np.repeat(np.arange(5), 10),
        "test": (
            (np.indices((16, 16))[0] // 3 + np.indices((16, 16))[1] // 4) % 5
        ).ravel(),
    }
    for split, y in labels.items():
        spectra = (
            np.clip(
                prototypes[y] * rng.uniform(0.9, 1.1, (len(y), 1))
                + rng.normal(0, 0.015, (len(y), len(wl))),
                0,
                None,
            )
            * 1e-9
        )
        filling = np.where(y == 0, rng.uniform(0.005, 0.02, len(y)), 0)
        fire_temperature = np.where(y == 0, rng.uniform(950, 1200, len(y)), 298.15)
        arrays.update(
            {
                split + "_spectra_W_nm": spectra,
                split + "_labels": y.astype(np.int32),
                split + "_fire_temperature_K": fire_temperature,
                split + "_filling_factor": filling,
            }
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def run(input_path, output):
    started = time.perf_counter()
    z = dict(np.load(input_path))
    if z["response"].shape != (8, 196, 98):
        raise ValueError(
            "Demo requires 8 temperatures, 196 channels and 98 wavelengths"
        )
    thermal = importlib.import_module("08_thermal_model")
    forward = importlib.import_module("09_simulate_etj_channels")
    trainer = importlib.import_module("11_train_and_evaluate")
    atmosphere = dict(
        thermal_wavelength_um=np.linspace(2, 14, 512),
        thermal_transmission=np.full(512, 0.8),
    )
    output.mkdir(parents=True, exist_ok=True)
    currents = {}
    for split in ("train", "validation", "test"):
        frp, power, delta = thermal.radiative_maps(
            z[split + "_fire_temperature_K"], z[split + "_filling_factor"], atmosphere
        )
        currents[split] = forward.integrate(z[split + "_spectra_W_nm"], delta, 200, z)
        if split == "test":
            np.save(output / "delta_temperature_K.npy", delta.reshape(16, 16))
    # One calibration scale from training inputs only; no test labels used.
    scale = normalized_scale(currents["train"])
    features = {
        key: (np.abs(value).astype(np.float32) / scale).astype(float)
        for key, value in currents.items()
    }
    importance = search._compute_ovr_lda_importance(
        features["train"], z["train_labels"]
    )
    score = search._aggregate_importance(importance, CLASS_VALUES)
    selected = np.sort(np.argsort(-score, kind="stable")[:10])
    model = trainer.fit_selected(features["train"], z["train_labels"], selected)
    logits = features["test"][:, selected] @ model.coef_.T + model.intercept_
    probabilities = softmax(logits, axis=1)
    prediction = CLASS_VALUES[logits.argmax(1)].reshape(16, 16)
    truth = CLASS_VALUES[z["test_labels"]].reshape(16, 16)
    cm = confusion_counts(truth, prediction)
    metrics = trainer.metrics(cm)
    validation_prediction = model.predict(features["validation"][:, selected])
    validation_cm = confusion_counts(
        CLASS_VALUES[z["validation_labels"]], CLASS_VALUES[validation_prediction]
    )
    assert np.isfinite(probabilities).all() and np.allclose(probabilities.sum(1), 1)
    assert cm.sum() == 256 and np.all(cm.sum(1) > 0)
    np.savez(
        output / "model.npz",
        selected_indices=selected,
        weights=model.coef_,
        bias=model.intercept_,
        class_values=CLASS_VALUES,
    )
    np.save(output / "probabilities.npy", probabilities.reshape(16, 16, 5))
    np.save(output / "predicted_labels.npy", prediction)
    np.save(output / "reference_labels.npy", truth)
    np.save(output / "confusion_counts.npy", cm)
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(6, 3), constrained_layout=True)
    for ax, values, title in zip(
        axes,
        [z["test_labels"].reshape(16, 16), logits.argmax(1).reshape(16, 16)],
        ["Synthetic reference", "Demo prediction"],
    ):
        ax.imshow(values, vmin=0, vmax=4, cmap="tab10", interpolation="nearest")
        ax.set_title(title)
        ax.set_axis_off()
    fig.savefig(output / "prediction.png", dpi=150)
    plt.close(fig)
    report = dict(
        seed=int(z["seed"]),
        samples=dict(train=150, validation=50, test=256),
        candidate_channels=196,
        selected_indices=selected.tolist(),
        class_names=CLASS_NAMES,
        class_values=CLASS_VALUES.tolist(),
        normalization="single training-derived absolute p99.9 scale",
        selection="mean OvR LDA importance; top 10 channels",
        validation_metrics=trainer.metrics(validation_cm),
        test_metrics=metrics,
        confusion_counts=cm.tolist(),
        solver=model.newton_diagnostics_,
        seconds=time.perf_counter() - started,
        scope="Synthetic functionality demonstration only; no EnMAP data or manuscript performance claims",
    )
    save_json(output / "metrics.json", report)
    print(
        f"Demo complete: 196 -> 10 channels; 256 test pixels; mean IoU={metrics['mean_iou']:.6f}; {report['seconds']:.2f} s"
    )
    print(f"Outputs: {output}")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    p.add_argument("--output", type=Path, default=ROOT / "outputs/demo")
    p.add_argument(
        "--generate-only",
        action="store_true",
        help="Regenerate the small bundled input from analytic formulas and seed 4201",
    )
    a = p.parse_args()
    if a.generate_only:
        generate(a.input)
        print(f"Generated: {a.input}")
    else:
        with threadpool_limits(limits=1):
            run(a.input, a.output)


if __name__ == "__main__":
    main()
