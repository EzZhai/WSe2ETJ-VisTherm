"""Select manuscript channels with OvR LDA + validation and train multinomial LR."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix

from config import CLASS_NAMES, CLASS_VALUES, NORMALIZATION_PERCENTILE, SELECTED_CHANNEL_COUNT, TEST_SCENE_IDS, save_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train_npz", type=Path)
    parser.add_argument("validation_npz", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--channels", type=int, default=SELECTED_CHANNEL_COUNT)
    parser.add_argument("--candidate-pool", type=int, default=50)
    parser.add_argument("--scene-manifest", type=Path)
    parser.add_argument("--cube-column")
    return parser.parse_args()


def classifier() -> LogisticRegression:
    # L-BFGS optimizes multinomial cross-entropy for multiclass targets.
    return LogisticRegression(C=1e9, solver="lbfgs", max_iter=10_000)


def iou_scores(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    scores = []
    for label in CLASS_VALUES:
        intersection = np.sum((y_true == label) & (y_pred == label))
        union = np.sum((y_true == label) | (y_pred == label))
        scores.append(intersection / union if union else np.nan)
    return np.asarray(scores)


def objective(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    scores = iou_scores(y_true, y_pred)
    fire = float(scores[np.flatnonzero(CLASS_VALUES == 0)[0]])
    return fire, float(np.nanmean(scores))


def fit_score(x_train: np.ndarray, y_train: np.ndarray, x_val: np.ndarray, y_val: np.ndarray, channels: list[int]) -> tuple[tuple[float, float], LogisticRegression]:
    model = classifier().fit(x_train[:, channels], y_train)
    return objective(y_val, model.predict(x_val[:, channels])), model


def ovr_lda_importance(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    coefficients = []
    for label in CLASS_VALUES:
        binary = (y == label).astype(np.uint8)
        model = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(x, binary)
        coefficients.append(np.abs(model.coef_[0]))
    return np.vstack(coefficients)


def ranks_descending(values: np.ndarray) -> np.ndarray:
    order = np.argsort(-values)
    ranks = np.empty_like(order)
    ranks[order] = np.arange(order.size)
    return ranks


def select_channels(x_train: np.ndarray, y_train: np.ndarray, x_val: np.ndarray, y_val: np.ndarray, count: int, candidate_pool: int):
    lda = ovr_lda_importance(x_train, y_train)
    fire_row = np.flatnonzero(CLASS_VALUES == 0)[0]
    single = np.empty(x_train.shape[1], dtype=float)
    single_mean = np.empty_like(single)
    for channel in range(x_train.shape[1]):
        (single[channel], single_mean[channel]), _ = fit_score(x_train, y_train, x_val, y_val, [channel])
    combined_rank = ranks_descending(lda[fire_row]) + ranks_descending(single) + 0.25 * ranks_descending(single_mean)
    candidates = list(np.argsort(combined_rank)[: max(count, min(candidate_pool, x_train.shape[1]))])
    selected: list[int] = []
    history = []
    while len(selected) < count:
        trials = []
        for channel in candidates:
            if channel in selected:
                continue
            score, _ = fit_score(x_train, y_train, x_val, y_val, selected + [channel])
            trials.append((score[0], score[1], channel))
        fire_iou, mean_iou, best = max(trials)
        selected.append(best)
        _, step_model = fit_score(x_train, y_train, x_val, y_val, selected)
        class_iou = iou_scores(y_val, step_model.predict(x_val[:, selected]))
        history.append(
            {
                "channel_count": len(selected),
                "added_channel": best,
                "fire_iou": fire_iou,
                "mean_iou": mean_iou,
                **{f"iou_{name}": value for name, value in zip(CLASS_NAMES, class_iou)},
            }
        )
    diagnostics = pd.DataFrame(
        {
            "channel_index": np.arange(x_train.shape[1]),
            "fire_ovr_lda_importance": lda[fire_row],
            "all_class_lda_importance": lda.mean(axis=0),
            "single_channel_fire_iou": single,
            "single_channel_mean_iou": single_mean,
            "combined_rank": combined_rank,
        }
    )
    return selected, pd.DataFrame(history), diagnostics


def evaluate(y_true: np.ndarray, y_pred: np.ndarray, output_dir: Path, prefix: str) -> dict:
    counts = confusion_matrix(y_true, y_pred, labels=CLASS_VALUES)
    column_normalized = counts / np.maximum(counts.sum(axis=0, keepdims=True), 1)
    scores = iou_scores(y_true, y_pred)
    np.save(output_dir / f"{prefix}_confusion_counts.npy", counts)
    np.save(output_dir / f"{prefix}_confusion_column_normalized.npy", column_normalized)
    return {"fire_iou": float(scores[0]), "mean_iou": float(np.nanmean(scores)), "class_iou": dict(zip(CLASS_NAMES, scores.tolist()))}


def infer_test_scenes(args: argparse.Namespace, model: LogisticRegression, selected: list[int]) -> dict:
    if not args.scene_manifest or not args.cube_column:
        return {}
    manifest = pd.read_csv(args.scene_manifest)
    output = args.output_dir / "test_predictions"
    output.mkdir(exist_ok=True)
    metrics = {}
    all_true = []
    all_predicted = []
    for row in manifest.loc[manifest.scene_id.isin(TEST_SCENE_IDS)].itertuples(index=False):
        base = args.scene_manifest.parent
        cube_path = Path(getattr(row, args.cube_column))
        label_path = Path(row.label_path)
        cube = np.load(cube_path if cube_path.is_absolute() else base / cube_path, mmap_mode="r")
        labels = np.load(label_path if label_path.is_absolute() else base / label_path)
        if cube.shape[:2] != labels.shape and cube.shape[1:] == labels.shape:
            cube = np.moveaxis(cube, 0, -1)
        scale = float(np.nanpercentile(np.abs(cube), NORMALIZATION_PERCENTILE))
        features = np.asarray(cube.reshape(-1, cube.shape[-1])[:, selected], dtype=np.float32) / max(scale, 1e-12)
        prediction = model.predict(features).reshape(labels.shape)
        probability = model.predict_proba(features).reshape(*labels.shape, len(model.classes_))
        np.save(output / f"{row.scene_id}_prediction.npy", prediction.astype(np.int16))
        np.save(output / f"{row.scene_id}_probability.npy", probability.astype(np.float32))
        valid = np.isin(labels, CLASS_VALUES)
        metrics[row.scene_id] = evaluate(labels[valid], prediction[valid], output, row.scene_id)
        all_true.append(labels[valid])
        all_predicted.append(prediction[valid])
    if all_true:
        metrics["aggregate"] = evaluate(
            np.concatenate(all_true), np.concatenate(all_predicted), output, "aggregate_test"
        )
    return metrics


def main() -> None:
    args = parse_args()
    train, validation = np.load(args.train_npz), np.load(args.validation_npz)
    x_train, y_train = train["X"], train["y"]
    x_val, y_val = validation["X"], validation["y"]
    if x_train.shape[1] != x_val.shape[1]:
        raise ValueError("Training and validation feature counts do not match.")
    channel_count = min(args.channels, x_train.shape[1])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    selected, history, diagnostics = select_channels(x_train, y_train, x_val, y_val, channel_count, args.candidate_pool)
    model = classifier().fit(x_train[:, selected], y_train)
    validation_metrics = evaluate(y_val, model.predict(x_val[:, selected]), args.output_dir, "validation")
    joblib.dump({"model": model, "selected_channels": selected, "class_values": CLASS_VALUES}, args.output_dir / "model.joblib")
    history.to_csv(args.output_dir / "channel_selection_history.csv", index=False)
    diagnostics.to_csv(args.output_dir / "channel_diagnostics.csv", index=False)
    pd.DataFrame({"selection_order": np.arange(1, len(selected) + 1), "channel_index": selected}).to_csv(
        args.output_dir / "selected_channels.csv", index=False
    )
    test_metrics = infer_test_scenes(args, model, selected)
    save_json(
        args.output_dir / "model_metadata.json",
        {
            "selection": "one-vs-rest LDA + single-channel validation + greedy downstream validation",
            "primary_selection_metric": "validation fire IoU",
            "secondary_selection_metric": "validation mean IoU",
            "selected_channel_count": len(selected),
            "selected_channels_zero_based": selected,
            "classifier": "multinomial logistic regression",
            "probabilities": "softmax",
            "spatial_postprocessing": False,
            "validation_metrics": validation_metrics,
            "held_out_test_metrics": test_metrics,
        },
    )


if __name__ == "__main__":
    main()
