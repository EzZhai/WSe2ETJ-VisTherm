"""Train the V6 LDA/beam/LR model and infer held-out scenes with pooled metrics."""

import os

for key in [
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
]:
    os.environ[key] = "1"
import argparse, itertools, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.special import softmax
from threadpoolctl import threadpool_limits
import channel_search as search
from strict_newton import VerifiedNewton
from config import CLASS_VALUES, CHANNEL_COUNTS, save_json
from model_io import read_json, load_scene_manifest, confusion_counts

_CONTEXT = None


def worker_init(x, y, xv, yv):
    global _CONTEXT
    threadpool_limits(limits=1)
    _CONTEXT = (x, y, xv, yv)


def evaluate_worker(subset):
    x, y, xv, yv = _CONTEXT
    search.FIT_RECORDS.clear()
    node = search._evaluate_subset(
        x, y, xv, yv, np.asarray(subset, np.int32), CLASS_VALUES, True
    )
    return node, list(search.FIT_RECORDS)


def metrics(cm):
    return search._metrics_from_confusion(cm, CLASS_VALUES)


def fire_reference(results, k):
    count = min(k, 75)
    path = Path(results) / "VNIR" / f"channels_{count:03d}" / "validation_metrics.json"
    if not path.exists():
        raise FileNotFoundError(f"Train the matched-count VNIR model first: {path}")
    fire = read_json(path)["per_class"]["0"]
    return dict(
        Fire_precision=fire["precision"],
        Fire_IoU=fire["iou"],
        reference_channel_count=count,
        scope="validation pixels only",
    )


def fit_selected(x, y, selected):
    model = VerifiedNewton(
        C=1e9, tol=1e-8, max_iter=1000, solver="newton-cholesky", random_state=42
    )
    model.fit(np.asarray(x[:, selected], float), y)
    return model


def export_model(folder, x, y, xv, yv, selected, reference=None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    selected = np.asarray(sorted(selected), np.int32)
    model = fit_selected(x, y, selected)
    np.savez(
        folder / "model.npz",
        weights=model.coef_,
        bias=model.intercept_,
        selected_indices=selected,
        class_values=CLASS_VALUES,
    )
    pred = model.predict(xv[:, selected])
    cm = np.bincount(yv.astype(np.int64) * 5 + pred, minlength=25).reshape(5, 5)
    np.save(folder / "validation_confusion_counts.npy", cm)
    m = metrics(cm)
    save_json(folder / "validation_metrics.json", m)
    fire = m["per_class"]["0"]
    satisfied = (
        None
        if reference is None
        else fire["precision"] >= reference["Fire_precision"] - 1e-12
        and fire["iou"] >= reference["Fire_IoU"] - 1e-12
    )
    save_json(
        folder / "model_metadata.json",
        dict(
            selected_indices=selected.tolist(),
            candidate_channels=x.shape[1],
            selected_channels=len(selected),
            solver=model.newton_diagnostics_,
            selection_objective="validation macro mean IoU",
            fire_reference=reference,
            fire_constraint_satisfied=satisfied,
            normalization="Scene-wide absolute p99.9 over all candidate channels; input cubes already normalized",
            spatial_postprocessing=False,
        ),
    )
    return m


def train(dataset, results, tech, counts, workers=1, fixed_channels=None):
    dataset = Path(dataset)
    results = Path(results)
    x = np.asarray(np.load(dataset / tech / "train.npy"), float)
    y = np.load(dataset / "train_labels.npy")
    xv = np.load(dataset / tech / "validation.npy", mmap_mode="r")
    yv = np.load(dataset / "val_labels.npy")
    if set(np.unique(y)) != set(range(5)) or set(np.unique(yv)) != set(range(5)):
        raise ValueError("Five internal class labels 0..4 are required")
    if not counts or any(k < 1 for k in counts) or len(counts) != len(set(counts)):
        raise ValueError("Channel counts must be distinct positive integers")
    counts = sorted(counts)
    if any(k > x.shape[1] for k in counts):
        raise ValueError("Requested more channels than available")
    home = results / tech
    home.mkdir(parents=True, exist_ok=True)
    search.FIT_RECORDS.clear()
    search.FIRE_REFERENCE = None
    if fixed_channels is not None:
        selected = np.asarray(fixed_channels, int)
        if (
            not len(selected)
            or len(set(selected)) != len(selected)
            or np.any(selected < 0)
            or np.any(selected >= x.shape[1])
        ):
            raise ValueError(
                "Fixed channel indices must be unique and within the candidate grid"
            )
        export_model(home / f"channels_{len(selected):03d}", x, y, xv, yv, selected)
        return
    importance = search._compute_ovr_lda_importance(x, y)
    score = search._aggregate_importance(importance, CLASS_VALUES)
    np.save(home / "ovr_lda_importance.npy", importance)
    np.save(home / "lda_global_score.npy", score)

    def run_search(executor):
        def prefetch(subsets, cache):
            pending = sorted(
                set(tuple(sorted(map(int, s))) for s in subsets) - set(cache)
            )
            if executor is None or not pending:
                return
            for node, records in executor.map(evaluate_worker, pending, chunksize=2):
                cache[tuple(node["subset"])] = node
                search.FIT_RECORDS.extend(records)

        search._prefetch_subsets = prefetch
        return search._hybrid_beam_search(x, y, xv, yv, CLASS_VALUES, score, counts)

    if tech == "RGB":
        nodes = [
            search._evaluate_subset(
                x, y, xv, yv, np.asarray(s, np.int32), CLASS_VALUES, True
            )
            for k in counts
            for s in itertools.combinations(range(x.shape[1]), k)
        ]
        shortlist = {
            k: search._sort_beam_nodes([n for n in nodes if len(n["subset"]) == k])[:5]
            for k in counts
        }
        single = np.array([n["objective"] for n in nodes if len(n["subset"]) == 1])
        hybrid, rank = search._build_hybrid_ranking(single, score)
        beam = dict(method="Exhaustive RGB subsets")
    elif workers > 1:
        with ProcessPoolExecutor(
            max_workers=workers, initializer=worker_init, initargs=(x, y, xv, yv)
        ) as executor:
            shortlist, single, hybrid, rank, beam = run_search(executor)
    else:
        shortlist, single, hybrid, rank, beam = run_search(None)
    np.save(home / "single_channel_validation_score.npy", single)
    np.save(home / "hybrid_channel_score.npy", hybrid)
    beam.update(
        objective="validation macro mean IoU",
        tie_breaker="validation fire IoU",
        LDA_aggregation="mean across five OvR models",
    )
    save_json(home / "beam_search_metadata.json", beam)
    for k in counts:
        reference = fire_reference(results, k) if tech.startswith("ETJ_") else None
        search.FIRE_REFERENCE = reference
        winner = search._final_rerank_candidates(
            k,
            shortlist[k],
            x,
            y,
            xv,
            yv,
            CLASS_VALUES,
            str(home / "final_rerank" / f"channels_{k:03d}"),
        )
        export_model(
            home / f"channels_{k:03d}", x, y, xv, yv, winner["subset"], reference
        )
    search.FIRE_REFERENCE = None
    save_json(
        home / "fit_diagnostics.json",
        dict(
            records=search.FIT_RECORDS,
            all_converged=all(r["converged"] for r in search.FIT_RECORDS),
        ),
    )


def infer(model_path, scene_manifest, tech, output):
    z = np.load(model_path)
    weights = z["weights"]
    bias = z["bias"]
    selected = z["selected_indices"]
    table = load_scene_manifest(scene_manifest)
    split = read_json(
        Path(__file__).resolve().parents[1] / "metadata/split_manifest.json"
    )
    missing = set(split["test_scene_ids"]) - set(table.scene_id)
    if missing:
        raise ValueError(f"Manifest is missing held-out test scenes: {sorted(missing)}")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    pooled = np.zeros((5, 5), np.int64)
    for row in table[table.scene_id.isin(split["test_scene_ids"])].itertuples(
        index=False
    ):
        cube = np.load(getattr(row, tech + "_path"), mmap_mode="r")
        if cube.ndim != 3 or cube.shape[-1] <= int(selected.max()):
            raise ValueError(
                f"Invalid normalized HWC feature shape for {row.scene_id}: {cube.shape}"
            )
        shape = cube.shape[:2]
        if np.load(row.label_path, mmap_mode="r").shape != shape:
            raise ValueError(
                f"Feature/reference spatial grids differ for {row.scene_id}"
            )
        flat = cube.reshape(-1, cube.shape[-1])
        folder = output / row.scene_id
        folder.mkdir(exist_ok=True)
        proba = np.lib.format.open_memmap(
            folder / "probabilities.npy", mode="w+", dtype=np.float32, shape=(*shape, 5)
        )
        pred = np.empty(len(flat), np.int16)
        for start in range(0, len(flat), 65536):
            block = (
                np.asarray(flat[start : start + 65536][:, selected], float) @ weights.T
                + bias
            )
            proba.reshape(-1, 5)[start : start + 65536] = softmax(block, axis=1).astype(
                np.float32
            )
            pred[start : start + 65536] = CLASS_VALUES[block.argmax(1)]
        proba.flush()
        np.save(folder / "pred_label_values.npy", pred.reshape(shape))
        cm = confusion_counts(np.load(row.label_path), pred.reshape(shape))
        pooled += cm
        np.save(folder / "confusion_counts.npy", cm)
        save_json(folder / "metrics.json", metrics(cm))
    np.save(output / "confusion_counts.npy", pooled)
    normalized = np.divide(
        pooled,
        pooled.sum(0)[None, :],
        out=np.full((5, 5), np.nan),
        where=pooled.sum(0)[None, :] > 0,
    )
    np.save(output / "confusion_column_normalized.npy", normalized)
    save_json(output / "aggregate_metrics.json", metrics(pooled))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    q = sub.add_parser("train")
    q.add_argument("dataset", type=Path)
    q.add_argument("results", type=Path)
    q.add_argument("--tech", required=True)
    q.add_argument("--counts", nargs="+", type=int)
    q.add_argument("--workers", type=int, default=1)
    q.add_argument(
        "--fixed-channels",
        nargs="+",
        type=int,
        help="Fit an explicit subset without running channel selection",
    )
    q = sub.add_parser("infer")
    q.add_argument("model", type=Path)
    q.add_argument("scene_manifest", type=Path)
    q.add_argument("output_dir", type=Path)
    q.add_argument("--tech", required=True)
    a = p.parse_args()
    with threadpool_limits(limits=1):
        if a.command == "train":
            counts = a.counts or (
                [1, 2, 3]
                if a.tech == "RGB"
                else (
                    [k for k in CHANNEL_COUNTS if k <= 75]
                    if a.tech == "VNIR"
                    else (
                        [k for k in CHANNEL_COUNTS if k <= 100]
                        if a.tech == "SWIR"
                        else list(CHANNEL_COUNTS)
                    )
                )
            )
            train(a.dataset, a.results, a.tech, counts, a.workers, a.fixed_channels)
        else:
            infer(a.model, a.scene_manifest, a.tech, a.output_dir)


if __name__ == "__main__":
    main()
