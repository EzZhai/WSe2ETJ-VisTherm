"""V6 hybrid beam search and final LR reranking.
LDA scores are class means; beam selection uses validation macro IoU with fire
IoU as the tie-breaker. ETJ final reranking additionally uses a VNIR reference.
Numerical candidate-generation functions are preserved from the executed V6 source.
"""

from __future__ import annotations
import json, os, time, warnings
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from strict_newton import VerifiedNewton

FIT_RECORDS = []
FIRE_REFERENCE = None
BEAM_WIDTH = 8
BEAM_FULL_EXPANSION_UNTIL_K = 2
CANDIDATE_POOL_TOP_SINGLE = 30
CANDIDATE_POOL_TOP_LDA = 30
CANDIDATE_POOL_EXTRA_OVER_K = 20
HYBRID_SINGLE_WEIGHT = 0.5
HYBRID_LDA_WEIGHT = 0.5
JUMP_ALTERNATIVE_CHANNELS = 12
JUMP_REPLACE_POSITIONS = 3
BEAM_SWAP_ROUNDS = 2
BEAM_SWAP_REMOVE_COUNT = 5
BEAM_SWAP_ADD_COUNT = 15
FINAL_RERANK_TOP_N = 5
FIRE_CLASS_VALUE = 0
SELECTION_OBJECTIVE = "mean_iou"
OBJECTIVE_TIE_BREAKER = "fire_iou"
SEARCH_LOGREG_C = 10000000.0
SEARCH_LOGREG_MAX_ITER = 300
SEARCH_LOGREG_TOL = 1e-06
SEARCH_LOGREG_SOLVER = "newton-cholesky"
FINAL_LOGREG_C = 1000000000.0
FINAL_LOGREG_MAX_ITER = 1000
FINAL_LOGREG_TOL = 1e-08
FINAL_LOGREG_SOLVER = "newton-cholesky"
RANDOM_STATE = 42
SUPPRESS_CONVERGENCE_WARNING = False
LDA_SOLVER = "svd"
AGGREGATE_MODE = "mean"
_EPS = 1e-12


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _save_json(path: str, data: Dict) -> None:
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)


def _format_seconds(seconds: float) -> str:
    """Format elapsed time."""
    seconds = float(seconds)
    if seconds < 60.0:
        return f"{seconds:.1f}s"
    minutes = int(seconds // 60)
    remaining_seconds = seconds - 60.0 * minutes
    if minutes < 60:
        return f"{minutes:d}m {remaining_seconds:.1f}s"
    hours = int(minutes // 60)
    remaining_minutes = minutes - 60 * hours
    return f"{hours:d}h {remaining_minutes:d}m {remaining_seconds:.1f}s"


def _get_model_n_iter(model: LogisticRegression) -> List[int]:
    """Return sklearn iteration counts as Python integers."""
    if not hasattr(model, "n_iter_"):
        return []
    return [int(value) for value in np.asarray(model.n_iter_).reshape(-1).tolist()]


def _softmax(scores: np.ndarray, axis: int = 1) -> np.ndarray:
    """Compute stable softmax probabilities."""
    shifted = scores - np.max(scores, axis=axis, keepdims=True)
    exp_scores = np.exp(shifted)
    denominator = np.sum(exp_scores, axis=axis, keepdims=True)
    return exp_scores / np.maximum(denominator, _EPS)


def _compute_ovr_lda_importance(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Compute OvR LDA importance."""
    classes = np.unique(y)
    n_features = int(X.shape[1])
    importance = np.zeros((classes.size, n_features), dtype=np.float64)
    for row_index, class_index in enumerate(classes.tolist()):
        y_binary = (y == int(class_index)).astype(np.int32)
        lda = LinearDiscriminantAnalysis(solver=LDA_SOLVER)
        lda.fit(X, y_binary)
        coefficient = np.asarray(lda.coef_, dtype=np.float64)
        importance[row_index] = np.abs(coefficient[0])
    return importance


def _aggregate_importance(
    importance: np.ndarray, class_values: np.ndarray
) -> np.ndarray:
    """Aggregate class-specific LDA importance."""
    mode = str(AGGREGATE_MODE).lower()
    if mode == "fire":
        fire_rows = np.flatnonzero(
            np.asarray(class_values, dtype=np.int64) == int(FIRE_CLASS_VALUE)
        )
        if fire_rows.size != 1:
            raise ValueError(
                "Exactly one Fire class row is required for fire-focused LDA importance."
            )
        return importance[int(fire_rows[0])].copy()
    if mode == "max":
        return np.max(importance, axis=0)
    if mode == "mean":
        return np.mean(importance, axis=0)
    if mode == "sum":
        return np.sum(importance, axis=0)
    raise ValueError("AGGREGATE_MODE must be fire, max, mean, or sum.")


def _create_logistic_regression(search_mode):
    return VerifiedNewton(
        C=SEARCH_LOGREG_C if search_mode else FINAL_LOGREG_C,
        tol=SEARCH_LOGREG_TOL if search_mode else FINAL_LOGREG_TOL,
        max_iter=SEARCH_LOGREG_MAX_ITER if search_mode else FINAL_LOGREG_MAX_ITER,
        solver="newton-cholesky",
        random_state=42,
    )


def _fit_model(model, X, y):
    model.fit(X, y)
    FIT_RECORDS.append(dict(model.newton_diagnostics_))


def _extract_logistic_weights(
    model: LogisticRegression, n_classes: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract LR weights and intercepts."""
    coefficient = np.asarray(model.coef_, dtype=np.float64)
    intercept = np.asarray(model.intercept_, dtype=np.float64).reshape(-1)
    if n_classes == 2 and coefficient.shape[0] == 1:
        weights = np.zeros((2, coefficient.shape[1]), dtype=np.float64)
        bias = np.zeros(2, dtype=np.float64)
        weights[1] = coefficient[0]
        bias[1] = intercept[0]
        return (weights, bias)
    if coefficient.shape[0] != n_classes:
        raise RuntimeError(
            f"Coefficient class mismatch: {coefficient.shape[0]} vs {n_classes}"
        )
    if intercept.size != n_classes:
        raise RuntimeError(f"Intercept class mismatch: {intercept.size} vs {n_classes}")
    return (coefficient, intercept)


def _train_classifier(
    X: np.ndarray,
    y: np.ndarray,
    selected_indices: np.ndarray,
    n_classes: int,
    search_mode: bool,
) -> Tuple[np.ndarray, np.ndarray, LogisticRegression]:
    """Train LR using selected channels."""
    model = _create_logistic_regression(search_mode=search_mode)
    _fit_model(model=model, X=X[:, selected_indices], y=y)
    weights, bias = _extract_logistic_weights(model, n_classes=n_classes)
    return (weights, bias, model)


def _confusion_from_internal_labels(
    true_indices: np.ndarray, predicted_indices: np.ndarray, n_classes: int
) -> np.ndarray:
    """Compute confusion matrix."""
    confusion = np.zeros((n_classes, n_classes), dtype=np.int64)
    true_flat = np.asarray(true_indices, dtype=np.int64).reshape(-1)
    predicted_flat = np.asarray(predicted_indices, dtype=np.int64).reshape(-1)
    valid = (
        (true_flat >= 0)
        & (true_flat < n_classes)
        & (predicted_flat >= 0)
        & (predicted_flat < n_classes)
    )
    np.add.at(confusion, (true_flat[valid], predicted_flat[valid]), 1)
    return confusion


def _metrics_from_confusion(confusion: np.ndarray, class_values: np.ndarray) -> Dict:
    """Compute accuracy, F1, and IoU metrics."""
    confusion_float = confusion.astype(np.float64)
    true_support = confusion_float.sum(axis=1)
    predicted_support = confusion_float.sum(axis=0)
    true_positive = np.diag(confusion_float)
    precision = np.divide(
        true_positive,
        predicted_support,
        out=np.zeros_like(true_positive),
        where=predicted_support > 0,
    )
    recall = np.divide(
        true_positive,
        true_support,
        out=np.zeros_like(true_positive),
        where=true_support > 0,
    )
    f1 = np.divide(
        2.0 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision),
        where=precision + recall > 0,
    )
    union = true_support + predicted_support - true_positive
    iou = np.divide(
        true_positive, union, out=np.zeros_like(true_positive), where=union > 0
    )
    total = float(confusion_float.sum())
    accuracy = float(true_positive.sum() / total) if total > 0 else 0.0
    valid_classes = true_support > 0
    macro_precision = (
        float(precision[valid_classes].mean()) if np.any(valid_classes) else 0.0
    )
    macro_recall = float(recall[valid_classes].mean()) if np.any(valid_classes) else 0.0
    macro_f1 = float(f1[valid_classes].mean()) if np.any(valid_classes) else 0.0
    mean_iou = float(iou[valid_classes].mean()) if np.any(valid_classes) else 0.0
    weighted_f1 = float(np.sum(f1 * true_support) / total) if total > 0 else 0.0
    per_class = {}
    for class_index, class_value in enumerate(class_values.tolist()):
        per_class[str(int(class_value))] = {
            "precision": float(precision[class_index]),
            "recall": float(recall[class_index]),
            "f1": float(f1[class_index]),
            "iou": float(iou[class_index]),
            "support": int(true_support[class_index]),
            "predicted_count": int(predicted_support[class_index]),
        }
    return {
        "accuracy": accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "mean_iou": mean_iou,
        "weighted_f1": weighted_f1,
        "total_evaluated_pixels": int(total),
        "per_class": per_class,
    }


def _selection_objective(metrics, class_values):
    return float(metrics["mean_iou"])


def _get_class_iou(metrics: Dict, class_value: int) -> float:
    """Return one class IoU."""
    key = str(int(class_value))
    if key not in metrics["per_class"]:
        return 0.0
    return float(metrics["per_class"][key]["iou"])


def _evaluate_subset(
    X_train, y_train, X_val, y_val, selected_indices, class_values, search_mode
):
    started = time.perf_counter()
    weights, bias, model = _train_classifier(
        X_train, y_train, selected_indices, 5, search_mode
    )
    duration = time.perf_counter() - started
    pred = (np.asarray(X_val[:, selected_indices], float) @ weights.T + bias).argmax(1)
    confusion = np.bincount(
        np.asarray(y_val, np.int64) * 5 + pred, minlength=25
    ).reshape(5, 5)
    metrics = _metrics_from_confusion(confusion, class_values)
    objective = float(metrics["mean_iou"])
    if FIRE_REFERENCE is not None and (not search_mode):
        fire = metrics["per_class"]["0"]
        eligible = (
            fire["precision"] >= FIRE_REFERENCE["Fire_precision"] - 1e-12
            and fire["iou"] >= FIRE_REFERENCE["Fire_IoU"] - 1e-12
        )
        objective += 2.0 * int(eligible)
    return dict(
        subset=tuple(map(int, selected_indices)),
        objective=objective,
        mean_iou=float(metrics["mean_iou"]),
        fire_iou=float(_get_class_iou(metrics, 0)),
        metrics=metrics,
        fit_time_seconds=duration,
        n_iter=_get_model_n_iter(model),
    )


def _evaluate_subset_cached(
    subset: Tuple[int, ...],
    cache: Dict[Tuple[int, ...], Dict],
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    class_values: np.ndarray,
) -> Dict:
    """Evaluate one fast-search subset with caching."""
    subset = tuple(sorted((int(value) for value in subset)))
    if subset in cache:
        return cache[subset]
    result = _evaluate_subset(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        selected_indices=np.asarray(subset, dtype=np.int32),
        class_values=class_values,
        search_mode=True,
    )
    cache[subset] = result
    return result


def _rank_values_to_score(values: np.ndarray) -> np.ndarray:
    """Convert descending ranks into zero-to-one scores."""
    values = np.asarray(values, dtype=np.float64)
    safe_values = np.nan_to_num(values, nan=-np.inf, posinf=np.inf, neginf=-np.inf)
    order = np.argsort(-safe_values, kind="stable")
    score = np.zeros(values.size, dtype=np.float64)
    if values.size == 1:
        score[0] = 1.0
        return score
    score[order] = np.linspace(1.0, 0.0, values.size)
    return score


def _build_hybrid_ranking(
    single_channel_scores: np.ndarray, lda_global_score: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Build hybrid single-channel and LDA ranking."""
    single_rank_score = _rank_values_to_score(single_channel_scores)
    lda_rank_score = _rank_values_to_score(lda_global_score)
    hybrid_score = (
        float(HYBRID_SINGLE_WEIGHT) * single_rank_score
        + float(HYBRID_LDA_WEIGHT) * lda_rank_score
    )
    hybrid_rank = np.argsort(-hybrid_score, kind="stable").astype(np.int32, copy=False)
    return (hybrid_score, hybrid_rank)


def _build_candidate_pool(
    target_k: int,
    n_features: int,
    single_channel_scores: np.ndarray,
    lda_global_score: np.ndarray,
    hybrid_rank: np.ndarray,
) -> np.ndarray:
    """Build hybrid candidate pool."""
    single_rank = np.argsort(-single_channel_scores, kind="stable")
    lda_rank = np.argsort(-lda_global_score, kind="stable")
    n_hybrid = min(
        n_features,
        max(
            int(target_k) + int(CANDIDATE_POOL_EXTRA_OVER_K),
            int(CANDIDATE_POOL_TOP_SINGLE),
            int(CANDIDATE_POOL_TOP_LDA),
        ),
    )
    pool = set((int(value) for value in hybrid_rank[:n_hybrid].tolist()))
    pool.update(
        (
            int(value)
            for value in single_rank[
                : min(n_features, int(CANDIDATE_POOL_TOP_SINGLE))
            ].tolist()
        )
    )
    pool.update(
        (
            int(value)
            for value in lda_rank[
                : min(n_features, int(CANDIDATE_POOL_TOP_LDA))
            ].tolist()
        )
    )
    if len(pool) < int(target_k):
        for channel in hybrid_rank.tolist():
            pool.add(int(channel))
            if len(pool) >= int(target_k):
                break
    ordered_pool = [int(value) for value in hybrid_rank.tolist() if int(value) in pool]
    return np.asarray(ordered_pool, dtype=np.int32)


def _sort_beam_nodes(nodes):
    return sorted(
        nodes,
        key=lambda z: (-float(z["objective"]), -float(z["fire_iou"]), z["subset"]),
    )


def _keep_best_beam_nodes(nodes: List[Dict]) -> List[Dict]:
    """Keep unique top beam nodes."""
    best_by_subset: Dict[Tuple[int, ...], Dict] = {}
    for node in nodes:
        subset = tuple(node["subset"])
        if subset not in best_by_subset:
            best_by_subset[subset] = node
        elif float(node["objective"]) > float(best_by_subset[subset]["objective"]):
            best_by_subset[subset] = node
    return _sort_beam_nodes(list(best_by_subset.values()))[: int(BEAM_WIDTH)]


def _generate_jump_candidates(
    parent_subset: Tuple[int, ...],
    target_k: int,
    candidate_pool: np.ndarray,
    hybrid_rank: np.ndarray,
) -> List[Tuple[int, ...]]:
    """Jump directly from a smaller subset to target K."""
    parent_set = set((int(value) for value in parent_subset))
    n_add = int(target_k) - len(parent_set)
    if n_add <= 0:
        return [tuple(sorted(parent_set))]
    ordered_remaining = [
        int(channel)
        for channel in candidate_pool.tolist()
        if int(channel) not in parent_set
    ]
    if len(ordered_remaining) < n_add:
        for channel in hybrid_rank.tolist():
            channel = int(channel)
            if channel in parent_set:
                continue
            if channel in ordered_remaining:
                continue
            ordered_remaining.append(channel)
            if len(ordered_remaining) >= n_add:
                break
    if len(ordered_remaining) < n_add:
        raise RuntimeError(f"Cannot grow subset to K={target_k}.")
    base_added = ordered_remaining[:n_add]
    base_subset = tuple(sorted(parent_set | set(base_added)))
    candidates = {base_subset}
    alternatives = ordered_remaining[n_add : n_add + int(JUMP_ALTERNATIVE_CHANNELS)]
    n_replace_positions = min(int(JUMP_REPLACE_POSITIONS), len(base_added))
    replace_positions = list(
        range(len(base_added) - n_replace_positions, len(base_added))
    )
    for position in replace_positions:
        for alternative in alternatives:
            modified_added = list(base_added)
            modified_added[position] = int(alternative)
            if len(set(modified_added)) != len(modified_added):
                continue
            subset = tuple(sorted(parent_set | set(modified_added)))
            if len(subset) == int(target_k):
                candidates.add(subset)
    return sorted(candidates)


def _generate_swap_candidates(
    subset: Tuple[int, ...], candidate_pool: np.ndarray, hybrid_score: np.ndarray
) -> List[Tuple[int, ...]]:
    """Generate fixed-K one-channel swaps."""
    selected_set = set((int(value) for value in subset))
    removable = sorted(
        selected_set, key=lambda channel: (float(hybrid_score[channel]), int(channel))
    )[: min(len(selected_set), int(BEAM_SWAP_REMOVE_COUNT))]
    addable = [
        int(channel)
        for channel in candidate_pool.tolist()
        if int(channel) not in selected_set
    ][: int(BEAM_SWAP_ADD_COUNT)]
    candidates = set()
    for remove_channel in removable:
        for add_channel in addable:
            new_set = set(selected_set)
            new_set.remove(int(remove_channel))
            new_set.add(int(add_channel))
            candidates.add(tuple(sorted(new_set)))
    return sorted(candidates)


def _hybrid_beam_search(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    class_values: np.ndarray,
    lda_global_score: np.ndarray,
    requested_channel_counts: List[int],
) -> Tuple[Dict[int, List[Dict]], np.ndarray, np.ndarray, np.ndarray, Dict]:
    """Generate top candidate subsets for each requested K."""
    n_features = int(X_train.shape[1])
    requested_counts = sorted(
        set(
            (
                int(value)
                for value in requested_channel_counts
                if int(value) > 0 and int(value) <= n_features
            )
        )
    )
    search_start_time = time.perf_counter()
    evaluation_cache: Dict[Tuple[int, ...], Dict] = {}
    shortlists_by_count: Dict[int, List[Dict]] = {}
    step_start_time = time.perf_counter()
    single_channel_scores = np.zeros(n_features, dtype=np.float64)
    single_nodes: List[Dict] = []
    _prefetch_subsets([(i,) for i in range(n_features)], evaluation_cache)
    for channel in range(n_features):
        subset = (int(channel),)
        result = _evaluate_subset_cached(
            subset=subset,
            cache=evaluation_cache,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            class_values=class_values,
        )
        single_channel_scores[channel] = float(result["objective"])
        single_nodes.append(result)
    beam_nodes = _keep_best_beam_nodes(single_nodes)
    step_time = time.perf_counter() - step_start_time
    total_time = time.perf_counter() - search_start_time
    print(
        f"[BEAM] k=1, best={beam_nodes[0]['objective']:.6f}, subset={beam_nodes[0]['subset']}, step_time={_format_seconds(step_time)}, total_time={_format_seconds(total_time)}"
    )
    hybrid_score, hybrid_rank = _build_hybrid_ranking(
        single_channel_scores=single_channel_scores, lda_global_score=lda_global_score
    )
    if n_features >= 2:
        step_start_time = time.perf_counter()
        candidate_subsets = set()
        for node in beam_nodes:
            current_subset = set((int(value) for value in node["subset"]))
            _prefetch_subsets([(i,) for i in range(n_features)], evaluation_cache)
            for channel in range(n_features):
                if int(channel) in current_subset:
                    continue
                subset = tuple(sorted(current_subset | {int(channel)}))
                candidate_subsets.add(subset)
        _prefetch_subsets(candidate_subsets, evaluation_cache)
        candidate_nodes = []
        for subset in sorted(candidate_subsets):
            result = _evaluate_subset_cached(
                subset=subset,
                cache=evaluation_cache,
                X_train=X_train,
                y_train=y_train,
                X_val=X_val,
                y_val=y_val,
                class_values=class_values,
            )
            candidate_nodes.append(result)
        beam_nodes = _keep_best_beam_nodes(candidate_nodes)
        step_time = time.perf_counter() - step_start_time
        total_time = time.perf_counter() - search_start_time
        print(
            f"[BEAM] k=2, candidates={len(candidate_subsets)}, best={beam_nodes[0]['objective']:.6f}, mIoU={beam_nodes[0]['mean_iou']:.6f}, fire IoU={beam_nodes[0]['fire_iou']:.6f}, step_time={_format_seconds(step_time)}, total_time={_format_seconds(total_time)}"
        )
    current_k = 2 if n_features >= 2 else 1
    for target_k in requested_counts:
        if int(target_k) <= current_k:
            continue
        target_start_time = time.perf_counter()
        candidate_pool = _build_candidate_pool(
            target_k=target_k,
            n_features=n_features,
            single_channel_scores=single_channel_scores,
            lda_global_score=lda_global_score,
            hybrid_rank=hybrid_rank,
        )
        jump_start_time = time.perf_counter()
        jump_subsets = set()
        for node in beam_nodes:
            generated = _generate_jump_candidates(
                parent_subset=tuple(node["subset"]),
                target_k=target_k,
                candidate_pool=candidate_pool,
                hybrid_rank=hybrid_rank,
            )
            jump_subsets.update(generated)
        _prefetch_subsets(jump_subsets, evaluation_cache)
        jump_nodes = []
        for subset in sorted(jump_subsets):
            result = _evaluate_subset_cached(
                subset=subset,
                cache=evaluation_cache,
                X_train=X_train,
                y_train=y_train,
                X_val=X_val,
                y_val=y_val,
                class_values=class_values,
            )
            jump_nodes.append(result)
        beam_nodes = _keep_best_beam_nodes(jump_nodes)
        jump_time = time.perf_counter() - jump_start_time
        total_time = time.perf_counter() - search_start_time
        print(
            f"[BEAM] k={target_k}, jump_candidates={len(jump_subsets)}, pool={candidate_pool.size}, best={beam_nodes[0]['objective']:.6f}, step_time={_format_seconds(jump_time)}, total_time={_format_seconds(total_time)}"
        )
        for swap_round in range(int(BEAM_SWAP_ROUNDS)):
            round_start_time = time.perf_counter()
            previous_best = float(beam_nodes[0]["objective"])
            swap_subsets = set((tuple(node["subset"]) for node in beam_nodes))
            for node in beam_nodes:
                generated = _generate_swap_candidates(
                    subset=tuple(node["subset"]),
                    candidate_pool=candidate_pool,
                    hybrid_score=hybrid_score,
                )
                swap_subsets.update(generated)
            _prefetch_subsets(swap_subsets, evaluation_cache)
            swap_nodes = []
            for subset in sorted(swap_subsets):
                result = _evaluate_subset_cached(
                    subset=subset,
                    cache=evaluation_cache,
                    X_train=X_train,
                    y_train=y_train,
                    X_val=X_val,
                    y_val=y_val,
                    class_values=class_values,
                )
                swap_nodes.append(result)
            beam_nodes = _keep_best_beam_nodes(swap_nodes)
            current_best = float(beam_nodes[0]["objective"])
            round_time = time.perf_counter() - round_start_time
            total_time = time.perf_counter() - search_start_time
            print(
                f"[BEAM] k={target_k}, swap_round={swap_round + 1}, candidates={len(swap_subsets)}, best={current_best:.6f}, step_time={_format_seconds(round_time)}, total_time={_format_seconds(total_time)}"
            )
            if current_best <= previous_best + 1e-12:
                break
        shortlist = _sort_beam_nodes(beam_nodes)[
            : min(int(FINAL_RERANK_TOP_N), len(beam_nodes))
        ]
        shortlists_by_count[int(target_k)] = shortlist
        current_k = int(target_k)
        target_time = time.perf_counter() - target_start_time
        total_time = time.perf_counter() - search_start_time
        print(
            f"[BEAM] k={target_k} completed, mIoU={beam_nodes[0]['mean_iou']:.6f}, fire IoU={beam_nodes[0]['fire_iou']:.6f}, shortlist={len(shortlist)}, target_time={_format_seconds(target_time)}, total_time={_format_seconds(total_time)}"
        )
    search_metadata = {
        "method": "hybrid_target_k_beam_search",
        "beam_width": int(BEAM_WIDTH),
        "beam_full_expansion_until_k": int(BEAM_FULL_EXPANSION_UNTIL_K),
        "final_rerank_top_n": int(FINAL_RERANK_TOP_N),
        "requested_channel_counts": requested_counts,
        "intermediate_k_above_2_evaluated": False,
        "candidate_pool": {
            "top_single": int(CANDIDATE_POOL_TOP_SINGLE),
            "top_lda": int(CANDIDATE_POOL_TOP_LDA),
            "extra_over_target_k": int(CANDIDATE_POOL_EXTRA_OVER_K),
            "hybrid_single_weight": float(HYBRID_SINGLE_WEIGHT),
            "hybrid_lda_weight": float(HYBRID_LDA_WEIGHT),
        },
        "search_logistic_regression": {
            "C": float(SEARCH_LOGREG_C),
            "max_iter": int(SEARCH_LOGREG_MAX_ITER),
            "tol": float(SEARCH_LOGREG_TOL),
            "solver": str(SEARCH_LOGREG_SOLVER),
        },
        "objective": "validation Fire IoU",
        "fire_class_value": int(FIRE_CLASS_VALUE),
        "tie_breaker": str(OBJECTIVE_TIE_BREAKER),
        "evaluated_unique_subsets": int(len(evaluation_cache)),
        "total_search_time_seconds": float(time.perf_counter() - search_start_time),
    }
    return (
        shortlists_by_count,
        single_channel_scores,
        hybrid_score,
        hybrid_rank,
        search_metadata,
    )


def _final_rerank_candidates(
    target_k: int,
    shortlist: List[Dict],
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    class_values: np.ndarray,
    output_dir: str,
) -> Dict:
    """Rerank fast beam candidates using final LR parameters."""
    _ensure_dir(output_dir)
    rerank_start_time = time.perf_counter()
    reranked = []
    print(f"\n[FINAL RERANK] k={target_k}, candidates={len(shortlist)}")
    for fast_rank, node in enumerate(shortlist, start=1):
        candidate_start_time = time.perf_counter()
        subset = tuple((int(value) for value in node["subset"]))
        final_result = _evaluate_subset(
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            selected_indices=np.asarray(subset, dtype=np.int32),
            class_values=class_values,
            search_mode=False,
        )
        candidate_time = time.perf_counter() - candidate_start_time
        rerank_record = {
            "subset": subset,
            "fast_rank": int(fast_rank),
            "search_objective": float(node["objective"]),
            "search_mean_iou": float(node["mean_iou"]),
            "search_fire_iou": float(node["fire_iou"]),
            "final_objective": float(final_result["objective"]),
            "final_mean_iou": float(final_result["mean_iou"]),
            "final_fire_iou": float(final_result["fire_iou"]),
            "final_metrics": final_result["metrics"],
            "final_n_iter": final_result["n_iter"],
            "fit_time_seconds": float(final_result["fit_time_seconds"]),
            "candidate_time_seconds": float(candidate_time),
        }
        reranked.append(rerank_record)
        print(
            f"[FINAL RERANK] k={target_k}, candidate={fast_rank}/{len(shortlist)}, search_mIoU={node['mean_iou']:.6f}, final_val_mIoU={final_result['mean_iou']:.6f}, fire IoU={final_result['fire_iou']:.6f}, n_iter={final_result['n_iter']}, time={_format_seconds(candidate_time)}"
        )
    reranked = sorted(
        reranked,
        key=lambda item: (
            -float(item["final_objective"]),
            -float(item["final_mean_iou"]),
            item["subset"],
        ),
    )
    for final_rank, item in enumerate(reranked, start=1):
        item["final_rank"] = int(final_rank)
    best = reranked[0]
    rerank_time = time.perf_counter() - rerank_start_time
    print(
        f"[FINAL RERANK] k={target_k} completed, best_fast_rank={best['fast_rank']}, final_val_mIoU={best['final_mean_iou']:.6f}, fire IoU={best['final_fire_iou']:.6f}, total_time={_format_seconds(rerank_time)}"
    )
    rows = []
    for item in reranked:
        rows.append(
            {
                "final_rank": int(item["final_rank"]),
                "fast_rank": int(item["fast_rank"]),
                "search_mean_iou": float(item["search_mean_iou"]),
                "search_fire_iou": float(item["search_fire_iou"]),
                "final_val_mean_iou": float(item["final_mean_iou"]),
                "final_val_fire_iou": float(item["final_fire_iou"]),
                "fit_time_seconds": float(item["fit_time_seconds"]),
                "n_iter": "|".join((str(value) for value in item["final_n_iter"])),
                "selected_indices": "|".join(
                    (str(int(value)) for value in item["subset"])
                ),
            }
        )
    pd.DataFrame(rows).to_csv(
        os.path.join(output_dir, "final_rerank_candidates.csv"), index=False
    )
    metadata = {
        "target_channels": int(target_k),
        "candidate_count": int(len(reranked)),
        "selection_objective": "final LR validation macro mean IoU with optional ETJ Fire constraints, with deterministic retained-source tie handling",
        "final_lr": {
            "C": float(FINAL_LOGREG_C),
            "max_iter": int(FINAL_LOGREG_MAX_ITER),
            "tol": float(FINAL_LOGREG_TOL),
            "solver": str(FINAL_LOGREG_SOLVER),
        },
        "best_final_rank": int(best["final_rank"]),
        "best_fast_rank": int(best["fast_rank"]),
        "best_final_val_mean_iou": float(best["final_mean_iou"]),
        "best_final_val_fire_iou": float(best["final_fire_iou"]),
        "best_selected_indices": [int(value) for value in best["subset"]],
        "rerank_time_seconds": float(rerank_time),
        "candidates": [
            {
                "final_rank": int(item["final_rank"]),
                "fast_rank": int(item["fast_rank"]),
                "search_mean_iou": float(item["search_mean_iou"]),
                "final_mean_iou": float(item["final_mean_iou"]),
                "final_fire_iou": float(item["final_fire_iou"]),
                "n_iter": item["final_n_iter"],
                "selected_indices": [int(value) for value in item["subset"]],
            }
            for item in reranked
        ],
    }
    _save_json(os.path.join(output_dir, "final_rerank_metadata.json"), metadata)
    return best


# The runner supplies optional deterministic parallel prefetch.
_prefetch_subsets = lambda subsets, cache: None
