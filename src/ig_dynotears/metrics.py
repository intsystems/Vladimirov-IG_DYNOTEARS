from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.stats import kendalltau, spearmanr
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class GraphMetrics:
    auroc: float
    auprc: float
    best_f1: float
    best_threshold: float
    precision: float
    recall: float
    f1: float
    shd: int
    precision_at_true_edges: float
    n_pred_edges: int
    n_true_edges: int

    def to_dict(self) -> dict[str, float | int]:
        return {
            "auroc": self.auroc,
            "auprc": self.auprc,
            "best_f1": self.best_f1,
            "best_threshold": self.best_threshold,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "shd": self.shd,
            "precision_at_true_edges": self.precision_at_true_edges,
            "n_pred_edges": self.n_pred_edges,
            "n_true_edges": self.n_true_edges,
        }


def flatten_off_diagonal(matrix: FloatArray) -> FloatArray:
    M = np.asarray(matrix)
    if M.ndim != 2 or M.shape[0] != M.shape[1]:
        raise ValueError("matrix must be square.")
    mask = ~np.eye(M.shape[0], dtype=bool)
    return M[mask]


def structural_hamming_distance(pred: FloatArray, true: FloatArray) -> int:
    pred_bin = np.asarray(pred, dtype=bool)
    true_bin = np.asarray(true, dtype=bool)
    if pred_bin.shape != true_bin.shape:
        raise ValueError("pred and true must have identical shapes.")
    mask = ~np.eye(pred_bin.shape[0], dtype=bool)
    return int(np.sum(pred_bin[mask] != true_bin[mask]))


def precision_at_k(scores: FloatArray, true_adj: FloatArray, k: int | None = None) -> float:
    """Precision among the top-k off-diagonal scores, defaulting to k=|E_true|."""
    score_mat = np.asarray(scores, dtype=float)
    true_mat = (np.asarray(true_adj, dtype=float) > 0).astype(int)
    y_true = flatten_off_diagonal(true_mat).astype(int)
    y_score = np.nan_to_num(flatten_off_diagonal(score_mat).astype(float), nan=0.0)
    if k is None:
        k = int(y_true.sum())
    k = int(k)
    if k <= 0:
        return float("nan")
    k = min(k, y_score.size)
    order = np.argsort(y_score)[::-1][:k]
    return float(y_true[order].mean()) if order.size else float("nan")


def off_diagonal_spearman(scores: FloatArray, oracle: FloatArray) -> float:
    """Spearman rank correlation between off-diagonal score and oracle matrices."""
    s = np.nan_to_num(flatten_off_diagonal(np.asarray(scores, dtype=float)), nan=0.0)
    o = np.nan_to_num(flatten_off_diagonal(np.asarray(oracle, dtype=float)), nan=0.0)
    if np.unique(s).size < 2 or np.unique(o).size < 2:
        return float("nan")
    return float(spearmanr(s, o).correlation)


def _rank_corr(x: FloatArray, y: FloatArray, method: str) -> float:
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    mask = np.isfinite(x_arr) & np.isfinite(y_arr)
    x_arr = x_arr[mask]
    y_arr = y_arr[mask]
    if x_arr.size < 2 or np.unique(x_arr).size < 2 or np.unique(y_arr).size < 2:
        return float("nan")
    if method == "spearman":
        return float(spearmanr(x_arr, y_arr).correlation)
    if method == "kendall":
        return float(kendalltau(x_arr, y_arr).correlation)
    raise ValueError(method)


def _dcg(gains: FloatArray) -> float:
    gains = np.asarray(gains, dtype=float)
    if gains.size == 0:
        return float("nan")
    discounts = 1.0 / np.log2(np.arange(gains.size, dtype=float) + 2.0)
    return float(np.sum(gains * discounts))


def effect_ranking_metrics(
    scores: FloatArray,
    oracle_effect: FloatArray,
    true_adj: FloatArray,
    k: int | None = None,
) -> dict[str, float | int]:
    """Evaluate score ranking against oracle effect magnitudes among true edges.

    These metrics are intentionally separate from binary support recovery. They ask whether
    a method ranks the already-present causal edges by distributional effect strength.
    """
    score_mat = np.asarray(scores, dtype=float)
    oracle_mat = np.asarray(oracle_effect, dtype=float)
    true_mat = (np.asarray(true_adj, dtype=float) > 0).astype(bool)
    if score_mat.shape != oracle_mat.shape or score_mat.shape != true_mat.shape:
        raise ValueError("scores, oracle_effect and true_adj must have identical shapes.")
    if score_mat.ndim != 2 or score_mat.shape[0] != score_mat.shape[1]:
        raise ValueError("scores must be a square matrix.")

    mask = true_mat.copy()
    np.fill_diagonal(mask, False)
    true_scores = np.nan_to_num(score_mat[mask].astype(float), nan=0.0, posinf=0.0, neginf=0.0)
    true_effects = np.nan_to_num(
        oracle_mat[mask].astype(float), nan=0.0, posinf=0.0, neginf=0.0
    )
    n_true = int(true_effects.size)
    if n_true == 0:
        return {
            "oracle_spearman_true_edges": float("nan"),
            "oracle_kendall_true_edges": float("nan"),
            "ndcg_effect_at_true_edges": float("nan"),
            "effect_mass_at_true_edges": float("nan"),
            "effect_regret_at_true_edges": float("nan"),
            "effect_ranking_k": 0,
        }

    if k is None:
        k_use = max(1, int(np.ceil(0.25 * n_true)))
    else:
        k_use = max(1, int(k))
    k_use = min(k_use, n_true)

    order = np.argsort(true_scores)[::-1][:k_use]
    ideal_order = np.argsort(true_effects)[::-1][:k_use]
    selected_effect = true_effects[order]
    ideal_effect = true_effects[ideal_order]
    total_effect = float(np.sum(true_effects))
    selected_mass = float(np.sum(selected_effect))
    ideal_mass = float(np.sum(ideal_effect))
    ideal_dcg = _dcg(ideal_effect)
    ndcg = _dcg(selected_effect) / ideal_dcg if ideal_dcg > 0 else float("nan")

    return {
        "oracle_spearman_true_edges": _rank_corr(true_scores, true_effects, "spearman"),
        "oracle_kendall_true_edges": _rank_corr(true_scores, true_effects, "kendall"),
        "ndcg_effect_at_true_edges": float(ndcg),
        "effect_mass_at_true_edges": selected_mass / total_effect
        if total_effect > 0
        else float("nan"),
        "effect_regret_at_true_edges": ideal_mass - selected_mass,
        "effect_ranking_k": int(k_use),
    }


def strong_effect_labels(
    oracle_effect: FloatArray,
    true_adj: FloatArray,
    quantile: float = 0.75,
) -> FloatArray:
    """Return a binary graph containing the strongest oracle-effect true edges."""
    oracle_mat = np.asarray(oracle_effect, dtype=float)
    true_mat = (np.asarray(true_adj, dtype=float) > 0).astype(bool)
    if oracle_mat.shape != true_mat.shape:
        raise ValueError("oracle_effect and true_adj must have identical shapes.")
    if oracle_mat.ndim != 2 or oracle_mat.shape[0] != oracle_mat.shape[1]:
        raise ValueError("oracle_effect must be a square matrix.")
    mask = true_mat.copy()
    np.fill_diagonal(mask, False)
    coords = np.argwhere(mask)
    labels = np.zeros_like(oracle_mat, dtype=int)
    if coords.size == 0:
        return labels
    effects = np.nan_to_num(oracle_mat[mask].astype(float), nan=0.0, posinf=0.0, neginf=0.0)
    q = float(np.clip(quantile, 0.0, 1.0))
    k = max(1, int(np.ceil((1.0 - q) * effects.size)))
    order = np.argsort(effects)[::-1][:k]
    for idx in order:
        i, j = coords[idx]
        labels[i, j] = 1
    np.fill_diagonal(labels, 0)
    return labels


def evaluate_strong_effect_graph(
    scores: FloatArray,
    oracle_effect: FloatArray,
    true_adj: FloatArray,
    quantile: float = 0.75,
    thresholds: list[float] | FloatArray | None = None,
) -> dict[str, float | int]:
    """Evaluate recovery of strongest oracle-effect true edges as a graph task."""
    labels = strong_effect_labels(oracle_effect, true_adj, quantile=quantile)
    metrics = evaluate_summary_graph(scores, labels, thresholds=thresholds)
    return {
        "strong_effect_auprc": metrics["auprc"],
        "strong_effect_auroc": metrics["auroc"],
        "strong_effect_best_f1": metrics["best_f1"],
        "n_strong_effect_edges": metrics["n_true_edges"],
    }


def _safe_auc(y_true: FloatArray, scores: FloatArray, kind: str) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    if kind == "roc":
        return float(roc_auc_score(y_true, scores))
    if kind == "pr":
        return float(average_precision_score(y_true, scores))
    raise ValueError(kind)


def evaluate_summary_graph(
    scores: FloatArray,
    true_adj: FloatArray,
    thresholds: list[float] | FloatArray | None = None,
    selected_threshold: float | None = None,
) -> dict[str, float | int]:
    """Evaluate continuous directed graph scores against a binary summary graph."""
    score_mat = np.asarray(scores, dtype=float)
    true_mat = (np.asarray(true_adj, dtype=float) > 0).astype(int)
    if score_mat.shape != true_mat.shape:
        raise ValueError("scores and true_adj must have identical shapes.")
    y_true = flatten_off_diagonal(true_mat).astype(int)
    y_score = flatten_off_diagonal(score_mat).astype(float)
    y_score = np.nan_to_num(y_score, nan=0.0, posinf=0.0, neginf=0.0)

    if thresholds is None:
        unique = np.unique(y_score)
        if unique.size <= 1:
            thresholds_arr = np.asarray([float(unique[0]) if unique.size else 0.0])
        else:
            thresholds_arr = np.unique(np.concatenate([[0.0], unique, np.linspace(0, unique.max(), 51)]))
    else:
        thresholds_arr = np.asarray(thresholds, dtype=float)
        if thresholds_arr.size == 0:
            raise ValueError("thresholds cannot be empty.")

    best_f1 = -1.0
    best_thr = float(thresholds_arr[0])
    for thr in thresholds_arr:
        pred = (y_score > float(thr)).astype(int)
        p, r, f, _ = precision_recall_fscore_support(
            y_true, pred, average="binary", zero_division=0
        )
        if float(f) > best_f1:
            best_f1 = float(f)
            best_thr = float(thr)

    use_thr = best_thr if selected_threshold is None else float(selected_threshold)
    pred_mat = (score_mat > use_thr).astype(int)
    np.fill_diagonal(pred_mat, 0)
    y_pred = flatten_off_diagonal(pred_mat).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    metrics = GraphMetrics(
        auroc=_safe_auc(y_true, y_score, "roc"),
        auprc=_safe_auc(y_true, y_score, "pr"),
        best_f1=float(best_f1),
        best_threshold=best_thr,
        precision=float(precision),
        recall=float(recall),
        f1=float(f1),
        shd=structural_hamming_distance(pred_mat, true_mat),
        precision_at_true_edges=precision_at_k(score_mat, true_mat),
        n_pred_edges=int(y_pred.sum()),
        n_true_edges=int(y_true.sum()),
    )
    return metrics.to_dict()
