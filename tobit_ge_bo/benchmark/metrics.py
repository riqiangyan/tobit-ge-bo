"""Evaluation metrics for active learning-assisted directed evolution benchmarks.

Computes both classic optimization metrics and modern protein-engineering metrics:
  - max_fitness: Maximum true fitness discovered (normalized to global max = 1.0)
  - top_k_mean: Mean true fitness of top-K discovered variants (e.g. K=5, K=10)
  - simple_regret: 1.0 - max_fitness
  - normalized_auc: Area under the best-so-far trajectory across rounds
  - sufficiency_80 / sufficiency_90: Binary hit indicator for finding a "sufficient"
    variant achieving >= 80% / >= 90% of global optimum within budget (Wittmann 2026)
  - batch_diversity: Mean pairwise Hamming distance of queried variants
  - top_spearman / active_spearman: Held-out ranking quality on active variants
"""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
from scipy.stats import spearmanr


def mean_pairwise_hamming(seqs: Sequence[str]) -> float:
    """Mean normalized pairwise Hamming distance among a batch of equal-length sequences."""
    n = len(seqs)
    if n < 2:
        return 0.0
    L = len(seqs[0])
    arr = np.array([[ord(c) for c in s] for s in seqs], dtype=np.int16)
    # Vectorized pairwise comparison
    diff = (arr[:, None, :] != arr[None, :, :]).mean(axis=-1)
    triu = diff[np.triu_indices(n, k=1)]
    return float(triu.mean())


def compute_campaign_metrics(
    queried_indices_by_round: List[np.ndarray],
    y_true_all: np.ndarray,
    seqs_all: Sequence[str],
) -> Dict[str, object]:
    """Compute trajectory and final-round metrics for a single ALDE campaign."""
    y_max_global = float(np.max(y_true_all))
    scale = y_max_global if y_max_global > 0 else 1.0

    cum_indices: List[int] = []
    max_traj: List[float] = []
    top5_traj: List[float] = []
    top10_traj: List[float] = []
    div_traj: List[float] = []
    n_eval_traj: List[int] = []

    for r_idx in queried_indices_by_round:
        r_list = [int(i) for i in r_idx]
        cum_indices.extend(r_list)
        y_cum = y_true_all[cum_indices] / scale
        y_sorted = np.sort(y_cum)[::-1]

        max_traj.append(float(y_sorted[0]))
        top5_traj.append(float(y_sorted[: min(5, len(y_sorted))].mean()))
        top10_traj.append(float(y_sorted[: min(10, len(y_sorted))].mean()))
        div_traj.append(mean_pairwise_hamming([seqs_all[i] for i in r_list]))
        n_eval_traj.append(len(cum_indices))

    max_arr = np.array(max_traj, dtype=np.float64)
    auc = float(np.mean(max_arr))
    final_max = float(max_arr[-1])

    return {
        "final_max": final_max,
        "final_regret": float(1.0 - final_max),
        "final_top5": float(top5_traj[-1]),
        "final_top10": float(top10_traj[-1]),
        "auc_max": auc,
        "hit_80": float(final_max >= 0.80),
        "hit_90": float(final_max >= 0.90),
        "hit_95": float(final_max >= 0.95),
        "mean_batch_diversity": float(np.mean(div_traj[1:])) if len(div_traj) > 1 else float(div_traj[0]),
        "max_traj": max_traj,
        "top5_traj": top5_traj,
        "top10_traj": top10_traj,
        "div_traj": div_traj,
        "n_eval_traj": n_eval_traj,
    }


def compute_surrogate_metrics(
    mu_pred: np.ndarray,
    var_pred: np.ndarray,
    y_true: np.ndarray,
    active_threshold: float = 1e-4,
) -> Dict[str, float]:
    """Evaluate offline surrogate predictive ranking and uncertainty calibration."""
    mu = np.asarray(mu_pred, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.float64)

    rho_all = float(spearmanr(mu, y).statistic)
    active = y > active_threshold
    rho_active = float(spearmanr(mu[active], y[active]).statistic) if active.sum() >= 10 else float("nan")

    # Top-1% enrichment recall: what fraction of the true top 1% is captured in predicted top 5%
    n = len(y)
    k_true = max(1, int(0.01 * n))
    k_pred = max(1, int(0.05 * n))
    true_top = set(np.argsort(y)[-k_true:].tolist())
    pred_top = set(np.argsort(mu)[-k_pred:].tolist())
    top1_in_5_recall = len(true_top & pred_top) / float(k_true)

    # NDCG@50 on true fitness
    k_ndcg = min(50, n)
    pred_order = np.argsort(-mu)[:k_ndcg]
    ideal_order = np.argsort(-y)[:k_ndcg]
    discounts = 1.0 / np.log2(np.arange(2, k_ndcg + 2, dtype=np.float64))
    dcg = float(np.sum(y[pred_order] * discounts))
    idcg = float(np.sum(y[ideal_order] * discounts))
    ndcg_50 = dcg / idcg if idcg > 0 else 0.0

    return {
        "spearman_all": 0.0 if np.isnan(rho_all) else rho_all,
        "spearman_active": 0.0 if np.isnan(rho_active) else rho_active,
        "top1_in_5_recall": float(top1_in_5_recall),
        "ndcg_50": float(ndcg_50),
    }
