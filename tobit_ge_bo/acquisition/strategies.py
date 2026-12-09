"""Latent-space batch acquisition strategies for directed evolution.

Implements:
  - latent_bucb: Portfolio Batch Upper Confidence Bound with pure-exploitation
    anchor and sequential rank-1 Schur-complement covariance downdates
    (Contal et al. ECML 2013; Desautels et al. JMLR 2014) in the linearized
    latent space. Simultaneously preserves low simple regret and batch diversity.
  - latent_ts: Exact Joint Posterior Batch Thompson Sampling over the top-M
    candidates using the full latent posterior covariance Sigma_M.
  - ucb: Standard marginal UCB (mu + beta * sigma).
  - ei: Standard marginal Expected Improvement.
  - greedy: Pure exploitation (top-B posterior mean).
  - ensemble_ts: Thompson Sampling via ensemble members (ALDE baseline).
  - random: Uniform random baseline.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.stats import norm


def _top_candidate_subset(
    mu: np.ndarray,
    std: np.ndarray,
    unseen_idx: np.ndarray,
    pool_size: int = 1200,
    batch_size: int = 48,
) -> np.ndarray:
    """Pre-filter top-M unseen candidates by conservative UCB (mu + 3*std) for exact joint covariance."""
    m_keep = min(len(unseen_idx), max(pool_size, batch_size * 8))
    if len(unseen_idx) <= m_keep:
        return unseen_idx
    score = mu[unseen_idx] + 3.0 * std[unseen_idx]
    top_local = np.argpartition(score, -m_keep)[-m_keep:]
    return unseen_idx[top_local]


def select_batch(
    model,
    X_pool: np.ndarray,
    seen_mask: np.ndarray,
    batch_size: int,
    strategy: str = "latent_bucb",
    beta: float = 2.0,
    zs_pool: Optional[np.ndarray] = None,
    rng: Optional[np.random.Generator] = None,
    top_m: int = 1200,
    best_latent: Optional[float] = None,
) -> np.ndarray:
    """Select `batch_size` distinct unseen indices from `X_pool`."""
    if rng is None:
        rng = np.random.default_rng(0)

    unseen_idx = np.flatnonzero(~seen_mask)
    if len(unseen_idx) <= batch_size:
        return unseen_idx.copy()

    strat = strategy.lower()
    if strat == "random":
        return rng.choice(unseen_idx, size=batch_size, replace=False)

    # Ensemble member TS (ALDE standard for DNN/Boosting ensembles)
    if strat == "ensemble_ts" and hasattr(model, "predict_members"):
        members = model.predict_members(X_pool[unseen_idx])  # (K, U)
        n_m = members.shape[0]
        chosen_local = []
        taken = np.zeros(len(unseen_idx), dtype=bool)
        for b in range(batch_size):
            m_idx = b % n_m
            scores = members[m_idx].copy()
            scores[taken] = -np.inf
            pick = int(np.argmax(scores))
            taken[pick] = True
            chosen_local.append(pick)
        return unseen_idx[np.array(chosen_local, dtype=np.int64)]

    # Predict marginal latent posterior over all unseen candidates
    zs_unseen = zs_pool[unseen_idx] if zs_pool is not None else None
    mu_u, var_u = model.predict_latent(X_pool[unseen_idx], zs_cand=zs_unseen, return_cov=False)
    std_u = np.sqrt(np.clip(var_u, 1e-12, None))

    if strat == "greedy":
        top_local = np.argpartition(mu_u, -batch_size)[-batch_size:]
        top_local = top_local[np.argsort(-mu_u[top_local])]
        return unseen_idx[top_local]

    if strat == "ucb":
        acq = mu_u + beta * std_u
        top_local = np.argpartition(acq, -batch_size)[-batch_size:]
        top_local = top_local[np.argsort(-acq[top_local])]
        return unseen_idx[top_local]

    if strat == "ei":
        f_best = float(np.max(mu_u)) if best_latent is None else float(best_latent)
        imp = mu_u - f_best
        z = imp / np.clip(std_u, 1e-9, None)
        ei = imp * norm.cdf(z) + std_u * norm.pdf(z)
        top_local = np.argpartition(ei, -batch_size)[-batch_size:]
        top_local = top_local[np.argsort(-ei[top_local])]
        return unseen_idx[top_local]

    # Joint-covariance batch strategies on pre-filtered top-M subset
    # Build full-length temporary arrays for subset helper
    mu_full = np.full(len(X_pool), -np.inf, dtype=np.float64)
    std_full = np.zeros(len(X_pool), dtype=np.float64)
    mu_full[unseen_idx] = mu_u
    std_full[unseen_idx] = std_u

    sub_idx = _top_candidate_subset(mu_full, std_full, unseen_idx, pool_size=top_m, batch_size=batch_size)
    zs_sub = zs_pool[sub_idx] if zs_pool is not None else None
    mu_sub, cov_sub = model.predict_latent(X_pool[sub_idx], zs_cand=zs_sub, return_cov=True)
    m_size = len(sub_idx)

    if strat in ("latent_bucb", "bucb"):
        # Portfolio GP-BUCB-PE: slot 0 anchors pure exploitation (beta_0 = 0),
        # subsequent slots ramp exploration across [0, beta] with rank-1 Schur downdates.
        noise_var = float(model.noise_std.item() ** 2) if hasattr(model, "noise_std") else 0.05
        noise_var = max(noise_var, 1e-4)
        cov_cur = cov_sub.copy()
        chosen = []
        taken = np.zeros(m_size, dtype=bool)
        for b in range(batch_size):
            # Slot 0 anchors pure exploitation (beta_0 = 0); slots 1..B-1 run full GP-BUCB exploration
            beta_b = 0.0 if (b == 0 and batch_size > 1) else beta
            diag_var = np.clip(np.diag(cov_cur), 1e-12, None)
            scores = mu_sub + beta_b * np.sqrt(diag_var)
            scores[taken] = -np.inf
            pick = int(np.argmax(scores))
            taken[pick] = True
            chosen.append(pick)
            # Rank-1 Schur complement downdate: Sigma <- Sigma - c c^T / (c_ii + sigma_n^2)
            col = cov_cur[:, pick]
            denom = max(float(col[pick]) + noise_var, 1e-8)
            cov_cur -= np.outer(col, col) / denom
        return sub_idx[np.array(chosen, dtype=np.int64)]

    if strat in ("latent_ts", "ts"):
        # Exact joint posterior batch Thompson sampling via Cholesky of Sigma_M
        jitter = 1e-6 * max(float(np.mean(np.diag(cov_sub))), 1e-4)
        L = None
        for _ in range(6):
            try:
                L = np.linalg.cholesky(cov_sub + jitter * np.eye(m_size))
                break
            except np.linalg.LinAlgError:
                jitter *= 10.0
        if L is None:
            # Fallback to eigendecomposition if numerical ill-conditioning occurs
            evals, evecs = np.linalg.eigh(cov_sub)
            evals = np.clip(evals, 1e-8, None)
            L = evecs * np.sqrt(evals)[None, :]

        # Draw batch_size correlated posterior trajectories simultaneously: (M, B)
        Z = rng.standard_normal((m_size, batch_size))
        samples = mu_sub[:, None] + L @ Z
        chosen = []
        taken = np.zeros(m_size, dtype=bool)
        for b in range(batch_size):
            s = samples[:, b].copy()
            s[taken] = -np.inf
            pick = int(np.argmax(s))
            taken[pick] = True
            chosen.append(pick)
        return sub_idx[np.array(chosen, dtype=np.int64)]

    raise ValueError(f"Unknown acquisition strategy: {strategy}")
