"""Closed-loop multi-round active learning directed evolution runner."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from tobit_ge_bo.acquisition.evolutionary import (
    PoolSequenceIndex,
    select_batch_adalead,
    select_batch_genetic_algorithm,
)
from tobit_ge_bo.acquisition.strategies import select_batch
from tobit_ge_bo.data.assay_simulator import AssayConfig, AssaySimulator
from tobit_ge_bo.models.baselines import (
    BoostingEnsembleBaseline,
    DNNEnsembleBaseline,
    LogExactGP,
    StandardExactGP,
)
from tobit_ge_bo.models.tobit_gp import WarpedTobitGP

from .metrics import compute_campaign_metrics


@dataclass
class MethodSpec:
    """Specification of a surrogate + acquisition combination."""

    name: str
    model_kind: str              # tobit_ge_gp, tobit_boxcox_gp, tobit_id_gp, warped_gp, comp_gp, std_gp, log_gp, dnn, rank_mlp, boosting, random
    acquisition: str = "latent_bucb"
    beta: float = 2.0
    use_zero_shot_mean: bool = False
    use_batch_kernel: bool = False
    fit_steps: int = 70
    lr: float = 0.08


def build_model_from_spec(
    spec: MethodSpec,
    input_dim: int,
    oh_dim: int,
    assay_cfg: AssayConfig,
    seed: int = 0,
):
    """Instantiate fresh surrogate model for a given round."""
    kind = spec.model_kind.lower()
    lod = assay_cfg.lod
    ceil = assay_cfg.ceiling

    if kind in ("random", "ga", "genetic"):
        return None
    if kind == "tobit_ge_gp":
        return WarpedTobitGP(
            input_dim=input_dim,
            oh_dim=oh_dim,
            kernel_type="composite",
            warping_type="boxcox_tanh",
            use_tobit=True,
            use_zero_shot_mean=spec.use_zero_shot_mean,
            use_batch_kernel=spec.use_batch_kernel,
            lower_bound=lod,
            upper_bound=ceil,
        )
    if kind == "tobit_boxcox_gp":
        return WarpedTobitGP(
            input_dim=input_dim,
            oh_dim=oh_dim,
            kernel_type="composite",
            warping_type="boxcox",
            use_tobit=True,
            use_zero_shot_mean=spec.use_zero_shot_mean,
            use_batch_kernel=spec.use_batch_kernel,
            lower_bound=lod,
            upper_bound=ceil,
        )
    if kind == "tobit_id_gp":
        return WarpedTobitGP(
            input_dim=input_dim,
            oh_dim=oh_dim,
            kernel_type="composite",
            warping_type="identity",
            use_tobit=True,
            use_zero_shot_mean=spec.use_zero_shot_mean,
            use_batch_kernel=spec.use_batch_kernel,
            lower_bound=lod,
            upper_bound=ceil,
        )
    if kind == "tobit_rbf_gp":
        return WarpedTobitGP(
            input_dim=input_dim,
            oh_dim=oh_dim,
            kernel_type="rbf",
            warping_type="boxcox_tanh",
            use_tobit=True,
            use_zero_shot_mean=spec.use_zero_shot_mean,
            use_batch_kernel=spec.use_batch_kernel,
            lower_bound=lod,
            upper_bound=ceil,
        )
    if kind == "warped_gp":
        return WarpedTobitGP(
            input_dim=input_dim,
            oh_dim=oh_dim,
            kernel_type="composite",
            warping_type="boxcox_tanh",
            use_tobit=False,
            use_zero_shot_mean=spec.use_zero_shot_mean,
            use_batch_kernel=spec.use_batch_kernel,
            lower_bound=None,
            upper_bound=None,
        )
    if kind == "comp_gp":
        return WarpedTobitGP(
            input_dim=input_dim,
            oh_dim=oh_dim,
            kernel_type="composite",
            warping_type="identity",
            use_tobit=False,
            use_zero_shot_mean=spec.use_zero_shot_mean,
            use_batch_kernel=spec.use_batch_kernel,
            lower_bound=None,
            upper_bound=None,
        )
    if kind == "std_gp":
        return StandardExactGP(
            input_dim=input_dim,
            oh_dim=oh_dim,
            use_zero_shot_mean=spec.use_zero_shot_mean,
            use_batch_kernel=spec.use_batch_kernel,
        )
    if kind == "log_gp":
        return LogExactGP(
            input_dim=input_dim,
            oh_dim=oh_dim,
            eps=1e-2,
            kernel_type="rbf",
            use_zero_shot_mean=spec.use_zero_shot_mean,
            use_batch_kernel=spec.use_batch_kernel,
        )
    if kind == "dnn":
        return DNNEnsembleBaseline(input_dim=input_dim, seed=seed, ranking_loss=False)
    if kind == "rank_mlp":
        return DNNEnsembleBaseline(input_dim=input_dim, seed=seed, ranking_loss=True)
    if kind == "boosting":
        return BoostingEnsembleBaseline(seed=seed)

    raise ValueError(f"Unknown model_kind: {spec.model_kind}")


def run_single_campaign(
    X_pool: np.ndarray,
    oh_dim: int,
    y_true: np.ndarray,
    seqs: Sequence[str],
    spec: MethodSpec,
    n_init: int = 32,
    batch_size: int = 32,
    n_rounds: int = 4,
    seed: int = 0,
    assay_cfg: Optional[AssayConfig] = None,
    zs_pool: Optional[np.ndarray] = None,
    init_indices: Optional[np.ndarray] = None,
    pool_index: Optional[PoolSequenceIndex] = None,
) -> Dict[str, object]:
    """Run one reproducible multi-round closed-loop ALDE campaign.

    Round 0: Evaluate `n_init` initial variants (shared across methods for a given seed).
    Rounds 1..n_rounds: Fit surrogate on cumulative measured data -> acquire `batch_size`
    new variants -> measure via AssaySimulator -> append.
    """
    t0 = time.perf_counter()
    if assay_cfg is None:
        assay_cfg = AssayConfig(name="clean", lod=0.0)

    n_total = len(y_true)
    rng = np.random.default_rng(seed)
    assay = AssaySimulator(assay_cfg, seed=seed + 10007)

    if init_indices is None:
        init_idx = rng.choice(n_total, size=min(n_init, n_total), replace=False)
    else:
        init_idx = np.asarray(init_indices, dtype=np.int64).copy()

    seen_mask = np.zeros(n_total, dtype=bool)
    seen_mask[init_idx] = True

    queried_by_round: List[np.ndarray] = [init_idx]
    obs_y_list: List[np.ndarray] = [assay.measure(y_true[init_idx], round_idx=0)]
    obs_idx_list: List[np.ndarray] = [init_idx]
    obs_batch_list: List[np.ndarray] = [np.zeros(len(init_idx), dtype=np.int64)]

    for r in range(1, n_rounds + 1):
        train_idx = np.concatenate(obs_idx_list)
        train_y = np.concatenate(obs_y_list)
        train_b = np.concatenate(obs_batch_list)
        X_train = X_pool[train_idx]
        zs_train = zs_pool[train_idx] if zs_pool is not None else None

        if spec.model_kind == "random":
            next_idx = select_batch(
                model=None,
                X_pool=X_pool,
                seen_mask=seen_mask,
                batch_size=batch_size,
                strategy="random",
                rng=rng,
            )
        elif spec.model_kind in ("ga", "genetic") or spec.acquisition.lower() == "ga":
            if pool_index is None:
                pool_index = PoolSequenceIndex(seqs)
            next_idx = select_batch_genetic_algorithm(
                pool_index=pool_index,
                train_idx=train_idx,
                train_y=train_y,
                seen_mask=seen_mask,
                batch_size=batch_size,
                rng=rng,
            )
        elif spec.model_kind == "zeroshot_only":
            # Pure zero-shot ranking baseline (no supervised learning)
            if zs_pool is None:
                raise ValueError("zs_pool is required for zeroshot_only baseline.")
            unseen_u = np.flatnonzero(~seen_mask)
            top_u = unseen_u[np.argsort(-zs_pool[unseen_u])[:batch_size]]
            next_idx = top_u
        else:
            model = build_model_from_spec(
                spec=spec,
                input_dim=X_pool.shape[1],
                oh_dim=oh_dim,
                assay_cfg=assay_cfg,
                seed=seed * 31 + r,
            )
            if isinstance(model, WarpedTobitGP):
                model.fit(
                    X_train,
                    train_y,
                    batch_ids=train_b if spec.use_batch_kernel else None,
                    zs=zs_train if spec.use_zero_shot_mean else None,
                    n_steps=spec.fit_steps,
                    lr=spec.lr,
                )
            else:
                model.fit(X_train, train_y, batch_ids=train_b, zs=zs_train)

            if spec.acquisition.lower() == "adalead":
                if pool_index is None:
                    pool_index = PoolSequenceIndex(seqs)
                next_idx = select_batch_adalead(
                    model=model,
                    X_pool=X_pool,
                    pool_index=pool_index,
                    train_idx=train_idx,
                    train_y=train_y,
                    seen_mask=seen_mask,
                    batch_size=batch_size,
                    rng=rng,
                    zs_pool=zs_pool if spec.use_zero_shot_mean else None,
                )
            else:
                # Best latent value so far (for EI)
                best_lat = None
                if spec.acquisition.lower() == "ei":
                    mu_tr, _ = model.predict_latent(X_train, zs_cand=zs_train if spec.use_zero_shot_mean else None)
                    best_lat = float(np.max(mu_tr))

                next_idx = select_batch(
                    model=model,
                    X_pool=X_pool,
                    seen_mask=seen_mask,
                    batch_size=batch_size,
                    strategy=spec.acquisition,
                    beta=spec.beta,
                    zs_pool=zs_pool if spec.use_zero_shot_mean else None,
                    rng=rng,
                    best_latent=best_lat,
                )

        seen_mask[next_idx] = True
        queried_by_round.append(next_idx)
        obs_idx_list.append(next_idx)
        obs_y_list.append(assay.measure(y_true[next_idx], round_idx=r))
        obs_batch_list.append(np.full(len(next_idx), r, dtype=np.int64))

    metrics = compute_campaign_metrics(queried_by_round, y_true, seqs)
    metrics["runtime_sec"] = float(time.perf_counter() - t0)
    metrics["method"] = spec.name
    metrics["seed"] = int(seed)
    metrics["assay"] = assay_cfg.name
    return metrics
