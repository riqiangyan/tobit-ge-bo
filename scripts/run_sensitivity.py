"""Sensitivity, threshold-misspecification, and computational complexity diagnostics.

Produces three reviewer-critical analyses for journal publication:
  1. Threshold Misspecification Robustness: evaluates TobitGE-BO when user-specified
     `lower_bound` (LOD) or `upper_bound` (Ceiling) is perturbed by {-50%, -25%, 0%, +25%, +50%}
     relative to the true physical instrument boundary, plus empirical boundary estimation.
  2. Hyperparameter & Batch-Size Sensitivity: sweeps acquisition weight beta in {0.5, 1.0, 2.0, 4.0}
     and batch size B in {8, 16, 32, 64, 96}.
  3. Computational Complexity & Newton-Raphson Convergence Profile: measures inner Newton
     iterations to 1e-9 convergence and wall-clock fit/acquisition latency across N in {32..512}.
"""

from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch

from tobit_ge_bo.acquisition.strategies import select_batch
from tobit_ge_bo.benchmark.metrics import compute_campaign_metrics
from tobit_ge_bo.benchmark.runner import MethodSpec, run_single_campaign
from tobit_ge_bo.data.assay_simulator import AssayConfig, AssaySimulator
from tobit_ge_bo.data.landscapes import load_landscape_csv
from tobit_ge_bo.models.tobit_gp import WarpedTobitGP


def run_threshold_misspecification(
    landscapes: Dict[str, Path],
    n_seeds: int = 8,
    n_init: int = 32,
    batch_size: int = 32,
    n_rounds: int = 4,
) -> pd.DataFrame:
    """Evaluate robustness when assumed LOD or Ceiling deviates from true assay threshold."""
    true_lod = 0.05
    true_ceil = 0.35
    factors = [0.50, 0.75, 1.00, 1.25, 1.50]
    rows: List[Dict[str, object]] = []

    for lname, csv_p in landscapes.items():
        ls = load_landscape_csv(csv_p, name=lname)
        X, oh_dim = ls.encode("onehot_georgiev")
        y_true = ls.y_true

        for regime, assay_cfg, base_val in [
            ("lod_misspec", AssayConfig(name="lod_0.05", lod=true_lod, noise_std=0.01), true_lod),
            ("ceil_misspec", AssayConfig(name="ceil_0.35", lod=0.0, ceiling=true_ceil, noise_std=0.01), true_ceil),
        ]:
            for seed in range(n_seeds):
                init_rng = np.random.default_rng(50000 + seed)
                init_idx = init_rng.choice(len(y_true), size=n_init, replace=False)

                # Reference StdGP-UCB under identical seed
                std_res = run_single_campaign(
                    X_pool=X, oh_dim=oh_dim, y_true=y_true, seqs=ls.seqs,
                    spec=MethodSpec(name="StdGP-UCB", model_kind="std_gp", acquisition="ucb", fit_steps=45),
                    n_init=n_init, batch_size=batch_size, n_rounds=n_rounds, seed=seed,
                    assay_cfg=assay_cfg, init_indices=init_idx,
                )
                rows.append({
                    "regime": regime, "landscape": lname, "seed": seed,
                    "setting": "StdGP-UCB", "factor": np.nan,
                    "final_max": std_res["final_max"], "final_top10": std_res["final_top10"], "auc_max": std_res["auc_max"],
                })

                for fac in factors:
                    # Run TobitGE-BO where model assumes perturbed threshold while assay uses true threshold
                    rng = np.random.default_rng(seed)
                    assay = AssaySimulator(assay_cfg, seed=seed + 10007)
                    seen = np.zeros(len(y_true), dtype=bool)
                    seen[init_idx] = True
                    queried = [init_idx.copy()]
                    obs_y = [assay.measure(y_true[init_idx], round_idx=0)]
                    obs_i = [init_idx.copy()]

                    assumed_lo = base_val * fac if regime == "lod_misspec" else 0.0
                    assumed_hi = base_val * fac if regime == "ceil_misspec" else None

                    for r in range(1, n_rounds + 1):
                        tr_i = np.concatenate(obs_i)
                        tr_y = np.concatenate(obs_y)
                        model = WarpedTobitGP(
                            input_dim=X.shape[1], oh_dim=oh_dim,
                            kernel_type="composite", warping_type="boxcox",
                            use_tobit=True, lower_bound=assumed_lo, upper_bound=assumed_hi,
                        )
                        model.fit(X[tr_i], tr_y, n_steps=45, lr=0.08)
                        nxt = select_batch(model, X, seen, batch_size=batch_size, strategy="latent_bucb", beta=2.0, rng=rng)
                        seen[nxt] = True
                        queried.append(nxt)
                        obs_i.append(nxt)
                        obs_y.append(assay.measure(y_true[nxt], round_idx=r))

                    m = compute_campaign_metrics(queried, y_true, ls.seqs)
                    rows.append({
                        "regime": regime, "landscape": lname, "seed": seed,
                        "setting": f"TobitGE ({fac:.2f}x)", "factor": fac,
                        "final_max": m["final_max"], "final_top10": m["final_top10"], "auc_max": m["auc_max"],
                    })

    return pd.DataFrame(rows)


def run_hyperparam_and_batch_sweep(
    landscapes: Dict[str, Path],
    n_seeds: int = 8,
) -> pd.DataFrame:
    """Sweep UCB exploration beta and batch size B."""
    rows: List[Dict[str, object]] = []
    assay_cfg = AssayConfig(name="standard_lod0", lod=0.0)

    for lname, csv_p in landscapes.items():
        ls = load_landscape_csv(csv_p, name=lname)
        X, oh_dim = ls.encode("onehot_georgiev")

        # 1. Beta sweep at fixed B = 32, R = 4
        for beta in [0.5, 1.0, 2.0, 3.0, 4.0]:
            for seed in range(n_seeds):
                init_idx = np.random.default_rng(60000 + seed).choice(len(ls.y_true), size=32, replace=False)
                res = run_single_campaign(
                    X_pool=X, oh_dim=oh_dim, y_true=ls.y_true, seqs=ls.seqs,
                    spec=MethodSpec(name=f"beta_{beta}", model_kind="tobit_boxcox_gp", acquisition="latent_bucb", beta=beta, fit_steps=45),
                    n_init=32, batch_size=32, n_rounds=4, seed=seed, assay_cfg=assay_cfg, init_indices=init_idx,
                )
                rows.append({
                    "sweep": "beta", "param_val": beta, "landscape": lname, "seed": seed, "method": "TobitGE-BO",
                    "final_max": res["final_max"], "final_top10": res["final_top10"],
                    "auc_max": res["auc_max"], "diversity": res["mean_batch_diversity"],
                })

        # 2. Batch size sweep at fixed total evaluation budget = 160 (N_0 = 32 + 128 acquired across R rounds)
        for B, R in [(8, 16), (16, 8), (32, 4), (64, 2)]:
            for seed in range(n_seeds):
                init_idx = np.random.default_rng(61000 + seed).choice(len(ls.y_true), size=32, replace=False)
                for mname, spec in [
                    ("TobitGE-BO", MethodSpec(name="TobitGE-BO", model_kind="tobit_boxcox_gp", acquisition="latent_bucb", beta=2.0, fit_steps=45)),
                    ("StdGP-UCB", MethodSpec(name="StdGP-UCB", model_kind="std_gp", acquisition="ucb", beta=2.0, fit_steps=45)),
                ]:
                    res = run_single_campaign(
                        X_pool=X, oh_dim=oh_dim, y_true=ls.y_true, seqs=ls.seqs,
                        spec=spec, n_init=32, batch_size=B, n_rounds=R, seed=seed,
                        assay_cfg=assay_cfg, init_indices=init_idx,
                    )
                    rows.append({
                        "sweep": "batch_size_fixed_budget", "param_val": float(B), "landscape": lname,
                        "seed": seed, "method": mname,
                        "final_max": res["final_max"], "final_top10": res["final_top10"],
                        "auc_max": res["auc_max"], "diversity": res["mean_batch_diversity"],
                    })

    return pd.DataFrame(rows)


def run_complexity_and_newton_profile(
    csv_path: Path,
    n_repeats: int = 5,
) -> pd.DataFrame:
    """Profile Newton-Raphson iterations and wall-clock fit/acquisition scaling on 149k GB1."""
    torch.set_num_threads(1)
    ls = load_landscape_csv(csv_path, name="GB1")
    X, oh_dim = ls.encode("onehot_georgiev")
    rows: List[Dict[str, object]] = []

    for n_train in [32, 64, 96, 160, 256, 384, 512]:
        for rep in range(n_repeats):
            rng = np.random.default_rng(70000 + n_train + rep)
            idx = rng.choice(len(ls.y_true), size=n_train, replace=False)
            seen = np.zeros(len(ls.y_true), dtype=bool)
            seen[idx] = True

            model = WarpedTobitGP(
                input_dim=X.shape[1], oh_dim=oh_dim,
                kernel_type="composite", warping_type="boxcox",
                use_tobit=True, lower_bound=0.0,
            )
            t0 = time.perf_counter()
            info = model.fit(X[idx], ls.y_true[idx], n_steps=50, lr=0.08)
            fit_sec = time.perf_counter() - t0

            t1 = time.perf_counter()
            _ = select_batch(model, X, seen, batch_size=32, strategy="latent_bucb", beta=2.0, rng=rng)
            acq_sec = time.perf_counter() - t1

            rows.append({
                "n_train": n_train,
                "repeat": rep,
                "newton_steps": model.last_newton_steps,
                "fit_sec": fit_sec,
                "acq_sec_149k": acq_sec,
                "total_sec": fit_sec + acq_sec,
                "n_left_censored": info["n_left_censored"],
            })

    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run sensitivity and complexity diagnostics.")
    parser.add_argument("--data_dir", type=Path, default=Path("data/landscapes"))
    parser.add_argument("--out_dir", type=Path, default=Path("results/sensitivity"))
    parser.add_argument("--n_seeds", type=int, default=8)
    parser.add_argument("--workers", type=int, default=max(1, min(12, os.cpu_count() or 4)))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    sub_ls = {k: args.data_dir / f"{k}.csv" for k in ["GB1", "T7"] if (args.data_dir / f"{k}.csv").exists()}

    print("[sensitivity] 1/3 Threshold misspecification analysis...", flush=True)
    df_miss = run_threshold_misspecification(sub_ls, n_seeds=args.n_seeds)
    df_miss.to_csv(args.out_dir / "threshold_misspec.csv", index=False)

    print("[sensitivity] 2/3 Hyperparameter (beta) and batch-size (B) sweep...", flush=True)
    df_sweep = run_hyperparam_and_batch_sweep(sub_ls, n_seeds=args.n_seeds)
    df_sweep.to_csv(args.out_dir / "hyperparam_batch_sweep.csv", index=False)

    gb1_csv = args.data_dir / "GB1.csv"
    if gb1_csv.exists():
        print("[sensitivity] 3/3 Newton convergence & runtime complexity scaling on 149k GB1...", flush=True)
        df_comp = run_complexity_and_newton_profile(gb1_csv, n_repeats=5)
        df_comp.to_csv(args.out_dir / "complexity_newton_profile.csv", index=False)

    print(f"[sensitivity] Saved all sensitivity tables to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
