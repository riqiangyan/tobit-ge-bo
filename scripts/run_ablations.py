"""Controlled component ablation study & offline surrogate + warping diagnostic.

Isolates each algorithmic component step by step:
  1. StdGP (RBF + UCB)
  2. + Composite Epistatic Kernel (CompGP + UCB)
  3. + Global-Epistasis Warping only (WarpedGP + UCB, no Tobit)
  4. + Tobit Censoring only (Tobit-ID GP + UCB, no Warping)
  5. + Warped Tobit GP (BoxCox + UCB)
  6. + Warped Tobit GP (BoxCox-Tanh + UCB)
  7. + Latent Batch Diversity GP-BUCB [Full TobitGE-BO]
  8. + Latent Joint Thompson Sampling [TobitGE-TS]

Also runs an offline low-N (N=96) held-out surrogate diagnostic and saves the
learned Global-Epistasis warping curve w_psi(y) for visualization.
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
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

from tobit_ge_bo.benchmark.metrics import compute_surrogate_metrics
from tobit_ge_bo.benchmark.runner import MethodSpec, build_model_from_spec, run_single_campaign
from tobit_ge_bo.data.assay_simulator import AssayConfig
from tobit_ge_bo.data.dms_loader import load_ssmula_with_plm
from tobit_ge_bo.data.landscapes import discover_processed_landscapes, load_landscape_csv
from tobit_ge_bo.models.tobit_gp import WarpedTobitGP


def get_ablation_methods(include_plm: bool = False) -> List[MethodSpec]:
    methods = [
        MethodSpec(name="1_StdGP_RBF_UCB", model_kind="std_gp", acquisition="ucb", beta=2.0, fit_steps=50),
        MethodSpec(name="2_CompGP_UCB", model_kind="comp_gp", acquisition="ucb", beta=2.0, fit_steps=50),
        MethodSpec(name="3_WarpedOnly_UCB", model_kind="warped_gp", acquisition="ucb", beta=2.0, fit_steps=50),
        MethodSpec(name="4_TobitOnly_UCB", model_kind="tobit_id_gp", acquisition="ucb", beta=2.0, fit_steps=50),
        MethodSpec(name="5_TobitBoxCox_UCB", model_kind="tobit_boxcox_gp", acquisition="ucb", beta=2.0, fit_steps=50),
        MethodSpec(name="6_TobitGE_Tanh_BUCB", model_kind="tobit_ge_gp", acquisition="latent_bucb", beta=2.0, fit_steps=50),
        MethodSpec(name="7_TobitGE_BUCB_Seq", model_kind="tobit_boxcox_gp", acquisition="latent_bucb", beta=2.0, fit_steps=50),
        MethodSpec(name="8_TobitGE_TS", model_kind="tobit_boxcox_gp", acquisition="latent_ts", beta=2.0, fit_steps=50),
    ]
    if include_plm:
        methods.append(
            MethodSpec(
                name="9_TobitGE_ESM2_Full",
                model_kind="tobit_boxcox_gp",
                acquisition="latent_bucb",
                beta=2.0,
                use_zero_shot_mean=True,
                fit_steps=50,
            )
        )
    return methods


_WORKER_CACHE: Dict[str, Tuple[np.ndarray, np.ndarray, int, np.ndarray, List[str], Optional[np.ndarray]]] = {}


def _run_worker(task: dict) -> dict:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["LOKY_MAX_CPU_COUNT"] = "1"
    torch.set_num_threads(1)

    lname = task["landscape"]
    csv_path = task["csv_path"]
    encoding = task["encoding"]
    plm_dir = task.get("plm_dir")
    cache_key = f"{lname}|{encoding}|{plm_dir}"
    if cache_key not in _WORKER_CACHE:
        ls_seq, X_seq, oh_dim = load_ssmula_with_plm(
            csv_path, name=lname, encoding=encoding, plm_cache_dir=None, use_plm_embeddings=False
        )
        ls_plm, X_plm, _ = load_ssmula_with_plm(
            csv_path, name=lname, encoding=encoding, plm_cache_dir=plm_dir, use_plm_embeddings=True
        )
        _WORKER_CACHE[cache_key] = (
            X_seq.astype(np.float32),
            X_plm.astype(np.float32),
            oh_dim,
            ls_seq.y_true,
            ls_seq.seqs,
            ls_plm.zs_scores,
        )

    X_seq, X_plm, oh_dim, y_true, seqs, zs_scores = _WORKER_CACHE[cache_key]
    spec: MethodSpec = task["spec"]
    uses_plm = "ESM" in spec.name
    seed = task["seed"]
    n_init = task["n_init"]
    init_rng = np.random.default_rng(30000 + seed)
    init_idx = init_rng.choice(len(y_true), size=min(n_init, len(y_true)), replace=False)

    res = run_single_campaign(
        X_pool=X_plm if uses_plm else X_seq,
        oh_dim=oh_dim,
        y_true=y_true,
        seqs=seqs,
        spec=spec,
        n_init=n_init,
        batch_size=task["batch_size"],
        n_rounds=task["n_rounds"],
        seed=seed,
        assay_cfg=task["assay_cfg"],
        zs_pool=zs_scores if uses_plm else None,
        init_indices=init_idx,
    )
    res["landscape"] = lname
    return res


def run_offline_diagnostic(
    selected: Dict[str, Path],
    out_dir: Path,
    encoding: str = "onehot_georgiev",
    n_train: int = 96,
    n_seeds: int = 5,
) -> None:
    """Evaluate offline low-N held-out ranking and save learned global-epistasis warping curves."""
    torch.set_num_threads(4)
    assay_cfg = AssayConfig(name="standard_lod0", lod=0.0)
    diag_models = [
        ("StdGP", MethodSpec(name="StdGP", model_kind="std_gp", fit_steps=65)),
        ("LogGP", MethodSpec(name="LogGP", model_kind="log_gp", fit_steps=65)),
        ("WarpedOnly", MethodSpec(name="WarpedOnly", model_kind="warped_gp", fit_steps=65)),
        ("TobitOnly", MethodSpec(name="TobitOnly", model_kind="tobit_id_gp", fit_steps=65)),
        ("TobitGE-GP", MethodSpec(name="TobitGE-GP", model_kind="tobit_boxcox_gp", fit_steps=65)),
    ]

    diag_rows = []
    warp_rows = []
    y_grid = torch.linspace(0.0, 1.0, 101, dtype=torch.float64)

    for lname, csv_path in selected.items():
        ls = load_landscape_csv(csv_path, name=lname)
        X, oh_dim = ls.encode(encoding=encoding)
        y = ls.y_true

        for seed in range(n_seeds):
            rng = np.random.default_rng(40000 + seed)
            perm = rng.permutation(len(y))
            tr = perm[:n_train]
            te = perm[n_train : min(len(y), n_train + 10000)]

            for mname, spec in diag_models:
                model = build_model_from_spec(spec, X.shape[1], oh_dim, assay_cfg, seed=seed)
                model.fit(X[tr], y[tr], n_steps=spec.fit_steps, lr=spec.lr)
                mu, var = model.predict_latent(X[te])
                m = compute_surrogate_metrics(mu, var, y[te])
                m["landscape"] = lname
                m["model"] = mname
                m["seed"] = seed
                diag_rows.append(m)

                # Save learned warping curve for seed 0 of TobitGE-GP
                if seed == 0 and mname == "TobitGE-GP" and isinstance(model, WarpedTobitGP):
                    with torch.no_grad():
                        w_vals = model.warping(y_grid).numpy()
                        # Normalize w_vals to [0, 1] for clean visual comparison of curvature
                        w_norm = (w_vals - w_vals.min()) / max(w_vals.max() - w_vals.min(), 1e-8)
                    for yv, wv, wn in zip(y_grid.numpy(), w_vals, w_norm):
                        warp_rows.append({
                            "landscape": lname,
                            "y_observed": float(yv),
                            "w_latent": float(wv),
                            "w_normalized": float(wn),
                        })

    pd.DataFrame(diag_rows).to_csv(out_dir / "offline_surrogate_raw.csv", index=False)
    off_sum = (
        pd.DataFrame(diag_rows)
        .groupby(["landscape", "model"], as_index=False)
        .agg(
            spearman_all=("spearman_all", "mean"),
            spearman_active=("spearman_active", "mean"),
            top1_in_5_recall=("top1_in_5_recall", "mean"),
            ndcg_50=("ndcg_50", "mean"),
        )
    )
    off_sum.to_csv(out_dir / "offline_surrogate_summary.csv", index=False)
    pd.DataFrame(warp_rows).to_csv(out_dir / "learned_warping_curves.csv", index=False)
    print("\n[ablations] Offline low-N (N=96) surrogate diagnostic summary:")
    print(off_sum.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run component ablations and offline diagnostics.")
    parser.add_argument("--data_dir", type=Path, default=Path("data/landscapes"))
    parser.add_argument("--plm_dir", type=Path, default=Path("data/plm_features"))
    parser.add_argument("--out_dir", type=Path, default=Path("results/ablations"))
    parser.add_argument("--landscapes", nargs="+", required=True)
    parser.add_argument("--encoding", type=str, default="onehot_georgiev")
    parser.add_argument("--n_init", type=int, default=32)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--n_rounds", type=int, default=4)
    parser.add_argument("--n_seeds", type=int, default=10)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    available = discover_processed_landscapes(args.data_dir)
    selected = {k: available[k] for k in args.landscapes if k in available}
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Offline low-N diagnostic + learned warping curves
    run_offline_diagnostic(selected, args.out_dir, encoding=args.encoding, n_train=96, n_seeds=5)

    # 2. Online closed-loop component ablation
    has_plm = all((args.plm_dir / f"{k}_esm2.npz").exists() for k in selected)
    methods = get_ablation_methods(include_plm=has_plm)
    assay_cfg = AssayConfig(name="standard_lod0", lod=0.0)
    tasks = []
    for lname, csv_path in selected.items():
        for seed in range(args.n_seeds):
            for spec in methods:
                tasks.append({
                    "landscape": lname,
                    "csv_path": str(csv_path),
                    "encoding": args.encoding,
                    "plm_dir": str(args.plm_dir) if has_plm else None,
                    "spec": spec,
                    "seed": seed,
                    "n_init": args.n_init,
                    "batch_size": args.batch_size,
                    "n_rounds": args.n_rounds,
                    "assay_cfg": assay_cfg,
                })

    print(f"\n[ablations] Running {len(tasks)} ablation campaigns across {args.workers} workers...")
    t0 = time.perf_counter()
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_run_worker, t) for t in tasks]
        done = 0
        for fut in as_completed(futs):
            res = fut.result()
            done += 1
            if done % 30 == 0 or done == len(tasks):
                print(f"  Progress: {done}/{len(tasks)} ({time.perf_counter()-t0:.1f}s)", flush=True)
            rows.append({k: v for k, v in res.items() if not isinstance(v, list)})

    df = pd.DataFrame(rows)
    df.to_csv(args.out_dir / "ablation_raw.csv", index=False)
    summary = (
        df.groupby("method", as_index=False)
        .agg(
            final_max_mean=("final_max", "mean"),
            final_max_std=("final_max", "std"),
            top10_mean=("final_top10", "mean"),
            auc_mean=("auc_max", "mean"),
            hit80_rate=("hit_80", "mean"),
            hit90_rate=("hit_90", "mean"),
            diversity=("mean_batch_diversity", "mean"),
        )
        .sort_values("method")
    )
    summary.to_csv(args.out_dir / "ablation_summary.csv", index=False)
    print("\n[ablations] Online ablation summary:")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
