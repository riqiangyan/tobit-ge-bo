"""Wet-lab assay stress-test benchmark script.

Evaluates robustness under realistic experimental artifacts:
  1. High Detection Limit (Left-Censoring, LOD = 0.05)
  2. Assay Ceiling Saturation (Right-Censoring, Ceiling = 0.35)
  3. Combined Wet-Lab Regime (LOD = 0.03 + Ceiling = 0.50 + 15% heteroscedastic noise + Batch Drift)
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

from tobit_ge_bo.acquisition.evolutionary import PoolSequenceIndex
from tobit_ge_bo.benchmark.runner import MethodSpec, run_single_campaign
from tobit_ge_bo.data.assay_simulator import AssayConfig
from tobit_ge_bo.data.dms_loader import load_ssmula_with_plm
from tobit_ge_bo.data.landscapes import discover_processed_landscapes


def get_stress_assays() -> List[AssayConfig]:
    return [
        AssayConfig(name="high_lod_0.05", lod=0.05, ceiling=None, noise_std=0.01),
        AssayConfig(name="ceiling_sat_0.35", lod=0.0, ceiling=0.35, noise_std=0.01),
        AssayConfig(
            name="wetlab_combined",
            lod=0.03,
            ceiling=0.50,
            noise_std=0.01,
            rel_noise=0.15,
            batch_shift_std=0.02,
            batch_scale_std=0.20,
        ),
    ]


def get_stress_methods(use_batch_kernel: bool, include_plm: bool = False) -> List[MethodSpec]:
    methods = [
        MethodSpec(
            name="TobitGE-BO",
            model_kind="tobit_boxcox_gp",
            acquisition="latent_bucb",
            beta=2.0,
            use_batch_kernel=use_batch_kernel,
            fit_steps=50,
        ),
        MethodSpec(name="StdGP-UCB", model_kind="std_gp", acquisition="ucb", beta=2.0, fit_steps=50),
        MethodSpec(name="LogGP-UCB", model_kind="log_gp", acquisition="ucb", beta=2.0, fit_steps=50),
        MethodSpec(name="DNN-Ens-TS", model_kind="dnn", acquisition="ensemble_ts"),
        MethodSpec(name="RankMLP-UCB", model_kind="rank_mlp", acquisition="ucb", beta=2.0),
        MethodSpec(name="Boost-Ens-TS", model_kind="boosting", acquisition="ensemble_ts"),
        MethodSpec(name="AdaLead", model_kind="dnn", acquisition="adalead"),
        MethodSpec(name="Tournament-GA", model_kind="ga", acquisition="ga"),
        MethodSpec(name="Random", model_kind="random", acquisition="random"),
    ]
    if include_plm:
        methods = [
            MethodSpec(
                name="TobitGE-BO (ESM-2)",
                model_kind="tobit_boxcox_gp",
                acquisition="latent_bucb",
                beta=2.0,
                use_zero_shot_mean=True,
                use_batch_kernel=use_batch_kernel,
                fit_steps=50,
            )
        ] + methods
    return methods


_WORKER_CACHE: Dict[str, Tuple[np.ndarray, np.ndarray, int, np.ndarray, List[str], Optional[np.ndarray], PoolSequenceIndex]] = {}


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
        p_idx = PoolSequenceIndex(ls_seq.seqs)
        _WORKER_CACHE[cache_key] = (
            X_seq.astype(np.float32),
            X_plm.astype(np.float32),
            oh_dim,
            ls_seq.y_true,
            ls_seq.seqs,
            ls_plm.zs_scores,
            p_idx,
        )

    X_seq, X_plm, oh_dim, y_true, seqs, zs_scores, p_idx = _WORKER_CACHE[cache_key]
    spec: MethodSpec = task["spec"]
    uses_plm = "ESM" in spec.name
    seed = task["seed"]
    n_init = task["n_init"]
    init_rng = np.random.default_rng(20000 + seed)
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
        pool_index=p_idx,
    )
    res["landscape"] = lname
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Run wet-lab assay stress tests.")
    parser.add_argument("--data_dir", type=Path, default=Path("data/landscapes"))
    parser.add_argument("--plm_dir", type=Path, default=Path("data/plm_features"))
    parser.add_argument("--out_dir", type=Path, default=Path("results/stress_tests"))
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
    has_plm = all((args.plm_dir / f"{k}_esm2.npz").exists() for k in selected)
    assays = get_stress_assays()

    tasks = []
    for assay_cfg in assays:
        use_bk = assay_cfg.batch_shift_std > 0 or assay_cfg.batch_scale_std > 0
        methods = get_stress_methods(use_batch_kernel=use_bk, include_plm=has_plm)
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

    print(f"[stress_tests] Running {len(tasks)} stress campaigns across {args.workers} workers...")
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

    args.out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(args.out_dir / "stress_raw.csv", index=False)

    summary = (
        df.groupby(["assay", "method"], as_index=False)
        .agg(
            final_max_mean=("final_max", "mean"),
            final_max_std=("final_max", "std"),
            top10_mean=("final_top10", "mean"),
            auc_mean=("auc_max", "mean"),
            hit80_rate=("hit_80", "mean"),
            hit90_rate=("hit_90", "mean"),
        )
        .sort_values(["assay", "final_max_mean"], ascending=[True, False])
    )
    summary.to_csv(args.out_dir / "stress_summary.csv", index=False)
    print("\n[stress_tests] Summary:")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
