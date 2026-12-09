"""Full-length multi-mutant DMS protein engineering benchmark (ProteinGym).

Evaluates TobitGE-BO (with and without ESM-2 650M priors/embeddings), Bayesian
optimization baselines, ensemble surrogates, and evolutionary computation
algorithms (`AdaLead`, `Tournament-GA`) across full-length multi-mutant DMS
datasets (`avGFP` L=238 N=51,714; `AAV2` L=735 N=42,328; `Pab1` L=577 N=37,708).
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
from tobit_ge_bo.data.dms_loader import download_proteingym_files, load_proteingym_landscape


def get_dms_methods(include_plm: bool = True) -> List[MethodSpec]:
    methods = [
        MethodSpec(name="TobitGE-BO", model_kind="tobit_boxcox_gp", acquisition="latent_bucb", beta=2.0, fit_steps=50),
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
                fit_steps=50,
            ),
            MethodSpec(
                name="StdGP-UCB (ESM-2)",
                model_kind="std_gp",
                acquisition="ucb",
                beta=2.0,
                use_zero_shot_mean=True,
                fit_steps=50,
            ),
            MethodSpec(name="ESM2-ZeroShot", model_kind="zeroshot_only", acquisition="greedy"),
        ] + methods
    return methods


_DMS_CACHE: Dict[str, Tuple[np.ndarray, np.ndarray, int, np.ndarray, List[str], Optional[np.ndarray], PoolSequenceIndex]] = {}


def _run_dms_worker(task: dict) -> dict:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["LOKY_MAX_CPU_COUNT"] = "1"
    torch.set_num_threads(1)

    dname = task["dataset"]
    pg_dir = task["pg_dir"]
    plm_dir = task["plm_dir"]
    max_v = task["max_variants"]
    ckey = f"{dname}|{pg_dir}|{plm_dir}|{max_v}"

    if ckey not in _DMS_CACHE:
        ls_seq, X_seq, oh_dim = load_proteingym_landscape(
            dname, proteingym_dir=pg_dir, plm_cache_dir=None,
            use_plm_embeddings=False, max_variants=max_v, seed=0,
        )
        ls_plm, X_plm, _ = load_proteingym_landscape(
            dname, proteingym_dir=pg_dir, plm_cache_dir=plm_dir,
            use_plm_embeddings=True, max_variants=max_v, seed=0,
        )
        p_idx = PoolSequenceIndex(ls_seq.seqs)
        _DMS_CACHE[ckey] = (
            X_seq.astype(np.float32),
            X_plm.astype(np.float32),
            oh_dim,
            ls_seq.y_true,
            ls_seq.seqs,
            ls_plm.zs_scores,
            p_idx,
        )

    X_seq, X_plm, oh_dim, y_true, seqs, zs_scores, p_idx = _DMS_CACHE[ckey]
    spec: MethodSpec = task["spec"]
    uses_plm = ("ESM" in spec.name) or (spec.model_kind == "zeroshot_only")
    X_use = X_plm if uses_plm else X_seq
    zs_use = zs_scores if uses_plm else None

    seed = task["seed"]
    n_init = task["n_init"]
    init_idx = np.random.default_rng(15000 + seed).choice(len(y_true), size=min(n_init, len(y_true)), replace=False)

    res = run_single_campaign(
        X_pool=X_use,
        oh_dim=oh_dim,
        y_true=y_true,
        seqs=seqs,
        spec=spec,
        n_init=n_init,
        batch_size=task["batch_size"],
        n_rounds=task["n_rounds"],
        seed=seed,
        assay_cfg=task["assay_cfg"],
        zs_pool=zs_use,
        init_indices=init_idx,
        pool_index=p_idx,
    )
    res["landscape"] = dname
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full-length ProteinGym DMS active learning benchmark.")
    parser.add_argument("--pg_dir", type=Path, default=Path("data/proteingym"))
    parser.add_argument("--plm_dir", type=Path, default=Path("data/plm_features"))
    parser.add_argument("--out_dir", type=Path, default=Path("results/proteingym_dms"))
    parser.add_argument("--datasets", nargs="+", default=["avGFP", "AAV2", "Pab1"])
    parser.add_argument("--n_init", type=int, default=32)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--n_rounds", type=int, default=4)
    parser.add_argument("--n_seeds", type=int, default=10)
    parser.add_argument("--max_variants", type=int, default=None)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    download_proteingym_files(args.pg_dir, names=args.datasets)
    has_plm = all((args.plm_dir / f"{d}_esm2.npz").exists() for d in args.datasets)
    methods = get_dms_methods(include_plm=has_plm)
    assay_cfg = AssayConfig(name="standard_lod0", lod=0.0)

    print(f"[proteingym_dms] Datasets: {args.datasets} | PLM features detected: {has_plm}")
    tasks = []
    for dname in args.datasets:
        for seed in range(args.n_seeds):
            for spec in methods:
                tasks.append({
                    "dataset": dname,
                    "pg_dir": str(args.pg_dir),
                    "plm_dir": str(args.plm_dir) if has_plm else None,
                    "max_variants": args.max_variants,
                    "spec": spec,
                    "seed": seed,
                    "n_init": args.n_init,
                    "batch_size": args.batch_size,
                    "n_rounds": args.n_rounds,
                    "assay_cfg": assay_cfg,
                })

    print(f"[proteingym_dms] Running {len(tasks)} full-length DMS campaigns across {args.workers} workers...")
    t0 = time.perf_counter()
    rows = []
    traj_rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_run_dms_worker, t) for t in tasks]
        done = 0
        for fut in as_completed(futs):
            res = fut.result()
            done += 1
            if done % 25 == 0 or done == len(tasks):
                print(f"  Progress: {done}/{len(tasks)} ({time.perf_counter() - t0:.1f}s)", flush=True)
            for r_idx, (n_ev, mx, t5, t10, dv) in enumerate(
                zip(res["n_eval_traj"], res["max_traj"], res["top5_traj"], res["top10_traj"], res["div_traj"])
            ):
                traj_rows.append({
                    "landscape": res["landscape"],
                    "method": res["method"],
                    "seed": res["seed"],
                    "round": r_idx,
                    "n_eval": n_ev,
                    "max_fitness": mx,
                    "top5_mean": t5,
                    "top10_mean": t10,
                    "batch_diversity": dv,
                })
            rows.append({k: v for k, v in res.items() if not isinstance(v, list)})

    args.out_dir.mkdir(parents=True, exist_ok=True)
    df_raw = pd.DataFrame(rows)
    df_traj = pd.DataFrame(traj_rows)
    df_raw.to_csv(args.out_dir / "dms_raw_runs.csv", index=False)
    df_traj.to_csv(args.out_dir / "dms_trajectories.csv", index=False)

    by_ds = (
        df_raw.groupby(["landscape", "method"], as_index=False)
        .agg(
            final_max_mean=("final_max", "mean"),
            final_max_std=("final_max", "std"),
            top10_mean=("final_top10", "mean"),
            auc_mean=("auc_max", "mean"),
            hit80_rate=("hit_80", "mean"),
            diversity=("mean_batch_diversity", "mean"),
            runtime_sec=("runtime_sec", "mean"),
        )
    )
    by_ds.to_csv(args.out_dir / "dms_summary_by_dataset.csv", index=False)

    overall = (
        df_raw.groupby("method", as_index=False)
        .agg(
            final_max_mean=("final_max", "mean"),
            final_max_std=("final_max", "std"),
            top10_mean=("final_top10", "mean"),
            auc_mean=("auc_max", "mean"),
            hit80_rate=("hit_80", "mean"),
            diversity=("mean_batch_diversity", "mean"),
            runtime_sec=("runtime_sec", "mean"),
        )
        .sort_values("final_max_mean", ascending=False)
    )
    overall.to_csv(args.out_dir / "dms_summary_overall.csv", index=False)
    print(f"\n[proteingym_dms] Completed in {time.perf_counter() - t0:.1f}s. Summary:")
    print(overall.to_string(index=False))


if __name__ == "__main__":
    main()
