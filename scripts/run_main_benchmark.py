"""Main multi-landscape closed-loop ALDE benchmark script.

Evaluates TobitGE-BO (both sequence-only and ESM-2 multimodal variants), Bayesian
optimization baselines, ensemble surrogates, and evolutionary computation baselines
(AdaLead, Tournament-GA) across combinatorially complete protein fitness landscapes
from Caltech's SSMuLA benchmark using paired random seeds.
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


def get_main_methods(include_plm: bool = False) -> List[MethodSpec]:
    methods = [
        MethodSpec(name="TobitGE-BO", model_kind="tobit_boxcox_gp", acquisition="latent_bucb", beta=2.0, fit_steps=50),
        MethodSpec(name="TobitGE-TS", model_kind="tobit_boxcox_gp", acquisition="latent_ts", beta=2.0, fit_steps=50),
        MethodSpec(name="StdGP-UCB", model_kind="std_gp", acquisition="ucb", beta=2.0, fit_steps=50),
        MethodSpec(name="StdGP-TS", model_kind="std_gp", acquisition="latent_ts", beta=2.0, fit_steps=50),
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


# Worker cache so each process loads, encodes, and indexes a landscape only once
_WORKER_CACHE: Dict[str, Tuple[np.ndarray, np.ndarray, int, np.ndarray, List[str], Optional[np.ndarray], PoolSequenceIndex]] = {}


def _run_worker(task: dict) -> dict:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["LOKY_MAX_CPU_COUNT"] = "1"
    torch.set_num_threads(1)

    lname = task["landscape"]
    csv_path = task["csv_path"]
    encoding = task["encoding"]
    plm_dir = task["plm_dir"]
    max_variants = task["max_variants"]
    cache_key = f"{lname}|{encoding}|{plm_dir}|{max_variants}"

    if cache_key not in _WORKER_CACHE:
        ls_seq, X_seq, oh_dim = load_ssmula_with_plm(
            csv_path, name=lname, encoding=encoding, plm_cache_dir=None,
            use_plm_embeddings=False, max_variants=max_variants, seed=0,
        )
        ls_plm, X_plm, _ = load_ssmula_with_plm(
            csv_path, name=lname, encoding=encoding, plm_cache_dir=plm_dir,
            use_plm_embeddings=True, max_variants=max_variants, seed=0,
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
    uses_plm = ("ESM" in spec.name) or (spec.model_kind == "zeroshot_only")
    X_use = X_plm if uses_plm else X_seq
    zs_use = zs_scores if uses_plm else None

    seed: int = task["seed"]
    n_init: int = task["n_init"]
    init_rng = np.random.default_rng(10000 + seed)
    init_idx = init_rng.choice(len(y_true), size=min(n_init, len(y_true)), replace=False)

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
    res["landscape"] = lname
    res["encoding"] = f"{encoding}+esm2" if uses_plm else encoding
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Run main multi-landscape MLDE benchmark.")
    parser.add_argument("--data_dir", type=Path, default=Path("data/landscapes"))
    parser.add_argument("--plm_dir", type=Path, default=Path("data/plm_features"))
    parser.add_argument("--out_dir", type=Path, default=Path("results/main_benchmark"))
    parser.add_argument("--landscapes", nargs="+", default=None, help="Specific landscape names to run")
    parser.add_argument("--encoding", type=str, default="onehot_georgiev")
    parser.add_argument("--n_init", type=int, default=32)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--n_rounds", type=int, default=4)
    parser.add_argument("--n_seeds", type=int, default=10)
    parser.add_argument("--max_variants", type=int, default=None)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    available = discover_processed_landscapes(args.data_dir)
    if not available:
        raise FileNotFoundError(f"No landscape CSVs found in {args.data_dir}. Run scripts/prepare_data.py first.")

    selected = {k: available[k] for k in args.landscapes if k in available} if args.landscapes else available
    has_all_plm = all((args.plm_dir / f"{k}_esm2.npz").exists() for k in selected)

    print(f"[main_benchmark] Landscapes ({len(selected)}): {list(selected.keys())} | PLM features detected: {has_all_plm}")
    methods = get_main_methods(include_plm=has_all_plm)
    assay_cfg = AssayConfig(name="standard_lod0", lod=0.0, ceiling=None, noise_std=0.0)

    tasks = []
    for lname, csv_path in selected.items():
        for seed in range(args.n_seeds):
            for spec in methods:
                tasks.append({
                    "landscape": lname,
                    "csv_path": str(csv_path),
                    "encoding": args.encoding,
                    "plm_dir": str(args.plm_dir) if has_all_plm else None,
                    "max_variants": args.max_variants,
                    "spec": spec,
                    "seed": seed,
                    "n_init": args.n_init,
                    "batch_size": args.batch_size,
                    "n_rounds": args.n_rounds,
                    "assay_cfg": assay_cfg,
                })

    print(f"[main_benchmark] Launching {len(tasks)} campaigns across {args.workers} CPU workers...")
    t0 = time.perf_counter()
    rows = []
    traj_rows = []

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_run_worker, t) for t in tasks]
        done = 0
        for fut in as_completed(futs):
            res = fut.result()
            done += 1
            if done % 30 == 0 or done == len(tasks):
                print(f"  Progress: {done}/{len(tasks)} ({time.perf_counter() - t0:.1f}s elapsed)", flush=True)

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
    df_raw.to_csv(args.out_dir / "raw_runs.csv", index=False)
    df_traj.to_csv(args.out_dir / "trajectories.csv", index=False)

    agg = (
        df_raw.groupby(["landscape", "method"], as_index=False)
        .agg(
            final_max_mean=("final_max", "mean"),
            final_max_std=("final_max", "std"),
            top10_mean=("final_top10", "mean"),
            auc_mean=("auc_max", "mean"),
            hit80_rate=("hit_80", "mean"),
            hit90_rate=("hit_90", "mean"),
            diversity=("mean_batch_diversity", "mean"),
            runtime_sec=("runtime_sec", "mean"),
        )
    )
    agg.to_csv(args.out_dir / "summary_by_landscape.csv", index=False)

    overall = (
        df_raw.groupby("method", as_index=False)
        .agg(
            final_max_mean=("final_max", "mean"),
            final_max_std=("final_max", "std"),
            top10_mean=("final_top10", "mean"),
            auc_mean=("auc_max", "mean"),
            hit80_rate=("hit_80", "mean"),
            hit90_rate=("hit_90", "mean"),
            diversity=("mean_batch_diversity", "mean"),
            runtime_sec=("runtime_sec", "mean"),
        )
        .sort_values("final_max_mean", ascending=False)
    )
    overall.to_csv(args.out_dir / "summary_overall.csv", index=False)

    print(f"\n[main_benchmark] Completed in {time.perf_counter() - t0:.1f}s. Overall summary:")
    print(overall.to_string(index=False))


if __name__ == "__main__":
    main()
