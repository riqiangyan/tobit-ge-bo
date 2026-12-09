"""Turnkey end-to-end experiment runner for Google Colab A100 GPU.

Executes the full journal-scale experimental suite (~2,900 closed-loop active
learning campaigns across 10 real protein datasets / 629,825 wet-lab variants):
  1. Streams 7 Caltech SSMuLA combinatorial landscapes + wild-type FASTAs &
     downloads 3 full-length multi-mutant ProteinGym DMS datasets (avGFP, AAV2, Pab1).
  2. Extracts ESM-2 (650M, `facebook/esm2_t33_650M_UR50D`) exact wild-type masked-marginal
     zero-shot log-likelihood priors and contextualized embeddings on A100 GPU (bfloat16).
  3. Runs Experiment 1: Combinatorial multi-landscape benchmark (14 methods, 840 campaigns).
  4. Runs Experiment 2: Full-length ProteinGym DMS benchmark (12 methods, 360 campaigns).
  5. Runs Experiment 3: Wet-lab assay stress tests (10 methods, 960 campaigns).
  6. Runs Experiment 4: Step-by-step component + PLM ablations (288 campaigns + offline low-N).
  7. Runs Experiment 5: Threshold misspecification, hyperparameter/batch sensitivity, & Newton scaling.
  8. Generates all publication figures and bundles CSVs + figures into `a100_results_bundle.zip`.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from tobit_ge_bo.data.dms_loader import load_proteingym_landscape
from tobit_ge_bo.data.landscapes import load_landscape_csv
from tobit_ge_bo.data.plm_extractor import (
    ESM2FeatureExtractor,
    extract_and_save_proteingym_esm2,
    extract_and_save_ssmula_esm2,
)

SSMU_TARGETS = ["GB1", "TrpB4", "TEV", "T7", "TrpB3A", "TrpB3C", "TrpB3D"]
PG_TARGETS = ["avGFP", "AAV2", "Pab1"]


def _run_cmd(cmd: list[str]) -> None:
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)


def extract_all_esm2_features(
    model_name: str,
    batch_size: int = 512,
    pca_dim: int = 32,
    plm_dir: Path = Path("data/plm_features"),
) -> None:
    """Run ESM-2 feature extraction across all 7 SSMuLA + 3 ProteinGym datasets and save diagnostics."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_label = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    print(f"\n[Stage 2] Loading {model_name} on {device} ({gpu_label})...", flush=True)
    t0 = time.perf_counter()

    extractor = ESM2FeatureExtractor(model_name=model_name, device=device, use_amp=True)
    plm_dir.mkdir(parents=True, exist_ok=True)

    for lname in SSMU_TARGETS:
        out_npz = plm_dir / f"{lname}_esm2.npz"
        if out_npz.exists():
            print(f"  [cached] {out_npz}")
            continue
        extract_and_save_ssmula_esm2(
            extractor=extractor,
            landscape_name=lname,
            csv_path=Path("data/landscapes") / f"{lname}.csv",
            fasta_dir=Path("data/fastas"),
            out_dir=plm_dir,
            batch_size=batch_size,
            pca_dim=pca_dim,
        )

    for pname in PG_TARGETS:
        out_npz = plm_dir / f"{pname}_esm2.npz"
        if out_npz.exists():
            print(f"  [cached] {out_npz}")
            continue
        extract_and_save_proteingym_esm2(
            extractor=extractor,
            short_name=pname,
            proteingym_dir=Path("data/proteingym"),
            out_dir=plm_dir,
            batch_size=batch_size,
            pca_dim=pca_dim,
        )

    # Compute zero-shot Spearman diagnostics across all 10 datasets
    diag_rows = []
    for lname in SSMU_TARGETS:
        ls = load_landscape_csv(Path("data/landscapes") / f"{lname}.csv", name=lname)
        zs = np.load(plm_dir / f"{lname}_esm2.npz")["zs_scores"].astype(np.float64)
        y = ls.y_true
        act = y > 0.01
        diag_rows.append({
            "dataset": lname,
            "tier": "SSMuLA_Combinatorial",
            "n_variants": len(y),
            "spearman_all": float(spearmanr(zs, y).statistic),
            "spearman_active": float(spearmanr(zs[act], y[act]).statistic) if act.sum() >= 10 else np.nan,
        })

    for pname in PG_TARGETS:
        ls, _, _ = load_proteingym_landscape(pname, plm_cache_dir=plm_dir, use_plm_embeddings=False)
        zs = ls.zs_scores
        y = ls.y_true
        act = y > 0.01
        diag_rows.append({
            "dataset": pname,
            "tier": "ProteinGym_FullLength",
            "n_variants": len(y),
            "spearman_all": float(spearmanr(zs, y).statistic),
            "spearman_active": float(spearmanr(zs[act], y[act]).statistic) if act.sum() >= 10 else np.nan,
        })

    diag_dir = Path("results/plm_diagnostics")
    diag_dir.mkdir(parents=True, exist_ok=True)
    df_diag = pd.DataFrame(diag_rows)
    df_diag.to_csv(diag_dir / "esm2_zeroshot_summary.csv", index=False)
    print(f"\n[Stage 2] ESM-2 extraction finished in {time.perf_counter() - t0:.1f}s. Zero-shot summary:")
    print(df_diag.to_string(index=False), flush=True)

    # Free GPU VRAM cleanly before launching CPU multiprocessing workers
    del extractor
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def bundle_results(bundle_path: Path = Path("a100_results_bundle.zip")) -> Path:
    """Package all result CSVs, figures, and landscape metadata into a compact ZIP (<5 MB)."""
    with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for folder in [Path("results"), Path("data/landscapes")]:
            if not folder.exists():
                continue
            for p in sorted(folder.rglob("*")):
                if p.is_dir():
                    continue
                if folder.name == "landscapes" and p.name != "landscape_summary.csv":
                    continue
                zf.write(p, arcname=p.as_posix())
    size_mb = bundle_path.stat().st_size / (1024 * 1024)
    print(f"\n[Bundle] Created {bundle_path} ({size_mb:.2f} MB) ready for download!", flush=True)
    return bundle_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full Colab A100 journal benchmark pipeline.")
    parser.add_argument("--esm_model", type=str, default="facebook/esm2_t33_650M_UR50D")
    parser.add_argument("--esm_batch_size", type=int, default=512)
    parser.add_argument("--n_seeds", type=int, default=10)
    parser.add_argument("--stress_seeds", type=int, default=8)
    parser.add_argument("--workers", type=int, default=max(2, min(12, os.cpu_count() or 4)))
    parser.add_argument("--bundle_out", type=Path, default=Path("a100_results_bundle.zip"))
    args = parser.parse_args()

    t_all = time.perf_counter()
    py = sys.executable

    # Stage 1: Datasets & FASTAs
    _run_cmd([
        py, "scripts/prepare_data.py",
        "--with_proteingym",
        "--landscapes", "GB1", "TrpB4", "TEV", "T7", "TrpB3A", "TrpB3C", "TrpB3D", "DHFR", "ParD2",
    ])

    # Stage 2: ESM-2 (650M) GPU feature & zero-shot extraction
    extract_all_esm2_features(
        model_name=args.esm_model,
        batch_size=args.esm_batch_size,
        pca_dim=32,
    )

    # Stage 3: Main Combinatorial Benchmark (6 SSMuLA landscapes x 14 methods)
    _run_cmd([
        py, "scripts/run_main_benchmark.py",
        "--landscapes", "GB1", "TrpB4", "TEV", "T7", "TrpB3A", "TrpB3C",
        "--n_init", "32", "--batch_size", "32", "--n_rounds", "4",
        "--n_seeds", str(args.n_seeds), "--workers", str(args.workers),
    ])

    # Stage 4: Full-Length Multi-Mutant ProteinGym DMS Benchmark (avGFP, AAV2, Pab1 x 12 methods)
    _run_cmd([
        py, "scripts/run_proteingym_benchmark.py",
        "--datasets", "avGFP", "AAV2", "Pab1",
        "--n_init", "32", "--batch_size", "32", "--n_rounds", "4",
        "--n_seeds", str(args.n_seeds), "--workers", str(args.workers),
    ])

    # Stage 5: Wet-Lab Assay Stress Tests
    _run_cmd([
        py, "scripts/run_stress_tests.py",
        "--landscapes", "GB1", "TrpB4", "T7", "TrpB3D",
        "--n_init", "32", "--batch_size", "32", "--n_rounds", "4",
        "--n_seeds", str(args.stress_seeds), "--workers", str(args.workers),
    ])

    # Stage 6: Component + PLM Ablations & Offline Low-N Ranking
    _run_cmd([
        py, "scripts/run_ablations.py",
        "--landscapes", "GB1", "TrpB4", "T7", "TrpB3A",
        "--n_init", "32", "--batch_size", "32", "--n_rounds", "4",
        "--n_seeds", str(args.stress_seeds), "--workers", str(args.workers),
    ])

    # Stage 7: Sensitivity, Threshold-Misspecification & Newton Complexity
    _run_cmd([
        py, "scripts/run_sensitivity.py",
        "--n_seeds", str(args.stress_seeds),
    ])

    # Stage 8: Generate figures & bundle ZIP
    _run_cmd([
        py, "scripts/generate_figures.py",
        "--landscapes", "GB1", "TrpB4", "TEV", "T7", "TrpB3A", "TrpB3C", "TrpB3D",
    ])

    bundle_results(args.bundle_out)
    print(f"\n=== ALL STAGES COMPLETED SUCCESSFULLY IN {(time.perf_counter() - t_all) / 60.0:.1f} MINUTES ===", flush=True)


if __name__ == "__main__":
    main()
