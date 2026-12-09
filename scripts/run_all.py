"""One-command full reproducibility pipeline for TobitGE-BO.

Executes:
  1. Download & extract official Caltech SSMuLA combinatorial protein landscapes
  2. Main multi-landscape closed-loop ALDE benchmark (6 diverse protein landscapes)
  3. Realistic wet-lab assay stress tests (LOD, ceiling saturation, combined + batch drift)
  4. Controlled component ablations + offline low-N ranking & warping diagnostics
  5. Publication-quality figure generation (300 DPI PNG + PDF)
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

DEFAULT_MAIN_LANDSCAPES = ["GB1", "TrpB4", "TEV", "T7", "TrpB3A", "TrpB3C"]
DEFAULT_STRESS_LANDSCAPES = ["GB1", "TrpB4", "T7", "TrpB3D"]
DEFAULT_ABLATION_LANDSCAPES = ["GB1", "TrpB4", "T7", "TrpB3A"]


def _run(cmd: list[str]) -> None:
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full TobitGE-BO benchmark suite.")
    parser.add_argument("--n_seeds", type=int, default=10)
    parser.add_argument("--n_init", type=int, default=32)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--n_rounds", type=int, default=4)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--skip_download", action="store_true")
    args = parser.parse_args()

    py = sys.executable

    prep_cmd = [py, "scripts/prepare_data.py"]
    if args.skip_download:
        prep_cmd.append("--skip_download")
    _run(prep_cmd)

    _run([
        py, "scripts/run_main_benchmark.py",
        "--landscapes", *DEFAULT_MAIN_LANDSCAPES,
        "--n_init", str(args.n_init),
        "--batch_size", str(args.batch_size),
        "--n_rounds", str(args.n_rounds),
        "--n_seeds", str(args.n_seeds),
        "--workers", str(args.workers),
    ])

    _run([
        py, "scripts/run_stress_tests.py",
        "--landscapes", *DEFAULT_STRESS_LANDSCAPES,
        "--n_init", str(args.n_init),
        "--batch_size", str(args.batch_size),
        "--n_rounds", str(args.n_rounds),
        "--n_seeds", str(min(10, args.n_seeds)),
        "--workers", str(args.workers),
    ])

    _run([
        py, "scripts/run_ablations.py",
        "--landscapes", *DEFAULT_ABLATION_LANDSCAPES,
        "--n_init", str(args.n_init),
        "--batch_size", str(args.batch_size),
        "--n_rounds", str(args.n_rounds),
        "--n_seeds", str(min(10, args.n_seeds)),
        "--workers", str(args.workers),
    ])

    _run([
        py, "scripts/generate_figures.py",
        "--landscapes", *DEFAULT_MAIN_LANDSCAPES, "TrpB3D", "DHFR", "ParD2",
    ])
    print("\nAll benchmarks and figures generated successfully in results/figures/.")


if __name__ == "__main__":
    main()
