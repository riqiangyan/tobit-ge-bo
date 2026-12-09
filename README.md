# TobitGE-BO

**Global-Epistasis Warped Tobit Gaussian Processes for Active Learning-Assisted Directed Evolution**

[![Tests](https://img.shields.io/badge/pytest-15%20passed-brightgreen.svg)](tests/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> Probabilistic surrogate modeling and batch Bayesian optimization for protein directed evolution under zero-inflation, assay censoring (LOD and ceiling saturation), global epistasis, and round-to-round batch drift.

---

## Motivation

Combinatorially complete protein fitness landscapes (such as Caltech's **SSMuLA** / **ALDE** benchmarks: `GB1`, `TrpB4`, `TEV`, `T7`, `TrpB3A–D`) violate the assumptions of standard Gaussian Process and MSE neural surrogates:
1. **Zero-Inflation & Left-Censoring:** 76%–95% of combinatorial mutants are non-functional or fall below the assay lower limit of detection (LOD).
2. **Assay Ceiling Saturation (Right-Censoring):** High-activity hits saturate colorimetric, fluorescence, or growth-coupled readouts, trapping standard regressors below the ceiling.
3. **Global Epistasis:** Latent biophysical traits (folding stability, catalytic free energy) map through monotonic nonlinearities onto observed fitness.
4. **Probit-Scale Ridge Collapse & Batch Redundancy:** Under heavy censoring, unconstrained likelihood optimization collapses lengthscales while marginal UCB clusters redundant clones.

<p align="center">
  <img src="results/figures/fig1_landscape_and_warping.png" width="95%" alt="Landscape diagnostics and learned global-epistasis warping curves"/>
</p>

---

## Method Overview

Mathematical derivations and proofs are detailed in [`docs/technical_report.md`](docs/technical_report.md):

1. **Canonical Range-Normalized Global-Epistasis Warping** ([`warping.py`](tobit_ge_bo/models/warping.py)): Strictly monotonic parametric warping $`\tilde{w}_\psi(y) \in [0, 1]`$ (shifted Box-Cox and Box-Cox-Tanh families) with analytic change-of-variables Jacobian $`\log \tilde{w}'_\psi(y)`$, decoupling curvature from latent variance scale.
2. **Unified Left- & Right-Censored Tobit GP with Implicit Differentiation** ([`tobit_gp.py`](tobit_ge_bo/models/tobit_gp.py)):
   * Strictly concave joint log-posterior solved via damped Newton-Raphson;
   * Reduces identically ($`< 10^{-8}`$) to exact GP inference in the uncensored linear limit;
   * Total marginal-likelihood gradients via one-step fixed-point implicit differentiation;
   * Laplace continued-fraction tail stabilization keeping inverse Mills ratios and curvature accurate across $`u \in [-500, +500]`$.
3. **Scale-Identifiable Epistatic Composite Kernel** ([`kernels.py`](tobit_ge_bo/models/kernels.py)): Combines an additive site-specific linear kernel with a Matérn-5/2 epistatic kernel over `[One-Hot | Georgiev]` descriptors (plus optional hierarchical round-level batch-drift kernel and learnable zero-shot prior mean), parameterized in log-space with a protein-geometry lengthscale lower bound.
4. **Latent-Space Batch Diversity (`Latent GP-BUCB` & `Joint TS`)** ([`strategies.py`](tobit_ge_bo/acquisition/strategies.py)): Operates in the linearized latent space using rank-1 Schur-complement posterior covariance downdates over top-$`M`$ candidates (~10 ms/batch on CPU).

---

## Benchmark Summary (1,468 Closed-Loop Campaigns on Empirical Landscapes)

Evaluated on **7 combinatorially complete experimental landscapes** from the SSMuLA archive (up to **159,132 variants** per library), using paired random seeds ($`N_0 = 32`$ initial variants + 4 rounds $`\times`$ 32 variants = 160 total evaluations):

### 1. Main Multi-Landscape Benchmark (6 Landscapes × 10 Paired Seeds = 540 Campaigns)

| Method | Final Max | **Top-10 Mean** | AUC | `GB1` Max / Top-10 | `T7` Top-10 | Batch Diversity | CPU Time/Run |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | ---: |
| **TobitGE-BO** | 0.5580 | **0.4026** | 0.4154 | **0.795 / 0.665** | **0.486** | **0.604** | 7.4s |
| `StdGP-UCB` (ALDE GP) | 0.5510 | 0.3974 | 0.4200 | 0.766 / 0.647 | 0.453 | 0.523 | 1.9s |
| `LogGP-UCB` ($`\log(y+0.01)`$) | **0.5770** | 0.3892 | **0.4290** | 0.765 / 0.650 | 0.426 | 0.545 | 1.9s |
| `DNN-Ens-TS` (ALDE DNN) | 0.5464 | 0.3894 | 0.3954 | 0.755 / 0.610 | 0.443 | 0.658 | 4.4s |
| `Boost-Ens-TS` (ALDE Boost) | 0.5620 | 0.3786 | 0.3924 | 0.727 / 0.596 | 0.383 | 0.652 | 27.0s |
| `RankMLP-UCB` (Pairwise BT) | 0.5652 | 0.3762 | 0.4038 | 0.802 / 0.648 | 0.359 | 0.592 | 5.7s |
| `Random` | 0.3845 | 0.1545 | 0.3059 | 0.401 / 0.136 | 0.276 | 0.950 | <0.1s |

* Highest overall **Top-10 discovered variant quality (`0.4026`)** across all 9 methods ($`p = 2.95 \times 10^{-3}`$ vs `Boost-Ens-TS`), highest Top-10 and AUC on 149k `GB1`, highest Top-10 on 94%-dead `T7`, and higher batch diversity than `StdGP-UCB` on 100% of paired runs ($`+0.081`$, $`p = 8.15 \times 10^{-12}`$).
* Fixed `LogGP-UCB` degrades on the upper tail of 159k `TrpB4` (`0.735` Max / `0.617` Top-10), whereas adaptive `TobitGE-BO` (`0.789` / `0.706`) and `TobitGE-TS` (`0.839`) adapt to landscape curvature from marginal likelihood.

<p align="center">
  <img src="results/figures/fig2_main_trajectories.png" width="95%" alt="Multi-round ALDE trajectories"/>
</p>

### 2. Wet-Lab Assay Stress Tests (672 Campaigns) & Controlled Ablations (256 Campaigns)

* **Wet-Lab Stress Tests** (`high_lod_0.05`, `ceiling_sat_0.35`, and `wetlab_combined` with LOD + Ceiling + 15% heteroscedastic noise + round-to-round batch drift across `GB1`, `TrpB4`, `T7`, `TrpB3D`): `TobitGE-BO` improves Top-10 variant quality over `StdGP-UCB` ($`+0.021`$), `LogGP-UCB` ($`+0.033`$, $`p = 8.96 \times 10^{-4}`$), `RankMLP-UCB` ($`+0.051`$, $`p = 2.31 \times 10^{-5}`$), and `Boost-Ens-TS` ($`+0.013`$), achieves the highest overall AUC (`0.6264`) under ceiling saturation, and ranks first on `GB1` (`Max 0.8089`, `Top-10 0.6525`) under combined wet-lab artifacts.
* **Component Ablation Synergy:** Combining Tobit censoring with Global-Epistasis warping improves max fitness by $`+0.068`$ to $`+0.076`$ over Tobit alone ($`p = 0.022`$) and $`+0.032`$ over warping alone; adding `Latent GP-BUCB` yields the highest ablation AUC (`0.5217`) and $`+0.074`$ batch diversity.
* **Offline Low-N Surrogate Ranking ($`N = 96`$):** Improves held-out Spearman correlation by **+25.3% (all)** and **+36.2% (active variants)** over `StdGP`.

<p align="center">
  <img src="results/figures/fig4_wetlab_stress_tests.png" width="92%" alt="Wet-lab assay stress tests"/>
</p>
<p align="center">
  <img src="results/figures/fig5_ablations_and_offline.png" width="92%" alt="Controlled ablations and offline diagnostics"/>
</p>

---

## Quickstart & Reproducibility

### Installation

```bash
git clone https://github.com/riqiangyan/tobit-ge-bo.git
cd tobit-ge-bo
pip install -r requirements.txt
pip install -e . --no-deps
```

### Run Unit Tests

```bash
pytest -v tests/
```

The 15 unit tests check:
* Extreme-tail stability of `normal_log_cdf_mills_curv` across $`u \in [-500, +500]`$;
* Reduction to exact GP marginal likelihood and posterior ($`< 10^{-8}`$);
* Central finite-difference verification of implicit Laplace LML gradients under simultaneous left-censoring, right-censoring, and monotonic warping;
* Right-censoring extrapolation above assay ceilings;
* Hierarchical batch-drift projection, zero-shot prior learning, and batch diversity.

### Minimal API Usage

```python
from tobit_ge_bo.data.landscapes import load_landscape_csv
from tobit_ge_bo.models.tobit_gp import WarpedTobitGP
from tobit_ge_bo.acquisition.strategies import select_batch

# Load a combinatorial landscape and encode sequences
ls = load_landscape_csv("data/landscapes/GB1.csv", name="GB1")
X, oh_dim = ls.encode("onehot_georgiev")

# Fit Warped Tobit GP on measured round data (with left/right censoring bounds)
model = WarpedTobitGP(
    input_dim=X.shape[1],
    oh_dim=oh_dim,
    kernel_type="composite",
    warping_type="boxcox",
    use_tobit=True,
    lower_bound=0.0,
    upper_bound=0.5,  # optional assay saturation ceiling
)
model.fit(X_train, y_train, batch_ids=round_ids)

# Select next diverse batch in the linearized latent biophysical space
next_indices = select_batch(
    model, X, seen_mask, batch_size=32, strategy="latent_bucb", beta=2.0
)
```

### Reproduce Benchmarks & Figures

```bash
# 1. Stream Caltech SSMuLA scale2max landscapes (~11 MB via HTTP Range, <90s)
python scripts/prepare_data.py --landscapes GB1 TrpB4 TEV T7 TrpB3A TrpB3C TrpB3D DHFR ParD2

# 2. Run all three benchmark suites and regenerate the 5 figures
python scripts/run_all.py --n_seeds 10 --workers 6
```

---

## Repository Structure

```text
tobit-ge-bo/
├── tobit_ge_bo/
│   ├── models/
│   │   ├── warping.py          # Canonical range-normalized BoxCox & BoxCox-Tanh warpings
│   │   ├── kernels.py          # Scale-identifiable Additive + Matérn-5/2 + Batch kernels
│   │   ├── tobit_gp.py         # WarpedTobitGP (Laplace Newton + implicit diff + CF tail stability)
│   │   └── baselines.py        # StdGP, LogGP, DNN Ensemble, Pairwise RankMLP, Boosting Ensemble
│   ├── acquisition/
│   │   └── strategies.py       # Latent GP-BUCB (Schur downdate), Joint TS, UCB, EI, Greedy
│   ├── data/
│   │   ├── landscapes.py       # SSMuLA/ALDE loader + zero-inflation & epistasis diagnostics
│   │   ├── encodings.py        # One-Hot, 19D Georgiev physicochemical, BLOSUM62
│   │   └── assay_simulator.py  # LOD, ceiling saturation, heteroscedastic noise, batch drift
│   └── benchmark/
│       ├── runner.py           # Closed-loop multi-round active learning simulator
│       └── metrics.py          # Max, Top-K, AUC, Sufficiency Hit Rates, Hamming Diversity, NDCG
├── scripts/                    # Data prep, main/stress/ablation benchmarks, figure generation
├── tests/                      # 15 mathematical & end-to-end verification tests
├── docs/technical_report.md    # Mathematical derivations, proofs, tables & discussion
└── results/                    # Saved benchmark CSVs & 300 DPI figures (PNG + PDF)
```

---

## Citation

```bibtex
@software{yan2026tobitgebo,
  author  = {Yan, Riqiang},
  title   = {TobitGE-BO: Global-Epistasis Warped Tobit Gaussian Processes for Active Learning-Assisted Directed Evolution},
  year    = {2026},
  url     = {https://github.com/riqiangyan/tobit-ge-bo}
}
```
