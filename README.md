# TobitGE-BO

**Global-Epistasis Warped Tobit Gaussian Processes with Language Model Priors for Active Learning-Assisted Directed Evolution**

[![Tests](https://img.shields.io/badge/pytest-19%20passed-brightgreen.svg)](tests/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> Probabilistic surrogate modeling and batch Bayesian optimization for protein directed evolution under severe zero-inflation, assay censoring (LOD and ceiling saturation), global epistasis, and multi-round batch drift—supporting both pretrained **ESM-2 (650M)** priors/embeddings and zero-GPU physicochemical sequence encodings.

<p align="center">
  <img src="results/figures/fig0_workflow_overview.png" width="100%" alt="Overview of the TobitGE-BO closed-loop directed evolution framework"/>
</p>

---

## Motivation

Empirical analyses across **10 experimental protein fitness landscapes (629,825 wet-lab variants)**—spanning 7 combinatorially complete multi-site libraries from Caltech's **SSMuLA** archive (`GB1`, `TrpB4`, `TEV`, `T7`, `TrpB3A–D`) and 3 full-length multi-mutant **ProteinGym** deep mutational scans (`avGFP`, `AAV2`, `Pab1`; lengths 238–735 aa)—expose four systematic violations of standard Gaussian Process and MSE ensemble assumptions:
1. **Zero-Inflation & Residual Dead-Control Noise (Left-Censoring):** 40%–94% of mutants fall below the assay lower limit of detection (LOD), with negative controls (e.g., triple stop-codon mutants) spreading across the lower 1.5%–3.8% background floor.
2. **Assay Ceiling Saturation (Right-Censoring):** High-activity hits saturate fluorescence, colorimetric, or growth-coupled readouts, trapping standard regressors below the ceiling.
3. **Global Epistasis:** Latent thermodynamic stability and catalytic barriers map through monotonic nonlinearities onto observed fitness.
4. **Probit-Scale Ridge Collapse & Batch Clone Redundancy:** Under heavy censoring, unconstrained GP optimization collapses lengthscales while marginal UCB clusters redundant clones.

<p align="center">
  <img src="results/figures/fig1_landscape_and_warping.png" width="95%" alt="Landscape diagnostics and learned global-epistasis warping curves"/>
</p>

---

## Method Overview

Full mathematical derivations, proofs, and extended experimental tables are available in [`docs/technical_report.md`](docs/technical_report.md):

1. **Multimodal ESM-2 Priors & Epistatic Composite Kernel** ([`plm_extractor.py`](tobit_ge_bo/data/plm_extractor.py), [`kernels.py`](tobit_ge_bo/models/kernels.py)): Combines exact **ESM-2 (650M)** wild-type masked-marginal evolutionary log-odds in a learnable prior mean $`m_\theta(x) = \beta_0 + \beta_1 \tilde{z}_{\text{ESM2}}(x)`$ with an additive linear + Matérn-5/2 epistatic kernel over `[Additive Sequence | Georgiev Physicochemical | ESM-2 Embeddings]` and optional round-level batch-drift random intercepts.
2. **Canonical Range-Normalized Global-Epistasis Warping** ([`warping.py`](tobit_ge_bo/models/warping.py)): Strictly increasing parametric warping $`\tilde{w}_\psi(y) \in [0, 1]`$ (shifted Box-Cox and Box-Cox-Tanh families) with analytic change-of-variables Jacobian $`\log \tilde{w}'_\psi(y)`$, decoupling curvature from latent variance scale.
3. **Unified Left-/Right-Censored Tobit GP with Implicit Differentiation** ([`tobit_gp.py`](tobit_ge_bo/models/tobit_gp.py)):
   * Globally strictly concave joint log-posterior solved via damped Newton-Raphson (7–9 iterations to $`10^{-9}`$ tolerance), plus adaptive background noise-floor censoring;
   * Exact reduction ($`< 10^{-8}`$) to standard GP inference in the uncensored linear limit;
   * Exact total marginal-likelihood gradients via one-step fixed-point Newton implicit differentiation and depth-16 Laplace continued-fraction tail stabilization across $`u \in [-500, +500]`$.
4. **Portfolio Latent-Space Batch Acquisition (`GP-BUCB-PE`)** ([`strategies.py`](tobit_ge_bo/acquisition/strategies.py)): Anchors slot 0 to pure latent mean exploitation ($`\beta_0 = 0`$) and diversifies slots $`1 \dots B-1`$ via rank-1 Schur-complement posterior covariance downdates.

---

## Benchmark Summary (2,848 Closed-Loop Campaigns Across 10 Experimental Datasets)

All methods are evaluated on real wet-lab measurements (zero synthetic neural-oracle reward hacking) with paired random seeds ($`N_0 = 32`$ shared initial variants + 4 rounds $`\times`$ 32 variants = 160 evaluations):

### 1. Grand Unified 9-Protein Benchmark (6 Combinatorial SSMuLA + 3 Full-Length ProteinGym DMS = 1,200 Campaigns)

| Method | `GB1` (149k) Max / Top-10 | `TrpB4` (159k) Max / Top-10 | Full-Length DMS Top-10 | **Grand Max** | **Grand Top-10** | **Hit ≥ 80%** | Paired Wilcoxon $`p`$ (Top-10) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TobitGE-BO (ESM-2)** | **0.865 / 0.709** | **0.884 / 0.802** | 0.5373 | 0.6899 | **0.5041** | **38.9%** | Reference |
| `StdGP-UCB (ESM-2)` | 0.751 / 0.609 | 0.812 / 0.732 | 0.4742 | **0.6961** | 0.4881 | 36.7% | $`p = 0.0155`$ (DMS) |
| **TobitGE-BO (Seq)** | 0.840 / 0.654 | 0.839 / 0.748 | 0.5325 | **0.6033**\*\* | **0.4501**\*\* | 25.6% | $`p = 1.05 \times 10^{-4}`$ |
| `StdGP-UCB` | 0.778 / 0.668 | 0.807 / 0.721 | 0.4713 | 0.5738 | 0.4242 | 17.8% | $`p = 1.84 \times 10^{-7}`$ |
| `Boost-Ens-TS` | 0.727 / 0.596 | 0.871 / 0.756 | 0.5107 | 0.5913 | 0.4226 | 20.0% | $`p = 1.23 \times 10^{-8}`$ |
| `LogGP-UCB` ($`\log(y+0.01)`$) | 0.768 / 0.651 | 0.704 / 0.604 | 0.4711 | 0.6028 | 0.4166 | 27.8% | $`p = 9.57 \times 10^{-10}`$ |
| `AdaLead` (Evolutionary) | 0.698 / 0.553 | 0.868 / 0.710 | **0.5514** | 0.5724 | 0.4143 | 23.3% | $`p = 7.72 \times 10^{-8}`$ |
| `DNN-Ens-TS` | 0.755 / 0.610 | 0.849 / 0.760 | 0.4629 | 0.5647 | 0.4136 | 17.8% | $`p = 4.56 \times 10^{-11}`$ |
| `RankMLP-UCB` | 0.802 / 0.648 | 0.790 / 0.688 | 0.4687 | 0.5787 | 0.4075 | 21.1% | $`p = 3.87 \times 10^{-11}`$ |
| `ESM2-ZeroShot` | 0.314 / 0.196 | 0.800 / 0.738 | 0.4147 | 0.6420 | 0.4047 | 34.4% | $`p = 1.07 \times 10^{-6}`$ |
| `Tournament-GA` | 0.412 / 0.191 | 0.557 / 0.315 | 0.5004 | 0.4942 | 0.2943 | 12.2% | $`p = 9.93 \times 10^{-14}`$ |
| `Random` | 0.401 / 0.136 | 0.528 / 0.220 | 0.4544 | 0.4517 | 0.2544 | 7.8% | $`p = 2.98 \times 10^{-16}`$ |

*(\*\*Highest Grand Max and Grand Top-10 among all nine zero-GPU sequence-only methods.)*

* **#1 on Large 4-Site Combinatorial Spaces:** `TobitGE-BO (ESM-2)` ranks first across all 14 methods on both 149k `GB1` (`0.8649` Max / `0.7086` Top-10) and 159k `TrpB4` (`0.8842` Max / `0.8017` Top-10), beating `StdGP-UCB (ESM-2)` by `+0.1135` Max on `GB1` and `+0.0724` Max on `TrpB4`.
* **Rescuing Full-Length DMS from Bimodal Censoring Collapse:** On full-length `avGFP` ($`L=238`$, $`N=51,714`$), Gaussian GPs collapse on the 50% dark-gate mode (`StdGP-UCB`: `0.591`, `StdGP-UCB (ESM-2)`: `0.567`), whereas `TobitGE-BO` (`0.731` / `0.576`) and `TobitGE-BO (ESM-2)` (`0.707` / `0.580`) recover top variants, beating `StdGP-UCB (ESM-2)` across full-length benchmarks ($`p = 0.0129`$ Max, $`p = 0.0155`$ Top-10).

<p align="center">
  <img src="results/figures/fig2_main_trajectories.png" width="95%" alt="Combinatorial SSMuLA multi-round trajectories"/>
</p>
<p align="center">
  <img src="results/figures/fig6_proteingym_fulllength.png" width="95%" alt="Full-length ProteinGym DMS benchmarks"/>
</p>

### 2. Wet-Lab Assay Stress Tests (960 Campaigns), 9-Stage Ablations (288 Campaigns), & Sensitivity

* **Wet-Lab Stress Regimes (`LOD = 0.05`, `Ceiling = 0.35`, `Combined Noise + Batch Drift`):** `TobitGE-BO (ESM-2)` achieves **#1 Top-10 quality (`0.6690`)** and **#1 overall AUC (`0.6381`)** across all 10 methods, outperforming `StdGP-UCB` ($`+0.0724`$, $`p = 1.98 \times 10^{-5}`$), `LogGP-UCB` ($`+0.0868`$, $`p = 4.23 \times 10^{-8}`$), `DNN-Ens-TS` ($`p = 3.28 \times 10^{-4}`$), `Boost-Ens-TS` ($`p = 2.30 \times 10^{-6}`$), and `AdaLead` ($`p = 3.05 \times 10^{-10}`$).
* **Monotonic 9-Stage Ablation Staircase:** Performance climbs monotonically from `StdGP` (`0.6098` Max, `15.6%` Hit80) → `+ Tobit Only` (`0.6438`, `31.3%`) → `+ Tobit + BoxCox` (`0.6567`) → `+ Latent GP-BUCB-PE (Seq)` (`0.6901` Max, `50.0%` Hit80) → **`+ ESM-2 Prior & Emb (Full)` (`0.7984` Max, `0.5757` Top-10, `62.5%` Hit80, `43.8%` Hit90)**.
* **Robustness & Speed:** Outperforms `StdGP-UCB` across the entire $`\pm 50\%`$ threshold-misspecification range and all plate batch sizes $`B \in \{8, 16, 32, 64\}`$, with inner damped Newton converging in 7–9 steps (~2.1s fit + ~1.5s 149k-pool acquisition on 1 CPU core).

<p align="center">
  <img src="results/figures/fig4_wetlab_stress_tests.png" width="92%" alt="Wet-lab assay stress tests"/>
</p>
<p align="center">
  <img src="results/figures/fig5_ablations_and_offline.png" width="92%" alt="Controlled 9-stage ablations and offline diagnostics"/>
</p>
<p align="center">
  <img src="results/figures/fig7_sensitivity_and_complexity.png" width="92%" alt="Threshold misspecification, throughput scaling, and Newton convergence"/>
</p>

---

## Quickstart & Reproducibility

```bash
git clone https://github.com/riqiangyan/tobit-ge-bo.git
cd tobit-ge-bo
pip install -r requirements.txt
pip install -e . --no-deps

# Run all 19 mathematical, evolutionary, and pipeline unit tests
pytest -v tests/

# Full GPU+CPU journal reproduction pipeline (ESM-2 650M extraction + all 5 experiment suites)
python scripts/run_colab_a100.py --esm_model facebook/esm2_t33_650M_UR50D --n_seeds 10
```

---

## Repository Structure

```text
tobit-ge-bo/
├── tobit_ge_bo/
│   ├── models/                 # warping.py, kernels.py, tobit_gp.py, baselines.py
│   ├── acquisition/            # strategies.py (GP-BUCB-PE, Joint TS), evolutionary.py (AdaLead, GA)
│   ├── data/                   # landscapes.py, dms_loader.py (ProteinGym), plm_extractor.py (ESM-2), encodings.py
│   └── benchmark/              # runner.py, metrics.py
├── scripts/                    # prepare_data, main/proteingym/stress/ablation/sensitivity runners, figure generators
├── colab/                      # One-click GPU reproduction notebook (ESM-2 650M + full benchmark suite)
├── tests/                      # 19 unit tests verifying mathematical properties & end-to-end pipelines
├── docs/technical_report.md    # Extended mathematical derivations, tables & mechanistic discussion
└── results/                    # Benchmark CSVs & 8 publication-grade 300 DPI figures (PNG + PDF)
```

---

## Citation

```bibtex
@software{yan2026tobitgebo,
  author  = {Yan, Riqiang},
  title   = {TobitGE-BO: Global-Epistasis Warped Tobit Gaussian Processes with Language Model Priors for Active Learning-Assisted Directed Evolution},
  year    = {2026},
  url     = {https://github.com/riqiangyan/tobit-ge-bo}
}
```
