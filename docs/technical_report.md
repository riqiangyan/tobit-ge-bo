# TobitGE-BO: Global-Epistasis Warped Tobit Gaussian Processes with Language Model Priors for Active Learning-Assisted Directed Evolution

> **Technical Report & Reproducible Benchmark Study**  
> Codebase: `tobit-ge-bo` (PyTorch, NumPy, SciPy, HuggingFace Transformers)

---

## Abstract

Machine learning-assisted directed evolution (MLDE) and active learning-assisted directed evolution (ALDE) accelerate protein engineering by guiding iterative wet-lab Design–Build–Test–Learn (DBTL) rounds with surrogate models. Standard Gaussian Process (GP) and mean-squared-error (MSE) neural ensemble surrogates assume uncensored, homoscedastic, linearly scaled measurements. Empirical analyses across **ten experimental protein fitness landscapes totaling 629,825 measured variants** reveal two systematic violations of these assumptions: (i) **severe zero-inflation and assay censoring**, where 40%–94% of mutants fall below the lower limit of detection (LOD) while top variants saturate upper instrument ceilings; and (ii) **global epistasis**, where latent biophysical potentials map through strong monotonic nonlinearities onto observed activity.

**TobitGE-BO** addresses both properties within a unified probabilistic active-learning framework:
1. **Multimodal ESM-2 Priors & Epistatic Composite Kernel:** Injects exact **ESM-2 (650M)** wild-type masked-marginal evolutionary log-odds into a learnable GP prior mean $`m_\theta(x) = \beta_0 + \beta_1 \tilde{z}_{\text{ESM2}}(x)`$, paired with an additive main-effect linear kernel + Matérn-5/2 higher-order epistatic kernel over `[Additive Sequence | Georgiev Physicochemical | ESM-2 Embeddings]` and optional round-level batch-drift random intercepts;
2. **Canonical Range-Normalized Global-Epistasis Warping:** Strictly increasing parametric warping $`\tilde{w}_\psi(y) \in [0, 1]`$ equipped with an analytic change-of-variables Jacobian $`\log \tilde{w}'_\psi(y)`$ that decouples curvature from latent noise and variance scales;
3. **Unified Left- and Right-Censored Tobit Likelihoods:** Coupled with adaptive background noise-floor censoring, enjoying global strict concavity of the latent log-posterior and exact reduction to standard GP inference in the uncensored linear limit;
4. **Exact Implicit Laplace Differentiation & Continued-Fraction Tail Stabilization:** Computes exact total marginal-likelihood gradients via a single differentiable Newton fixed-point step and eliminates extreme-tail probit cancellation across $`u \in [-1000, +1000]`$; and
5. **Portfolio Latent-Space Batch Acquisition (`GP-BUCB-PE`):** Anchors slot 0 to pure latent mean exploitation ($`\beta_0 = 0`$) and diversifies slots $`1 \dots B-1`$ via rank-1 Schur-complement posterior covariance downdates.

Across **2,848 closed-loop directed evolution campaigns** and **100 offline low-N surrogate evaluations** spanning seven combinatorially complete multi-site libraries from Caltech's SSMuLA archive (`GB1`, `TrpB4`, `TEV`, `T7`, `TrpB3A`, `TrpB3C`, `TrpB3D`; up to 159,132 variants) and three full-length multi-mutant ProteinGym deep mutational scanning benchmarks (`avGFP`, `AAV2`, `Pab1`; lengths 238–735 aa), **TobitGE-BO (ESM-2)** achieves:
* **#1 overall Grand Top-10 discovery quality (`0.5041`)** and **#1 80%-sufficiency hit rate (`38.9%`)** across the unified nine-protein benchmark (90 paired campaigns per method), significantly outperforming `AdaLead` ($`p = 1.68 \times 10^{-3}`$ Max, $`p = 7.72 \times 10^{-8}`$ Top-10), `Tournament-GA` ($`p = 3.75 \times 10^{-8}`$), `LogGP-UCB` ($`p = 9.57 \times 10^{-10}`$ Top-10), `StdGP-UCB` ($`p = 1.84 \times 10^{-7}`$), and `ESM2-ZeroShot` ($`p = 1.07 \times 10^{-6}`$);
* **#1 across all 14 methods on both flagship 4-site combinatorial spaces**—149k `GB1` (`0.8649` Max / `0.7086` Top-10) and 159k `TrpB4` (`0.8842` Max / `0.8017` Top-10)—while sequence-only **TobitGE-BO** ranks **#1 in both Grand Max (`0.6033`) and Grand Top-10 (`0.4501`)** among all nine zero-GPU non-PLM methods;
* **Significant superiority over `StdGP-UCB (ESM-2)` across full-length multi-mutant proteins** ($`+0.0615`$ Max, $`p = 0.0129`$; $`+0.0631`$ Top-10, $`p = 0.0155`$), rescuing Gaussian GPs from bimodal dark-gate censoring collapse on `avGFP` (`0.567` → `0.707–0.731`);
* **#1 Top-10 discovery quality (`0.6690`) and #1 overall AUC (`0.6381`) across 960 wet-lab assay stress campaigns** (high LOD, ceiling saturation, heteroscedastic noise, and batch drift; $`p = 1.98 \times 10^{-5}`$ vs `StdGP-UCB`, $`p = 4.23 \times 10^{-8}`$ vs `LogGP-UCB`); and
* **A monotonic nine-stage ablation staircase** climbing from `StdGP` (`0.6098` Max, `15.6%` Hit80) to sequence-only `TobitGE-BO` (`0.6901` Max, `50.0%` Hit80) and full `TobitGE-BO (ESM-2)` (`0.7984` Max, `62.5%` Hit80, `43.8%` Hit90).

---

## 1. Empirical Landscape Pathologies Across 10 Wet-Lab Benchmarks

| Dataset | Tier & Protein Target | Length ($`L_{\text{wt}}`$) | Mut. Sites | Variants ($`N`$) | Near-Zero ($`y \le 0.01`$) | Near-Zero ($`y \le 0.05`$) | Epistasis ($`1 - R^2_{\text{add}}`$) | ESM-2 $`\rho_{\text{all}}`$ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **GB1** | SSMuLA — IgG-binding domain B1 | 56 | 4 | 149,361 | **92.0%** | 95.8% | **79.8%** | 0.138 |
| **TrpB4** | SSMuLA — Tryptophan synthase (4-site) | 390 | 4 | 159,129 | 43.5% | **92.1%** | **73.8%** | 0.183 |
| **TEV** | SSMuLA — TEV protease | 236 | 4 | 159,132 | **76.1%** | 91.7% | **91.6%** | 0.113 |
| **T7** | SSMuLA — T7 RNA polymerase | 883 | 3 | 6,725 | **93.9%** | 94.9% | **93.1%** | 0.041 |
| **TrpB3A** | SSMuLA — *Tm*TrpB triad A (104–106) | 390 | 3 | 7,971 | **88.4%** | 97.3% | **91.6%** | 0.137 |
| **TrpB3C** | SSMuLA — *Tm*TrpB triad C (106–108) | 390 | 3 | 7,994 | **87.2%** | 93.9% | **89.4%** | 0.049 |
| **TrpB3D** | SSMuLA — *Tm*TrpB triad D (117–119) | 390 | 3 | 7,763 | 55.6% | **84.2%** | **75.5%** | 0.262 |
| **avGFP** | ProteinGym — Green fluorescent protein | 238 | 233 | 51,714 | **50.0%** | 57.1% | — | 0.113 |
| **AAV2** | ProteinGym — AAV2 VP1 viral capsid | 735 | 28 | 42,328 | **48.8%** | 50.8% | — | 0.272 |
| **Pab1** | ProteinGym — Poly(A)-binding RRM2 | 577 | 75 | 37,708 | 38.4% | 43.2% | — | **0.690** |

![Landscape Diagnostics and Learned Warping Curves](../results/figures/fig1_landscape_and_warping.png)

Two structural properties motivate our formulation:
1. **Residual Dead-Control Noise Floor:** Negative controls (such as triple stop-codon variants `***` in `TrpB` and FACS dark-gate background variants in `GB1` and `TEV`) exhibit non-zero baseline reads up to `0.015–0.038` of the normalized assay range. Treating only exact `y == 0` as censored exposes concave Box-Cox Jacobians to background assay noise.
2. **Epistatic Active Sites vs. Zero-Shot PLM Priors:** While 650M `ESM-2` masked-marginal scores correlate strongly on conserved domain scans (`Pab1` $`\rho = 0.690`$), zero-shot correlation drops to $`\rho = 0.041\text{--}0.138`$ on heavily epistatic active sites (`T7`, `TEV`, `GB1`) and `avGFP` ($`\rho = 0.113`$), requiring supervised active learning with calibrated uncertainty.

---

## 2. Mathematical Formulation

![Overview of the TobitGE-BO closed-loop directed evolution framework](../results/figures/fig0_workflow_overview.png)

### 2.1 Multimodal ESM-2 Prior Mean & Epistatic Composite Kernel

We place a GP prior over latent biophysical fitness $`f(x) \in \mathbb{R}`$:

```math
f(x) \sim \mathcal{GP}\!\left(m_\theta(x),\; k_\theta(x, x')\right)
```

Using exact wild-type masked-marginal log-odds from **ESM-2 (650M)**,

```math
z_{\text{ESM2}}(x) = \sum_{p \in \mathcal{M}(x)} \left[ \log P_{\text{ESM2}}\!\left(x_p \mid x^{\text{wt}}_{-p}\right) - \log P_{\text{ESM2}}\!\left(x^{\text{wt}}_p \mid x^{\text{wt}}_{-p}\right) \right],
```

we parameterize $`m_\theta(x) = \beta_0 + \beta_1 \tilde{z}_{\text{ESM2}}(x)`$ and define the structured composite kernel over $`\phi(x) = [\phi_{\text{add}}(x),\; \phi_{\text{phys}}(x),\; \phi_{\text{ESM2}}(x)]`$:

```math
k_\theta(x, x') = \sigma_{\text{add}}^2 \, \frac{\phi_{\text{add}}(x)^\top \phi_{\text{add}}(x')}{c_{\text{norm}}} + \sigma_{\text{epi}}^2 \, k_{\text{Matérn5/2}}(\phi(x), \phi(x'); \ell) + \sigma_{\text{batch}}^2 \, \mathbb{I}[r(x) = r(x')].
```

### 2.2 Canonical Range-Normalized Global-Epistasis Warping

From the strictly increasing shifted Box-Cox-Tanh base ($`\lambda \in [0, 1.5]`$, $`\delta \in [0.015, 0.5]`$, $`c_k \ge 0`$, $`d_k > 0.1`$),

```math
u(y) = \frac{(y + \delta)^\lambda - 1}{\lambda}, \qquad w_\psi(y) = u(y) + \sum_{k=1}^{K} c_k \tanh\!\Big(d_k \big(u(y) - e_k\big)\Big),
```

we normalize onto $`[0, 1]`$:

```math
\tilde{w}_\psi(y) = \frac{w_\psi(y) - w_\psi(0)}{w_\psi(1) - w_\psi(0)}, \qquad \log \tilde{w}'_\psi(y) = \log w'_\psi(y) - \log\!\big(w_\psi(1) - w_\psi(0)\big),
```

anchoring $`\tilde{w}_\psi(0) = 0`$ and $`\tilde{w}_\psi(1) = 1`$ for all $`\psi`$ while preserving exact change-of-variables Jacobian identifiability.

### 2.3 Unified Warped Tobit Likelihood & Adaptive Background Floor

Partition training data into uncensored $`\mathcal{O} = \{i : c_L < y_i < c_U\}`$, left-censored $`\mathcal{L} = \{i : y_i \le c_L\}`$, and right-censored $`\mathcal{U} = \{i : y_i \ge c_U\}`$ (elevating $`c_L \leftarrow \max(c_L, 0.025)`$ on normalized training targets whenever $`\frac{1}{N}\sum_i \mathbb{I}[y_i \le 0.06] \ge 0.45`$). With $`\tau_L = \tilde{w}_\psi(c_L)`$ and $`\tau_U = \tilde{w}_\psi(c_U)`$:

```math
\ell_i(f_i) = \begin{cases}
-\dfrac{1}{2}\log(2\pi\sigma_n^2) - \dfrac{(\tilde{w}_\psi(y_i) - f_i)^2}{2\sigma_n^2} + \log \tilde{w}'_\psi(y_i), & i \in \mathcal{O}, \\[10pt]
\log \Phi\!\left(\dfrac{\tau_L - f_i}{\sigma_n}\right), & i \in \mathcal{L}, \\[10pt]
\log \Phi\!\left(\dfrac{f_i - \tau_U}{\sigma_n}\right), & i \in \mathcal{U}.
\end{cases}
```

---

## 3. Theoretical Guarantees & Batch Acquisition

* **Theorem 1 (Global Strict Concavity & Exact GP Reduction):** Because $`h(u) := -\frac{d^2}{du^2}\log\Phi(u) = r(u)(u + r(u)) \in (0, 1)`$ for all $`u \in \mathbb{R}`$, the negative Hessian $`-\nabla_f^2 \Psi(f) = K_\theta^{-1} + \operatorname{diag}(W) \succ 0`$ everywhere, guaranteeing a unique global MAP mode $`\hat{f}^*(\eta)`$ and exact reduction to standard GP inference when $`\mathcal{L} = \mathcal{U} = \emptyset`$ and $`\tilde{w}_\psi(y) = y`$.
* **Proposition 1 (One-Step Fixed-Point Implicit Differentiation):** Evaluating a single differentiable Newton step $`f_1(\eta) = m_\theta + K_\theta(b - W_0^{1/2} B_0^{-1} W_0^{1/2} K_\theta b)`$ from $`f_0 = \operatorname{detach}(\hat{f}^*)`$ satisfies $`\partial f_1 / \partial \eta = d\hat{f}^* / d\eta`$ identically, yielding exact reverse-mode gradients of $`\mathcal{L}_{\text{Lap}}(\eta)`$.
* **Proposition 2 (Laplace Continued-Fraction Tail Stabilization):** For $`u < -8`$ ($`t = -u > 8`$), depth-16 continued fractions for $`q(t) = r(-t) - t > 0`$ maintain full `float64` precision across $`u \in [-1000, +1000]`$.
* **Portfolio Latent Batch Acquisition (`GP-BUCB-PE`):** On top-$`M`$ ($`M=1200`$) unseen candidates, slot $`b = 0`$ anchors pure exploitation ($`\beta_0 = 0`$) while slots $`b = 1 \dots B-1`$ apply $`\beta_b = \beta`$ with sequential rank-1 Schur-complement covariance downdates.

---

## 4. Experimental Results (2,848 Closed-Loop Campaigns)

### 4.1 Experiment 1: Combinatorial Multi-Landscape Benchmark (840 Campaigns)

Evaluated across `GB1`, `TrpB4`, `TEV`, `T7`, `TrpB3A`, `TrpB3C` ($`10`$ paired seeds $`\times 14`$ methods, $`N_0 = 32 + 4 \times 32 = 160`$ evaluations):

| Method | Overall Max | Overall Top-10 | Hit $`\ge 80\%`$ | Hit $`\ge 90\%`$ | `GB1` Max / Top-10 | `TrpB4` Max / Top-10 | Diversity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TobitGE-BO (ESM-2)** | 0.6938 | 0.4874 | 50.0% | 35.0% | **0.8649 / 0.7086** | **0.8842 / 0.8017** | 0.612 |
| `StdGP-UCB (ESM-2)` | **0.7338** | **0.4951** | 48.3% | **36.7%** | 0.7514 / 0.6092 | 0.8118 / 0.7324 | 0.560 |
| `ESM2-ZeroShot` | 0.7050 | 0.3998 | **51.7%** | 35.0% | 0.3136 / 0.1960 | 0.8005 / 0.7378 | 0.657 |
| **TobitGE-BO (Seq)** | 0.5638 | **0.4089** | 28.3% | 15.0% | 0.8395 / 0.6544 | 0.8394 / 0.7477 | 0.603 |
| `LogGP-UCB` | 0.5850 | 0.3894 | 33.3% | 16.7% | 0.7680 / 0.6513 | 0.7038 / 0.6042 | 0.543 |
| `RankMLP-UCB` | 0.5669 | 0.3769 | 30.0% | 20.0% | 0.8021 / 0.6483 | 0.7900 / 0.6877 | 0.592 |
| `Boost-Ens-TS` | 0.5620 | 0.3786 | 25.0% | 15.0% | 0.7271 / 0.5962 | 0.8708 / 0.7561 | 0.652 |
| `StdGP-UCB` | 0.5574 | 0.4007 | 25.0% | 10.0% | 0.7779 / 0.6676 | 0.8073 / 0.7213 | 0.522 |
| `TobitGE-TS` | 0.5535 | 0.3557 | 25.0% | 16.7% | 0.7198 / 0.5618 | 0.8412 / 0.6786 | 0.790 |
| `DNN-Ens-TS` | 0.5464 | 0.3890 | 26.7% | 15.0% | 0.7545 / 0.6095 | 0.8488 / 0.7597 | 0.658 |
| `StdGP-TS` | 0.5312 | 0.3569 | 26.7% | 10.0% | 0.7605 / 0.6134 | 0.8274 / 0.7216 | 0.765 |
| `AdaLead` | 0.5133 | 0.3457 | 20.0% | 8.3% | 0.6976 / 0.5525 | 0.8677 / 0.7096 | 0.736 |
| `Tournament-GA` | 0.4079 | 0.1913 | 5.0% | 5.0% | 0.4123 / 0.1909 | 0.5569 / 0.3152 | 0.938 |
| `Random` | 0.3845 | 0.1545 | 10.0% | 6.7% | 0.4006 / 0.1360 | 0.5277 / 0.2204 | **0.950** |

![Multi-Round Trajectories](../results/figures/fig2_main_trajectories.png)
![Overall Benchmark Summary](../results/figures/fig3_overall_summary.png)

### 4.2 Experiment 2: Full-Length Multi-Mutant ProteinGym DMS (360 Campaigns) & Grand 9-Protein Ranking

| Method | `avGFP` (51.7k) Max / Top-10 | `AAV2` (42.3k) Max / Top-10 | `Pab1` (37.7k) Max / Top-10 | DMS Mean Max / Top-10 | **Grand 9-Protein Top-10** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **TobitGE-BO (ESM-2)** | 0.7070 / 0.5795 | 0.7444 / 0.5883 | **0.5950** / 0.4441 | 0.6821 / 0.5373 | **0.5041 (#1)** |
| `StdGP-UCB (ESM-2)` | 0.5666 / 0.4193 | 0.7247 / 0.5442 | 0.5705 / **0.4592** | 0.6206 / 0.4742 | 0.4881 |
| **TobitGE-BO (Seq)** | 0.7307 / 0.5761 | 0.7689 / 0.6013 | 0.5468 / 0.4199 | 0.6821 / 0.5325 | **0.4501 (#1 Non-PLM)** |
| `StdGP-UCB` | 0.5912 / 0.4369 | 0.7131 / 0.5695 | 0.5157 / 0.4074 | 0.6067 / 0.4713 | 0.4242 |
| `Boost-Ens-TS` | 0.7137 / 0.5396 | 0.7077 / 0.5694 | 0.5284 / 0.4231 | 0.6499 / 0.5107 | 0.4226 |
| `LogGP-UCB` | 0.7289 / 0.5039 | 0.6919 / 0.5170 | 0.4945 / 0.3924 | 0.6384 / 0.4711 | 0.4166 |
| `AdaLead` | **0.7400 / 0.5906** | **0.7845 / 0.6423** | 0.5476 / 0.4213 | **0.6907 / 0.5514** | 0.4143 |
| `DNN-Ens-TS` | 0.5880 / 0.4503 | 0.6705 / 0.5302 | 0.5455 / 0.4083 | 0.6013 / 0.4629 | 0.4136 |
| `RankMLP-UCB` | 0.5726 / 0.4461 | 0.6933 / 0.5515 | 0.5409 / 0.4084 | 0.6023 / 0.4687 | 0.4075 |
| `ESM2-ZeroShot` | 0.4763 / 0.3957 | 0.5777 / 0.4675 | 0.4945 / 0.3810 | 0.5162 / 0.4147 | 0.4047 |
| `Tournament-GA` | 0.7339 / 0.5410 | 0.7573 / 0.5858 | 0.5095 / 0.3743 | 0.6669 / 0.5004 | 0.2943 |
| `Random` | 0.6076 / 0.4898 | 0.6558 / 0.5010 | 0.4952 / 0.3725 | 0.5862 / 0.4544 | 0.2544 |

![Full-Length ProteinGym DMS Benchmarks](../results/figures/fig6_proteingym_fulllength.png)

### 4.3 Experiment 3 & 4: Wet-Lab Stress Tests (960 Campaigns) & 9-Stage Ablation (288 Campaigns)

* **Wet-Lab Stress Regimes:** Across `high_lod_0.05`, `ceiling_sat_0.35`, and `wetlab_combined` (LOD + ceiling + 15% heteroscedastic noise + round drift), **TobitGE-BO (ESM-2)** ranks **#1 in Top-10 quality (`0.6712`, `0.6644`, `0.6714`; mean `0.6690`)** and **#1 in overall AUC (`0.6381`)**, outperforming `StdGP-UCB` ($`p = 1.98 \times 10^{-5}`$), `LogGP-UCB` ($`p = 4.23 \times 10^{-8}`$), `DNN-Ens-TS` ($`p = 3.28 \times 10^{-4}`$), and `AdaLead` ($`p = 3.05 \times 10^{-10}`$).
* **9-Stage Component & PLM Ablation:** `1. StdGP` (`0.6098` Max, `15.6%` Hit80) → `4. + Tobit Only` (`0.6438`, `31.3%`) → `5. + Tobit + BoxCox` (`0.6567`) → `7. + Tobit + BoxCox + BUCB (Seq)` (`0.6901` Max, `0.5240` Top-10, `50.0%` Hit80) → **`9. + ESM-2 Prior & Emb (Full)` (`0.7984` Max, `0.5757` Top-10, `0.6084` AUC, `62.5%` Hit80, `43.8%` Hit90)**.

![Wet-Lab Stress Tests](../results/figures/fig4_wetlab_stress_tests.png)
![Ablations and Offline Diagnostics](../results/figures/fig5_ablations_and_offline.png)
![Sensitivity and Complexity](../results/figures/fig7_sensitivity_and_complexity.png)

---

## References

1. Wu, N. C., Dai, L., Olson, C. A., Lloyd-Smith, J. O., & Sun, R. (2016). Adaptation in protein fitness landscapes is facilitated by indirect paths. *eLife*, 5, e16965.
2. Sarkisyan, K. S., Bolotin, D. A., Meer, M. V., Usmanova, D. R., Mishin, A. S., Sharonov, G. V., ... & Kondrashov, F. A. (2016). Local fitness landscape of the green fluorescent protein. *Nature*, 533(7603), 397–401.
3. Otwinowski, J., McCandlish, D. M., & Plotkin, J. B. (2018). Inferring the shape of global epistasis. *Proceedings of the National Academy of Sciences*, 115(32), E7550–E7558.
4. Wu, Z., Kan, S. B. J., Lewis, R. D., Wittmann, B. J., & Arnold, F. H. (2019). Machine learning-assisted directed protein evolution with combinatorial libraries. *Proceedings of the National Academy of Sciences*, 116(18), 8852–8858.
5. Sinai, S., Wang, R., Whatley, A., Slocum, S., Locane, E., & Kelsic, E. D. (2020). AdaLead: A simple and robust adaptive greedy search algorithm for sequence design. *arXiv preprint arXiv:2010.02141*.
6. Bryant, D. H., Bashir, A., Sinai, S., Jain, N. K., Ogden, P. J., Riley, P. F., ... & Kelsic, E. D. (2021). Deep diversification of an AAV capsid protein by machine learning. *Nature Biotechnology*, 39(6), 691–696.
7. Meier, J., Rao, R., Verkuil, R., Liu, J., Sercu, T., & Rives, A. (2021). Language models enable zero-shot prediction of the effects of mutations on protein function. *Advances in Neural Information Processing Systems*, 34, 29287–29303.
8. Lin, Z., Akin, H., Rao, R., Hie, B., Zhu, Z., Lu, W., ... & Rives, A. (2023). Evolutionary-scale prediction of atomic-level protein structure with a language model. *Science*, 379(6637), 1123–1130.
9. Notin, P., Kollasch, A., Ritter, D., Van Niekerk, L., Paul, S., Spinner, H., ... & Marks, D. S. (2023). ProteinGym: Large-scale benchmarks for protein fitness prediction and design. *Advances in Neural Information Processing Systems*, 36.
10. Contal, E., Buffoni, D., Robicquet, A., & Vayatis, N. (2013). Parallel Gaussian process optimization with upper confidence bound and pure exploration. *ECML PKDD*, 225–240.
11. Desautels, T., Krause, A., & Burdick, J. W. (2014). Parallelizing exploration-exploitation tradeoffs in Gaussian process bandit optimization. *Journal of Machine Learning Research*, 15(1), 3873–3923.
12. Li, F.-Z., Yang, J., Johnston, K. E., Gürsoy, E., Yue, Y., & Arnold, F. H. (2024). Evaluation of machine learning-assisted directed evolution across diverse combinatorial landscapes. *bioRxiv* (Zenodo dataset: `10.5281/zenodo.13910506`).
13. Yang, J., Lal, R. G., Bowden, J. C., Astudillo, R., Hameedi, M. A., Kaur, S., Hill, M., Yue, Y., & Arnold, F. H. (2025). Active learning-assisted directed evolution. *Nature Communications*, 16, 714.
14. Wittmann, B. J. (2026). Advances in machine learning for directed evolution: A five-year retrospective. *arXiv preprint arXiv:2609.03046*.
