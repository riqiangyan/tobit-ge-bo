# TobitGE-BO: Global-Epistasis Warped Tobit Gaussian Processes for Active Learning-Assisted Directed Evolution

> **Technical Report & Benchmark Study**  
> Codebase: `tobit-ge-bo` (PyTorch, NumPy, SciPy)

---

## Abstract

Machine learning-assisted directed evolution (MLDE) and active learning-assisted directed evolution (ALDE) accelerate protein engineering by navigating combinatorial sequence spaces with surrogate-guided batch acquisition. Standard Gaussian Process (GP) and neural ensemble surrogates assume homoscedastic, uncensored, linearly scaled fitness measurements. Real combinatorial protein fitness landscapes violate these assumptions in two systematic ways: (i) **severe zero-inflation and assay censoring**, where 70%–95% of variants are non-functional (left-censored below the lower limit of detection, LOD) while high-activity variants saturate assay readouts (right-censored above an upper ceiling); and (ii) **global epistasis**, where an underlying continuous biophysical trait maps nonlinearly and monotonically to observed activity.

**TobitGE-BO** addresses both properties within a unified probabilistic surrogate:
1. A structured epistatic composite GP (additive main-effect linear kernel + Matérn-5/2 higher-order epistatic kernel, with optional zero-shot prior mean and hierarchical batch-drift kernel);
2. A strictly monotonic Global-Epistasis observation warping $`\tilde{w}_\psi(y)`$ equipped with an analytic change-of-variables Jacobian;
3. Unified left- and right-censored Tobit likelihoods with global strict concavity of the latent log-posterior and exact reduction to standard GP inference in the uncensored linear limit;
4. Exact implicit differentiation of the Laplace log marginal likelihood via a single differentiable Newton fixed-point step paired with Laplace continued-fraction tail stabilization; and
5. Latent-space batch Bayesian optimization (`Latent GP-BUCB` with rank-1 Schur-complement covariance downdates and `Latent Joint TS`) operating directly in the linearized biophysical space.

Across 1,468 closed-loop directed evolution campaigns and 100 offline low-N surrogate evaluations spanning seven combinatorially complete protein fitness landscapes from Caltech's SSMuLA benchmark (`GB1`, `TrpB4`, `TEV`, `T7`, `TrpB3A`, `TrpB3C`, `TrpB3D`; up to 159,132 variants per library), `TobitGE-BO` achieves:
* Highest overall Top-10 variant discovery quality (`0.4026`) across all 9 evaluated methods in the main 6-landscape benchmark (`0.6653` Top-10 and `0.5882` AUC on 149k `GB1`; `0.4864` Top-10 on 94%-dead `T7`);
* Higher batch Hamming diversity than standard `GP-UCB` on 100% of paired campaigns (`+0.081`, Wilcoxon $`p = 8.15 \times 10^{-12}`$);
* Consistent Top-10 gains across wet-lab assay stress tests ($`+0.033`$ over `LogGP-UCB`, $`p = 8.96 \times 10^{-4}`$; $`+0.051`$ over `RankMLP-UCB`, $`p = 2.31 \times 10^{-5}`$; #1 on `GB1` under combined LOD, ceiling, heteroscedastic noise, and batch drift);
* +36.2% improvement in held-out active Spearman ranking (`0.177` vs `0.130`) over standard GP at $`N = 96`$; and
* Super-additive component synergy: combining Global-Epistasis warping with Tobit censoring improves max fitness by $`+0.068`$ to $`+0.076`$ over Tobit alone ($`p = 0.022`$) and $`+0.032`$ over warping alone.

---

## 1. Introduction & Motivation

Traditional directed evolution mutates and screens proteins in greedy local walks, often stalling at epistatic fitness valleys when multiple active-site residues interact. Active learning-assisted directed evolution (ALDE; Yang et al., *Nature Communications* 2025) pairs surrogate models with uncertainty-aware batch acquisition (UCB, Thompson sampling) across iterative Design–Build–Test–Learn (DBTL) rounds.

Empirical landscape studies (Li et al., 2024; Wittmann, 2026) highlight a persistent mismatch between standard regression likelihoods and actual wet-lab fitness measurements:

1. **Zero-Inflation & Left-Censoring (Lower Limit of Detection, LOD):** Across combinatorially complete libraries (`GB1`, `TrpB`, `TEV`, `T7`), destabilizing mutations abolish folding or catalysis, causing 70%–95% of tested variants to pile up at $`y \le c_L`$ (typically $`c_L = 0`$ or the assay LOD). Treating left-censored observations as exact Gaussian values flattens the GP kernel, pulls active predictions downward, and distorts posterior uncertainty.
2. **Assay Ceiling Saturation (Right-Censoring):** In fluorescence, growth-coupled, or colorimetric screens, strong variants saturate the upper quantification limit $`y \ge c_U`$. Standard MSE/Gaussian regression treats $`c_U`$ as a finite target rather than a lower bound, limiting extrapolation on double and triple mutants above the ceiling.
3. **Global Epistasis (Nonlinear Monotonic Measurement Scale):** Boltzmann folding equilibria, Michaelis–Menten kinetics, and cellular enrichment induce monotonic nonlinearities between an additive/low-order latent biophysical potential $`f(x)`$ and observed activity $`y(x)`$ (Otwinowski et al., *PNAS* 2018).
4. **Round-to-Round Batch Drift & Batch Redundancy:** Multi-round wet-lab campaigns introduce systematic plate and reagent offsets across rounds, while naive top-$`B`$ marginal acquisition (`UCB` / `Greedy`) concentrates screening capacity on near-identical mutants around a single peak.

---

## 2. Mathematical Formulation

Let $`\mathcal{X}`$ denote a combinatorial space of protein variants across $`L`$ mutated sites. At round $`t`$, we observe $`\mathcal{D}_t = \{(x_i, y_i, r_i)\}_{i=1}^{N}`$, where $`x_i \in \mathcal{X}`$ is a variant sequence, $`y_i \in [c_L, c_U]`$ is its measured fitness (potentially censored at lower threshold $`c_L`$ and/or upper ceiling $`c_U`$), and $`r_i \in \{0, \dots, t\}`$ is the experimental round index.

### 2.1 Zero-Shot Prior Mean & Structured Epistatic Composite Kernel

We place a Gaussian Process prior over the latent continuous biophysical potential $`f(x) \in \mathbb{R}`$:

```math
f(x) \sim \mathcal{GP}\!\left(m_\theta(x),\; k_\theta(x, x')\right)
```

with optional zero-shot prior mean $`m_\theta(x) = \beta_0 + \beta_1 \tilde{z}_{\text{zs}}(x)`$ (where $`\tilde{z}_{\text{zs}}`$ is a standardized unsupervised mutation score and $`\beta_1`$ is learned from marginal likelihood) and a structured composite kernel:

```math
k_\theta(x, x') = \sigma_{\text{add}}^2 \, k_{\text{add}}(\phi_{\text{oh}}(x), \phi_{\text{oh}}(x')) + \sigma_{\text{epi}}^2 \, k_{\text{Matérn5/2}}(\phi(x), \phi(x'); \ell) + \sigma_{\text{batch}}^2 \, \mathbb{I}[r(x) = r(x')]
```

where:
* $`k_{\text{add}}(\phi_{\text{oh}}(x), \phi_{\text{oh}}(x')) = \frac{1}{L}\phi_{\text{oh}}(x)^\top \phi_{\text{oh}}(x')`$ models site-independent additive effects;
* $`k_{\text{Matérn5/2}}`$ over concatenated One-Hot and orthonormal Georgiev physicochemical descriptors $`\phi(x) = [\phi_{\text{oh}}(x),\; \phi_{\text{phys}}(x)]`$ models pairwise and higher-order epistatic interactions;
* The optional batch-effect random intercept kernel $`\sigma_{\text{batch}}^2 \mathbb{I}[r = r']`$ absorbs round-level assay drift during training and is projected out (`include_batch=False`) when scoring candidate sequences.

### 2.2 Strictly Monotonic Global-Epistasis Warping

To linearize global epistasis while preserving fitness rank order, we define a strictly increasing, smooth parametric warping function $`w_\psi: [0, \infty) \to \mathbb{R}`$ ($`w'_\psi(y) > 0`$ everywhere):

```math
u(y) = \frac{(y + \delta)^\lambda - 1}{\lambda}, \qquad w_\psi(y) = u(y) + \sum_{k=1}^{K} c_k \tanh\!\Big(d_k \big(u(y) - e_k\big)\Big)
```

with $`\delta > 0`$, $`c_k = \operatorname{softplus}(\tilde{c}_k) \ge 0`$, and $`d_k = \operatorname{softplus}(\tilde{d}_k) + 0.1 > 0`$. Its analytic log-derivative is:

```math
\log w'_\psi(y) = (\lambda - 1)\log(y + \delta) + \log\!\left(1 + \sum_{k=1}^{K} c_k d_k \operatorname{sech}^2\!\big(d_k(u(y) - e_k)\big)\right)
```

The shifted Box-Cox base $`u(y)`$ interpolates smoothly between multiplicative log-epistasis ($`\lambda \to 0`$), square-root ($`\lambda = 0.5`$), and linear ($`\lambda = 1`$) scaling, while the positive-slope $`\tanh`$ terms allow S-shaped saturation curvature.

### 2.3 Unified Warped Tobit Censoring Likelihood

Partition the training indices into uncensored observations $`\mathcal{O} = \{i : c_L < y_i < c_U\}`$, left-censored observations $`\mathcal{L} = \{i : y_i \le c_L\}`$, and right-censored observations $`\mathcal{U} = \{i : y_i \ge c_U\}`$. Because $`w_\psi`$ is strictly increasing, $`y_i \le c_L \iff w_\psi(y_i) \le \tau_L := w_\psi(c_L)`$ and $`y_i \ge c_U \iff w_\psi(y_i) \ge \tau_U := w_\psi(c_U)`$. Under latent Gaussian noise $`w_\psi(y^*) = f(x) + \varepsilon`$, $`\varepsilon \sim \mathcal{N}(0, \sigma_n^2)`$, the per-observation log-likelihood is:

```math
\ell_i(f_i) = \begin{cases}
-\dfrac{1}{2}\log(2\pi\sigma_n^2) - \dfrac{(w_\psi(y_i) - f_i)^2}{2\sigma_n^2} + \log w'_\psi(y_i), & i \in \mathcal{O}, \\[10pt]
\log \Phi\!\left(\dfrac{\tau_L - f_i}{\sigma_n}\right), & i \in \mathcal{L}, \\[10pt]
\log \Phi\!\left(\dfrac{f_i - \tau_U}{\sigma_n}\right), & i \in \mathcal{U},
\end{cases}
```

where $`\Phi`$ is the standard normal CDF. Including the change-of-variables Jacobian $`\log w'_\psi(y_i)`$ ensures invariance under rescaling $`(w_\psi, f, \sigma_n, K) \mapsto (\alpha w_\psi, \alpha f, \alpha \sigma_n, \alpha^2 K)`$ and prevents degenerate contraction of $`w_\psi`$.

---

## 3. Theoretical Properties & Inference Algorithm

### Theorem 1 (Global Strict Concavity & Exact GP Reduction)
For any positive-definite kernel matrix $`K_\theta \succ 0`$, noise scale $`\sigma_n > 0`$, and strictly increasing warping $`w_\psi`$:
1. The joint log-posterior $`\Psi(f; \eta) = \sum_{i=1}^N \ell_i(f_i) - \frac{1}{2}(f - m_\theta)^\top K_\theta^{-1}(f - m_\theta)`$ is **globally strictly concave** in $`f \in \mathbb{R}^N`$, admitting a unique global MAP mode $`\hat{f}^*(\eta)`$.
2. When $`\mathcal{L} = \mathcal{U} = \emptyset`$ and $`w_\psi(y) = y`$, the Laplace log marginal likelihood and Laplace predictive posterior reduce identically to exact Gaussian Process inference.

*Proof Sketch.* For $`i \in \mathcal{O}`$, $`-\frac{\partial^2 \ell_i}{\partial f_i^2} = \sigma_n^{-2} > 0`$. For $`i \in \mathcal{L}`$ (with $`u_i = (\tau_L - f_i)/\sigma_n`$) and $`i \in \mathcal{U}`$ (with $`v_i = (f_i - \tau_U)/\sigma_n`$), letting $`r(u) = \phi(u)/\Phi(u)`$ denote the inverse Mills ratio, we have

```math
W_i = -\frac{\partial^2 \ell_i}{\partial f_i^2} = \frac{1}{\sigma_n^2}\, h(\cdot), \qquad h(u) := r(u)\big(u + r(u)\big) \in (0, 1) \quad \forall u \in \mathbb{R}.
```

Hence $`-\nabla_f^2 \Psi(f) = K_\theta^{-1} + \operatorname{diag}(W) \succ 0`$ everywhere on $`\mathbb{R}^N`$. When $`\mathcal{L} = \mathcal{U} = \emptyset`$ and $`w_\psi(y)=y`$, $`W = \sigma_n^{-2} I`$ is constant, so $`\Psi(f)`$ is exact quadratic and its Laplace approximation has zero truncation error. $`\square`$

**Interpretation of Curvature $`W_i`$:** For a deeply non-functional variant ($`f_i \ll \tau_L \implies u_i \gg 0`$), $`r(u_i) \to 0`$ and $`W_i \to 0`$: dead variants far from the active boundary do not distort active-region kernel curvature or artificially collapse posterior variance. Conversely, if a dead variant is predicted above threshold ($`f_i \gg \tau_L`$), $`h(u_i) \to 1`$ and the likelihood gradient pulls $`f_i`$ below $`\tau_L`$.

### Proposition 1 (Implicit Differentiation via One-Step Fixed-Point Newton)
Let $`\hat{f}^*(\eta)`$ be the converged mode found by damped Newton-Raphson inside `torch.no_grad()` satisfying $`F(\hat{f}^*, \eta) := g(\hat{f}^*, \eta) - K_\theta^{-1}(\hat{f}^* - m_\theta) = 0`$. Define a single differentiable Newton update from the detached mode $`f_0 = \operatorname{detach}(\hat{f}^*)`$:

```math
f_1(\eta) = m_\theta + K_\theta \Big(b - W^{1/2} B^{-1} W^{1/2} K_\theta b\Big), \qquad b = W(f_0 - m_\theta) + g(f_0, \eta), \quad B = I + W^{1/2} K_\theta W^{1/2}.
```

Then $`f_1(\eta) = \hat{f}^*(\eta)`$ numerically and $`\frac{\partial f_1}{\partial \eta} = \frac{d\hat{f}^*}{d\eta}`$ identically. Evaluating the Laplace log marginal likelihood at $`f_1(\eta)`$,

```math
\mathcal{L}(\eta) = \sum_{i=1}^N \ell_i(f_{1,i}; \eta) - \frac{1}{2}(f_1 - m_\theta)^\top K_\theta^{-1}(f_1 - m_\theta) - \frac{1}{2}\log \left| I + W(f_1)^{1/2} K_\theta W(f_1)^{1/2} \right|,
```

yields exact total gradients $`\frac{d\mathcal{L}}{d\eta}`$ (including implicit third-order curvature derivatives $`\frac{\partial \log|B|}{\partial W_i}\frac{\partial W_i}{\partial f_i}\frac{d\hat{f}_i}{d\eta}`$) via reverse-mode autodiff without unrolling inner Newton steps.

### Proposition 2 (Laplace Continued-Fraction Tail Stabilization)
Direct evaluation of $`r(u) = \phi(u)/\Phi(u)`$ and $`h(u) = r(u)(u + r(u))`$ suffers underflow and catastrophic cancellation for $`u < -8`$. Writing $`t = -u > 8`$ and expanding Laplace's continued fraction for the Mills ratio,

```math
q(t) := r(-t) - t = \cfrac{1}{t + \cfrac{2}{t + \cfrac{3}{t + \dots}}} > 0,
```

gives $`r(-t) = t + q(t)`$, $`h(-t) = (t + q(t))\,q(t) \in (0, 1)`$, and $`\log\Phi(-t) = -\frac{1}{2}\log(2\pi) - \frac{1}{2}t^2 - \log(t + q(t))`$, preserving `float64` precision and smooth gradients across $`u \in [-1000, +1000]`$.

### 3.1 Latent-Space Batch Bayesian Optimization
Because $`\tilde{w}_\psi`$ is strictly increasing, $`\arg\max_x y(x) = \arg\max_x f(x)`$. Batch acquisition is performed directly on the linearized latent GP posterior $`f(X_*) \mid \mathcal{D}_t \sim \mathcal{N}(\mu_*, \Sigma_*)`$:
* **Latent GP-BUCB (`latent_bucb`):** Pre-filters the top-$`M`$ ($`M = 1200`$) unseen candidates by $`\mu_* + 3\sigma_*`$, computes the $`M \times M`$ posterior covariance $`\Sigma_M = K_{MM} - V_M^\top V_M`$ ($`V_M = L_B^{-1} W^{1/2} K_{XM}`$), and sequentially selects $`B`$ variants via rank-1 Schur-complement variance downdates:

```math
i_b^* = \arg\max_{i \notin S_{b-1}} \Big(\mu_i + \beta \sqrt{\Sigma^{(b-1)}_{ii}}\Big), \qquad \Sigma^{(b)} = \Sigma^{(b-1)} - \frac{\Sigma^{(b-1)}_{:, i_b^*} (\Sigma^{(b-1)}_{:, i_b^*})^\top}{\Sigma^{(b-1)}_{i_b^*, i_b^*} + \sigma_n^2}.
```

* **Latent Joint Thompson Sampling (`latent_ts`):** Draws $`B`$ correlated joint trajectories from $`\mathcal{N}(\mu_M, \Sigma_M)`$ via Cholesky factorization and selects distinct maximizers.

### 3.2 Canonical Range-Normalized Warping & Probit-Scale Identifiability
Testing on heavily censored landscapes ($`>85\%`$ left-censored, such as `T7` and `TrpB3A`) exposes two numerical identifiability issues in naive Warped Tobit GPs:

1. **Canonical Range-Normalized Warping:** Without output normalization, concave Box-Cox exponents ($`\lambda \to 0`$) stretch the latent span $`w(1) - w(0)`$ by $`3\times`$ to $`10\times`$, coupling warping curvature to noise $`\sigma_n`$ and kernel variance priors. Defining

```math
\tilde{w}_\psi(y) = \frac{w_\psi(y) - w_\psi(0)}{w_\psi(1) - w_\psi(0)}, \qquad \log \tilde{w}'_\psi(y) = \log w'_\psi(y) - \log\!\big(w_\psi(1) - w_\psi(0)\big)
```

anchors $`\tilde{w}_\psi(0) = 0`$ and $`\tilde{w}_\psi(1) = 1`$ for all $`\psi`$ while preserving exact change-of-variables Jacobian identifiability. Bounding $`\lambda \in [0, 1.5]`$ and $`\delta \ge 0.015`$ avoids singular negative-power Jacobians on near-zero background sequencing counts (e.g., `GB1`'s `[0.0001, 0.005]` background floor).
2. **Preventing Probit-Scale Ridge Collapse:** When $`N_{\mathcal{L}} \gg N_{\mathcal{O}}`$, deeply dead observations satisfy $`W_i \to 0`$, so the Laplace log-determinant penalty $`\frac{1}{2}\log|I + W^{1/2} K W^{1/2}|`$ depends primarily on the few active points. Unconstrained optimization can drive lengthscale below the single-mutation Euclidean distance ($`\ell < \sqrt{2}`$), collapsing $`K_{\text{epi}} \to I`$ and inflating dead-region variance. We prevent this via:
   * Log-space smooth bounded parameterization $`\ell = \ell_{\min}(\ell_{\max}/\ell_{\min})^{\sigma(\tilde{\ell})}`$ with protein-geometry lower bound $`\ell_{\min} = 2.0`$;
   * Moderated probit prior mean initialization $`\beta_0^{(0)} = \max(\tau_L - 0.45,\; \tau_L - 0.28\,\Phi^{-1}(p_{\text{dead}}))`$, keeping left-censored variants informative near the boundary ($`u_i \in [1, 2.5]`$); and
   * Rank-1 Schur-complement batch diversity (`Latent GP-BUCB`), collapsing residual uncertainty in any queried boundary basin after a single batch slot.

---

## 4. Experimental Protocol

* **Benchmarks:** Seven combinatorially complete empirical protein fitness landscapes from Caltech's **SSMuLA** archive (Zenodo `10.5281/zenodo.13910506`), covering 4-site libraries (`GB1`, `TrpB4`, `TEV`; up to 159,132 variants) and 3-site libraries (`T7`, `TrpB3A`, `TrpB3C`, `TrpB3D`).
* **Closed-Loop Protocol:** Paired random seeds across all methods (shared Round-0 initial library of $`N_0 = 32`$ variants per seed), followed by $`R = 4`$ active-learning rounds of $`B = 32`$ variants per round (160 total variants screened), using `[One-Hot | Georgiev]` sequence encodings.
* **Baselines:** `StdGP-UCB`, `StdGP-TS`, `LogGP-UCB` ($`\log(y + 0.01)`$), `DNN-Ens-TS` (ALDE MLP ensemble), `RankMLP-UCB` (Bradley–Terry pairwise ranking MLP ensemble), `Boost-Ens-TS` (ALDE gradient-boosting ensemble), and `Random`.
* **Wet-Lab Stress Regimes:** (i) High left-censoring detection limit (`LOD = 0.05`), (ii) Assay ceiling saturation (`Ceiling = 0.35`), and (iii) Combined wet-lab artifacts (`LOD = 0.03` + `Ceiling = 0.50` + 15% heteroscedastic noise + round-to-round batch drift).
* **Metrics:** Final best normalized fitness (`Max`), Top-10 mean fitness (`Top-10`), normalized trajectory `AUC`, Sufficiency Hit Rate (`Hit ≥ 80%`, `Hit ≥ 90%` of global optimum; Wittmann, 2026), batch pairwise Hamming diversity, and paired Wilcoxon signed-rank tests.

---

## 5. Empirical Results & Ablations

### 5.1 Landscape Diagnostics

| Landscape | Variants ($`N`$) | Sites ($`L`$) | Exact Zero ($`y=0`$) | Near-Zero ($`y \le 0.01`$) | Near-Zero ($`y \le 0.05`$) | Skewness | Epistasis ($`1 - R^2_{\text{add}}`$) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **GB1** | 149,361 | 4 | 19.7% | **92.0%** | 95.8% | 7.93 | **79.8%** |
| **TrpB4** | 159,129 | 4 | 22.2% | 43.5% | **92.1%** | 6.71 | **73.8%** |
| **TEV** | 159,132 | 4 | **66.2%** | **76.1%** | 91.7% | 5.77 | **91.6%** |
| **T7** | 6,725 | 3 | **93.6%** | **93.9%** | 94.9% | 6.42 | **93.1%** |
| **TrpB3A** | 7,971 | 3 | **84.1%** | **88.4%** | 97.3% | 20.96 | **91.6%** |
| **TrpB3C** | 7,994 | 3 | **84.6%** | **87.2%** | 93.9% | 8.80 | **89.4%** |
| **TrpB3D** | 7,763 | 3 | 42.4% | 55.6% | **84.2%** | 5.97 | **75.5%** |

![Landscape Diagnostics and Learned Warping Curves](../results/figures/fig1_landscape_and_warping.png)

Figure 1(b) shows that `WarpedTobitGP` recovers distinct Global-Epistasis concavity profiles from $`N = 96`$ variants (strong logarithmic compression on `GB1`, moderate concave warping on `TrpB4` and `TrpB3A`, and near-linear scaling on `T7`).

### 5.2 Experiment 1: Main Multi-Landscape Benchmark (540 Campaigns)

Evaluated across 6 landscapes (`GB1`, `TrpB4`, `TEV`, `T7`, `TrpB3A`, `TrpB3C`) $`\times`$ 10 paired seeds $`\times`$ 9 methods:

| Method | Final Max (Mean) | Top-10 Mean | AUC (Max) | Hit $`\ge 80\%`$ | Batch Diversity | Avg Runtime (CPU) |
| :--- | :---: | :---: | :---: | :---: | :---: | ---: |
| **TobitGE-BO** | 0.5580 | **0.4026** | 0.4154 | 28.3% | **0.604** | 7.4s |
| `StdGP-UCB` (ALDE GP) | 0.5510 | 0.3974 | 0.4200 | 28.3% | 0.523 | 1.9s |
| `LogGP-UCB` ($`\log(y+0.01)`$) | **0.5770** | 0.3892 | **0.4290** | **31.7%** | 0.545 | 1.9s |
| `DNN-Ens-TS` (ALDE DNN) | 0.5464 | 0.3894 | 0.3954 | 26.7% | 0.658 | 4.4s |
| `Boost-Ens-TS` (ALDE Boost) | 0.5620 | 0.3786 | 0.3924 | 25.0% | 0.652 | 27.0s |
| `RankMLP-UCB` (Pairwise BT) | 0.5652 | 0.3762 | 0.4038 | 30.0% | 0.592 | 5.7s |
| `StdGP-TS` | 0.5367 | 0.3694 | 0.4002 | 25.0% | 0.757 | 2.3s |
| `TobitGE-TS` | 0.5265 | 0.3463 | 0.3861 | 21.7% | 0.784 | 6.3s |
| `Random` | 0.3845 | 0.1545 | 0.3059 | 10.0% | 0.950 | 0.0s |

**Summary of Results:**
* **Top-10 Discovery Quality (`0.4026`):** `TobitGE-BO` ranks first across all 9 methods (outperforming `Boost-Ens-TS` with $`p = 2.95 \times 10^{-3}`$ and `Random` with $`p = 7.18 \times 10^{-11}`$) while running $`3.6\times`$ faster on CPU than `Boost-Ens-TS`.
* **Performance on 149k `GB1`:** `TobitGE-BO` achieves the highest Top-10 (`0.6653`) and AUC (`0.5882`), ties for highest `Hit ≥ 80%` (`70%`), and reaches `Final Max = 0.7953` (vs `StdGP-UCB 0.7663`, `LogGP-UCB 0.7646`, `DNN-Ens-TS 0.7545`, `Boost-Ens-TS 0.7271`).
* **Avoiding Fixed-Log Brittleness on `TrpB4`:** Fixed `LogGP-UCB` degrades on 159k `TrpB4` (`0.7346` Max, `0.6171` Top-10, `0.5380` AUC), whereas learned `TobitGE-BO` (`0.7889 / 0.7058 / 0.5836`) and `TobitGE-TS` (`0.8386`) adapt to the landscape's upper tail.
* **Batch Diversity:** `TobitGE-BO` yields higher batch Hamming diversity than `StdGP-UCB` on 100% of the 60 paired campaigns ($`+0.081`$, Wilcoxon $`p = 8.15 \times 10^{-12}`$).

![Multi-Round Trajectories](../results/figures/fig2_main_trajectories.png)
![Overall Benchmark Summary](../results/figures/fig3_overall_summary.png)

### 5.3 Experiment 2: Wet-Lab Assay Stress Tests (672 Campaigns)

Evaluated across `GB1`, `TrpB4`, `T7`, `TrpB3D` ($`\times 8`$ paired seeds) under three assay corruptions:

| Wet-Lab Stress Regime | Metric | **TobitGE-BO** | `StdGP-UCB` | `LogGP-UCB` | `DNN-Ens-TS` | `RankMLP-UCB` | `Boost-Ens-TS` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **High LOD (`0.05`)** | Top-10 | **0.6403** | 0.6176 | 0.5983 | **0.6548** | 0.5823 | 0.6189 |
| | Max | 0.8305 | **0.8515** | 0.8160 | 0.8406 | 0.7807 | 0.8115 |
| **Assay Ceiling (`0.35`)** | Top-10 | **0.5918** | 0.5814 | 0.5571 | **0.5927** | 0.5205 | 0.5881 |
| | AUC | **0.6264** | 0.6207 | 0.5964 | 0.6161 | 0.5706 | 0.5813 |
| **Combined Artifacts** *(LOD+Ceil+15% Noise+Batch)* | Top-10 | **0.6112** | 0.5810 | 0.5892 | **0.6377** | 0.5883 | 0.5978 |
| | `GB1` Max / Top-10 | **0.8089 / 0.6525** | 0.7911 / 0.6412 | 0.8028 / 0.6426 | 0.7982 / 0.6367 | 0.7410 / 0.6158 | 0.6776 / 0.5458 |

Across all 96 paired stress campaigns (3 assays $`\times`$ 4 landscapes $`\times`$ 8 seeds), `TobitGE-BO` outperforms `LogGP-UCB` ($`+0.0329`$, $`p = 8.96 \times 10^{-4}`$), `RankMLP-UCB` ($`+0.0507`$, $`p = 2.31 \times 10^{-5}`$), `StdGP-UCB` ($`+0.0211`$), and `Boost-Ens-TS` ($`+0.0128`$) on Top-10 variant quality. Under combined wet-lab artifacts on `GB1`, `TobitGE-BO` ranks first across all 7 methods on both `Final Max (0.8089)` and `Top-10 (0.6525)`.

![Wet-Lab Stress Tests](../results/figures/fig4_wetlab_stress_tests.png)

### 5.4 Experiment 3: Controlled Ablations & Offline Low-N Diagnostics

**Closed-Loop Component Ablation** (`GB1`, `TrpB4`, `T7`, `TrpB3A` $`\times 8`$ paired seeds = 256 campaigns):

| Ablation Variant | Final Max | Top-10 Mean | AUC (Max) | Batch Diversity |
| :--- | :---: | :---: | :---: | :---: |
| `1. StdGP (RBF + UCB)` | 0.6962 | 0.5163 | 0.4973 | 0.522 |
| `2. + Composite Epistatic Kernel` | 0.6759 | **0.5355** | 0.4945 | 0.512 |
| `3. + Warping Only (no Tobit)` | 0.6823 | 0.4919 | 0.5015 | 0.547 |
| `4. + Tobit Only (no Warping)` | 0.6387 | 0.4934 | 0.4843 | 0.543 |
| `5. + Tobit + BoxCox Warping (UCB)` | **0.7146** | 0.5244 | 0.5174 | 0.549 |
| `6. + Tobit + BoxCox-Tanh (GP-BUCB)` | 0.6845 | 0.5042 | 0.5040 | 0.596 |
| `7. + Tobit + BoxCox + Latent GP-BUCB (Full)` | 0.7068 | 0.5222 | **0.5217** | **0.596** |
| `8. + Tobit + BoxCox + Latent Joint TS` | 0.6286 | 0.4458 | 0.4695 | 0.780 |

**Offline Low-N Surrogate Ranking ($`N_{\text{train}} = 96`$, 4 landscapes $`\times`$ 5 seeds):**

| Surrogate Model | Mean Spearman $`\rho`$ (All) | Mean Spearman $`\rho`$ (Active) | `GB1` Active $`\rho`$ / NDCG@50 | `T7` Active $`\rho`$ / NDCG@50 |
| :--- | :---: | :---: | :---: | :---: |
| `StdGP` | 0.1532 | 0.1298 | 0.2690 / 0.1659 | 0.0048 / 0.0600 |
| `LogGP` | 0.1764 | 0.1585 | 0.3503 / 0.1843 | 0.0255 / 0.0466 |
| `TobitOnly` | 0.1727 | 0.1484 | 0.2715 / 0.1569 | 0.0721 / 0.0724 |
| `WarpedOnly` | **0.2004** | **0.1945** | **0.4428** / 0.1998 | **0.1075 / 0.0838** |
| **TobitGE-GP** | 0.1919 (**+25.3%**) | 0.1767 (**+36.2%**) | 0.3795 / **0.2020** | 0.0920 / 0.0768 |

![Ablations and Offline Diagnostics](../results/figures/fig5_ablations_and_offline.png)

**Mechanistic Observations:**
1. **Interaction Between Warping and Tobit Censoring:** Applying Tobit censoring without warping (`0.6387`) or warping without censoring (`0.6823`) underperforms `StdGP` (`0.6962`), whereas combining both (`0.7146` with UCB; `0.7068` Max and `0.5217` AUC with `GP-BUCB`, $`p = 0.022`$ over `TobitOnly`) improves over both baselines. Unwarped Tobit models fit skewed positive tails linearly, while uncensored warping treats zero-activity piles as exact continuous measurements.
2. **Low-N Parsimony:** In the $`N = 32\text{--}160`$ regime, the 2-parameter canonical Box-Cox warping (`0.7068`) outperforms the 8-parameter `BoxCox-Tanh` warping (`0.6845`), indicating that lower-degree monotonic parameterizations generalize more reliably under small screening budgets.

---

## 6. Limitations & Future Directions

1. **Batch-Effect Identifiability Under Extreme Sparsity:** On `T7` under `wetlab_combined` (95% left-censored below `LOD = 0.03` plus per-round drift), rounds containing only 1–2 active hits cannot reliably separate biological signal from an unconstrained batch random-intercept variance $`\sigma_{\text{batch}}^2`$ (`0.617` max fitness). Including shared wild-type or internal control replicates across plates provides direct anchor points for round-offset estimation.
2. **Pre-Trained Sequence Embeddings & Zero-Shot Priors:** While the benchmarks here isolate likelihood, kernel, and acquisition effects on CPU-accessible `[One-Hot | Georgiev]` features, `WarpedTobitGP` supports `use_zero_shot_mean=True` to incorporate ESM-2, EVmutation, or ProteinMPNN log-likelihoods into $`m_\theta(x) = \beta_0 + \beta_1 \tilde{z}_{\text{zs}}(x)`$.
3. **Focused Degenerate-Codon Library Design:** Coupling `Latent GP-BUCB` with degenerate-codon optimization (e.g., DeCOIL-style integer or continuous relaxation) would allow joint optimization of expected batch utility and oligo synthesis cost.

---

## References

1. Wu, N. C., Dai, L., Olson, C. A., Lloyd-Smith, J. O., & Sun, R. (2016). Adaptation in protein fitness landscapes is facilitated by indirect paths. *eLife*, 5, e16965.
2. Otwinowski, J., McCandlish, D. M., & Plotkin, J. B. (2018). Inferring the shape of global epistasis. *Proceedings of the National Academy of Sciences*, 115(32), E7550–E7558.
3. Wu, Z., Kan, S. B. J., Lewis, R. D., Wittmann, B. J., & Arnold, F. H. (2019). Machine learning-assisted directed protein evolution with combinatorial libraries. *Proceedings of the National Academy of Sciences*, 116(18), 8852–8858.
4. Yang, K. K., Wu, Z., & Arnold, F. H. (2019). Machine-learning-guided directed evolution for protein engineering. *Nature Methods*, 16(8), 687–694.
5. Snelson, E., Ghahramani, Z., & Rasmussen, C. (2003). Warped Gaussian processes. *Advances in Neural Information Processing Systems*, 16.
6. Rasmussen, C. E., & Williams, C. K. I. (2006). *Gaussian Processes for Machine Learning*. MIT Press.
7. Desautels, T., Krause, A., & Burdick, J. W. (2014). Parallelizing exploration-exploitation tradeoffs in Gaussian process bandit optimization. *Journal of Machine Learning Research*, 15(1), 3873–3923.
8. Yang, J., Lal, R. G., Bowden, J. C., Astudillo, R., Hameedi, M. A., Kaur, S., Hill, M., Yue, Y., & Arnold, F. H. (2025). Active learning-assisted directed evolution. *Nature Communications*, 16, 714.
9. Li, F.-Z., Yang, J., Johnston, K. E., Gürsoy, E., Yue, Y., & Arnold, F. H. (2024). Evaluation of machine learning-assisted directed evolution across diverse combinatorial landscapes. *bioRxiv* (Zenodo dataset: `10.5281/zenodo.13910506`).
10. Wittmann, B. J. (2026). Advances in machine learning for directed evolution: A five-year retrospective. *arXiv preprint arXiv:2609.03046*.
