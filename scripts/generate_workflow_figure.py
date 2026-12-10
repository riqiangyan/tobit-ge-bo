"""Generate publication-grade minimalist schematic (Fig. 1) for TobitGE-BO.

Strictly aligned with Algorithm 1 and Sections III-IV of the manuscript:
  - Panel (a): Offline sequence & ESM-2 (650M) encoding feeding parallel GP prior
               mean m_theta(x) and additive-epistatic composite kernel k_theta(x, x').
  - Panel (b): Exact inverse pair of convex censored wet-lab readouts y = w_psi^{-1}(f)
               clipped to [c_L, c_U] and concave canonical warping w_tilde_psi(y) in [0, 1],
               followed by consistent per-datum Tobit log-likelihood l_i(f_i) (O, L, U)
               and globally concave Laplace MAP + 1-step implicit autodiff.
  - Panel (c): Latent-space GP-BUCB-PE sequential rank-1 Schur covariance downdate.
  - Bottom:    Orthogonal closed-loop DBTL wire feeding measured batch B_r -> updated
               dataset D_r back into surrogate re-fitting (Panel b) without re-running ESM-2.

Outputs:
    results/figures/fig0_workflow_overview.png (300 DPI)
    results/figures/fig0_workflow_overview.pdf (vector)
"""

from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(REPO_ROOT, "results", "figures")
os.makedirs(OUT_DIR, exist_ok=True)


def set_academic_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "stix",
        "axes.edgecolor": "#262626",
        "axes.linewidth": 0.85,
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.dpi": 300,
    })


def draw_box(ax, x, y, w, h, fc="#FFFFFF", ec="#4B5563", lw=0.85, ls="-", r=0.04, zorder=2):
    if r <= 0:
        p = Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder)
    else:
        p = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle=f"round,pad=0.0,rounding_size={r}",
            facecolor=fc,
            edgecolor=ec,
            linewidth=lw,
            linestyle=ls,
            zorder=zorder,
        )
    ax.add_patch(p)
    return p


def draw_arrow(ax, x0, y0, x1, y1, color="#262626", lw=1.1, ls="-", ms=10, zorder=8):
    arr = FancyArrowPatch(
        (x0, y0),
        (x1, y1),
        arrowstyle="-|>,head_length=0.46,head_width=0.25",
        color=color,
        linewidth=lw,
        linestyle=ls,
        mutation_scale=ms,
        shrinkA=0.0,
        shrinkB=0.0,
        zorder=zorder,
    )
    ax.add_patch(arr)
    return arr


def canonical_boxcox(y: np.ndarray, lam: float = 0.25, delta: float = 0.05) -> np.ndarray:
    u = ((y + delta) ** lam - 1.0) / lam
    u0 = (delta ** lam - 1.0) / lam
    u1 = ((1.0 + delta) ** lam - 1.0) / lam
    return (u - u0) / (u1 - u0)


def inv_canonical_boxcox(z: np.ndarray, lam: float = 0.25, delta: float = 0.05) -> np.ndarray:
    u0 = (delta ** lam - 1.0) / lam
    u1 = ((1.0 + delta) ** lam - 1.0) / lam
    u = u0 + z * (u1 - u0)
    base = np.clip(lam * u + 1.0, 1e-9, None)
    return np.clip(base ** (1.0 / lam) - delta, 0.0, 1.2)


def build_workflow_figure():
    set_academic_style()

    # Balanced academic two-column aspect ratio (~2.14 : 1)
    FIG_W, FIG_H = 12.6, 5.88
    fig = plt.figure(figsize=(FIG_W, FIG_H), facecolor="#FFFFFF")

    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, FIG_W)
    ax.set_ylim(0.0, FIG_H)
    ax.axis("off")

    # Restrained academic palette (ink + steel blue + brick red + amber + slate)
    INK = "#1A1A1A"
    SUB = "#4B5563"
    BLUE = "#2B5B84"
    BLUE_LT = "#EDF3F8"
    RED = "#B44133"
    RED_LT = "#FBECE9"
    AMBER = "#B56A14"
    AMBER_LT = "#FDF3E3"
    TEAL = "#256D65"

    def add_inset(x, y, w, h):
        return fig.add_axes([x / FIG_W, y / FIG_H, w / FIG_W, h / FIG_H])

    # =========================================================================
    # Three dashed panel zones (flat white canvas, balanced vertical height)
    # =========================================================================
    y_top = 5.66
    y_bot = 1.26
    h_panel = y_top - y_bot  # 4.40

    p1_x, p1_w = 0.18, 3.12
    p2_x, p2_w = 3.82, 5.18
    p3_x, p3_w = 9.52, 2.90

    for px, pw, label in [
        (p1_x, p1_w, "(a) Multimodal Encoding & GP Prior"),
        (p2_x, p2_w, "(b) Warped Tobit GP Surrogate"),
        (p3_x, p3_w, "(c) Latent Batch Acquisition"),
    ]:
        draw_box(ax, px, y_bot, pw, h_panel, fc="#FFFFFF", ec="#CBD5E1", lw=0.85, ls="--", r=0.06, zorder=1)
        ax.text(px + 0.13, y_top - 0.21, label, fontsize=8.8, fontweight="bold", color=INK, ha="left", va="center", zorder=5)

    # =========================================================================
    # PANEL (a): Offline Sequence Pool -> PARALLEL Prior Mean & Composite Kernel
    # =========================================================================
    # Top box: Candidate sequence pool & WT (precomputed once)
    seq_x, seq_y, seq_w, seq_h = p1_x + 0.14, 4.48, p1_w - 0.28, 0.78
    draw_box(ax, seq_x, seq_y, seq_w, seq_h, fc="#FAFAFA", ec="#6B7280", lw=0.8, r=0.03, zorder=2)
    ax.text(seq_x + 0.10, seq_y + 0.62, r"Pool $\mathcal{X}$ & Wild-Type $x^{\mathrm{wt}}$  (precomputed once)",
            fontsize=7.2, color=INK, ha="left", va="center", zorder=4)

    aas = ["M", "K", "V", "D", "…", "G", "W", "L", "F", "…", "T"]
    mut_pos = {2, 3, 6, 8}
    rx0 = seq_x + 0.11
    for idx, aa in enumerate(aas):
        rx = rx0 + idx * 0.240
        is_m = idx in mut_pos
        draw_box(
            ax, rx, seq_y + 0.10, 0.198, 0.28,
            fc=RED_LT if is_m else "#FFFFFF",
            ec=RED if is_m else "#9CA3AF",
            lw=0.75 if is_m else 0.6, r=0.02, zorder=4,
        )
        ax.text(rx + 0.099, seq_y + 0.24, aa, fontsize=6.9, fontweight="bold" if is_m else "normal",
                color=RED if is_m else INK, ha="center", va="center", zorder=5)

    # Parallel fork bus from Sequence Pool to (1) Prior Mean and (2) Composite Kernel!
    # Both parallel branches merge cleanly INSIDE Panel (a)'s right edge before exiting.
    m_x, m_y, m_w, m_h = p1_x + 0.30, 3.00, p1_w - 0.56, 1.18
    k_x, k_y, k_w, k_h = p1_x + 0.30, 1.44, p1_w - 0.56, 1.24

    x_rail = p1_x + 0.16
    y_m_mid = m_y + m_h / 2.0
    y_k_mid = k_y + k_h / 2.0
    ax.plot([x_rail, x_rail], [seq_y, y_k_mid], color=INK, lw=0.95, zorder=3)
    draw_arrow(ax, x_rail, y_m_mid, m_x - 0.02, y_m_mid, color=INK, lw=0.95, ms=8.5)
    draw_arrow(ax, x_rail, y_k_mid, k_x - 0.02, y_k_mid, color=INK, lw=0.95, ms=8.5)

    # Box 1: ESM-2 Prior Mean (parallel branch 1)
    draw_box(ax, m_x, m_y, m_w, m_h, fc="#FFFFFF", ec="#4B5563", lw=0.85, r=0.03, zorder=2)
    ax.text(m_x + 0.09, m_y + 1.00, "ESM-2 (650M) Prior Mean",
            fontsize=7.6, fontweight="bold", color=BLUE, ha="left", va="center", zorder=4)
    ax.text(m_x + m_w / 2.0, m_y + 0.62,
            r"$z_{\mathrm{ESM2}}(x) = \sum_{p \in \mathcal{M}(x)} \log\frac{P(x_p \mid x^{\mathrm{wt}}_{-p})}{P(x^{\mathrm{wt}}_p \mid x^{\mathrm{wt}}_{-p})}$",
            fontsize=7.9, color=INK, ha="center", va="center", zorder=4)
    ax.text(m_x + m_w / 2.0, m_y + 0.20,
            r"$m_\theta(x) = \beta_0 + \beta_1\,\tilde{z}_{\mathrm{ESM2}}(x)$",
            fontsize=8.2, color=INK, ha="center", va="center", zorder=4)

    # Box 2: Additive-Epistatic Composite Kernel (parallel branch 2)
    draw_box(ax, k_x, k_y, k_w, k_h, fc="#FFFFFF", ec="#4B5563", lw=0.85, r=0.03, zorder=2)
    ax.text(k_x + 0.09, k_y + 1.05, "Epistatic Composite Kernel",
            fontsize=7.6, fontweight="bold", color=BLUE, ha="left", va="center", zorder=4)
    ax.text(k_x + k_w / 2.0, k_y + 0.76,
            r"$\phi(x) = [\phi_{\mathrm{add}},\;\phi_{\mathrm{phys}},\;\phi_{\mathrm{ESM2}}]$",
            fontsize=7.8, color=SUB, ha="center", va="center", zorder=4)
    ax.text(k_x + k_w / 2.0, k_y + 0.44,
            r"$k_\theta = \sigma_{\mathrm{add}}^2 k_{\mathrm{add}} + \sigma_{\mathrm{epi}}^2 k_{\mathrm{M5/2}} + \sigma_{\mathrm{batch}}^2\,\mathbb{I}[r\!=\!r']$",
            fontsize=7.3, color=INK, ha="center", va="center", zorder=4)
    ax.text(k_x + k_w / 2.0, k_y + 0.16,
            r"Lengthscale bound $\ell \geq \ell_{\min} = 2.0$",
            fontsize=6.9, color=SUB, ha="center", va="center", zorder=4)

    # Merge parallel outputs cleanly INSIDE Panel (a) -> single GP Prior arrow across gap into Panel (b)
    x_merge = p1_x + p1_w - 0.11
    y_ab = 2.86
    ax.plot([m_x + m_w, x_merge], [y_m_mid, y_m_mid], color=INK, lw=0.95, zorder=3)
    ax.plot([k_x + k_w, x_merge], [y_k_mid, y_k_mid], color=INK, lw=0.95, zorder=3)
    ax.plot([x_merge, x_merge], [y_k_mid, y_m_mid], color=INK, lw=0.95, zorder=3)
    draw_arrow(ax, x_merge, y_ab, p2_x - 0.03, y_ab, color=INK, lw=1.2, ms=10.5)
    mid_ab = 0.5 * (p1_x + p1_w + p2_x)
    ax.text(mid_ab, y_ab + 0.14, "GP Prior", fontsize=7.2, fontweight="bold", color=INK, ha="center", va="bottom")
    ax.text(mid_ab, y_ab - 0.14, r"$(m_\theta, K_\theta)$", fontsize=7.6, color=SUB, ha="center", va="top")

    # =========================================================================
    # PANEL (b): Mathematically Consistent Censored Readouts <-> Canonical Warping
    # =========================================================================
    # Both inset plots are cleanly proportioned (~1.85 x 1.62 -> near square!)
    c_L, c_U = 0.10, 0.72
    lam_demo, del_demo = 0.24, 0.05
    tau_L = float(canonical_boxcox(np.array([c_L]), lam_demo, del_demo)[0])
    tau_U = float(canonical_boxcox(np.array([c_U]), lam_demo, del_demo)[0])

    # --- Inset 1: Censored Observations y = clip(w_tilde^{-1}(f), c_L, c_U) ---
    ax_obs = add_inset(p2_x + 0.48, 3.48, 1.82, 1.62)
    rng = np.random.default_rng(11)
    fg = np.linspace(-0.25, 1.15, 240)
    # Exact convex inverse of canonical Box-Cox mapping latent f -> raw fitness y
    y_true = np.where(fg <= 0.0, 0.0, inv_canonical_boxcox(np.clip(fg, 0.0, 1.15), lam_demo, del_demo))
    y_clip = np.clip(y_true, c_L, c_U)

    ax_obs.axhspan(-0.02, c_L, color=RED_LT, alpha=0.95, zorder=1)
    ax_obs.axhspan(c_U, 1.05, color=AMBER_LT, alpha=0.95, zorder=1)
    ax_obs.axhline(c_L, color=RED, ls="--", lw=0.85, zorder=3)
    ax_obs.axhline(c_U, color=AMBER, ls="--", lw=0.85, zorder=3)
    ax_obs.plot(fg, y_true, color="#9CA3AF", ls=":", lw=1.0, zorder=2)
    ax_obs.plot(fg, y_clip, color=INK, lw=1.2, zorder=3)

    # Sample consistent observations along the exact convex curve + latent noise
    f_L = np.linspace(-0.18, tau_L - 0.05, 8)
    f_O = np.linspace(tau_L + 0.05, tau_U - 0.04, 8)
    f_U = np.linspace(tau_U + 0.06, 1.08, 4)
    y_O = np.clip(inv_canonical_boxcox(f_O + rng.normal(0, 0.025, len(f_O)), lam_demo, del_demo), c_L + 0.03, c_U - 0.03)

    ax_obs.scatter(f_L, np.full(len(f_L), c_L * 0.45), s=13, color=RED, zorder=5)
    ax_obs.scatter(f_O, y_O, s=15, color=BLUE, edgecolor="#FFFFFF", lw=0.35, zorder=6)
    ax_obs.scatter(f_U, np.full(len(f_U), c_U + 0.045), s=15, color=AMBER, marker="^", zorder=5)

    ax_obs.text(-0.20, 0.85, r"Ceiling $\mathcal{U}$ ($y\!\geq\!c_U$)", fontsize=6.5, color=AMBER)
    ax_obs.text(-0.20, 0.16, r"Dead $\mathcal{L}$ ($y\!\leq\!c_L$)", fontsize=6.5, color=RED)
    ax_obs.text(0.18, 0.43, r"Active $\mathcal{O}$", fontsize=6.7, color=BLUE)

    ax_obs.set_xlim(-0.25, 1.15)
    ax_obs.set_ylim(-0.02, 1.05)
    ax_obs.set_xticks([])
    ax_obs.set_yticks([c_L, c_U])
    ax_obs.set_yticklabels([r"$c_L$", r"$c_U$"], fontsize=7.3)
    ax_obs.set_xlabel(r"Latent potential $f(x)$", fontsize=7.2, labelpad=2.5, color=INK)
    ax_obs.set_ylabel(r"Observed $y$", fontsize=7.2, labelpad=1.5, color=INK)
    ax_obs.set_title("Censored Assay Readouts", fontsize=7.7, color=INK, pad=4.0)
    ax_obs.spines["top"].set_visible(False)
    ax_obs.spines["right"].set_visible(False)

    # Transformation arrow Plot 1 -> Plot 2
    draw_arrow(ax, p2_x + 2.38, 4.29, p2_x + 2.86, 4.29, color=RED, lw=1.25, ms=10)
    ax.text(p2_x + 2.62, 4.41, r"$\tilde{w}_\psi(y)$", fontsize=8.8, color=RED, ha="center", va="bottom")
    ax.text(p2_x + 2.62, 4.16, "Linearize", fontsize=6.6, color=SUB, ha="center", va="top")

    # --- Inset 2: Exact Matching Canonical Box-Cox Warping (near-square!) ---
    ax_w = add_inset(p2_x + 3.24, 3.48, 1.72, 1.62)
    yg = np.linspace(0.0, 1.0, 200)
    w1 = canonical_boxcox(yg, lam_demo, del_demo)
    w2 = canonical_boxcox(yg, 0.56, 0.10)

    ax_w.plot([0, 1], [0, 1], color="#9CA3AF", ls="--", lw=0.85)
    ax_w.plot(yg, w2, color=AMBER, lw=1.0, alpha=0.82)
    ax_w.plot(yg, w1, color=RED, lw=1.7)

    ax_w.plot([c_L, c_L], [0, tau_L], color=RED, ls=":", lw=0.85)
    ax_w.plot([0, c_L], [tau_L, tau_L], color=RED, ls=":", lw=0.85)
    ax_w.scatter([c_L], [tau_L], s=15, color=RED, zorder=6)

    ax_w.plot([c_U, c_U], [0, tau_U], color=AMBER, ls=":", lw=0.85)
    ax_w.plot([0, c_U], [tau_U, tau_U], color=AMBER, ls=":", lw=0.85)
    ax_w.scatter([c_U], [tau_U], s=15, color=AMBER, marker="^", zorder=6)
    ax_w.scatter([0, 1], [0, 1], s=15, color=INK, zorder=7)

    ax_w.text(0.42, 0.34, "Identity", fontsize=6.4, color="#6B7280", rotation=40)
    ax_w.text(0.18, 0.08, r"$\tilde{w}_\psi:[0,1]\!\to\![0,1]$", fontsize=6.5, color=RED, zorder=8,
              bbox=dict(boxstyle="square,pad=0.12", facecolor="#FFFFFF", edgecolor="none", alpha=0.92))

    ax_w.set_xlim(-0.03, 1.05)
    ax_w.set_ylim(-0.03, 1.06)
    ax_w.set_xticks([0, c_L, c_U, 1])
    ax_w.set_xticklabels(["0", r"$c_L$", r"$c_U$", "1"], fontsize=6.9)
    ax_w.set_yticks([0, tau_L, tau_U, 1])
    ax_w.set_yticklabels(["0", r"$\tau_L$", r"$\tau_U$", "1"], fontsize=6.9)
    ax_w.set_xlabel(r"Normalized $y$", fontsize=7.2, labelpad=2.5, color=INK)
    ax_w.set_ylabel(r"$\tilde{w}_\psi(y)$", fontsize=7.3, labelpad=1.0, color=INK)
    ax_w.set_title("Canonical Global-Epistasis Map", fontsize=7.7, color=INK, pad=4.0)
    ax_w.spines["top"].set_visible(False)
    ax_w.spines["right"].set_visible(False)

    # Causal DAG arrows: BOTH top plots (raw censored y & warping w_tilde_psi) feed into Tobit Log-Likelihood,
    # which then feeds horizontally into Laplace MAP & Implicit Autodiff!
    lk_x, lk_y, lk_w, lk_h = p2_x + 0.14, 1.44, 2.38, 1.40
    lp_x, lp_y, lp_w, lp_h = lk_x + lk_w + 0.16, 1.44, 2.36, 1.40

    y_bus = 3.04
    x_obs_c = p2_x + 1.39
    x_w_c = p2_x + 4.10
    x_lk_c = lk_x + lk_w / 2.0
    ax.plot([x_obs_c, x_obs_c], [3.14, y_bus], color=INK, lw=0.9, zorder=3)
    ax.plot([x_w_c, x_w_c], [3.14, y_bus], color=INK, lw=0.9, zorder=3)
    ax.plot([x_obs_c, x_w_c], [y_bus, y_bus], color=INK, lw=0.9, zorder=3)
    draw_arrow(ax, x_lk_c, y_bus, x_lk_c, lk_y + lk_h + 0.02, color=INK, lw=0.95, ms=9)

    # Bottom-left box: Mathematically Consistent Per-Datum Log-Likelihood l_i(f_i)
    draw_box(ax, lk_x, lk_y, lk_w, lk_h, fc="#FFFFFF", ec="#4B5563", lw=0.85, r=0.03, zorder=2)
    ax.text(lk_x + 0.10, lk_y + 1.22, r"Tobit Log-Likelihood $\ell_i(f_i)$",
            fontsize=7.6, fontweight="bold", color=RED, ha="left", va="center", zorder=4)
    ax.text(lk_x + 0.10, lk_y + 0.90,
            r"$\mathcal{O}:\;\log\mathcal{N}(\tilde{w}_\psi(y_i)\mid f_i,\sigma_n^2) + \log\tilde{w}'_\psi(y_i)$",
            fontsize=7.0, color=BLUE, ha="left", va="center", zorder=4)
    ax.text(lk_x + 0.10, lk_y + 0.57,
            r"$\mathcal{L}:\;\log\Phi((\tau_L-f_i)/\sigma_n)$  (adaptive $c_L$)",
            fontsize=7.2, color=RED, ha="left", va="center", zorder=4)
    ax.text(lk_x + 0.10, lk_y + 0.25,
            r"$\mathcal{U}:\;\log\Phi((f_i-\tau_U)/\sigma_n)$  (ceiling $c_U$)",
            fontsize=7.2, color=AMBER, ha="left", va="center", zorder=4)

    # Arrow Likelihood -> Laplace Inference
    draw_arrow(ax, lk_x + lk_w + 0.01, lk_y + lk_h / 2.0, lp_x - 0.02, lp_y + lp_h / 2.0, color=INK, lw=0.95, ms=8.5)

    # Bottom-right box: Concave Laplace MAP & Implicit Autodiff
    draw_box(ax, lp_x, lp_y, lp_w, lp_h, fc="#FFFFFF", ec="#4B5563", lw=0.85, r=0.03, zorder=2)
    ax.text(lp_x + 0.10, lp_y + 1.22, "Laplace MAP & Implicit Autodiff",
            fontsize=7.6, fontweight="bold", color=RED, ha="left", va="center", zorder=4)
    ax.text(lp_x + 0.10, lp_y + 0.92,
            r"Concave: $-\nabla^2\Psi = K_\theta^{-1} + W \succ 0$",
            fontsize=7.3, color=INK, ha="left", va="center", zorder=4)
    ax.text(lp_x + 0.10, lp_y + 0.65,
            r"Damped Newton (7–9 steps) + CF tails",
            fontsize=7.1, color=INK, ha="left", va="center", zorder=4)
    ax.text(lp_x + 0.10, lp_y + 0.39,
            r"1-step implicit grad: $\partial f_1/\partial\eta = d\hat{f}^*/d\eta$",
            fontsize=7.3, color=INK, ha="left", va="center", zorder=4)
    ax.text(lp_x + 0.10, lp_y + 0.14,
            r"Batch drift $\sigma_{\mathrm{batch}}^2$ projected out at test",
            fontsize=6.9, color=SUB, ha="left", va="center", zorder=4)

    # Connector (b) -> (c)
    draw_arrow(ax, p2_x + p2_w + 0.03, y_ab, p3_x - 0.03, y_ab, color=INK, lw=1.2, ms=10.5)
    mid_bc = 0.5 * (p2_x + p2_w + p3_x)
    ax.text(mid_bc, y_ab + 0.14, "Latent", fontsize=7.2, fontweight="bold", color=INK, ha="center", va="bottom")
    ax.text(mid_bc, y_ab - 0.14, r"$(\mu_*, \Sigma_*)$", fontsize=7.6, color=SUB, ha="center", va="top")

    # =========================================================================
    # PANEL (c): Latent Batch Acquisition (GP-BUCB-PE)
    # =========================================================================
    ax_acq = add_inset(p3_x + 0.38, 3.48, 2.36, 1.62)
    xg = np.linspace(0.0, 10.0, 240)
    mu = (
        0.55 * np.exp(-0.5 * ((xg - 2.4) / 1.00) ** 2)
        + 0.42 * np.exp(-0.5 * ((xg - 7.3) / 1.30) ** 2)
        + 0.18 * np.exp(-0.5 * ((xg - 5.0) / 0.80) ** 2)
    )
    sig0 = 0.23 + 0.09 * np.sin(0.9 * xg) ** 2 + 0.08 * np.exp(-0.5 * ((xg - 7.6) / 1.2) ** 2)
    i0 = int(np.argmax(mu))

    K_full = (sig0[:, None] * sig0[None, :]) * np.exp(-0.5 * ((xg[:, None] - xg[None, :]) / 0.82) ** 2)
    sn2 = 0.015

    c0 = K_full[:, i0]
    K1 = K_full - np.outer(c0, c0) / (K_full[i0, i0] + sn2)
    sig1 = np.sqrt(np.clip(np.diag(K1), 1e-6, None))
    i1 = int(np.argmax(mu + 1.8 * sig1))

    c1 = K1[:, i1]
    K2 = K1 - np.outer(c1, c1) / (K1[i1, i1] + sn2)
    sig2 = np.sqrt(np.clip(np.diag(K2), 1e-6, None))
    i2 = int(np.argmax(mu + 1.8 * sig2))

    ax_acq.fill_between(xg, mu - 1.45 * sig0, mu + 1.45 * sig0, color=BLUE_LT, alpha=0.95, label=r"Initial $\pm\beta\sigma^{(0)}$")
    ax_acq.fill_between(xg, mu - 1.45 * sig2, mu + 1.45 * sig2, color=BLUE, alpha=0.22, label="Post-downdate")
    ax_acq.plot(xg, mu + 1.45 * sig0, color="#93B4CF", ls="--", lw=0.75)
    ax_acq.plot(xg, mu, color=BLUE, lw=1.45)

    ax_acq.scatter([xg[i0]], [mu[i0]], s=46, marker="*", color=RED, edgecolor="#FFFFFF", lw=0.3, zorder=8)
    ax_acq.scatter([xg[i1], xg[i2]], [mu[i1] + 1.45 * sig1[i1], mu[i2] + 1.45 * sig2[i2]],
                   s=22, color=AMBER, edgecolor="#FFFFFF", lw=0.35, zorder=8)

    ax_acq.annotate(r"$b=0$ ($\beta_0=0$)", xy=(xg[i0], mu[i0] + 0.03), xytext=(0.25, 0.98),
                    fontsize=6.5, color=RED,
                    arrowprops=dict(arrowstyle="->", color=RED, lw=0.75, shrinkA=0, shrinkB=2))
    ax_acq.annotate(r"$b=1\ldots B\!-\!1$", xy=(xg[i1] - 0.1, mu[i1] + 1.45 * sig1[i1]), xytext=(4.25, 0.98),
                    fontsize=6.5, color=AMBER,
                    arrowprops=dict(arrowstyle="->", color=AMBER, lw=0.75, shrinkA=0, shrinkB=2))

    ax_acq.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", framealpha=0.88, edgecolor="none",
                  fontsize=5.9, handlelength=1.1, borderpad=0.22, labelspacing=0.18)
    ax_acq.set_xlim(0.0, 10.0)
    ax_acq.set_ylim(-0.34, 1.25)
    ax_acq.set_xticks([])
    ax_acq.set_yticks([])
    ax_acq.set_xlabel(r"Unseen $\mathcal{U}_{r-1}=\mathcal{X}\setminus\mathcal{D}_{r-1}$", fontsize=7.1, labelpad=2.5, color=INK)
    ax_acq.set_ylabel(r"Latent $f(x)$", fontsize=7.1, labelpad=1.5, color=INK)
    ax_acq.set_title("GP-BUCB-PE Variance Downdate", fontsize=7.6, color=INK, pad=4.0)
    ax_acq.spines["top"].set_visible(False)
    ax_acq.spines["right"].set_visible(False)

    ac_x, ac_y, ac_w, ac_h = p3_x + 0.14, 1.44, p3_w - 0.28, 1.40
    draw_arrow(ax, p3_x + p3_w / 2.0, 3.10, p3_x + p3_w / 2.0, ac_y + ac_h + 0.02, color=INK, lw=0.95, ms=9)

    draw_box(ax, ac_x, ac_y, ac_w, ac_h, fc="#FFFFFF", ec="#4B5563", lw=0.85, r=0.03, zorder=2)
    ax.text(ac_x + 0.10, ac_y + 1.22, "Rank-1 Schur Batching",
            fontsize=7.6, fontweight="bold", color=TEAL, ha="left", va="center", zorder=4)
    ax.text(ac_x + ac_w / 2.0, ac_y + 0.90,
            r"$i^*_b = \arg\max_i\left(\mu_i + \beta_b\sqrt{\Sigma^{(b)}_{ii}}\right)$",
            fontsize=7.6, color=INK, ha="center", va="center", zorder=4)
    ax.text(ac_x + ac_w / 2.0, ac_y + 0.49,
            r"$\Sigma^{(b+1)} = \Sigma^{(b)} - \frac{\Sigma^{(b)}_{:,i^*_b}(\Sigma^{(b)}_{:,i^*_b})^\top}{\Sigma^{(b)}_{i^*_b,i^*_b} + \sigma_n^2}$",
            fontsize=8.3, color=INK, ha="center", va="center", zorder=4)
    ax.text(ac_x + ac_w / 2.0, ac_y + 0.14,
            r"Monotonic $\tilde{w}_\psi \Rightarrow \arg\max_x\, f = \arg\max_x\, y_{\mathrm{true}}$",
            fontsize=6.5, color=SUB, ha="center", va="center", zorder=4)

    # =========================================================================
    # BOTTOM: Accurate Orthogonal Closed-Loop DBTL Feedback into Panel (b)
    # (ESM-2 features in Panel (a) are precomputed once; loop updates D_r & refits GP!)
    # =========================================================================
    y_wire = 0.56
    x_c_out = p3_x + p3_w / 2.0
    x_b_in = p2_x + p2_w / 2.0

    # Wet-Lab Assay box & Dataset Update box cleanly balanced underneath Panels (b)-(c)
    wl_w, wl_h = 3.68, 0.64
    wl_x, wl_y = 6.52, y_wire - wl_h / 2.0
    draw_box(ax, wl_x, wl_y, wl_w, wl_h, fc="#FAFAFA", ec=INK, lw=0.95, r=0.03, zorder=4)
    ax.text(wl_x + wl_w / 2.0, wl_y + 0.43, "Wet-Lab Functional Screening Assay",
            fontsize=7.9, fontweight="bold", color=INK, ha="center", va="center", zorder=5)
    ax.text(wl_x + wl_w / 2.0, wl_y + 0.17, "LOD censoring, ceiling saturation, noise & plate drift",
            fontsize=6.8, color=SUB, ha="center", va="center", zorder=5)

    ds_w, ds_h = 3.12, 0.64
    ds_x, ds_y = 2.66, y_wire - ds_h / 2.0
    draw_box(ax, ds_x, ds_y, ds_w, ds_h, fc="#FAFAFA", ec=INK, lw=0.95, r=0.03, zorder=4)
    ax.text(ds_x + ds_w / 2.0, ds_y + 0.43, r"Update Library $\mathcal{D}_r \leftarrow \mathcal{D}_{r-1} \cup \mathcal{B}_r$",
            fontsize=7.9, fontweight="bold", color=INK, ha="center", va="center", zorder=5)
    ax.text(ds_x + ds_w / 2.0, ds_y + 0.17, r"Censored observations $\{(x_i, y_i, r_i)\}$, $y_i \in [c_L, c_U]$",
            fontsize=6.8, color=SUB, ha="center", va="center", zorder=5)

    # Wire 1: Panel (c) bottom -> right side of Wet-Lab Assay
    ax.plot([x_c_out, x_c_out], [y_bot, y_wire], color=INK, lw=1.15, zorder=3)
    draw_arrow(ax, x_c_out, y_wire, wl_x + wl_w + 0.03, y_wire, color=INK, lw=1.15, ms=10)
    ax.text(x_c_out - 0.14, 1.04, r"Query batch $\mathcal{B}_r$ ($|\mathcal{B}_r|=B$)",
            fontsize=7.2, color=INK, ha="right", va="center")

    # Wire 2: Wet-Lab Assay -> Dataset Update
    draw_arrow(ax, wl_x, y_wire, ds_x + ds_w + 0.03, y_wire, color=INK, lw=1.15, ms=10)
    ax.text(0.5 * (wl_x + ds_x + ds_w), y_wire + 0.12, r"$(x_i, y_i, r_i)$",
            fontsize=7.2, color=INK, ha="center", va="bottom")

    # Wire 3: Dataset Update -> UP directly into Panel (b) (Refit Warped Tobit GP on D_r)
    x_refit = p2_x + 1.18
    draw_arrow(ax, x_refit, ds_y + ds_h, x_refit, y_bot - 0.03, color=RED, lw=1.2, ms=10.5)
    ax.text(x_refit + 0.12, 1.05, r"Refit surrogate on $\mathcal{D}_r$ (Round $r \leftarrow r+1$)",
            fontsize=7.2, fontweight="bold", color=RED, ha="left", va="center")

    png_path = os.path.join(OUT_DIR, "fig0_workflow_overview.png")
    pdf_path = os.path.join(OUT_DIR, "fig0_workflow_overview.pdf")
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.05, facecolor="#FFFFFF")
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.05, facecolor="#FFFFFF")
    plt.close(fig)
    print(f"Saved: {png_path} ({os.path.getsize(png_path):,} bytes)")
    print(f"Saved: {pdf_path} ({os.path.getsize(pdf_path):,} bytes)")


if __name__ == "__main__":
    build_workflow_figure()
