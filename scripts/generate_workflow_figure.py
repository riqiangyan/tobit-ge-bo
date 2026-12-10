"""Generate minimalist publication-grade schematic (Fig. 1) for TobitGE-BO.

Designed in clean vector academic style (flat white canvas, hairline strokes,
STIX math typography, restrained steel-blue / brick-red palette, orthogonal
closed-loop feedback routing) matching IEEE TEVC / Nature / NeurIPS standards.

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
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.dpi": 300,
    })


def draw_box(ax, x, y, w, h, fc="#FFFFFF", ec="#262626", lw=0.85, ls="-", r=0.05, zorder=2):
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
        arrowstyle="-|>,head_length=0.45,head_width=0.24",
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


def build_workflow_figure():
    set_academic_style()

    FIG_W, FIG_H = 13.8, 4.75
    fig = plt.figure(figsize=(FIG_W, FIG_H), facecolor="#FFFFFF")

    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, FIG_W)
    ax.set_ylim(0.0, FIG_H)
    ax.axis("off")

    # Restrained academic palette (ink + muted steel blue + brick red + slate)
    INK = "#1A1A1A"
    SUB = "#4B5563"
    RULE = "#CBD5E1"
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
    # Three subtle dashed panel zones (flat white, zero pastel cards)
    # =========================================================================
    y_top = 4.52
    y_bot = 1.08
    h_panel = y_top - y_bot

    p1_x, p1_w = 0.18, 3.22
    p2_x, p2_w = 3.92, 5.66
    p3_x, p3_w = 10.10, 3.52

    for px, pw, label in [
        (p1_x, p1_w, "(a) Multimodal Encoding & GP Prior"),
        (p2_x, p2_w, "(b) Warped Tobit GP Surrogate"),
        (p3_x, p3_w, "(c) Latent Batch Acquisition (GP-BUCB-PE)"),
    ]:
        draw_box(ax, px, y_bot, pw, h_panel, fc="#FFFFFF", ec="#D1D5DB", lw=0.85, ls="--", r=0.06, zorder=1)
        ax.text(px + 0.12, y_top - 0.19, label, fontsize=8.8, fontweight="bold", color=INK, ha="left", va="center", zorder=5)

    # =========================================================================
    # PANEL (a): Sequence Pool -> ESM-2 Prior Mean & Composite Kernel
    # =========================================================================
    # Sequence diagram
    seq_x, seq_y, seq_w, seq_h = p1_x + 0.14, 3.52, p1_w - 0.28, 0.62
    draw_box(ax, seq_x, seq_y, seq_w, seq_h, fc="#FAFAFA", ec="#9CA3AF", lw=0.75, r=0.04, zorder=2)
    ax.text(seq_x + 0.10, seq_y + 0.47, r"Variant $x \in \mathcal{X}$  (relative to wild-type $x^{\mathrm{wt}}$)",
            fontsize=7.3, color=INK, ha="left", va="center", zorder=4)

    # Minimalist residue blocks
    aas = ["M", "K", "V", "D", "…", "G", "W", "L", "F", "…", "T"]
    mut_pos = {2, 3, 6, 8}
    rx_start = seq_x + 0.12
    for idx, aa in enumerate(aas):
        rx = rx_start + idx * 0.248
        is_m = idx in mut_pos
        draw_box(
            ax,
            rx,
            seq_y + 0.08,
            0.205,
            0.22,
            fc=RED_LT if is_m else "#FFFFFF",
            ec=RED if is_m else "#9CA3AF",
            lw=0.75 if is_m else 0.6,
            r=0.02,
            zorder=4,
        )
        ax.text(rx + 0.102, seq_y + 0.19, aa, fontsize=6.8, fontweight="bold" if is_m else "normal",
                color=RED if is_m else INK, ha="center", va="center", zorder=5)

    # Two clean arrows splitting down into Prior Mean & Composite Kernel
    cx_a = p1_x + p1_w / 2.0
    draw_arrow(ax, cx_a, seq_y, cx_a, 3.24, color=INK, lw=0.95, ms=9)

    # Box: ESM-2 Prior Mean
    m_x, m_y, m_w, m_h = p1_x + 0.14, 2.28, p1_w - 0.28, 0.94
    draw_box(ax, m_x, m_y, m_w, m_h, fc="#FFFFFF", ec="#4B5563", lw=0.85, r=0.03, zorder=2)
    ax.text(m_x + 0.10, m_y + 0.78, "ESM-2 (650M) Zero-Shot Prior Mean",
            fontsize=7.5, fontweight="bold", color=BLUE, ha="left", va="center", zorder=4)
    ax.text(m_x + m_w / 2.0, m_y + 0.48,
            r"$z_{\mathrm{ESM2}}(x) = \sum_{p \in \mathcal{M}(x)} \log \frac{P(x_p \mid x^{\mathrm{wt}}_{-p})}{P(x^{\mathrm{wt}}_p \mid x^{\mathrm{wt}}_{-p})}$",
            fontsize=8.2, color=INK, ha="center", va="center", zorder=4)
    ax.text(m_x + m_w / 2.0, m_y + 0.15,
            r"$m_\theta(x) = \beta_0 + \beta_1 \tilde{z}_{\mathrm{ESM2}}(x)$",
            fontsize=8.4, color=INK, ha="center", va="center", zorder=4)

    draw_arrow(ax, cx_a, m_y, cx_a, 2.04, color=INK, lw=0.95, ms=9)

    # Box: Composite Kernel
    k_x, k_y, k_w, k_h = p1_x + 0.14, 1.22, p1_w - 0.28, 0.80
    draw_box(ax, k_x, k_y, k_w, k_h, fc="#FFFFFF", ec="#4B5563", lw=0.85, r=0.03, zorder=2)
    ax.text(k_x + 0.10, k_y + 0.65, "Additive-Epistatic Composite Kernel",
            fontsize=7.5, fontweight="bold", color=BLUE, ha="left", va="center", zorder=4)
    ax.text(k_x + k_w / 2.0, k_y + 0.41,
            r"$\phi(x) = [\phi_{\mathrm{add}},\; \phi_{\mathrm{phys}},\; \phi_{\mathrm{ESM2}}]$",
            fontsize=7.9, color=SUB, ha="center", va="center", zorder=4)
    ax.text(k_x + k_w / 2.0, k_y + 0.16,
            r"$k_\theta = \sigma_{\mathrm{add}}^2\,k_{\mathrm{lin}} + \sigma_{\mathrm{epi}}^2\,k_{\mathrm{M5/2}} + \sigma_{\mathrm{batch}}^2\,\mathbb{I}[r\!=\!r']$",
            fontsize=7.8, color=INK, ha="center", va="center", zorder=4)

    # Connector (a) -> (b)
    draw_arrow(ax, p1_x + p1_w + 0.03, 2.80, p2_x - 0.04, 2.80, color=INK, lw=1.25, ms=11)
    mid_ab = 0.5 * (p1_x + p1_w + p2_x)
    ax.text(mid_ab, 2.94, "GP Prior", fontsize=7.2, fontweight="bold", color=INK, ha="center", va="bottom")
    ax.text(mid_ab, 2.66, r"$(m_\theta, K_\theta)$", fontsize=7.6, color=SUB, ha="center", va="top")

    # =========================================================================
    # PANEL (b): Censored Observations -> Canonical Warping -> Tobit Laplace MAP
    # =========================================================================
    # Inset 1: Raw Censored Assay Readouts
    ax_obs = add_inset(p2_x + 0.44, 2.74, 2.02, 1.24)
    rng = np.random.default_rng(7)
    fg = np.linspace(-2.2, 2.2, 200)
    y_true = 1.0 / (1.0 + np.exp(-2.15 * (fg - 0.35)))
    c_L, c_U = 0.11, 0.72
    y_clip = np.clip(y_true, c_L, c_U)

    ax_obs.axhspan(0.0, c_L, color=RED_LT, alpha=0.95, zorder=1)
    ax_obs.axhspan(c_U, 1.04, color=AMBER_LT, alpha=0.95, zorder=1)
    ax_obs.axhline(c_L, color=RED, ls="--", lw=0.85, zorder=3)
    ax_obs.axhline(c_U, color=AMBER, ls="--", lw=0.85, zorder=3)
    ax_obs.plot(fg, y_true, color="#9CA3AF", ls=":", lw=0.95, zorder=2)
    ax_obs.plot(fg, y_clip, color=INK, lw=1.15, zorder=3)

    f_L = np.linspace(-2.05, -0.78, 9)
    f_O = np.linspace(-0.46, 0.72, 8)
    f_U = np.linspace(1.05, 2.05, 5)
    y_O = np.clip(1.0 / (1.0 + np.exp(-2.15 * (f_O - 0.35))) + rng.normal(0, 0.03, len(f_O)), c_L + 0.03, c_U - 0.03)

    ax_obs.scatter(f_L, np.full(len(f_L), c_L * 0.48), s=11, color=RED, zorder=5)
    ax_obs.scatter(f_O, y_O, s=13, color=BLUE, edgecolor="#FFFFFF", lw=0.3, zorder=6)
    ax_obs.scatter(f_U, np.full(len(f_U), c_U + 0.045), s=13, color=AMBER, marker="^", zorder=5)

    ax_obs.text(-2.12, 0.85, r"Ceiling $\mathcal{U}$", fontsize=6.7, color=AMBER)
    ax_obs.text(-2.12, 0.16, r"Dead $\mathcal{L}$ (40–94%)", fontsize=6.4, color=RED)
    ax_obs.text(0.68, 0.36, r"Active $\mathcal{O}$", fontsize=6.7, color=BLUE)

    ax_obs.set_xlim(-2.25, 2.25)
    ax_obs.set_ylim(-0.02, 1.05)
    ax_obs.set_xticks([])
    ax_obs.set_yticks([c_L, c_U])
    ax_obs.set_yticklabels([r"$c_L$", r"$c_U$"], fontsize=7.2)
    ax_obs.set_xlabel(r"Latent potential $f(x)$", fontsize=7.0, labelpad=2.0, color=INK)
    ax_obs.set_ylabel(r"Observed $y$", fontsize=7.0, labelpad=1.5, color=INK)
    ax_obs.set_title("Censored Assay Observations", fontsize=7.6, color=INK, pad=3.5)
    ax_obs.spines["top"].set_visible(False)
    ax_obs.spines["right"].set_visible(False)

    # Clean thin arrow between Plot 1 and Plot 2
    draw_arrow(ax, p2_x + 2.54, 3.36, p2_x + 3.06, 3.36, color=RED, lw=1.25, ms=10)
    ax.text(p2_x + 2.80, 3.47, r"$\tilde{w}_\psi(y)$", fontsize=8.8, color=RED, ha="center", va="bottom")
    ax.text(p2_x + 2.80, 3.24, "Warping", fontsize=6.6, color=SUB, ha="center", va="top")

    # Inset 2: Canonical Monotonic Global-Epistasis Warping
    ax_w = add_inset(p2_x + 3.46, 2.74, 1.98, 1.24)
    yg = np.linspace(0.0, 1.0, 200)
    u1 = ((yg + 0.05) ** 0.25 - 1.0) / 0.25
    w1 = (u1 - u1[0]) / (u1[-1] - u1[0])
    u2 = ((yg + 0.10) ** 0.58 - 1.0) / 0.58
    w2 = (u2 - u2[0]) / (u2[-1] - u2[0])

    tau_L = float(np.interp(c_L, yg, w1))
    tau_U = float(np.interp(c_U, yg, w1))

    ax_w.plot([0, 1], [0, 1], color="#9CA3AF", ls="--", lw=0.85)
    ax_w.plot(yg, w2, color=AMBER, lw=1.0, alpha=0.8)
    ax_w.plot(yg, w1, color=RED, lw=1.65)

    ax_w.plot([c_L, c_L], [0, tau_L], color=RED, ls=":", lw=0.8)
    ax_w.plot([0, c_L], [tau_L, tau_L], color=RED, ls=":", lw=0.8)
    ax_w.scatter([c_L], [tau_L], s=14, color=RED, zorder=6)

    ax_w.plot([c_U, c_U], [0, tau_U], color=AMBER, ls=":", lw=0.8)
    ax_w.plot([0, c_U], [tau_U, tau_U], color=AMBER, ls=":", lw=0.8)
    ax_w.scatter([c_U], [tau_U], s=14, color=AMBER, marker="^", zorder=6)
    ax_w.scatter([0, 1], [0, 1], s=14, color=INK, zorder=7)

    ax_w.text(0.45, 0.36, "Linear", fontsize=6.2, color="#6B7280", rotation=28)
    ax_w.text(0.20, 0.07, r"$\tilde{w}_\psi:[0,1]\!\to\![0,1]$", fontsize=6.5, color=RED, zorder=8,
              bbox=dict(boxstyle="square,pad=0.12", facecolor="#FFFFFF", edgecolor="none", alpha=0.9))

    ax_w.set_xlim(-0.03, 1.05)
    ax_w.set_ylim(-0.03, 1.06)
    ax_w.set_xticks([0, c_L, c_U, 1])
    ax_w.set_xticklabels(["0", r"$c_L$", r"$c_U$", "1"], fontsize=6.8)
    ax_w.set_yticks([0, tau_L, tau_U, 1])
    ax_w.set_yticklabels(["0", r"$\tau_L$", r"$\tau_U$", "1"], fontsize=6.8)
    ax_w.set_xlabel(r"Normalized $y$", fontsize=7.0, labelpad=2.0, color=INK)
    ax_w.set_ylabel(r"$\tilde{w}_\psi(y)$", fontsize=7.2, labelpad=1.0, color=INK)
    ax_w.set_title("Canonical Global-Epistasis Map", fontsize=7.6, color=INK, pad=3.5)
    ax_w.spines["top"].set_visible(False)
    ax_w.spines["right"].set_visible(False)

    # Thin vertical arrows down to Likelihood & Laplace Inference boxes
    draw_arrow(ax, p2_x + 1.44, 2.38, p2_x + 1.44, 2.16, color=INK, lw=0.9, ms=8.5)
    draw_arrow(ax, p2_x + 4.30, 2.38, p2_x + 4.30, 2.16, color=INK, lw=0.9, ms=8.5)

    # Bottom-left box: Dual-Censored Tobit Likelihood
    lk_x, lk_y, lk_w, lk_h = p2_x + 0.14, 1.22, 2.58, 0.92
    draw_box(ax, lk_x, lk_y, lk_w, lk_h, fc="#FFFFFF", ec="#4B5563", lw=0.85, r=0.03, zorder=2)
    ax.text(lk_x + 0.10, lk_y + 0.77, "Unified Tobit Log-Likelihood",
            fontsize=7.4, fontweight="bold", color=RED, ha="left", va="center", zorder=4)
    ax.text(lk_x + 0.10, lk_y + 0.54,
            r"$\mathcal{O}:\;\mathcal{N}(\tilde{w}_\psi(y_i)\mid f_i,\sigma_n^2)\,\tilde{w}'_\psi(y_i)$",
            fontsize=7.7, color=BLUE, ha="left", va="center", zorder=4)
    ax.text(lk_x + 0.10, lk_y + 0.31,
            r"$\mathcal{L}:\;\log\Phi((\tau_L-f_i)/\sigma_n)$  (bg floor)",
            fontsize=7.4, color=RED, ha="left", va="center", zorder=4)
    ax.text(lk_x + 0.10, lk_y + 0.11,
            r"$\mathcal{U}:\;\log\Phi((f_i-\tau_U)/\sigma_n)$  (CF tail)",
            fontsize=7.4, color=AMBER, ha="left", va="center", zorder=4)

    # Small horizontal arrow Lik -> Laplace
    draw_arrow(ax, lk_x + lk_w + 0.02, lk_y + lk_h / 2.0, lk_x + lk_w + 0.20, lk_y + lk_h / 2.0,
               color=INK, lw=0.95, ms=9)

    # Bottom-right box: Laplace MAP & Implicit Differentiation
    lp_x, lp_y, lp_w, lp_h = lk_x + lk_w + 0.22, 1.22, 2.58, 0.92
    draw_box(ax, lp_x, lp_y, lp_w, lp_h, fc="#FFFFFF", ec="#4B5563", lw=0.85, r=0.03, zorder=2)
    ax.text(lp_x + 0.10, lp_y + 0.77, "Concave Laplace MAP & Autodiff",
            fontsize=7.4, fontweight="bold", color=RED, ha="left", va="center", zorder=4)
    ax.text(lp_x + 0.10, lp_y + 0.54,
            r"$-\nabla^2\Psi = K_\theta^{-1} + W \succ 0$  (7–9 Newton)",
            fontsize=7.4, color=INK, ha="left", va="center", zorder=4)
    ax.text(lp_x + 0.10, lp_y + 0.31,
            r"Implicit grad: $\partial f_1/\partial\eta = d\hat{f}^*/d\eta$",
            fontsize=7.5, color=INK, ha="left", va="center", zorder=4)
    ax.text(lp_x + 0.10, lp_y + 0.11,
            r"Test prediction projects out $\sigma_{\mathrm{batch}}^2$",
            fontsize=7.1, color=SUB, ha="left", va="center", zorder=4)

    # Connector (b) -> (c)
    draw_arrow(ax, p2_x + p2_w + 0.03, 2.80, p3_x - 0.04, 2.80, color=INK, lw=1.25, ms=11)
    mid_bc = 0.5 * (p2_x + p2_w + p3_x)
    ax.text(mid_bc, 2.94, "Posterior", fontsize=7.2, fontweight="bold", color=INK, ha="center", va="bottom")
    ax.text(mid_bc, 2.66, r"$(\mu_*, \Sigma_*)$", fontsize=7.6, color=SUB, ha="center", va="top")

    # =========================================================================
    # PANEL (c): Latent Batch Acquisition (GP-BUCB-PE)
    # =========================================================================
    ax_acq = add_inset(p3_x + 0.40, 2.74, 2.94, 1.24)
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
                   s=20, color=AMBER, edgecolor="#FFFFFF", lw=0.35, zorder=8)

    ax_acq.annotate(r"$b=0$ ($\beta_0=0$)", xy=(xg[i0], mu[i0] + 0.03), xytext=(0.25, 0.96),
                    fontsize=6.5, color=RED,
                    arrowprops=dict(arrowstyle="->", color=RED, lw=0.75, shrinkA=0, shrinkB=2))
    ax_acq.annotate(r"$b=1\ldots B\!-\!1$", xy=(xg[i1] - 0.1, mu[i1] + 1.45 * sig1[i1]), xytext=(4.35, 0.96),
                    fontsize=6.5, color=AMBER,
                    arrowprops=dict(arrowstyle="->", color=AMBER, lw=0.75, shrinkA=0, shrinkB=2))

    ax_acq.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", framealpha=0.86, edgecolor="none",
                  fontsize=5.8, handlelength=1.1, borderpad=0.22, labelspacing=0.18)
    ax_acq.set_xlim(0.0, 10.0)
    ax_acq.set_ylim(-0.34, 1.24)
    ax_acq.set_xticks([])
    ax_acq.set_yticks([])
    ax_acq.set_xlabel(r"Unseen pool $\mathcal{U}_{r-1}$ (top-$M$ shortlist)", fontsize=7.0, labelpad=2.0, color=INK)
    ax_acq.set_ylabel(r"Latent $f(x)$", fontsize=7.0, labelpad=1.5, color=INK)
    ax_acq.set_title("Sequential Schur Covariance Downdate", fontsize=7.6, color=INK, pad=3.5)
    ax_acq.spines["top"].set_visible(False)
    ax_acq.spines["right"].set_visible(False)

    draw_arrow(ax, p3_x + p3_w / 2.0, 2.38, p3_x + p3_w / 2.0, 2.16, color=INK, lw=0.9, ms=8.5)

    # Math box for GP-BUCB-PE
    ac_x, ac_y, ac_w, ac_h = p3_x + 0.14, 1.22, p3_w - 0.28, 0.92
    draw_box(ax, ac_x, ac_y, ac_w, ac_h, fc="#FFFFFF", ec="#4B5563", lw=0.85, r=0.03, zorder=2)
    ax.text(ac_x + 0.10, ac_y + 0.77, "Rank-1 Schur Batching (Monotonicity-Exact)",
            fontsize=7.3, fontweight="bold", color=TEAL, ha="left", va="center", zorder=4)
    ax.text(ac_x + ac_w / 2.0, ac_y + 0.45,
            r"$\Sigma^{(b+1)} = \Sigma^{(b)} - \frac{\Sigma^{(b)}_{:,i^*_b}(\Sigma^{(b)}_{:,i^*_b})^\top}{\Sigma^{(b)}_{i^*_b,i^*_b} + \sigma_n^2}$",
            fontsize=8.6, color=INK, ha="center", va="center", zorder=4)
    ax.text(ac_x + ac_w / 2.0, ac_y + 0.13,
            r"$\arg\max_x\, y_{\mathrm{true}}(x) = \arg\max_x\, f(x)$  ($B = 32$ / round)",
            fontsize=7.1, color=SUB, ha="center", va="center", zorder=4)

    # =========================================================================
    # BOTTOM: Minimalist Orthogonal Closed-Loop DBTL Wire (Zero Giant Banner!)
    # =========================================================================
    y_wire = 0.46
    x_c_out = p3_x + p3_w / 2.0
    x_a_in = p1_x + p1_w / 2.0
    x_b_in = p2_x + p2_w / 2.0

    # Two clean sharp-bordered operational boxes along the bottom wire
    wl_w, wl_h = 4.30, 0.56
    wl_x, wl_y = 5.05, y_wire - wl_h / 2.0
    draw_box(ax, wl_x, wl_y, wl_w, wl_h, fc="#FAFAFA", ec=INK, lw=0.95, r=0.04, zorder=4)
    ax.text(wl_x + wl_w / 2.0, wl_y + 0.38, "Wet-Lab Functional Screening Assay",
            fontsize=7.8, fontweight="bold", color=INK, ha="center", va="center", zorder=5)
    ax.text(wl_x + wl_w / 2.0, wl_y + 0.15, "Real measurements (LOD, ceiling saturation, noise & plate drift)",
            fontsize=6.9, color=SUB, ha="center", va="center", zorder=5)

    # Right-angle wire: Panel (c) down -> Left into Wet-Lab Assay
    ax.plot([x_c_out, x_c_out], [y_bot, y_wire], color=INK, lw=1.15, zorder=3)
    draw_arrow(ax, x_c_out, y_wire, wl_x + wl_w + 0.03, y_wire, color=INK, lw=1.15, ms=10)
    ax.text(0.5 * (x_c_out + wl_x + wl_w), y_wire + 0.10, r"Selected batch $\mathcal{B}_r$ ($B = 32$)",
            fontsize=7.3, color=INK, ha="center", va="bottom")

    # Wire: Wet-Lab Assay -> Left -> Up into Panel (a)
    ax.plot([wl_x, x_a_in], [y_wire, y_wire], color=INK, lw=1.15, zorder=3)
    draw_arrow(ax, x_a_in, y_wire, x_a_in, y_bot - 0.03, color=INK, lw=1.15, ms=10)
    ax.text(0.5 * (wl_x + x_a_in), y_wire + 0.10, r"Update $\mathcal{D}_r \leftarrow \mathcal{D}_{r-1} \cup \mathcal{B}_r$",
            fontsize=7.3, color=INK, ha="center", va="bottom")
    ax.text(x_a_in + 0.12, 0.80, r"Round $r \leftarrow r+1$", fontsize=7.0, color=SUB, ha="left", va="center")

    # Dashed vertical observation tap from Wet-Lab Assay straight up into Panel (b)
    draw_arrow(ax, x_b_in, wl_y + wl_h + 0.01, x_b_in, y_bot - 0.03, color=RED, lw=1.0, ls="--", ms=9.5)
    ax.text(x_b_in + 0.10, 0.90, r"Censored targets $y_i \in [c_L, c_U]$", fontsize=7.0, color=RED, ha="left", va="center")

    png_path = os.path.join(OUT_DIR, "fig0_workflow_overview.png")
    pdf_path = os.path.join(OUT_DIR, "fig0_workflow_overview.pdf")
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.05, facecolor="#FFFFFF")
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.05, facecolor="#FFFFFF")
    plt.close(fig)
    print(f"Saved: {png_path} ({os.path.getsize(png_path):,} bytes)")
    print(f"Saved: {pdf_path} ({os.path.getsize(pdf_path):,} bytes)")


if __name__ == "__main__":
    build_workflow_figure()
