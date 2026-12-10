"""Generate publication-grade vector workflow schematic (Fig. 1 / Overview) for TobitGE-BO.

Produces both a 300-DPI PNG (for README/docs) and an infinitely sharp vector PDF
(for IEEE Transactions / Workshop LaTeX manuscripts):
    results/figures/fig0_workflow_overview.png
    results/figures/fig0_workflow_overview.pdf
"""

from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(REPO_ROOT, "results", "figures")
os.makedirs(OUT_DIR, exist_ok=True)


def set_pub_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "mathtext.fontset": "dejavusans",
        "axes.edgecolor": "#475569",
        "axes.linewidth": 0.9,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.dpi": 300,
    })


def draw_rounded_box(
    ax,
    x,
    y,
    w,
    h,
    facecolor="#FFFFFF",
    edgecolor="#334155",
    lw=1.3,
    radius=0.14,
    zorder=2,
    linestyle="-",
    alpha=1.0,
):
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={radius}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        linestyle=linestyle,
        alpha=alpha,
        zorder=zorder,
    )
    ax.add_patch(box)
    return box


def draw_header_bar(ax, x, y, w, h, num_text, title_text, bg_color, radius=0.11, zorder=4):
    draw_rounded_box(ax, x, y, w, h, facecolor=bg_color, edgecolor="none", lw=0, radius=radius, zorder=zorder)
    cx = x + 0.27
    cy = y + h / 2.0
    circ = patches.Circle((cx, cy), radius=0.15, facecolor="#FFFFFF", edgecolor="none", zorder=zorder + 1)
    ax.add_patch(circ)
    ax.text(
        cx,
        cy,
        num_text,
        color=bg_color,
        fontsize=9.2,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=zorder + 2,
    )
    ax.text(
        x + 0.51,
        cy,
        title_text,
        color="#FFFFFF",
        fontsize=9.8,
        fontweight="bold",
        ha="left",
        va="center",
        zorder=zorder + 2,
    )


def draw_pill_tag(ax, x, y, w, h, text, bg_color, text_color="#FFFFFF", border_color="none", fontsize=7.2, zorder=6, bold=True):
    draw_rounded_box(
        ax,
        x,
        y,
        w,
        h,
        facecolor=bg_color,
        edgecolor=border_color,
        lw=0.8 if border_color != "none" else 0.0,
        radius=h / 2.0,
        zorder=zorder,
    )
    ax.text(
        x + w / 2.0,
        y + h / 2.0,
        text,
        color=text_color,
        fontsize=fontsize,
        fontweight="bold" if bold else "normal",
        ha="center",
        va="center",
        zorder=zorder + 1,
    )


def draw_arrow(ax, x0, y0, x1, y1, color="#334155", lw=1.8, rad=0.0, mutation_scale=13, zorder=8, ls="-"):
    # Note: head_length & head_width are in units of mutation_scale (default 0.4 / 0.2)
    arr = FancyArrowPatch(
        (x0, y0),
        (x1, y1),
        arrowstyle="-|>,head_length=0.52,head_width=0.30",
        connectionstyle=f"arc3,rad={rad}",
        color=color,
        linewidth=lw,
        linestyle=ls,
        mutation_scale=mutation_scale,
        shrinkA=0.0,
        shrinkB=0.0,
        zorder=zorder,
    )
    ax.add_patch(arr)
    return arr


def build_workflow_figure():
    set_pub_style()

    FIG_W, FIG_H = 15.6, 6.65
    fig = plt.figure(figsize=(FIG_W, FIG_H), facecolor="#FFFFFF")

    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, FIG_W)
    ax.set_ylim(0.0, FIG_H)
    ax.axis("off")

    # =========================================================================
    # Palette (Nature / Okabe-Ito inspired scientific tones)
    # =========================================================================
    C_NAVY = "#1E3A5F"
    C_BLUE_BG = "#F4F7FC"
    C_BLUE_BD = "#3B6998"
    C_BLUE_SOFT = "#E2ECF7"

    C_RED = "#A82E22"
    C_RED_BG = "#FDF6F4"
    C_RED_BD = "#C04133"
    C_RED_SOFT = "#FCE5E1"

    C_TEAL = "#146B62"
    C_TEAL_BG = "#F1FAF8"
    C_TEAL_BD = "#238A7E"
    C_TEAL_SOFT = "#DAF1ED"

    C_AMBER = "#A65E0E"
    C_AMBER_BG = "#FFFBF2"
    C_AMBER_BD = "#D48826"

    C_DARK = "#0F172A"
    C_MUTED = "#475569"

    def add_inset(x, y, w, h):
        return fig.add_axes([x / FIG_W, y / FIG_H, w / FIG_W, h / FIG_H])

    # =========================================================================
    # STAGE 1 CARD: Multimodal Encoding & ESM-2 Prior
    # =========================================================================
    s1_x, s1_y, s1_w, s1_h = 0.22, 1.72, 3.88, 4.72
    draw_rounded_box(ax, s1_x, s1_y, s1_w, s1_h, facecolor=C_BLUE_BG, edgecolor=C_BLUE_BD, lw=1.5, radius=0.16, zorder=1)
    draw_header_bar(ax, s1_x + 0.12, s1_y + s1_h - 0.50, s1_w - 0.24, 0.38, "1", "Multimodal Encoding & PLM Prior", C_NAVY)

    # Sub-box 1A: Sequence Pool & Wild-Type
    b1a_x, b1a_y, b1a_w, b1a_h = s1_x + 0.15, s1_y + 3.12, s1_w - 0.30, 0.98
    draw_rounded_box(ax, b1a_x, b1a_y, b1a_w, b1a_h, facecolor="#FFFFFF", edgecolor="#B8CBE0", lw=1.0, radius=0.10, zorder=2)
    ax.text(b1a_x + 0.13, b1a_y + 0.79, r"Protein Sequence Pool $\mathcal{X}$ & Wild-Type $x^{\mathrm{wt}}$",
            fontsize=8.3, fontweight="bold", color=C_DARK, ha="left", va="center", zorder=4)
    ax.text(b1a_x + 0.13, b1a_y + 0.55, "• Combinatorial libraries (SSMuLA: up to 159k)",
            fontsize=7.2, color=C_MUTED, ha="left", va="center", zorder=4)
    ax.text(b1a_x + 0.13, b1a_y + 0.36, "• Full-length multi-mutant DMS (L = 238–735)",
            fontsize=7.2, color=C_MUTED, ha="left", va="center", zorder=4)

    # Stylized amino-acid mutation badge strip
    residues = ["M", "K", "V", "D", "·", "G", "W", "L", "F", "·", "T"]
    mut_idx = {2, 3, 6, 8}
    rx0 = b1a_x + 0.18
    for idx, aa in enumerate(residues):
        rx = rx0 + idx * 0.296
        is_mut = idx in mut_idx
        bg = C_RED_SOFT if is_mut else "#EEF2F7"
        ec = C_RED_BD if is_mut else "#CBD5E1"
        tc = C_RED if is_mut else "#334155"
        draw_rounded_box(ax, rx, b1a_y + 0.06, 0.24, 0.19, facecolor=bg, edgecolor=ec, lw=0.75, radius=0.04, zorder=4)
        ax.text(rx + 0.12, b1a_y + 0.155, aa, fontsize=6.8, fontweight="bold", color=tc, ha="center", va="center", zorder=5)

    draw_arrow(ax, s1_x + s1_w / 2.0, b1a_y - 0.02, s1_x + s1_w / 2.0, b1a_y - 0.18, color=C_BLUE_BD, lw=1.4, mutation_scale=11)

    # Sub-box 1B: ESM-2 (650M) Masked-Marginal Prior Mean
    b1b_x, b1b_y, b1b_w, b1b_h = s1_x + 0.15, s1_y + 1.66, s1_w - 0.30, 1.26
    draw_rounded_box(ax, b1b_x, b1b_y, b1b_w, b1b_h, facecolor="#FFFFFF", edgecolor="#B8CBE0", lw=1.0, radius=0.10, zorder=2)
    ax.text(b1b_x + 0.13, b1b_y + 1.08, "ESM-2 (650M) Evolutionary Prior Mean",
            fontsize=8.3, fontweight="bold", color=C_NAVY, ha="left", va="center", zorder=4)
    ax.text(b1b_x + b1b_w / 2.0, b1b_y + 0.74,
            r"$z_{\mathrm{ESM2}}(x) = \sum_{p \in \mathcal{M}(x)} \log\frac{P(x_p \mid x^{\mathrm{wt}}_{-p})}{P(x^{\mathrm{wt}}_p \mid x^{\mathrm{wt}}_{-p})}$",
            fontsize=8.0, color=C_DARK, ha="center", va="center", zorder=4)
    draw_rounded_box(ax, b1b_x + 0.14, b1b_y + 0.26, b1b_w - 0.28, 0.27, facecolor=C_BLUE_SOFT, edgecolor="none", radius=0.06, zorder=3)
    ax.text(b1b_x + b1b_w / 2.0, b1b_y + 0.395,
            r"$m_\theta(x) = \beta_0 + \beta_1\,\tilde{z}_{\mathrm{ESM2}}(x)$",
            fontsize=8.4, fontweight="bold", color=C_NAVY, ha="center", va="center", zorder=4)
    ax.text(b1b_x + b1b_w / 2.0, b1b_y + 0.12,
            r"Ridge-regularized $\beta_1 \to 0$ automatically if prior misaligns",
            fontsize=6.7, style="italic", color=C_MUTED, ha="center", va="center", zorder=4)

    draw_arrow(ax, s1_x + s1_w / 2.0, b1b_y - 0.02, s1_x + s1_w / 2.0, b1b_y - 0.18, color=C_BLUE_BD, lw=1.4, mutation_scale=11)

    # Sub-box 1C: Epistatic Composite Kernel
    b1c_x, b1c_y, b1c_w, b1c_h = s1_x + 0.15, s1_y + 0.16, s1_w - 0.30, 1.30
    draw_rounded_box(ax, b1c_x, b1c_y, b1c_w, b1c_h, facecolor="#FFFFFF", edgecolor="#B8CBE0", lw=1.0, radius=0.10, zorder=2)
    ax.text(b1c_x + 0.13, b1c_y + 1.11, "Additive-Epistatic Composite Kernel",
            fontsize=8.3, fontweight="bold", color=C_NAVY, ha="left", va="center", zorder=4)

    chip_w = 1.05
    chip_y = b1c_y + 0.72
    draw_pill_tag(ax, b1c_x + 0.13, chip_y, chip_w, 0.25, r"$\phi_{\mathrm{add}}$ (Site)", "#E0E7FF", "#1E3A8A", "#A5B4FC", fontsize=6.9, bold=False)
    draw_pill_tag(ax, b1c_x + 1.26, chip_y, chip_w, 0.25, r"$\phi_{\mathrm{phys}}$ (19D)", "#DCFCE7", "#14532D", "#86EFAC", fontsize=6.9, bold=False)
    draw_pill_tag(ax, b1c_x + 2.39, chip_y, chip_w, 0.25, r"$\phi_{\mathrm{ESM2}}$ (32D)", "#FEE2E2", "#7F1D1D", "#FCA5A5", fontsize=6.9, bold=False)

    ax.text(b1c_x + b1c_w / 2.0, b1c_y + 0.45,
            r"$k_\theta = \sigma_{\mathrm{add}}^2\,k_{\mathrm{lin}} + \sigma_{\mathrm{epi}}^2\,k_{\mathrm{Mat\acute{e}rn\text{-}5/2}} + \sigma_{\mathrm{batch}}^2\,\mathbb{I}[r\!=\!r']$",
            fontsize=7.6, color=C_DARK, ha="center", va="center", zorder=4)
    draw_pill_tag(ax, b1c_x + 0.16, b1c_y + 0.08, b1c_w - 0.32, 0.23,
                  r"Lengthscale bound $\ell \geq 2.0$  |  Batch-drift term", C_BLUE_SOFT, C_NAVY, "none", fontsize=6.6, bold=False)

    # =========================================================================
    # ARROW: Stage 1 -> Stage 2
    # =========================================================================
    s2_x, s2_y, s2_w, s2_h = 4.72, 1.72, 6.02, 4.72
    draw_arrow(ax, s1_x + s1_w + 0.04, 4.08, s2_x - 0.05, 4.08, color=C_NAVY, lw=2.2, mutation_scale=15)
    mid12 = 0.5 * (s1_x + s1_w + s2_x)
    ax.text(mid12, 4.24, "GP Prior", fontsize=7.6, fontweight="bold", color=C_NAVY, ha="center", va="bottom", zorder=9)
    ax.text(mid12, 3.90, r"$(m_\theta, K_\theta)$", fontsize=7.5, color=C_NAVY, ha="center", va="top", zorder=9)

    # =========================================================================
    # STAGE 2 CARD (CENTER STAR): Global-Epistasis Warped Tobit GP Surrogate
    # =========================================================================
    draw_rounded_box(ax, s2_x, s2_y, s2_w, s2_h, facecolor=C_RED_BG, edgecolor=C_RED_BD, lw=1.8, radius=0.16, zorder=1)
    draw_header_bar(ax, s2_x + 0.12, s2_y + s2_h - 0.50, s2_w - 0.24, 0.38, "2",
                    "Global-Epistasis Warped Tobit GP Surrogate (Core Model)", C_RED)

    # Top Inset Plots Container
    p2_x, p2_y, p2_w, p2_h = s2_x + 0.16, s2_y + 2.02, s2_w - 0.32, 2.08
    draw_rounded_box(ax, p2_x, p2_y, p2_w, p2_h, facecolor="#FFFFFF", edgecolor="#E6B8B2", lw=1.0, radius=0.10, zorder=2)

    # --- Inset Plot 2A: Raw Censored & Nonlinear Wet-Lab Observations ---
    ax2a = add_inset(p2_x + 0.44, p2_y + 0.34, 2.04, 1.44)
    rng = np.random.default_rng(7)
    f_grid = np.linspace(-2.2, 2.2, 200)
    y_true_curve = 1.0 / (1.0 + np.exp(-2.15 * (f_grid - 0.35)))
    c_L, c_U = 0.10, 0.72
    y_obs_curve = np.clip(y_true_curve, c_L, c_U)

    ax2a.axhspan(0.0, c_L, color="#FECACA", alpha=0.65, zorder=1)
    ax2a.axhspan(c_U, 1.03, color="#FDE68A", alpha=0.65, zorder=1)
    ax2a.axhline(c_L, color=C_RED, ls="--", lw=0.95, zorder=3)
    ax2a.axhline(c_U, color=C_AMBER, ls="--", lw=0.95, zorder=3)

    ax2a.plot(f_grid, y_true_curve, color="#94A3B8", ls=":", lw=1.1, zorder=2)
    ax2a.plot(f_grid, y_obs_curve, color="#334155", lw=1.35, zorder=3)

    f_pts_L = np.linspace(-2.05, -0.78, 10)
    f_pts_O = np.linspace(-0.48, 0.72, 9)
    f_pts_U = np.linspace(1.05, 2.05, 5)
    y_pts_O = np.clip(1.0 / (1.0 + np.exp(-2.15 * (f_pts_O - 0.35))) + rng.normal(0, 0.032, len(f_pts_O)), c_L + 0.03, c_U - 0.03)

    ax2a.scatter(f_pts_L, np.full(len(f_pts_L), c_L * 0.50), s=14, color=C_RED, edgecolor="none", alpha=0.88, zorder=5)
    ax2a.scatter(f_pts_O, y_pts_O, s=18, color="#2563EB", edgecolor="#FFFFFF", lw=0.4, zorder=6)
    ax2a.scatter(f_pts_U, np.full(len(f_pts_U), c_U + 0.045), s=17, color=C_AMBER, marker="^", edgecolor="none", zorder=5)

    ax2a.text(-2.12, 0.855, r"Ceiling $\mathcal{U}$ ($y \geq c_U$)", fontsize=6.3, fontweight="bold", color="#92400E")
    ax2a.text(-2.12, 0.165, r"Dead $\mathcal{L}$ (40–94%)", fontsize=6.3, fontweight="bold", color=C_RED,
              bbox=dict(boxstyle="round,pad=0.10", facecolor="#FFFFFF", edgecolor="none", alpha=0.78))
    ax2a.text(0.68, 0.36, r"Active $\mathcal{O}$", fontsize=6.5, fontweight="bold", color="#1D4ED8")

    ax2a.set_xlim(-2.25, 2.25)
    ax2a.set_ylim(-0.02, 1.05)
    ax2a.set_xticks([])
    ax2a.set_yticks([c_L, c_U])
    ax2a.set_yticklabels([r"$c_L$", r"$c_U$"], fontsize=7.0)
    ax2a.set_xlabel("Latent Potential $f(x)$", fontsize=7.1, labelpad=2.5, color=C_DARK)
    ax2a.set_ylabel("Raw $y$", fontsize=7.1, labelpad=1.5, color=C_DARK)
    ax2a.set_title("Observed Assay Readouts", fontsize=7.8, fontweight="bold", color=C_DARK, pad=4.0)
    ax2a.spines["top"].set_visible(False)
    ax2a.spines["right"].set_visible(False)

    # Clean transformation arrow between Plot 2A and Plot 2B
    draw_arrow(ax, p2_x + 2.58, p2_y + 1.06, p2_x + 3.16, p2_y + 1.06, color=C_RED, lw=1.9, mutation_scale=13)
    ax.text(p2_x + 2.87, p2_y + 1.18, r"$\tilde{w}_\psi(y)$", fontsize=8.8, fontweight="bold", color=C_RED, ha="center", va="bottom", zorder=9)
    ax.text(p2_x + 2.87, p2_y + 0.94, "Canonical\nWarping", fontsize=6.6, color=C_MUTED, ha="center", va="top", zorder=9)

    # --- Inset Plot 2B: Canonical Range-Normalized Monotonic Warping ---
    ax2b = add_inset(p2_x + 3.58, p2_y + 0.34, 1.96, 1.44)
    y_grid = np.linspace(0.0, 1.0, 200)
    lam, delta = 0.25, 0.05
    u_raw = ((y_grid + delta) ** lam - 1.0) / lam
    w_norm = (u_raw - u_raw[0]) / (u_raw[-1] - u_raw[0])
    u_raw2 = ((y_grid + 0.10) ** 0.58 - 1.0) / 0.58
    w_norm2 = (u_raw2 - u_raw2[0]) / (u_raw2[-1] - u_raw2[0])

    tau_L = float(np.interp(c_L, y_grid, w_norm))
    tau_U = float(np.interp(c_U, y_grid, w_norm))

    ax2b.plot([0, 1], [0, 1], color="#94A3B8", ls="--", lw=1.0)
    ax2b.plot(y_grid, w_norm2, color="#F59E0B", lw=1.2, alpha=0.82)
    ax2b.plot(y_grid, w_norm, color=C_RED, lw=2.0)

    ax2b.plot([c_L, c_L], [0, tau_L], color=C_RED, ls=":", lw=0.95)
    ax2b.plot([0, c_L], [tau_L, tau_L], color=C_RED, ls=":", lw=0.95)
    ax2b.scatter([c_L], [tau_L], s=18, color=C_RED, zorder=6)

    ax2b.plot([c_U, c_U], [0, tau_U], color=C_AMBER, ls=":", lw=0.95)
    ax2b.plot([0, c_U], [tau_U, tau_U], color=C_AMBER, ls=":", lw=0.95)
    ax2b.scatter([c_U], [tau_U], s=18, color=C_AMBER, marker="^", zorder=6)

    ax2b.scatter([0, 1], [0, 1], s=20, color=C_DARK, zorder=7)
    ax2b.text(0.41, 0.34, "Identity GP", fontsize=6.1, color="#64748B", rotation=32)
    ax2b.text(0.24, 0.06, r"$\tilde{w}_\psi:[0,1]\!\to\![0,1]$" + "\n" + r"Exact $\log\tilde{w}'_\psi(y)$",
              fontsize=6.0, fontweight="bold", color=C_RED, zorder=8,
              bbox=dict(boxstyle="round,pad=0.17", facecolor="#FFF5F4", edgecolor="#F5C6C0", lw=0.6, alpha=1.0))

    ax2b.set_xlim(-0.03, 1.05)
    ax2b.set_ylim(-0.03, 1.06)
    ax2b.set_xticks([0, c_L, c_U, 1])
    ax2b.set_xticklabels(["0", r"$c_L$", r"$c_U$", "1"], fontsize=6.6)
    ax2b.set_yticks([0, tau_L, tau_U, 1])
    ax2b.set_yticklabels(["0", r"$\tau_L$", r"$\tau_U$", "1"], fontsize=6.6)
    ax2b.set_xlabel("Normalized Fitness $y$", fontsize=7.1, labelpad=2.5, color=C_DARK)
    ax2b.set_ylabel(r"$\tilde{w}_\psi(y)$", fontsize=7.1, labelpad=1.0, color=C_DARK)
    ax2b.set_title("Range-Normalized Global Epistasis", fontsize=7.8, fontweight="bold", color=C_DARK, pad=4.0)
    ax2b.spines["top"].set_visible(False)
    ax2b.spines["right"].set_visible(False)

    # Downward arrows from Inset Container -> Bottom 2 inference cards
    draw_arrow(ax, s2_x + 1.54, p2_y - 0.02, s2_x + 1.54, p2_y - 0.18, color=C_RED_BD, lw=1.4, mutation_scale=11)
    draw_arrow(ax, s2_x + 4.48, p2_y - 0.02, s2_x + 4.48, p2_y - 0.18, color=C_RED_BD, lw=1.4, mutation_scale=11)

    # Sub-box 2C (bottom-left): Dual-Censored Tobit Likelihood
    b2c_x, b2c_y, b2c_w, b2c_h = s2_x + 0.16, s2_y + 0.16, 2.74, 1.66
    draw_rounded_box(ax, b2c_x, b2c_y, b2c_w, b2c_h, facecolor="#FFFFFF", edgecolor="#E6B8B2", lw=1.0, radius=0.10, zorder=2)
    ax.text(b2c_x + 0.12, b2c_y + 1.46, "Dual-Censored Tobit Likelihood",
            fontsize=8.2, fontweight="bold", color=C_RED, ha="left", va="center", zorder=4)
    ax.text(b2c_x + 0.12, b2c_y + 1.16,
            r"$\mathcal{O}$: $\mathcal{N}(\tilde{w}_\psi(y_i) \mid f_i, \sigma_n^2)\,\tilde{w}'_\psi(y_i)$",
            fontsize=7.5, color="#1D4ED8", ha="left", va="center", zorder=4)
    ax.text(b2c_x + 0.12, b2c_y + 0.85,
            r"$\mathcal{L}$: $\log\Phi\!\left(\frac{\tau_L - f_i}{\sigma_n}\right)$  (adaptive floor)",
            fontsize=7.5, color=C_RED, ha="left", va="center", zorder=4)
    ax.text(b2c_x + 0.12, b2c_y + 0.53,
            r"$\mathcal{U}$: $\log\Phi\!\left(\frac{f_i - \tau_U}{\sigma_n}\right)$  (ceiling sat.)",
            fontsize=7.5, color=C_AMBER, ha="left", va="center", zorder=4)
    draw_pill_tag(ax, b2c_x + 0.10, b2c_y + 0.10, b2c_w - 0.20, 0.24,
                  r"Laplace CF (depth 16): float64 on $u \in [-10^3, 10^3]$", C_RED_SOFT, C_RED, "none", fontsize=6.15, bold=False)

    # Small horizontal arrow 2C -> 2D
    draw_arrow(ax, b2c_x + b2c_w + 0.02, b2c_y + b2c_h / 2.0, b2c_x + b2c_w + 0.20, b2c_y + b2c_h / 2.0,
               color=C_RED, lw=1.5, mutation_scale=11)

    # Sub-box 2D (bottom-right): Exact Implicit Laplace MAP Inference
    b2d_x, b2d_y, b2d_w, b2d_h = b2c_x + b2c_w + 0.22, s2_y + 0.16, 2.74, 1.66
    draw_rounded_box(ax, b2d_x, b2d_y, b2d_w, b2d_h, facecolor="#FFFFFF", edgecolor="#E6B8B2", lw=1.0, radius=0.10, zorder=2)
    ax.text(b2d_x + 0.12, b2d_y + 1.46, "Implicit Laplace MAP & Autodiff",
            fontsize=8.2, fontweight="bold", color=C_RED, ha="left", va="center", zorder=4)
    ax.text(b2d_x + 0.12, b2d_y + 1.17,
            r"• Globally concave: $K_\theta^{-1} + W \succ 0$",
            fontsize=7.3, color=C_DARK, ha="left", va="center", zorder=4)
    ax.text(b2d_x + 0.12, b2d_y + 0.90,
            r"• Damped Newton: 7–9 steps ($\mathrm{tol}=10^{-9}$)",
            fontsize=7.2, color=C_DARK, ha="left", va="center", zorder=4)
    ax.text(b2d_x + 0.12, b2d_y + 0.60,
            r"• 1-step implicit grad: $\frac{\partial f_1}{\partial \eta} = \frac{d\hat{f}^*}{d\eta}$",
            fontsize=7.4, color=C_DARK, ha="left", va="center", zorder=4)
    draw_pill_tag(ax, b2d_x + 0.10, b2d_y + 0.10, b2d_w - 0.20, 0.24,
                  r"Exact GP limit  |  Drift $\sigma_{\mathrm{batch}}^2$ projected out", C_RED_SOFT, C_RED, "none", fontsize=6.25, bold=False)

    # =========================================================================
    # ARROW: Stage 2 -> Stage 3
    # =========================================================================
    s3_x, s3_y, s3_w, s3_h = 11.40, 1.72, 3.98, 4.72
    draw_arrow(ax, s2_x + s2_w + 0.04, 4.08, s3_x - 0.05, 4.08, color=C_TEAL, lw=2.2, mutation_scale=15)
    mid23 = 0.5 * (s2_x + s2_w + s3_x)
    ax.text(mid23, 4.22, "Latent\nPosterior", fontsize=7.1, fontweight="bold", color=C_TEAL, ha="center", va="bottom", linespacing=1.08, zorder=9)
    ax.text(mid23, 3.90, r"$(\mu_*, \Sigma_*)$", fontsize=7.4, color=C_TEAL, ha="center", va="top", zorder=9)

    # =========================================================================
    # STAGE 3 CARD: Latent-Space Portfolio Batch Acquisition (GP-BUCB-PE)
    # =========================================================================
    draw_rounded_box(ax, s3_x, s3_y, s3_w, s3_h, facecolor=C_TEAL_BG, edgecolor=C_TEAL_BD, lw=1.5, radius=0.16, zorder=1)
    draw_header_bar(ax, s3_x + 0.12, s3_y + s3_h - 0.50, s3_w - 0.24, 0.38, "3",
                    "Latent Batch Acquisition (GP-BUCB-PE)", C_TEAL)

    p3_x, p3_y, p3_w, p3_h = s3_x + 0.15, s3_y + 2.02, s3_w - 0.30, 2.08
    draw_rounded_box(ax, p3_x, p3_y, p3_w, p3_h, facecolor="#FFFFFF", edgecolor="#A8D8D2", lw=1.0, radius=0.10, zorder=2)

    # --- Inset Plot 3A: GP-BUCB-PE Sequential Schur Variance Downdate ---
    ax3 = add_inset(p3_x + 0.42, p3_y + 0.36, 3.12, 1.42)
    xg = np.linspace(0.0, 10.0, 240)
    mu = (
        0.55 * np.exp(-0.5 * ((xg - 2.45) / 1.00) ** 2)
        + 0.42 * np.exp(-0.5 * ((xg - 7.35) / 1.30) ** 2)
        + 0.18 * np.exp(-0.5 * ((xg - 5.05) / 0.80) ** 2)
    )
    sig0 = 0.23 + 0.09 * np.sin(0.9 * xg) ** 2 + 0.08 * np.exp(-0.5 * ((xg - 7.6) / 1.2) ** 2)

    i0 = int(np.argmax(mu))

    def rbf_k(a, b, ls=0.82):
        return np.exp(-0.5 * ((a[:, None] - b[None, :]) / ls) ** 2)

    K_full = (sig0[:, None] * sig0[None, :]) * rbf_k(xg, xg, ls=0.82)
    sn2 = 0.015

    c0 = K_full[:, i0]
    K1 = K_full - np.outer(c0, c0) / (K_full[i0, i0] + sn2)
    sig1 = np.sqrt(np.clip(np.diag(K1), 1e-6, None))
    i1 = int(np.argmax(mu + 1.8 * sig1))

    c1 = K1[:, i1]
    K2 = K1 - np.outer(c1, c1) / (K1[i1, i1] + sn2)
    sig2 = np.sqrt(np.clip(np.diag(K2), 1e-6, None))
    i2 = int(np.argmax(mu + 1.8 * sig2))

    ax3.fill_between(xg, mu - 1.5 * sig0, mu + 1.5 * sig0, color="#99F6E4", alpha=0.42, label=r"Initial $\pm\beta\sigma^{(0)}$")
    ax3.fill_between(xg, mu - 1.5 * sig2, mu + 1.5 * sig2, color="#14B8A6", alpha=0.34, label="After Schur downdate")
    ax3.plot(xg, mu + 1.5 * sig0, color="#5EEAD4", ls="--", lw=0.9)
    ax3.plot(xg, mu, color=C_TEAL, lw=1.8)

    ax3.scatter([xg[i0]], [mu[i0]], s=65, marker="*", color=C_RED, edgecolor="#FFFFFF", lw=0.4, zorder=8)
    ax3.scatter([xg[i1], xg[i2]], [mu[i1] + 1.5 * sig1[i1], mu[i2] + 1.5 * sig2[i2]],
                s=28, color="#D97706", edgecolor="#FFFFFF", lw=0.5, zorder=8)

    ax3.annotate(r"Slot $b=0$ ($\beta_0=0$)", xy=(xg[i0], mu[i0] + 0.04), xytext=(0.20, 0.98),
                 fontsize=6.4, fontweight="bold", color=C_RED,
                 arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.9, shrinkA=0, shrinkB=2))
    ax3.annotate(r"Slots $b=1\ldots B\!-\!1$" + "\n(diverse UCB)", xy=(xg[i1] - 0.10, mu[i1] + 1.5 * sig1[i1]),
                 xytext=(3.95, 0.94), fontsize=6.2, fontweight="bold", color="#B45309",
                 arrowprops=dict(arrowstyle="->", color="#B45309", lw=0.9, shrinkA=0, shrinkB=3))

    ax3.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", framealpha=0.85, edgecolor="none",
               fontsize=5.8, handlelength=1.2, borderpad=0.25, labelspacing=0.2)

    ax3.set_xlim(0.0, 10.0)
    ax3.set_ylim(-0.34, 1.24)
    ax3.set_xticks([])
    ax3.set_yticks([])
    ax3.set_xlabel(r"Unseen Pool $\mathcal{U}_{r-1}$ (Top-$M$ Shortlist)", fontsize=7.0, labelpad=2.5, color=C_DARK)
    ax3.set_ylabel("Latent $f(x)$", fontsize=7.0, labelpad=2.0, color=C_DARK)
    ax3.set_title("Pure-Exploit Anchor + Variance Collapse", fontsize=7.8, fontweight="bold", color=C_DARK, pad=4.0)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    draw_arrow(ax, s3_x + s3_w / 2.0, p3_y - 0.02, s3_x + s3_w / 2.0, p3_y - 0.18, color=C_TEAL_BD, lw=1.4, mutation_scale=11)

    # Sub-box 3B: Rank-1 Schur-Complement Update
    b3b_x, b3b_y, b3b_w, b3b_h = s3_x + 0.15, s3_y + 0.16, s3_w - 0.30, 1.66
    draw_rounded_box(ax, b3b_x, b3b_y, b3b_w, b3b_h, facecolor="#FFFFFF", edgecolor="#A8D8D2", lw=1.0, radius=0.10, zorder=2)
    ax.text(b3b_x + 0.12, b3b_y + 1.46, "Sequential Schur-Complement Batching",
            fontsize=8.2, fontweight="bold", color=C_TEAL, ha="left", va="center", zorder=4)
    ax.text(b3b_x + 0.12, b3b_y + 1.18,
            r"• Monotonicity $\Rightarrow \arg\max_x\, y_{\mathrm{true}} = \arg\max_x\, f$",
            fontsize=7.2, color=C_DARK, ha="left", va="center", zorder=4)
    ax.text(b3b_x + b3b_w / 2.0, b3b_y + 0.72,
            r"$\Sigma^{(b+1)} \leftarrow \Sigma^{(b)} - \frac{\Sigma^{(b)}_{:,i^*_b}(\Sigma^{(b)}_{:,i^*_b})^\top}{\Sigma^{(b)}_{i^*_b,i^*_b} + \sigma_n^2}$",
            fontsize=8.5, color=C_TEAL, ha="center", va="center", zorder=4)
    draw_pill_tag(ax, b3b_x + 0.10, b3b_y + 0.10, b3b_w - 0.20, 0.24,
                  "150k pool in ~0.6–1.5 s (CPU) | Eliminates clone redundancy", C_TEAL_SOFT, C_TEAL, "none", fontsize=6.25, bold=False)

    # =========================================================================
    # BOTTOM STRIP: Closed-Loop Wet-Lab DBTL Screening Cycle
    # =========================================================================
    bot_x, bot_y, bot_w, bot_h = 0.22, 0.18, 15.16, 1.04
    draw_rounded_box(ax, bot_x, bot_y, bot_w, bot_h, facecolor=C_AMBER_BG, edgecolor=C_AMBER_BD, lw=1.5, radius=0.14, zorder=1)

    # Editorial badge straddling top edge of bottom strip cleanly between left & center arrows
    draw_pill_tag(ax, 3.62, bot_y + bot_h - 0.12, 2.76, 0.24,
                  "CLOSED-LOOP DBTL FEEDBACK", C_AMBER, "#FFFFFF", "none", fontsize=6.9, zorder=7)

    # 3 equal-height symmetrical workflow nodes flowing Right -> Left
    node_y, node_h = bot_y + 0.13, 0.74

    # Node R (Right, aligned under Stage 3)
    nr_x, nr_w = 11.48, 3.74
    draw_rounded_box(ax, nr_x, node_y, nr_w, node_h, facecolor="#FFFFFF", edgecolor="#E5B976", lw=1.0, radius=0.09, zorder=3)
    ax.text(nr_x + nr_w / 2.0, node_y + 0.50, r"Selected Variant Batch $\mathcal{B}_r$",
            fontsize=8.3, fontweight="bold", color=C_TEAL, ha="center", va="center", zorder=5)
    ax.text(nr_x + nr_w / 2.0, node_y + 0.21, "Diverse plate design (B = 32 variants / round)",
            fontsize=7.2, color=C_MUTED, ha="center", va="center", zorder=5)

    # Node M (Middle, aligned under Stage 2)
    nm_x, nm_w = 5.04, 5.42
    draw_rounded_box(ax, nm_x, node_y, nm_w, node_h, facecolor="#FFFFFF", edgecolor="#E5B976", lw=1.0, radius=0.09, zorder=3)
    ax.text(nm_x + nm_w / 2.0, node_y + 0.50, "Wet-Lab Functional Screening Assay (Real Measurements)",
            fontsize=8.3, fontweight="bold", color=C_AMBER, ha="center", va="center", zorder=5)
    ax.text(nm_x + nm_w / 2.0, node_y + 0.21, "LOD censoring, ceiling saturation, heteroscedastic noise & round-to-round plate drift",
            fontsize=7.0, color=C_MUTED, ha="center", va="center", zorder=5)

    # Node L (Left, aligned under Stage 1)
    nl_x, nl_w = 0.38, 3.74
    draw_rounded_box(ax, nl_x, node_y, nl_w, node_h, facecolor="#FFFFFF", edgecolor="#E5B976", lw=1.0, radius=0.09, zorder=3)
    ax.text(nl_x + nl_w / 2.0, node_y + 0.50, r"Update Library $\mathcal{D}_r \leftarrow \mathcal{D}_{r-1} \cup \mathcal{B}_r$",
            fontsize=8.3, fontweight="bold", color=C_NAVY, ha="center", va="center", zorder=5)
    ax.text(nl_x + nl_w / 2.0, node_y + 0.21, r"Rounds $r = 1 \ldots R$  (Total budget $N = 160$)",
            fontsize=7.2, color=C_MUTED, ha="center", va="center", zorder=5)

    # Horizontal arrows Right -> Middle -> Left
    cy_bot = node_y + node_h / 2.0
    draw_arrow(ax, nr_x - 0.04, cy_bot, nm_x + nm_w + 0.05, cy_bot, color=C_AMBER, lw=2.0, mutation_scale=14)
    ax.text(0.5 * (nr_x + nm_x + nm_w), cy_bot + 0.14, "Synthesize\n& Screen", fontsize=6.6, fontweight="bold",
            color=C_AMBER, ha="center", va="bottom", zorder=9)

    draw_arrow(ax, nm_x - 0.04, cy_bot, nl_x + nl_w + 0.05, cy_bot, color=C_AMBER, lw=2.0, mutation_scale=14)
    ax.text(0.5 * (nm_x + nl_x + nl_w), cy_bot + 0.13, r"$(x_i, y_i, r_i)$", fontsize=7.2, fontweight="bold",
            color=C_AMBER, ha="center", va="bottom", zorder=9)

    # Vertical loop arrows connecting Top Cards <-> Bottom Strip
    # 1) Stage 3 bottom -> Node R top
    x_down = s3_x + s3_w / 2.0
    draw_arrow(ax, x_down, s3_y - 0.03, x_down, bot_y + bot_h + 0.03, color=C_TEAL, lw=2.1, mutation_scale=14)
    ax.text(x_down + 0.14, 0.5 * (s3_y + bot_y + bot_h), r"Query $\mathcal{B}_r$",
            fontsize=7.5, fontweight="bold", color=C_TEAL, ha="left", va="center", zorder=9)

    # 2) Node L top -> Stage 1 bottom
    x_up1 = s1_x + s1_w / 2.0
    draw_arrow(ax, x_up1, bot_y + bot_h + 0.03, x_up1, s1_y - 0.03, color=C_NAVY, lw=2.1, mutation_scale=14)
    ax.text(x_up1 + 0.14, 0.5 * (s1_y + bot_y + bot_h), r"Next Round ($r \leftarrow r+1$)",
            fontsize=7.4, fontweight="bold", color=C_NAVY, ha="left", va="center", zorder=9)

    # 3) Direct dashed observation tap from Wet-Lab Screening -> Stage 2 (censored targets)
    x_up2 = s2_x + s2_w / 2.0
    draw_arrow(ax, x_up2, bot_y + bot_h + 0.03, x_up2, s2_y - 0.03, color=C_RED_BD, lw=1.7, ls="--", mutation_scale=13)
    ax.text(x_up2 + 0.14, 0.5 * (s2_y + bot_y + bot_h), r"Censored targets $y_i \in [c_L, c_U]$",
            fontsize=7.3, fontweight="bold", color=C_RED, ha="left", va="center", zorder=9)

    png_path = os.path.join(OUT_DIR, "fig0_workflow_overview.png")
    pdf_path = os.path.join(OUT_DIR, "fig0_workflow_overview.pdf")
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor="#FFFFFF")
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.06, facecolor="#FFFFFF")
    plt.close(fig)
    print(f"Saved: {png_path} ({os.path.getsize(png_path):,} bytes)")
    print(f"Saved: {pdf_path} ({os.path.getsize(pdf_path):,} bytes)")


if __name__ == "__main__":
    build_workflow_figure()
