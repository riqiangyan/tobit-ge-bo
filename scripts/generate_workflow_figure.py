"""Generate publication-grade 2x2 closed-loop schematic (Fig. 1) for TobitGE-BO.

Balanced 1.69:1 two-column journal layout (12.2 x 7.2 in) combining minimalist
scientific illustrations (3D protein ribbon structure & 96-well screening plate)
with mathematically exact vector plots and STIX equations aligned to Algorithm 1:
  - Panel (a) Top-Left:     Offline protein encoding & parallel GP prior (m_theta, K_theta)
  - Panel (b) Top-Right:    Exact inverse convex censored assay <-> concave canonical warping,
                            consistent log-likelihood l_i(f_i), and concave Laplace MAP
  - Panel (c) Bottom-Right: Exact sequential GP-BUCB-PE rank-1 Schur covariance downdate
                            (b = 0 pure exploit star; b = 1, 2 on exact downdated UCB rims)
  - Panel (d) Bottom-Left:  Wet-lab 96-well functional screening & library update D_r
                            routing strictly back to Panel (b) without re-running ESM-2.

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
from PIL import Image

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(REPO_ROOT, "results", "figures")
ASSETS_DIR = os.path.join(OUT_DIR, "assets")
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
            (x, y), w, h,
            boxstyle=f"round,pad=0.0,rounding_size={r}",
            facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder,
        )
    ax.add_patch(p)
    return p


def draw_arrow(ax, x0, y0, x1, y1, color="#262626", lw=1.15, ls="-", ms=10.5, zorder=8):
    arr = FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle="-|>,head_length=0.46,head_width=0.25",
        color=color, linewidth=lw, linestyle=ls, mutation_scale=ms,
        shrinkA=0.0, shrinkB=0.0, zorder=zorder,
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
    return np.clip(base ** (1.0 / lam) - delta, 0.0, 1.3)


def build_workflow_figure():
    set_academic_style()

    # Balanced golden-ratio 2x2 journal layout (12.2 x 7.25 in -> 1.68 : 1)
    FIG_W, FIG_H = 12.2, 7.25
    fig = plt.figure(figsize=(FIG_W, FIG_H), facecolor="#FFFFFF")

    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, FIG_W)
    ax.set_ylim(0.0, FIG_H)
    ax.axis("off")

    # Restrained academic palette
    INK = "#1A1A1A"
    SUB = "#4B5563"
    BORDER = "#CBD5E1"
    BLUE = "#2B5B84"
    BLUE_LT = "#EBF2F8"
    RED = "#B44133"
    RED_LT = "#FBECE9"
    AMBER = "#B56A14"
    AMBER_LT = "#FDF3E3"
    TEAL = "#1F6E65"

    def add_inset(x, y, w, h):
        return fig.add_axes([x / FIG_W, y / FIG_H, w / FIG_W, h / FIG_H])

    def place_image(img_path, x, y, w, h, zorder=3):
        im = np.asarray(Image.open(img_path).convert("RGB"))
        ih, iw = im.shape[:2]
        # Fit preserving exact aspect ratio inside (x, y, w, h)
        scale = min(w / iw, h / ih)
        dw, dh = iw * scale, ih * scale
        ox = x + 0.5 * (w - dw)
        oy = y + 0.5 * (h - dh)
        ax.imshow(im, extent=(ox, ox + dw, oy, oy + dh), aspect="auto", interpolation="antialiased", zorder=zorder)

    # =========================================================================
    # 2x2 Panel Geometry (zero empty lopsided voids)
    # =========================================================================
    col1_x, col1_w = 0.18, 5.10
    col2_x, col2_w = 5.82, 6.20

    row1_y, row1_h = 3.92, 3.16  # Top row: (a) & (b)
    row2_y, row2_h = 0.18, 3.16  # Bottom row: (d) & (c)

    for px, py, pw, ph, title in [
        (col1_x, row1_y, col1_w, row1_h, "(a) Protein Library & Multimodal GP Prior  (precomputed once)"),
        (col2_x, row1_y, col2_w, row1_h, "(b) Global-Epistasis Warped Tobit GP Surrogate"),
        (col2_x, row2_y, col2_w, row2_h, "(c) Latent Portfolio Batch Acquisition (GP-BUCB-PE)"),
        (col1_x, row2_y, col1_w, row2_h, "(d) Wet-Lab Screening & Closed-Loop DBTL Update"),
    ]:
        draw_box(ax, px, py, pw, ph, fc="#FFFFFF", ec=BORDER, lw=0.9, ls="--", r=0.06, zorder=1)
        ax.text(px + 0.14, py + ph - 0.21, title, fontsize=8.7, fontweight="bold", color=INK, ha="left", va="center", zorder=5)

    # =========================================================================
    # PANEL (a) TOP-LEFT: 3D Protein Ribbon + Parallel ESM-2 Prior & Composite Kernel
    # =========================================================================
    # Left sub-zone: ChimeraX-style 3D protein ribbon structure + residue mutation strip
    protein_img = os.path.join(ASSETS_DIR, "protein_ribbon.png")
    place_image(protein_img, col1_x + 0.14, row1_y + 0.88, 1.82, 1.82, zorder=3)

    ax.text(col1_x + 1.05, row1_y + 0.72, r"Wild-type $x^{\mathrm{wt}}$ & mutants $x \in \mathcal{X}$",
            fontsize=7.0, color=INK, ha="center", va="center", zorder=4)

    # Compact residue mutation strip under protein
    aas = ["M", "K", "V", "D", "…", "G", "W", "L", "F"]
    mut_pos = {2, 3, 6, 8}
    rx0 = col1_x + 0.16
    for idx, aa in enumerate(aas):
        rx = rx0 + idx * 0.200
        is_m = idx in mut_pos
        draw_box(ax, rx, row1_y + 0.34, 0.172, 0.22,
                 fc=RED_LT if is_m else "#FFFFFF", ec=RED if is_m else "#9CA3AF",
                 lw=0.75 if is_m else 0.55, r=0.02, zorder=4)
        ax.text(rx + 0.086, row1_y + 0.45, aa, fontsize=6.4, fontweight="bold" if is_m else "normal",
                color=RED if is_m else INK, ha="center", va="center", zorder=5)
    ax.text(col1_x + 1.05, row1_y + 0.16, "Combinatorial & full-length DMS",
            fontsize=6.6, color=SUB, ha="center", va="center", zorder=4)

    # Right sub-zone: Two PARALLEL boxes (Prior Mean & Composite Kernel)
    m_x, m_y, m_w, m_h = col1_x + 2.26, row1_y + 1.56, 2.54, 1.16
    k_x, k_y, k_w, k_h = col1_x + 2.26, row1_y + 0.18, 2.54, 1.22

    # Clean parallel fork from protein/sequence zone -> BOTH m_theta and k_theta
    x_fork = col1_x + 2.08
    ym_mid = m_y + m_h / 2.0
    yk_mid = k_y + k_h / 2.0
    y_src = 0.5 * (ym_mid + yk_mid)
    ax.plot([col1_x + 1.96, x_fork], [y_src, y_src], color=INK, lw=0.95, zorder=3)
    ax.plot([x_fork, x_fork], [yk_mid, ym_mid], color=INK, lw=0.95, zorder=3)
    draw_arrow(ax, x_fork, ym_mid, m_x - 0.02, ym_mid, color=INK, lw=0.95, ms=8.5)
    draw_arrow(ax, x_fork, yk_mid, k_x - 0.02, yk_mid, color=INK, lw=0.95, ms=8.5)

    # Box 1: ESM-2 Prior Mean
    draw_box(ax, m_x, m_y, m_w, m_h, fc="#FFFFFF", ec="#4B5563", lw=0.85, r=0.03, zorder=2)
    ax.text(m_x + 0.09, m_y + 0.99, "ESM-2 (650M) Prior Mean",
            fontsize=7.6, fontweight="bold", color=BLUE, ha="left", va="center", zorder=4)
    ax.text(m_x + m_w / 2.0, m_y + 0.61,
            r"$z_{\mathrm{ESM2}}(x)=\sum_{p\in\mathcal{M}(x)}\log\frac{P(x_p\mid x^{\mathrm{wt}}_{-p})}{P(x^{\mathrm{wt}}_p\mid x^{\mathrm{wt}}_{-p})}$",
            fontsize=7.8, color=INK, ha="center", va="center", zorder=4)
    ax.text(m_x + m_w / 2.0, m_y + 0.19,
            r"$m_\theta(x)=\beta_0+\beta_1\,\tilde{z}_{\mathrm{ESM2}}(x)$",
            fontsize=8.1, color=INK, ha="center", va="center", zorder=4)

    # Box 2: Additive-Epistatic Composite Kernel
    draw_box(ax, k_x, k_y, k_w, k_h, fc="#FFFFFF", ec="#4B5563", lw=0.85, r=0.03, zorder=2)
    ax.text(k_x + 0.09, k_y + 1.04, "Epistatic Composite Kernel",
            fontsize=7.6, fontweight="bold", color=BLUE, ha="left", va="center", zorder=4)
    ax.text(k_x + k_w / 2.0, k_y + 0.75,
            r"$\phi(x)=[\phi_{\mathrm{add}},\;\phi_{\mathrm{phys}},\;\phi_{\mathrm{ESM2}}]$",
            fontsize=7.8, color=SUB, ha="center", va="center", zorder=4)
    ax.text(k_x + k_w / 2.0, k_y + 0.44,
            r"$k_\theta=\sigma_{\mathrm{add}}^2 k_{\mathrm{add}}+\sigma_{\mathrm{epi}}^2 k_{\mathrm{M5/2}}+\sigma_{\mathrm{batch}}^2\,\mathbb{I}[r\!=\!r']$",
            fontsize=7.3, color=INK, ha="center", va="center", zorder=4)
    ax.text(k_x + k_w / 2.0, k_y + 0.15,
            r"Lengthscale bound $\ell\geq\ell_{\min}=2.0$",
            fontsize=6.9, color=SUB, ha="center", va="center", zorder=4)

    # Merge bracket INSIDE Panel (a) right edge -> single arrow into Panel (b)
    x_merge = col1_x + col1_w - 0.12
    ax.plot([m_x + m_w, x_merge], [ym_mid, ym_mid], color=INK, lw=0.95, zorder=3)
    ax.plot([k_x + k_w, x_merge], [yk_mid, yk_mid], color=INK, lw=0.95, zorder=3)
    ax.plot([x_merge, x_merge], [yk_mid, ym_mid], color=INK, lw=0.95, zorder=3)
    draw_arrow(ax, x_merge, y_src, col2_x - 0.03, y_src, color=INK, lw=1.25, ms=10.5)
    mid_ab = 0.5 * (col1_x + col1_w + col2_x)
    ax.text(mid_ab, y_src + 0.14, "GP Prior", fontsize=7.3, fontweight="bold", color=INK, ha="center", va="bottom")
    ax.text(mid_ab, y_src - 0.14, r"$(m_\theta,K_\theta)$", fontsize=7.5, color=SUB, ha="center", va="top")

    # =========================================================================
    # PANEL (b) TOP-RIGHT: Exact Censored Readouts <-> Canonical Warping + Tobit Laplace
    # =========================================================================
    c_L, c_U = 0.14, 0.66
    lam_demo, del_demo = 0.28, 0.05
    tau_L = float(canonical_boxcox(np.array([c_L]), lam_demo, del_demo)[0])
    tau_U = float(canonical_boxcox(np.array([c_U]), lam_demo, del_demo)[0])

    # --- Plot 1: Mathematically Exact Censored Assay Readouts ---
    ax_obs = add_inset(col2_x + 0.56, row1_y + 1.54, 2.04, 1.10)
    rng = np.random.default_rng(19)
    fg = np.linspace(-0.22, 1.06, 240)
    y_true = np.where(fg <= 0.0, 0.0, inv_canonical_boxcox(np.clip(fg, 0.0, 1.06), lam_demo, del_demo))

    ax_obs.axhspan(0.0, c_L, color=RED_LT, alpha=0.95, zorder=1)
    ax_obs.axhspan(c_U, 1.06, color=AMBER_LT, alpha=0.95, zorder=1)
    ax_obs.axhline(c_L, color=RED, ls="--", lw=0.85, zorder=3)
    ax_obs.axhline(c_U, color=AMBER, ls="--", lw=0.85, zorder=3)
    # Uncensored underlying inverse global-epistasis curve (dotted across full latent domain)
    ax_obs.plot(fg, y_true, color="#9CA3AF", ls=":", lw=1.0, zorder=2)
    # Observed active + ceiling-saturated curve (no solid wall above red background dots on left!)
    mask_active_ceil = fg >= tau_L
    ax_obs.plot(fg[mask_active_ceil], np.minimum(y_true[mask_active_ceil], c_U), color=INK, lw=1.2, zorder=3)

    # Left-censored dead/background variants strictly inside y <= c_L (adaptive floor + LOD)
    f_L = np.array([-0.17, -0.11, -0.05, 0.02, 0.09, 0.16, 0.23, 0.30])
    y_L = np.array([0.04, 0.08, 0.03, 0.10, 0.05, 0.13, 0.08, 0.135])
    ax_obs.scatter(f_L, y_L, s=13, color=RED, edgecolor="#FFFFFF", lw=0.25, zorder=6)

    # Active uncensored observations scattered around exact convex inverse curve in (c_L, c_U)
    f_O = np.array([0.39, 0.45, 0.51, 0.58, 0.64, 0.70, 0.75, 0.80])
    y_O = np.clip(inv_canonical_boxcox(f_O + rng.normal(0, 0.026, len(f_O)), lam_demo, del_demo), c_L + 0.03, c_U - 0.03)
    ax_obs.scatter(f_O, y_O, s=15, color=BLUE, edgecolor="#FFFFFF", lw=0.35, zorder=6)

    # Right-censored ceiling points: ALL 3 open gray circles sit EXACTLY ON y_true(f) > c_U
    # and project cleanly down via dotted drop lines onto downward triangles ON y = c_U (no double arrowhead!)
    f_U = np.array([0.87, 0.93, 0.99])
    y_U_true = inv_canonical_boxcox(f_U, lam_demo, del_demo)
    ax_obs.scatter(f_U, y_U_true, s=13, facecolors="#FFFFFF", edgecolors="#6B7280", lw=0.8, zorder=6)
    for xu, yu in zip(f_U, y_U_true):
        ax_obs.plot([xu, xu], [c_U + 0.02, yu - 0.025], color=AMBER, ls=":", lw=1.0, zorder=5)
    ax_obs.scatter(f_U, np.full(len(f_U), c_U), s=20, color=AMBER, marker="v", edgecolor="#FFFFFF", lw=0.3, zorder=7)

    # Region labels strictly inside their own zones and matching Section IV.C (y >= c_U, y <= c_L)
    ax_obs.text(-0.18, 0.84, r"Ceiling $\mathcal{U}$ ($y \geq c_U$)", fontsize=6.4, color=AMBER, fontweight="bold")
    ax_obs.text(0.42, 0.045, r"Dead $\mathcal{L}$ ($y \leq c_L$)", fontsize=6.4, color=RED, fontweight="bold")
    ax_obs.text(0.06, 0.43, r"Active $\mathcal{O}$", fontsize=6.7, color=BLUE, fontweight="bold")

    ax_obs.set_xlim(-0.22, 1.06)
    ax_obs.set_ylim(-0.01, 1.06)
    ax_obs.set_xticks([])
    ax_obs.set_yticks([c_L, c_U])
    ax_obs.set_yticklabels([r"$c_L$", r"$c_U$"], fontsize=7.2)
    ax_obs.set_xlabel(r"Latent potential $f(x)$", fontsize=7.0, labelpad=2.0, color=INK)
    ax_obs.set_ylabel(r"Observed $y$", fontsize=7.0, labelpad=1.5, color=INK)
    ax_obs.set_title("Censored Assay Readouts", fontsize=7.6, color=INK, pad=3.5)
    ax_obs.spines["top"].set_visible(False)
    ax_obs.spines["right"].set_visible(False)

    # Warping arrow Plot 1 -> Plot 2
    draw_arrow(ax, col2_x + 2.74, row1_y + 2.09, col2_x + 3.42, row1_y + 2.09, color=RED, lw=1.25, ms=10)
    ax.text(col2_x + 3.08, row1_y + 2.20, r"$\tilde{w}_\psi(y)$", fontsize=8.8, color=RED, ha="center", va="bottom")
    ax.text(col2_x + 3.08, row1_y + 1.96, "Linearize", fontsize=6.5, color=SUB, ha="center", va="top")

    # --- Plot 2: Exact 1-to-1 Matching Canonical Box-Cox Map (single bijective curve!) ---
    ax_w = add_inset(col2_x + 3.92, row1_y + 1.54, 1.66, 1.10)
    yg = np.linspace(0.0, 1.0, 200)
    w1 = canonical_boxcox(yg, lam_demo, del_demo)

    ax_w.plot([0, 1], [0, 1], color="#9CA3AF", ls="--", lw=0.85)
    ax_w.plot(yg, w1, color=RED, lw=1.75)

    ax_w.plot([c_L, c_L], [0, tau_L], color=RED, ls=":", lw=0.85)
    ax_w.plot([0, c_L], [tau_L, tau_L], color=RED, ls=":", lw=0.85)
    ax_w.scatter([c_L], [tau_L], s=15, color=RED, zorder=6)

    ax_w.plot([c_U, c_U], [0, tau_U], color=AMBER, ls=":", lw=0.85)
    ax_w.plot([0, c_U], [tau_U, tau_U], color=AMBER, ls=":", lw=0.85)
    ax_w.scatter([c_U], [tau_U], s=15, color=AMBER, marker="v", zorder=6)
    ax_w.scatter([0, 1], [0, 1], s=14, color=INK, zorder=7)

    ax_w.text(0.42, 0.34, "Identity", fontsize=6.2, color="#6B7280", rotation=32)
    ax_w.text(0.20, 0.08, r"$\tilde{w}_\psi:[0,1]\!\to\![0,1]$", fontsize=6.4, color=RED, zorder=8,
              bbox=dict(boxstyle="square,pad=0.10", facecolor="#FFFFFF", edgecolor="none", alpha=0.9))

    ax_w.set_xlim(-0.03, 1.05)
    ax_w.set_ylim(-0.03, 1.06)
    ax_w.set_xticks([0, c_L, c_U, 1])
    ax_w.set_xticklabels(["0", r"$c_L$", r"$c_U$", "1"], fontsize=6.7)
    ax_w.set_yticks([0, tau_L, tau_U, 1])
    ax_w.set_yticklabels(["0", r"$\tau_L$", r"$\tau_U$", "1"], fontsize=6.7)
    ax_w.set_xlabel(r"Normalized $y$", fontsize=7.0, labelpad=1.2, color=INK)
    ax_w.set_ylabel(r"$\tilde{w}_\psi(y)$", fontsize=7.1, labelpad=1.0, color=INK)
    ax_w.set_title("Canonical Global-Epistasis Map", fontsize=7.6, color=INK, pad=3.5)
    ax_w.spines["top"].set_visible(False)
    ax_w.spines["right"].set_visible(False)

    # Causal bus: Both top plots -> Tobit Log-Likelihood -> Laplace MAP & Implicit Autodiff
    lk_x, lk_y, lk_w, lk_h = col2_x + 0.16, row1_y + 0.16, 2.86, 0.96
    lp_x, lp_y, lp_w, lp_h = lk_x + lk_w + 0.22, row1_y + 0.16, 2.80, 0.96

    y_bus = row1_y + 1.19
    ax.plot([col2_x + 1.58, col2_x + 1.58], [row1_y + 1.25, y_bus], color=INK, lw=0.9, zorder=3)
    ax.plot([col2_x + 4.75, col2_x + 4.75], [row1_y + 1.25, y_bus], color=INK, lw=0.9, zorder=3)
    ax.plot([col2_x + 1.58, col2_x + 4.75], [y_bus, y_bus], color=INK, lw=0.9, zorder=3)
    draw_arrow(ax, lk_x + lk_w / 2.0, y_bus, lk_x + lk_w / 2.0, lk_y + lk_h + 0.02, color=INK, lw=0.95, ms=8.5)

    # Box: Consistent Per-Datum Tobit Log-Likelihood
    draw_box(ax, lk_x, lk_y, lk_w, lk_h, fc="#FFFFFF", ec="#4B5563", lw=0.85, r=0.03, zorder=2)
    ax.text(lk_x + 0.09, lk_y + 0.81, r"Tobit Log-Likelihood $\ell_i(f_i)$",
            fontsize=7.5, fontweight="bold", color=RED, ha="left", va="center", zorder=4)
    ax.text(lk_x + 0.09, lk_y + 0.56,
            r"$\mathcal{O}:\;\log\mathcal{N}(\tilde{w}_\psi(y_i)\mid f_i,\sigma_n^2)+\log\tilde{w}'_\psi(y_i)$",
            fontsize=6.9, color=BLUE, ha="left", va="center", zorder=4)
    ax.text(lk_x + 0.09, lk_y + 0.34,
            r"$\mathcal{L}:\;\log\Phi((\tau_L-f_i)/\sigma_n)$  (adaptive $c_L$)",
            fontsize=7.0, color=RED, ha="left", va="center", zorder=4)
    ax.text(lk_x + 0.09, lk_y + 0.13,
            r"$\mathcal{U}:\;\log\Phi((f_i-\tau_U)/\sigma_n)$  (ceiling $c_U$)",
            fontsize=7.0, color=AMBER, ha="left", va="center", zorder=4)

    draw_arrow(ax, lk_x + lk_w + 0.02, lk_y + lk_h / 2.0, lp_x - 0.02, lp_y + lp_h / 2.0, color=INK, lw=0.95, ms=8.5)

    # Box: Concave Laplace MAP & 1-Step Implicit Autodiff
    draw_box(ax, lp_x, lp_y, lp_w, lp_h, fc="#FFFFFF", ec="#4B5563", lw=0.85, r=0.03, zorder=2)
    ax.text(lp_x + 0.09, lp_y + 0.81, "Laplace MAP & Implicit Autodiff",
            fontsize=7.5, fontweight="bold", color=RED, ha="left", va="center", zorder=4)
    ax.text(lp_x + 0.09, lp_y + 0.57,
            r"Concave: $-\nabla^2\Psi=K_\theta^{-1}+\mathrm{diag}(W)\succ 0$",
            fontsize=6.8, color=INK, ha="left", va="center", zorder=4)
    ax.text(lp_x + 0.09, lp_y + 0.35,
            r"Damped Newton (7–9) + $\partial f_1/\partial\eta=d\hat{f}^*/d\eta$ + CF",
            fontsize=6.6, color=INK, ha="left", va="center", zorder=4)
    ax.text(lp_x + 0.09, lp_y + 0.13,
            r"Batch drift $\sigma_{\mathrm{batch}}^2$ projected out at prediction",
            fontsize=6.7, color=SUB, ha="left", va="center", zorder=4)

    # =========================================================================
    # VERTICAL ARROW: Panel (b) -> Panel (c)
    # =========================================================================
    x_bc = col2_x + col2_w * 0.62
    draw_arrow(ax, x_bc, row1_y - 0.02, x_bc, row2_y + row2_h + 0.03, color=INK, lw=1.25, ms=10.5)
    ax.text(x_bc + 0.14, 0.5 * (row1_y + row2_y + row2_h), r"Latent posterior $(\mu_*, \Sigma_*)$",
            fontsize=7.4, fontweight="bold", color=INK, ha="left", va="center")

    # =========================================================================
    # PANEL (c) BOTTOM-RIGHT: 100% Mathematically Exact GP-BUCB-PE Sequential Downdate
    # =========================================================================
    ax_acq = add_inset(col2_x + 0.52, row2_y + 0.46, 3.12, 2.16)
    xg = np.linspace(0.0, 10.0, 300)
    # 3 clearly separated latent modes so b=0, b=1, b=2 demonstrate unambiguous peak jumping
    mu = (
        0.58 * np.exp(-0.5 * ((xg - 2.1) / 0.85) ** 2)
        + 0.47 * np.exp(-0.5 * ((xg - 7.6) / 0.95) ** 2)
        + 0.36 * np.exp(-0.5 * ((xg - 4.9) / 0.85) ** 2)
    )
    # Smooth well-behaved prior std
    sig0 = 0.24 + 0.05 * np.exp(-0.5 * ((xg - 7.7) / 1.1) ** 2) + 0.04 * np.exp(-0.5 * ((xg - 4.8) / 1.0) ** 2)
    beta_plot = 1.55  # EXACT same beta used for BOTH selection AND curve plotting!

    K0 = (sig0[:, None] * sig0[None, :]) * np.exp(-0.5 * ((xg[:, None] - xg[None, :]) / 0.72) ** 2)
    sn2 = 0.0012  # small latent noise so rank-1 Schur pinch onto mu(x) is crisp!

    # Step 0 (b=0): Pure exploitation anchor beta_0 = 0 -> argmax mu
    i0 = int(np.argmax(mu))
    c0 = K0[:, i0]
    K1 = K0 - np.outer(c0, c0) / (K0[i0, i0] + sn2)
    sig1 = np.sqrt(np.clip(np.diag(K1), 1e-8, None))
    ucb1 = mu + beta_plot * sig1

    # Step 1 (b=1): argmax (mu + beta * sig1)
    i1 = int(np.argmax(ucb1))
    c1 = K1[:, i1]
    K2 = K1 - np.outer(c1, c1) / (K1[i1, i1] + sn2)
    sig2 = np.sqrt(np.clip(np.diag(K2), 1e-8, None))
    ucb2 = mu + beta_plot * sig2

    # Step 2 (b=2): argmax (mu + beta * sig2)
    i2 = int(np.argmax(ucb2))
    c2 = K2[:, i2]
    K3 = K2 - np.outer(c2, c2) / (K2[i2, i2] + sn2)
    sig3 = np.sqrt(np.clip(np.diag(K3), 1e-8, None))

    # Plot strictly consistent curves:
    # 1) Initial UCB^(0) light band (dashed upper rim shows why naive UCB would re-pick around x_0)
    ax_acq.fill_between(xg, mu - beta_plot * sig0, mu + beta_plot * sig0,
                        color="#EEF2F6", alpha=1.0, zorder=1, label=r"Initial $\mu_* \pm \beta\sigma^{(0)}$")
    ax_acq.plot(xg, mu + beta_plot * sig0, color="#94A3B8", ls="--", lw=0.85, zorder=2)

    # 2) Post b=0 downdate upper rim (UCB^(1)) where b=1 is strictly selected
    ax_acq.plot(xg, ucb1, color=AMBER, ls="-", lw=1.05, alpha=0.88, zorder=4, label=r"$\mathrm{UCB}^{(1)}$ after $b\!=\!0$")

    # 3) Post b=0,1 downdate upper rim (UCB^(2)) where b=2 is strictly selected (draw cleanly over right & middle)
    ax_acq.plot(xg, ucb2, color=TEAL, ls=(0, (3.2, 1.8)), lw=1.1, alpha=0.92, zorder=5, label=r"$\mathrm{UCB}^{(2)}$ after $b\!=\!1$")

    # 4) Final post-downdate posterior band mu +/- beta*sig3 pinching tightly at ALL THREE selected points!
    ax_acq.fill_between(xg, mu - beta_plot * sig3, mu + beta_plot * sig3,
                        color="#BDD4E7", alpha=0.72, zorder=3, label=r"Collapsed $\mu_* \pm \beta\sigma^{(3)}$")

    # 5) Latent mean curve mu_*(x) (explicitly included in legend!)
    ax_acq.plot(xg, mu, color=BLUE, lw=1.65, zorder=6, label=r"Latent mean $\mu_*(x)$")

    # Vertical dotted drop guides linking selected UCB points (b=1, b=2) down to their collapsed waists on mu(x)
    ax_acq.plot([xg[i1], xg[i1]], [mu[i1], ucb1[i1]], color=AMBER, ls=":", lw=0.85, zorder=5)
    ax_acq.plot([xg[i2], xg[i2]], [mu[i2], ucb2[i2]], color=TEAL, ls=":", lw=0.85, zorder=5)

    # Exact markers strictly ON their selecting curves!
    ax_acq.scatter([xg[i0]], [mu[i0]], s=58, marker="*", color=RED, edgecolor="#FFFFFF", lw=0.35, zorder=9)
    ax_acq.scatter([xg[i1]], [ucb1[i1]], s=28, marker="o", color=AMBER, edgecolor="#FFFFFF", lw=0.45, zorder=9)
    ax_acq.scatter([xg[i2]], [ucb2[i2]], s=26, marker="D", color=TEAL, edgecolor="#FFFFFF", lw=0.45, zorder=9)

    ax_acq.annotate(r"$b=0$ ($\beta_0=0$)", xy=(xg[i0] - 0.05, mu[i0] + 0.03), xytext=(0.14, 1.07),
                    fontsize=6.5, fontweight="bold", color=RED,
                    arrowprops=dict(arrowstyle="->", color=RED, lw=0.8, shrinkA=0, shrinkB=2))
    ax_acq.annotate(r"$b=1$", xy=(xg[i1], ucb1[i1] + 0.02), xytext=(8.25, 1.06),
                    fontsize=6.5, fontweight="bold", color=AMBER,
                    arrowprops=dict(arrowstyle="->", color=AMBER, lw=0.8, shrinkA=0, shrinkB=2))
    ax_acq.annotate(r"$b=2$", xy=(xg[i2], ucb2[i2] + 0.02), xytext=(4.35, 1.06),
                    fontsize=6.5, fontweight="bold", color=TEAL,
                    arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.8, shrinkA=0, shrinkB=2))

    ax_acq.legend(loc="lower center", ncol=2, frameon=True, facecolor="#FFFFFF", framealpha=0.92,
                  edgecolor="none", fontsize=5.35, handlelength=1.25, columnspacing=0.65,
                  borderpad=0.20, labelspacing=0.14)

    ax_acq.set_xlim(0.0, 10.0)
    ax_acq.set_ylim(-0.62, 1.24)
    ax_acq.set_xticks([])
    ax_acq.set_yticks([])
    ax_acq.set_xlabel(r"Unseen pool $\mathcal{U}_{r-1}=\mathcal{X}\setminus\mathcal{D}_{r-1}$ (top-$M$ shortlist)",
                      fontsize=6.9, labelpad=2.5, color=INK)
    ax_acq.set_ylabel(r"Latent potential $f(x)$", fontsize=7.0, labelpad=1.5, color=INK)
    ax_acq.set_title("Sequential Schur Variance Collapse", fontsize=7.6, color=INK, pad=3.5)
    ax_acq.spines["top"].set_visible(False)
    ax_acq.spines["right"].set_visible(False)

    # Right sub-zone of Panel (c): Exact GP-BUCB-PE Algorithm Box
    ac_x, ac_y, ac_w, ac_h = col2_x + 3.80, row2_y + 0.34, 2.24, 2.34
    draw_box(ax, ac_x, ac_y, ac_w, ac_h, fc="#FFFFFF", ec="#4B5563", lw=0.85, r=0.03, zorder=2)
    ax.text(ac_x + 0.10, ac_y + 2.14, "Rank-1 Schur Batching",
            fontsize=7.6, fontweight="bold", color=TEAL, ha="left", va="center", zorder=4)
    ax.text(ac_x + 0.10, ac_y + 1.85,
            r"1. Slot $b=0$: $\beta_0=0$ (exploit)",
            fontsize=7.0, color=RED, ha="left", va="center", zorder=4)
    ax.text(ac_x + 0.10, ac_y + 1.57,
            r"2. Slots $b=1\ldots B\!-\!1$: $\beta_b=\beta$",
            fontsize=7.0, color=INK, ha="left", va="center", zorder=4)
    ax.text(ac_x + ac_w / 2.0, ac_y + 1.23,
            r"$i^*_b = \arg\max_{i\notin\mathcal{B}_r}\left(\mu_i + \beta_b\sqrt{\Sigma^{(b)}_{ii}}\right)$",
            fontsize=7.1, color=INK, ha="center", va="center", zorder=4)
    ax.text(ac_x + ac_w / 2.0, ac_y + 0.72,
            r"$\Sigma^{(b+1)} = \Sigma^{(b)} - \frac{\Sigma^{(b)}_{:,i^*_b}(\Sigma^{(b)}_{:,i^*_b})^\top}{\Sigma^{(b)}_{i^*_b,i^*_b} + \sigma_n^2}$",
            fontsize=8.0, color=INK, ha="center", va="center", zorder=4)
    ax.text(ac_x + ac_w / 2.0, ac_y + 0.24,
            r"Monotonic $\tilde{w}_\psi \Rightarrow \arg\max_x\, f = \arg\max_x\, y_{\mathrm{true}}$",
            fontsize=6.3, color=SUB, ha="center", va="center", zorder=4)

    # =========================================================================
    # HORIZONTAL ARROW: Panel (c) -> Panel (d)
    # =========================================================================
    y_cd = row2_y + row2_h * 0.48
    draw_arrow(ax, col2_x - 0.02, y_cd, col1_x + col1_w + 0.03, y_cd, color=INK, lw=1.25, ms=10.5)
    mid_cd = 0.5 * (col1_x + col1_w + col2_x)
    ax.text(mid_cd, y_cd + 0.14, r"Batch $\mathcal{B}_r$", fontsize=7.3, fontweight="bold", color=INK, ha="center", va="bottom")
    ax.text(mid_cd, y_cd - 0.14, r"$(|\mathcal{B}_r|=B)$", fontsize=7.1, color=SUB, ha="center", va="top")

    # =========================================================================
    # PANEL (d) BOTTOM-LEFT: 96-Well Microplate Illustration + Assay & Library Update
    # =========================================================================
    plate_img = os.path.join(ASSETS_DIR, "microplate_assay.png")
    place_image(plate_img, col1_x + 0.12, row2_y + 0.62, 2.34, 2.06, zorder=3)
    ax.text(col1_x + 1.29, row2_y + 0.40, "96-well functional assay plate",
            fontsize=7.1, color=INK, ha="center", va="center", zorder=4)
    ax.text(col1_x + 1.29, row2_y + 0.19, "(sparse active hits above LOD)",
            fontsize=6.6, color=SUB, ha="center", va="center", zorder=4)

    # Right sub-zone of Panel (d): Assay Artifacts + Dataset Update
    as_x, as_y, as_w, as_h = col1_x + 2.54, row2_y + 1.48, 2.40, 1.20
    up_x, up_y, up_w, up_h = col1_x + 2.54, row2_y + 0.20, 2.40, 1.00

    draw_box(ax, as_x, as_y, as_w, as_h, fc="#FFFFFF", ec="#4B5563", lw=0.85, r=0.03, zorder=2)
    ax.text(as_x + 0.10, as_y + 1.01, "Physical Assay Effects",
            fontsize=7.6, fontweight="bold", color=AMBER, ha="left", va="center", zorder=4)
    ax.text(as_x + 0.10, as_y + 0.72, r"• Left censoring ($y_i \leq c_L$, LOD)",
            fontsize=6.9, color=INK, ha="left", va="center", zorder=4)
    ax.text(as_x + 0.10, as_y + 0.45, r"• Right censoring ($y_i \geq c_U$, ceiling)",
            fontsize=6.9, color=INK, ha="left", va="center", zorder=4)
    ax.text(as_x + 0.10, as_y + 0.19, "• Heteroscedastic noise & plate drift",
            fontsize=6.9, color=INK, ha="left", va="center", zorder=4)

    draw_arrow(ax, as_x + as_w / 2.0, as_y, as_x + as_w / 2.0, up_y + up_h + 0.02, color=INK, lw=0.95, ms=8.5)

    draw_box(ax, up_x, up_y, up_w, up_h, fc="#FAFAFA", ec=INK, lw=0.9, r=0.03, zorder=2)
    ax.text(up_x + 0.10, up_y + 0.81, "DBTL Library Update",
            fontsize=7.6, fontweight="bold", color=RED, ha="left", va="center", zorder=4)
    ax.text(up_x + up_w / 2.0, up_y + 0.49,
            r"$\mathcal{D}_r \leftarrow \mathcal{D}_{r-1} \cup \{(x_i, y_i, r)\}_{i \in \mathcal{B}_r}$",
            fontsize=7.5, color=INK, ha="center", va="center", zorder=4)
    ax.text(up_x + up_w / 2.0, up_y + 0.18,
            r"$\mathcal{U}_r \leftarrow \mathcal{X} \setminus \mathcal{D}_r$   (Round $r = 1 \ldots R$)",
            fontsize=7.0, color=SUB, ha="center", va="center", zorder=4)

    # =========================================================================
    # CLOSED-LOOP RETURN WIRE: Panel (d) -> Center Corridor -> Panel (b) (ZERO CROSSINGS!)
    # =========================================================================
    y_corr = 0.5 * (row1_y + row2_y + row2_h)  # 3.63
    x_d_out = up_x + up_w * 0.72               # 4.45 (right side of Panel d)
    x_b_in = col2_x + 0.92                     # 6.74 (left side of Panel b, well left of x_bc=9.66!)

    ax.plot([x_d_out, x_d_out], [row2_y + row2_h, y_corr], color=RED, lw=1.35, zorder=7)
    ax.plot([x_d_out, x_b_in], [y_corr, y_corr], color=RED, lw=1.35, zorder=7)
    draw_arrow(ax, x_b_in, y_corr, x_b_in, row1_y - 0.03, color=RED, lw=1.35, ms=11, zorder=8)
    ax.text(0.5 * (x_d_out + x_b_in) - 0.05, y_corr + 0.08,
            r"Refit surrogate on $\mathcal{D}_r$ (Round $r \leftarrow r+1$)",
            fontsize=7.3, fontweight="bold", color=RED, ha="center", va="bottom",
            bbox=dict(boxstyle="square,pad=0.06", facecolor="#FFFFFF", edgecolor="none", alpha=0.92), zorder=9)

    png_path = os.path.join(OUT_DIR, "fig0_workflow_overview.png")
    pdf_path = os.path.join(OUT_DIR, "fig0_workflow_overview.pdf")
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor="#FFFFFF")
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.06, facecolor="#FFFFFF")
    plt.close(fig)
    print(f"Saved: {png_path} ({os.path.getsize(png_path):,} bytes)")
    print(f"Saved: {pdf_path} ({os.path.getsize(pdf_path):,} bytes)")


if __name__ == "__main__":
    build_workflow_figure()
