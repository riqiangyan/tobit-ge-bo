"""Generate publication-quality figures (300 DPI PNG + vector PDF) for TobitGE-BO.

Produces 7 data figures harmonized with the Figure 1 architecture palette & typography:
  - fig1_landscape_and_warping: Landscape censoring diagnostics + learned global-epistasis curves
  - fig2_main_trajectories: Multi-round ALDE trajectories across combinatorial landscapes
  - fig3_overall_summary: Aggregated performance, Top-10 quality, and sufficiency hit rates
  - fig4_wetlab_stress_tests: Performance under wet-lab censoring, saturation, noise, & batch drift
  - fig5_ablations_and_offline: Step-by-step component + PLM ablation + offline low-N diagnostics
  - fig6_proteingym_fulllength: Full-length multi-mutant ProteinGym DMS benchmarks (avGFP, AAV2, Pab1)
  - fig7_sensitivity_and_complexity: Threshold misspecification, batch scaling, & Newton convergence
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Unified Academic Visual System (harmonized with Figure 1)
# ---------------------------------------------------------------------------
INK = "#1E293B"
SUB_INK = "#475569"
SPINE_COL = "#64748B"
GRID_COL = "#E2E8F0"
PANEL_BG = "#FAFBFD"

C_CRIMSON = "#C0392B"
C_CRIMSON_DK = "#8E2419"
C_CRIMSON_LT = "#FDF2F1"

C_AMBER = "#D97706"
C_AMBER_DK = "#9A4D04"
C_AMBER_LT = "#FEF7EB"

C_BLUE = "#1E5AA8"
C_BLUE_DK = "#133C73"
C_BLUE_LT = "#EEF4FC"

C_TEAL = "#147A6F"
C_TEAL_DK = "#0D554D"

C_PLUM = "#6B3FA0"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "stix",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.titlecolor": INK,
    "axes.titlepad": 8,
    "axes.labelsize": 9.5,
    "axes.labelcolor": INK,
    "axes.edgecolor": SPINE_COL,
    "axes.linewidth": 0.85,
    "axes.facecolor": PANEL_BG,
    "xtick.labelsize": 8.6,
    "ytick.labelsize": 8.6,
    "xtick.color": SUB_INK,
    "ytick.color": SUB_INK,
    "xtick.major.width": 0.75,
    "ytick.major.width": 0.75,
    "xtick.major.size": 3.2,
    "ytick.major.size": 3.2,
    "legend.fontsize": 8.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID_COL,
    "grid.alpha": 0.85,
    "grid.linewidth": 0.65,
    "grid.linestyle": "--",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.facecolor": "#FFFFFF",
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
})

METHOD_COLORS = {
    "TobitGE-BO (ESM-2)": C_CRIMSON,  # Primary focal
    "TobitGE-BO": C_AMBER,            # Zero-GPU focal
    "TobitGE-TS": "#CA9A2E",          # Ochre
    "StdGP-UCB (ESM-2)": C_BLUE,      # Top PLM baseline
    "StdGP-UCB": "#4A86C8",           # Steel blue
    "StdGP-TS": "#8BB6E0",            # Soft sky
    "LogGP-UCB": C_TEAL,              # Emerald teal
    "AdaLead": "#8D6249",             # Warm umber
    "DNN-Ens-TS": "#9E638B",          # Muted rose-plum
    "RankMLP-UCB": C_PLUM,            # Royal plum
    "Boost-Ens-TS": "#64748B",        # Cool slate
    "ESM2-ZeroShot": "#7F9A47",       # Muted sage
    "Tournament-GA": "#9484B8",       # Soft lavender
    "Random": "#B8C1CC",              # Light silver
}

# (linestyle, linewidth, marker, markersize, zorder, band_alpha)
METHOD_STYLES = {
    "TobitGE-BO (ESM-2)": ("-", 2.5, "o", 5.2, 12, 0.16),
    "TobitGE-BO":         ("-", 2.2, "s", 4.8, 11, 0.13),
    "TobitGE-TS":         ("-", 1.6, "d", 4.0, 9,  0.07),
    "StdGP-UCB (ESM-2)":  ("--", 1.85, "^", 4.6, 10, 0.09),
    "StdGP-UCB":          ("--", 1.45, "v", 3.8, 7,  0.05),
    "StdGP-TS":           (":",  1.25, "<", 3.3, 5,  0.04),
    "LogGP-UCB":          ("-.", 1.65, "D", 4.1, 8,  0.07),
    "AdaLead":            ("-.", 1.65, "h", 4.2, 8,  0.07),
    "DNN-Ens-TS":         ("--", 1.25, "P", 3.6, 6,  0.045),
    "RankMLP-UCB":        ("-.", 1.25, "X", 3.6, 6,  0.045),
    "Boost-Ens-TS":       (":",  1.25, "*", 4.0, 5,  0.04),
    "ESM2-ZeroShot":      (":",  1.45, "x", 4.0, 6,  0.04),
    "Tournament-GA":      (":",  1.25, "+", 4.0, 4,  0.04),
    "Random":             (":",  1.15, None, 0.0, 3, 0.03),
}

DEFAULT_SSMULAS = ["GB1", "TrpB4", "TEV", "T7", "TrpB3A", "TrpB3C", "TrpB3D"]

LANDSCAPE_SIZES = {
    "GB1": "149k",
    "TrpB4": "159k",
    "TEV": "159k",
    "T7": "6.7k",
    "TrpB3A": "8.0k",
    "TrpB3C": "8.0k",
    "TrpB3D": "7.8k",
}


def _soft_tint(hex_col: str, alpha: float = 0.86) -> tuple[float, float, float, float]:
    return to_rgba(hex_col, alpha)


def _style_ax(ax: plt.Axes, grid_axis: str = "both") -> None:
    ax.set_axisbelow(True)
    ax.grid(False)
    if grid_axis in ("x", "y", "both"):
        ax.grid(True, axis=grid_axis, color=GRID_COL, linestyle="--", linewidth=0.65, alpha=0.85)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SPINE_COL)
    ax.spines["bottom"].set_color(SPINE_COL)


def _legend_box(ax_or_fig, *args, **kwargs):
    defaults = dict(
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#CBD5E1",
        framealpha=0.95,
        fancybox=True,
        borderpad=0.45,
        handlelength=1.8,
    )
    defaults.update(kwargs)
    leg = ax_or_fig.legend(*args, **defaults)
    if leg is not None and leg.get_frame() is not None:
        leg.get_frame().set_linewidth(0.75)
    return leg


def _save(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.png", dpi=300, facecolor="#FFFFFF")
    fig.savefig(out_dir / f"{stem}.pdf", facecolor="#FFFFFF")
    plt.close(fig)
    print(f"  Saved {out_dir / (stem + '.png')}")


def plot_fig1_landscape_and_warping(
    summary_csv: Path,
    warping_csv: Path,
    out_dir: Path,
    selected_landscapes: list[str] | None = None,
) -> None:
    df_ls = pd.read_csv(summary_csv)
    target_ls = selected_landscapes if selected_landscapes else DEFAULT_SSMULAS
    sub_ls = df_ls[df_ls["landscape"].isin(target_ls)].copy()
    if len(sub_ls) > 0:
        df_ls = sub_ls
    df_ls = df_ls.sort_values("frac_near_zero_01", ascending=False).reset_index(drop=True)

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.15), gridspec_kw={"width_ratios": [1.18, 1.0]})

    # Panel (a): Grouped Bar — Near-Zero & Epistasis
    ax = axes[0]
    _style_ax(ax, grid_axis="y")
    x = np.arange(len(df_ls))
    w = 0.37
    dead_pct = df_ls["frac_near_zero_01"].to_numpy() * 100.0
    epi_pct = df_ls["epistasis_fraction"].to_numpy() * 100.0

    ax.bar(
        x - w / 2, dead_pct, width=w,
        color=_soft_tint(C_CRIMSON, 0.84), edgecolor=C_CRIMSON_DK, linewidth=0.95,
        label=r"Near-Zero / Dead ($y \leq 0.01$)", zorder=3,
    )
    ax.bar(
        x + w / 2, epi_pct, width=w,
        color=_soft_tint(C_BLUE, 0.80), edgecolor=C_BLUE_DK, linewidth=0.95,
        label=r"Non-Additive Epistasis ($1 - R^2_{\mathrm{add}}$)", zorder=3,
    )

    mean_dead = float(np.mean(dead_pct))
    ax.axhline(mean_dead, color=C_CRIMSON, linestyle=":", linewidth=1.15, alpha=0.70, zorder=2)
    ax.annotate(
        f"Mean dead: {mean_dead:.0f}%",
        xy=(5.55, mean_dead), xytext=(5.55, mean_dead + 11.5),
        color=C_CRIMSON_DK, fontsize=7.6, fontweight="bold", ha="center", va="bottom",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#FFFFFF", edgecolor="#F3C5BF", linewidth=0.7, alpha=0.95),
        arrowprops=dict(arrowstyle="->", color=C_CRIMSON, lw=0.9, shrinkA=1, shrinkB=2),
        zorder=6,
    )

    for i, (dv, ev) in enumerate(zip(dead_pct, epi_pct)):
        ax.text(i - w / 2, dv + 1.3, f"{dv:.0f}%", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=C_CRIMSON_DK)
        ax.text(i + w / 2, ev + 1.3, f"{ev:.0f}%", ha="center", va="bottom", fontsize=7.2, color=C_BLUE_DK)

    ax.set_xticks(x)
    ax.set_xticklabels(df_ls["landscape"], fontsize=8.5, fontweight="bold", color=INK)
    ax.set_ylabel("Fraction of Landscape (%)")
    ax.set_ylim(0, 118)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_title("(a) Severe Zero-Inflation & Epistasis in Real Landscapes")
    _legend_box(ax, loc="upper right", fontsize=7.8)

    # Panel (b): Learned Canonical Global-Epistasis Warping Curves
    ax = axes[1]
    _style_ax(ax, grid_axis="both")
    if warping_csv.exists():
        df_w = pd.read_csv(warping_csv)
        ax.plot([0, 1], [0, 1], color="#94A3B8", linestyle="--", linewidth=1.35, label="Identity (Standard GP)", zorder=2)
        warp_colors = {
            "GB1": C_BLUE,
            "T7": C_AMBER,
            "TrpB3A": C_TEAL,
            "TrpB4": C_PLUM,
        }
        fallback = [C_BLUE, C_AMBER, C_TEAL, C_PLUM, C_CRIMSON]
        max_curve_y = None
        max_curve_x = None
        for idx_l, (lname, grp) in enumerate(df_w.groupby("landscape")):
            grp = grp.sort_values("y_observed")
            col = warp_colors.get(lname, fallback[idx_l % len(fallback)])
            xv = grp["y_observed"].to_numpy()
            yv = grp["w_normalized"].to_numpy()
            ls_w = "--" if lname == "TrpB3A" else "-"
            ax.plot(xv, yv, linewidth=2.3, linestyle=ls_w, color=col, label=lname, zorder=4)
            if max_curve_y is None or float(yv.mean()) > float(max_curve_y.mean()):
                max_curve_x, max_curve_y = xv, yv

        if max_curve_x is not None:
            ax.fill_between(max_curve_x, max_curve_x, max_curve_y, color=C_PLUM, alpha=0.07, zorder=1)
            ax.annotate(
                "Strong concave\nglobal epistasis",
                xy=(0.24, 0.62), xytext=(0.33, 0.45),
                fontsize=7.6, color=C_PLUM, fontweight="bold", ha="left",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="#FFFFFF", edgecolor="#DDD0EC", linewidth=0.65, alpha=0.92),
                arrowprops=dict(arrowstyle="->", color=C_PLUM, lw=1.0, connectionstyle="arc3,rad=-0.14"),
                zorder=5,
            )

        ax.scatter([0, 1], [0, 1], s=28, color=INK, edgecolor="#FFFFFF", linewidth=0.9, zorder=6)
        ax.set_xlim(-0.03, 1.04)
        ax.set_ylim(-0.03, 1.05)
        ax.set_xlabel(r"Observed Normalized Fitness $y$")
        ax.set_ylabel(r"Canonical Learned Latent Scale $\tilde{w}_\psi(y)$")
        ax.set_title(r"(b) Learned Global-Epistasis Warping Curves ($N = 96$)")
        _legend_box(ax, loc="lower right", fontsize=8.0)
    else:
        ax.text(0.5, 0.5, "Warping curves not found", ha="center", va="center")

    fig.tight_layout(w_pad=2.2)
    _save(fig, out_dir, "fig1_landscape_and_warping")


def plot_fig2_main_trajectories(traj_csv: Path, out_dir: Path) -> None:
    df = pd.read_csv(traj_csv)
    landscapes = sorted(df["landscape"].unique())
    n_ls = len(landscapes)
    ncols = min(3, n_ls)
    nrows = int(np.ceil(n_ls / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(4.15 * ncols, 3.45 * nrows), squeeze=False)
    plot_order = [
        "TobitGE-BO (ESM-2)", "TobitGE-BO", "StdGP-UCB (ESM-2)", "StdGP-UCB",
        "LogGP-UCB", "DNN-Ens-TS", "RankMLP-UCB", "Boost-Ens-TS",
        "AdaLead", "Tournament-GA", "Random",
    ]
    present_methods = [m for m in plot_order if m in df["method"].unique()]

    for idx, lname in enumerate(landscapes):
        ax = axes[idx // ncols][idx % ncols]
        _style_ax(ax, grid_axis="both")
        sub = df[df["landscape"] == lname]
        # Draw baselines first, focal proposed methods on top
        for m in reversed(present_methods):
            msub = sub[sub["method"] == m]
            stats = msub.groupby("n_eval")["max_fitness"].agg(["mean", "sem"]).reset_index()
            ls_style, lw, mk, ms, zo, balpha = METHOD_STYLES.get(m, ("-", 1.3, None, 0.0, 5, 0.05))
            color = METHOD_COLORS.get(m, "#555555")
            ax.fill_between(
                stats["n_eval"],
                stats["mean"] - stats["sem"],
                stats["mean"] + stats["sem"],
                color=color, alpha=balpha, linewidth=0, zorder=zo - 1,
            )
            ax.plot(
                stats["n_eval"], stats["mean"],
                label=m, color=color, linestyle=ls_style, linewidth=lw,
                marker=mk, markersize=ms,
                markeredgecolor="#FFFFFF" if mk not in (None, "+", "x") else color,
                markeredgewidth=0.75 if mk not in (None, "+", "x") else 1.1,
                zorder=zo,
            )

        sz_tag = LANDSCAPE_SIZES.get(lname, "")
        title_str = f"({chr(97 + idx)}) {lname}" + (f" ({sz_tag})" if sz_tag else "")
        ax.set_title(title_str)
        ax.set_xticks([32, 64, 96, 128, 160])
        ax.set_xlim(28, 165)
        ax.set_ylim(0.0, 1.05)
        if idx // ncols == nrows - 1:
            ax.set_xlabel("Cumulative Variants Screened")
        if idx % ncols == 0:
            ax.set_ylabel("Best Normalized Fitness Found")

    for idx in range(n_ls, nrows * ncols):
        axes[idx // ncols][idx % ncols].axis("off")

    # Preserve legend order matching plot_order
    handles_map = dict(zip(*reversed(axes[0][0].get_legend_handles_labels())))
    handles = [handles_map[m] for m in present_methods if m in handles_map]
    labels = [m for m in present_methods if m in handles_map]
    _legend_box(
        fig, handles, labels,
        loc="upper center", bbox_to_anchor=(0.5, 1.015),
        ncol=min(6, len(labels)), fontsize=8.3, columnspacing=1.2, handletextpad=0.5,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.915], h_pad=1.6, w_pad=1.3)
    _save(fig, out_dir, "fig2_main_trajectories")


def plot_fig3_overall_summary(raw_csv: Path, out_dir: Path) -> None:
    df = pd.read_csv(raw_csv)
    agg = (
        df.groupby("method", as_index=False)
        .agg(
            final_max=("final_max", "mean"),
            final_max_sem=("final_max", "sem"),
            top10=("final_top10", "mean"),
            top10_sem=("final_top10", "sem"),
            hit80=("hit_80", "mean"),
            hit90=("hit_90", "mean"),
            auc=("auc_max", "mean"),
        )
        .sort_values("final_max", ascending=True)
        .reset_index(drop=True)
    )

    fig, axes = plt.subplots(1, 3, figsize=(13.2, max(4.6, 0.40 * len(agg))), sharey=True)
    y_pos = np.arange(len(agg))
    methods = list(agg["method"])

    # Soft highlight stripes behind proposed TobitGE-BO methods across all 3 panels
    for ax in axes:
        _style_ax(ax, grid_axis="x")
        for i, m in enumerate(methods):
            if m == "TobitGE-BO (ESM-2)":
                ax.axhspan(i - 0.46, i + 0.46, color=C_CRIMSON_LT, zorder=0)
            elif m == "TobitGE-BO":
                ax.axhspan(i - 0.46, i + 0.46, color=C_AMBER_LT, zorder=0)

    def _bar_colors_edges():
        fcs, ecs, lws = [], [], []
        for m in methods:
            c = METHOD_COLORS.get(m, "#64748B")
            is_ours = m in ("TobitGE-BO (ESM-2)", "TobitGE-BO")
            fcs.append(_soft_tint(c, 0.90 if is_ours else 0.76))
            ecs.append(C_CRIMSON_DK if m == "TobitGE-BO (ESM-2)" else (C_AMBER_DK if m == "TobitGE-BO" else c))
            lws.append(1.15 if is_ours else 0.65)
        return fcs, ecs, lws

    fcs, ecs, lws = _bar_colors_edges()
    err_kw = dict(ecolor="#334155", elinewidth=1.0, capsize=2.2, capthick=0.9)

    # Panel (a): Final Best Fitness
    ax = axes[0]
    best_a = int(agg["final_max"].idxmax())
    for i in range(len(agg)):
        ax.barh(
            y_pos[i], agg["final_max"].iloc[i], xerr=agg["final_max_sem"].iloc[i],
            height=0.68, color=fcs[i], edgecolor=ecs[i], linewidth=lws[i],
            error_kw=err_kw, zorder=3,
        )
        v, e = agg["final_max"].iloc[i], agg["final_max_sem"].iloc[i]
        is_hi = i == best_a or methods[i].startswith("TobitGE-BO")
        ax.text(
            v + e + 0.014, i, f"{v:.3f}",
            va="center", fontsize=7.9,
            fontweight="bold" if is_hi else "normal",
            color=INK if is_hi else SUB_INK,
        )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(methods, fontsize=8.6)
    for lbl in ax.get_yticklabels():
        if lbl.get_text() in ("TobitGE-BO (ESM-2)", "TobitGE-BO"):
            lbl.set_fontweight("bold")
            lbl.set_color(C_CRIMSON_DK if "ESM-2" in lbl.get_text() else C_AMBER_DK)
    ax.set_xlabel("Mean Best Fitness (± SEM)")
    ax.set_xlim(0, min(1.02, float(agg["final_max"].max()) + 0.19))
    ax.set_title("(a) Final Best Fitness Across Landscapes")

    # Panel (b): Top-10 Discovered Variant Quality
    ax = axes[1]
    best_b = int(agg["top10"].idxmax())
    for i in range(len(agg)):
        ax.barh(
            y_pos[i], agg["top10"].iloc[i], xerr=agg["top10_sem"].iloc[i],
            height=0.68, color=fcs[i], edgecolor=ecs[i], linewidth=lws[i],
            error_kw=err_kw, zorder=3,
        )
        v, e = agg["top10"].iloc[i], agg["top10_sem"].iloc[i]
        is_hi = i == best_b or methods[i].startswith("TobitGE-BO")
        ax.text(
            v + e + 0.011, i, f"{v:.3f}",
            va="center", fontsize=7.9,
            fontweight="bold" if is_hi else "normal",
            color=INK if is_hi else SUB_INK,
        )
    ax.set_xlabel("Mean Top-10 Fitness (± SEM)")
    ax.set_xlim(0, min(0.85, float(agg["top10"].max()) + 0.16))
    ax.set_title("(b) Top-10 Discovered Variant Quality")

    # Panel (c): Sufficiency Hit Rate
    ax = axes[2]
    h = 0.34
    h80 = agg["hit80"].to_numpy() * 100.0
    h90 = agg["hit90"].to_numpy() * 100.0
    ax.barh(
        y_pos + h / 2, h80, height=h,
        color=_soft_tint(C_TEAL, 0.84), edgecolor=C_TEAL_DK, linewidth=0.75,
        label="Hit ≥ 80% Global Opt.", zorder=3,
    )
    ax.barh(
        y_pos - h / 2, h90, height=h,
        color=_soft_tint(C_AMBER, 0.86), edgecolor=C_AMBER_DK, linewidth=0.75,
        label="Hit ≥ 90% Global Opt.", zorder=3,
    )
    for i, v80 in enumerate(h80):
        if v80 >= 25.0 or methods[i].startswith("TobitGE-BO"):
            ax.text(v80 + 1.0, i + h / 2, f"{v80:.0f}%", va="center", fontsize=7.2, color=C_TEAL_DK,
                    fontweight="bold" if methods[i].startswith("TobitGE-BO") else "normal")
    ax.set_xlabel("Sufficiency Hit Rate (%)")
    ax.set_xlim(0, max(62.0, float(h80.max()) + 13.0))
    ax.set_title("(c) Sufficiency Probability Within Budget")
    _legend_box(ax, loc="lower right", fontsize=8.0)

    fig.tight_layout(w_pad=1.4)
    _save(fig, out_dir, "fig3_overall_summary")


def plot_fig4_wetlab_stress_tests(stress_raw_csv: Path, out_dir: Path) -> None:
    df = pd.read_csv(stress_raw_csv)
    assays = [a for a in ["high_lod_0.05", "ceiling_sat_0.35", "wetlab_combined"] if a in df["assay"].unique()]
    titles = {
        "high_lod_0.05": "(a) High Detection Limit\n(Left-Censored LOD = 0.05)",
        "ceiling_sat_0.35": "(b) Assay Ceiling Saturation\n(Right-Censored Ceiling = 0.35)",
        "wetlab_combined": "(c) Combined Wet-Lab Artifacts\n(LOD + Ceiling + 15% Noise + Batch Drift)",
    }

    method_order = [
        "TobitGE-BO (ESM-2)", "TobitGE-BO", "StdGP-UCB", "LogGP-UCB",
        "DNN-Ens-TS", "RankMLP-UCB", "Boost-Ens-TS", "AdaLead", "Tournament-GA", "Random",
    ]
    present = [m for m in method_order if m in df["method"].unique()]

    fig, axes = plt.subplots(2, len(assays), figsize=(4.55 * len(assays), 6.9), sharey="row")
    if len(assays) == 1:
        axes = axes[:, None]

    row_specs = [
        ("final_max", "Mean True Best Fitness (± SEM)", 1.04),
        ("final_top10", "Mean Top-10 True Fitness (± SEM)", 0.84),
    ]
    err_kw = dict(ecolor="#334155", elinewidth=0.95, capsize=2.0, capthick=0.85)

    for r_i, (col, ylabel, ymax) in enumerate(row_specs):
        for c_i, assay_name in enumerate(assays):
            ax = axes[r_i, c_i]
            _style_ax(ax, grid_axis="y")
            sub = df[df["assay"] == assay_name]
            agg = sub.groupby("method")[col].agg(["mean", "sem"]).reindex(present)
            x = np.arange(len(present))

            # Subtle vertical backdrop spotlighting our two proposed methods
            n_ours = sum(1 for m in present if m.startswith("TobitGE-BO"))
            if n_ours > 0:
                ax.axvspan(-0.5, n_ours - 0.5, color="#FDF3F1", zorder=0)
                ax.axvline(n_ours - 0.5, color="#E2C4BE", linestyle=":", linewidth=0.95, zorder=1)

            best_idx = int(np.nanargmax(agg["mean"].to_numpy()))
            for i, m in enumerate(present):
                v = agg["mean"].iloc[i]
                e = agg["sem"].iloc[i]
                base_c = METHOD_COLORS.get(m, "#64748B")
                is_ours = m.startswith("TobitGE-BO")
                ec = C_CRIMSON_DK if m == "TobitGE-BO (ESM-2)" else (C_AMBER_DK if m == "TobitGE-BO" else base_c)
                ax.bar(
                    x[i], v, yerr=e, width=0.72,
                    color=_soft_tint(base_c, 0.90 if is_ours else 0.72),
                    edgecolor=ec, linewidth=1.25 if is_ours else 0.65,
                    error_kw=err_kw, zorder=3,
                )
                is_best = i == best_idx
                txt = f"{v:.2f}"
                bbox_kw = (
                    dict(boxstyle="round,pad=0.14", facecolor="#FFFFFF", edgecolor="#F3C5BF", linewidth=0.75)
                    if (is_best and r_i == 1 and is_ours) else None
                )
                ax.text(
                    i, v + e + (0.020 if bbox_kw else 0.014), txt, ha="center", va="bottom",
                    fontsize=7.3 if is_best else 6.9,
                    fontweight="bold" if (is_best or is_ours) else "normal",
                    color=C_CRIMSON_DK if (is_best and is_ours) else (INK if is_best else SUB_INK),
                    bbox=bbox_kw,
                    zorder=6,
                )

            ax.set_xticks(x)
            ax.set_xlim(-0.6, len(present) - 0.4)
            if r_i == 1:
                ax.set_xticklabels(present, rotation=34, ha="right", fontsize=8.1)
                for lbl in ax.get_xticklabels():
                    if lbl.get_text().startswith("TobitGE-BO"):
                        lbl.set_fontweight("bold")
                        lbl.set_color(C_CRIMSON_DK if "ESM-2" in lbl.get_text() else C_AMBER_DK)
            else:
                ax.set_xticklabels([])
                ax.set_title(titles.get(assay_name, assay_name), fontsize=10.0)
            ax.set_ylim(0, ymax)
        axes[r_i, 0].set_ylabel(ylabel)

    fig.tight_layout(h_pad=1.1, w_pad=1.2)
    _save(fig, out_dir, "fig4_wetlab_stress_tests")


def plot_fig5_ablations_and_offline(
    ablation_raw_csv: Path,
    offline_raw_csv: Path,
    out_dir: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.65), gridspec_kw={"width_ratios": [1.18, 1.0]})

    # Panel (a): Progressive Ablation Staircase (Vivid-style tonal progression + delta callouts)
    ax = axes[0]
    _style_ax(ax, grid_axis="x")
    df_ab = pd.read_csv(ablation_raw_csv)
    label_map = {
        "1_StdGP_RBF_UCB": "1. StdGP (RBF + UCB)",
        "2_CompGP_UCB": "2. + Composite Kernel",
        "3_WarpedOnly_UCB": "3. + Warping Only",
        "4_TobitOnly_UCB": "4. + Tobit Only",
        "5_TobitBoxCox_UCB": "5. + Tobit + BoxCox (UCB)",
        "6_TobitGE_Tanh_BUCB": "6. + Tobit + BoxCox-Tanh (BUCB)",
        "7_TobitGE_BUCB_Full": "7. + Tobit + BoxCox + BUCB (Seq)",
        "7_TobitGE_BUCB_Seq": "7. + Tobit + BoxCox + BUCB (Seq)",
        "8_TobitGE_TS": "8. + Tobit + BoxCox + Joint TS",
        "9_TobitGE_ESM2_Full": "9. + ESM-2 Prior & Emb (Full)",
    }
    order = [k for k in label_map if k in df_ab["method"].unique()]
    agg = df_ab.groupby("method")["final_max"].agg(["mean", "sem"]).reindex(order)
    y = np.arange(len(order))

    # Progressive cool-to-warm tonal hierarchy (replaces chaotic rainbow)
    stage_styles = {
        "1_StdGP_RBF_UCB":     ("#94A3B8", "#64748B", 0.85),
        "2_CompGP_UCB":        ("#87A3BC", "#55718A", 0.85),
        "3_WarpedOnly_UCB":    ("#6A98BF", "#416B8F", 0.85),
        "4_TobitOnly_UCB":     ("#3F8F85", "#24665E", 0.90),
        "5_TobitBoxCox_UCB":   ("#1E5AA8", "#133C73", 0.95),
        "6_TobitGE_Tanh_BUCB": ("#E08E2B", "#A66312", 1.00),
        "7_TobitGE_BUCB_Full": (C_AMBER,   C_AMBER_DK, 1.15),
        "7_TobitGE_BUCB_Seq":  (C_AMBER,   C_AMBER_DK, 1.15),
        "8_TobitGE_TS":        ("#9B86B8", "#6C578A", 0.85),
        "9_TobitGE_ESM2_Full": (C_CRIMSON, C_CRIMSON_DK, 1.30),
    }

    baseline_val = float(agg["mean"].iloc[0])
    ax.axvline(baseline_val, color="#64748B", linestyle=":", linewidth=1.15, zorder=2)

    err_kw = dict(ecolor="#334155", elinewidth=1.0, capsize=2.3, capthick=0.9)
    for i, k in enumerate(order):
        v, e = agg["mean"].iloc[i], agg["sem"].iloc[i]
        fc, ec, lw = stage_styles.get(k, (C_BLUE, C_BLUE_DK, 0.9))
        if k == "9_TobitGE_ESM2_Full":
            ax.axhspan(i - 0.45, i + 0.45, color=C_CRIMSON_LT, zorder=0)
        elif k in ("7_TobitGE_BUCB_Seq", "7_TobitGE_BUCB_Full"):
            ax.axhspan(i - 0.45, i + 0.45, color=C_AMBER_LT, zorder=0)
        ax.barh(
            y[i], v, xerr=e, height=0.66,
            color=_soft_tint(fc, 0.90 if lw >= 1.15 else 0.80),
            edgecolor=ec, linewidth=lw, error_kw=err_kw, zorder=3,
        )
        is_key = k in ("9_TobitGE_ESM2_Full", "7_TobitGE_BUCB_Seq", "7_TobitGE_BUCB_Full")
        delta = v - baseline_val
        if k == "9_TobitGE_ESM2_Full":
            lbl_txt = f"{v:.3f}  (+{delta:.3f})"
            ax.text(
                v + e + 0.013, i, lbl_txt, va="center", fontsize=8.0, fontweight="bold",
                color=C_CRIMSON_DK,
                bbox=dict(boxstyle="round,pad=0.18", facecolor="#FFFFFF", edgecolor="#F3C5BF", linewidth=0.7),
            )
        elif k in ("7_TobitGE_BUCB_Seq", "7_TobitGE_BUCB_Full"):
            ax.text(v + e + 0.013, i, f"{v:.3f} (+{delta:.3f})", va="center", fontsize=7.8, fontweight="bold", color=C_AMBER_DK)
        else:
            ax.text(v + e + 0.012, i, f"{v:.3f}", va="center", fontsize=7.8, color=SUB_INK)

    ax.set_yticks(y)
    ax.set_yticklabels([label_map[k] for k in order], fontsize=8.4)
    for lbl in ax.get_yticklabels():
        if "Full" in lbl.get_text():
            lbl.set_fontweight("bold")
            lbl.set_color(C_CRIMSON_DK)
        elif "(Seq)" in lbl.get_text():
            lbl.set_fontweight("bold")
            lbl.set_color(C_AMBER_DK)
    ax.invert_yaxis()
    ax.set_xlabel("Mean Final Best Fitness (± SEM)")
    ax.set_xlim(0, 1.12)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_title("(a) Controlled 9-Stage Component & PLM Ablation")

    # Panel (b): Offline Low-N Surrogate Ranking Diagnostic
    ax = axes[1]
    _style_ax(ax, grid_axis="y")
    if offline_raw_csv.exists():
        df_off = pd.read_csv(offline_raw_csv)
        m_order = [m for m in ["StdGP", "LogGP", "WarpedOnly", "TobitOnly", "TobitGE-GP"] if m in df_off["model"].unique()]
        agg_off = df_off.groupby("model")[["spearman_all", "spearman_active", "top1_in_5_recall"]].mean().reindex(m_order)
        x = np.arange(len(m_order))
        w = 0.25

        if "TobitGE-GP" in m_order:
            t_idx = m_order.index("TobitGE-GP")
            ax.axvspan(t_idx - 0.45, t_idx + 0.45, color=C_BLUE_LT, zorder=0)

        b1 = ax.bar(
            x - w, agg_off["spearman_all"], width=w,
            color=_soft_tint("#7FAFD4", 0.88), edgecolor="#4B7BA3", linewidth=0.8,
            label=r"All Spearman $\rho$", zorder=3,
        )
        b2 = ax.bar(
            x, agg_off["spearman_active"], width=w,
            color=_soft_tint(C_BLUE, 0.88), edgecolor=C_BLUE_DK, linewidth=0.9,
            label=r"Active Spearman $\rho$", zorder=3,
        )
        b3 = ax.bar(
            x + w, agg_off["top1_in_5_recall"], width=w,
            color=_soft_tint(C_AMBER, 0.86), edgecolor=C_AMBER_DK, linewidth=0.85,
            label="Top-1% in Top-5% Recall", zorder=3,
        )
        for bars, col_t in ((b1, "#3A6487"), (b2, C_BLUE_DK), (b3, C_AMBER_DK)):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.006, f"{h:.2f}", ha="center", va="bottom", fontsize=7.2, color=col_t)

        ax.set_xticks(x)
        ax.set_xticklabels(m_order, rotation=18, ha="right", fontsize=8.5)
        for lbl in ax.get_xticklabels():
            if lbl.get_text() == "TobitGE-GP":
                lbl.set_fontweight("bold")
                lbl.set_color(C_BLUE_DK)
        ax.set_ylabel(r"Held-Out Ranking Score ($N_{\mathrm{train}} = 96$)")
        ax.set_ylim(0, max(0.365, float(agg_off.to_numpy().max()) + 0.095))
        ax.set_title("(b) Offline Low-N Surrogate Ranking Diagnostic")
        _legend_box(ax, loc="upper left", fontsize=7.8)

    fig.tight_layout(w_pad=2.0)
    _save(fig, out_dir, "fig5_ablations_and_offline")


def plot_fig6_proteingym_fulllength(dms_traj_csv: Path, dms_raw_csv: Path, out_dir: Path) -> None:
    df_t = pd.read_csv(dms_traj_csv)
    df_r = pd.read_csv(dms_raw_csv)
    datasets = [d for d in ["avGFP", "AAV2", "Pab1"] if d in df_t["landscape"].unique()]
    if not datasets:
        datasets = sorted(df_t["landscape"].unique())

    fig, axes = plt.subplots(
        1, len(datasets) + 1,
        figsize=(3.85 * len(datasets) + 3.85, 3.85),
        gridspec_kw={"width_ratios": [1.0] * len(datasets) + [1.18]},
    )
    plot_order = [
        "TobitGE-BO (ESM-2)", "TobitGE-BO", "StdGP-UCB (ESM-2)", "StdGP-UCB",
        "LogGP-UCB", "DNN-Ens-TS", "RankMLP-UCB", "AdaLead", "Tournament-GA", "ESM2-ZeroShot", "Random",
    ]
    present = [m for m in plot_order if m in df_t["method"].unique()]

    ds_titles = {
        "avGFP": "avGFP (L=238, 51.7k)",
        "AAV2": "AAV2 Capsid (L=735, 42.3k)",
        "Pab1": "Pab1 RRM2 (L=577, 37.7k)",
    }

    for i, dname in enumerate(datasets):
        ax = axes[i]
        _style_ax(ax, grid_axis="both")
        sub = df_t[df_t["landscape"] == dname]
        for m in reversed(present):
            msub = sub[sub["method"] == m]
            stats = msub.groupby("n_eval")["max_fitness"].agg(["mean", "sem"]).reset_index()
            ls_s, lw, mk, ms, zo, balpha = METHOD_STYLES.get(m, ("-", 1.3, None, 0.0, 5, 0.05))
            col = METHOD_COLORS.get(m, "#555555")
            ax.fill_between(
                stats["n_eval"], stats["mean"] - stats["sem"], stats["mean"] + stats["sem"],
                color=col, alpha=balpha, linewidth=0, zorder=zo - 1,
            )
            ax.plot(
                stats["n_eval"], stats["mean"],
                label=m, color=col, linestyle=ls_s, linewidth=lw,
                marker=mk, markersize=ms,
                markeredgecolor="#FFFFFF" if mk not in (None, "+", "x") else col,
                markeredgewidth=0.75 if mk not in (None, "+", "x") else 1.1,
                zorder=zo,
            )

        if dname == "avGFP":
            ax.annotate(
                "StdGP collapses\non dark gate",
                xy=(144, 0.567), xytext=(82, 0.35),
                fontsize=7.3, color=C_BLUE_DK, fontweight="bold", ha="center",
                bbox=dict(boxstyle="round,pad=0.20", facecolor="#FFFFFF", edgecolor="#BFD7F2", linewidth=0.7),
                arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.95, connectionstyle="arc3,rad=0.18"),
                zorder=15,
            )

        ax.set_title(f"({chr(97 + i)}) {ds_titles.get(dname, dname)}", fontsize=9.8)
        ax.set_xlabel("Cumulative Variants Screened")
        ax.set_xticks([32, 64, 96, 128, 160])
        ax.set_xlim(28, 165)
        ax.set_ylim(0.28, 0.90)
        if i == 0:
            ax.set_ylabel("Best Normalized Fitness Found")

    # Last panel: Overall Top-10 Mean across full-length DMS benchmarks
    ax = axes[-1]
    _style_ax(ax, grid_axis="x")
    agg = df_r.groupby("method")["final_top10"].agg(["mean", "sem"]).sort_values("mean", ascending=True)
    yp = np.arange(len(agg))
    methods_d = list(agg.index)
    err_kw = dict(ecolor="#334155", elinewidth=0.95, capsize=2.0, capthick=0.85)

    for idx_b, m in enumerate(methods_d):
        v, e = agg["mean"].iloc[idx_b], agg["sem"].iloc[idx_b]
        c = METHOD_COLORS.get(m, "#64748B")
        is_ours = m in ("TobitGE-BO (ESM-2)", "TobitGE-BO")
        if m == "TobitGE-BO (ESM-2)":
            ax.axhspan(idx_b - 0.45, idx_b + 0.45, color=C_CRIMSON_LT, zorder=0)
        elif m == "TobitGE-BO":
            ax.axhspan(idx_b - 0.45, idx_b + 0.45, color=C_AMBER_LT, zorder=0)
        ec = C_CRIMSON_DK if m == "TobitGE-BO (ESM-2)" else (C_AMBER_DK if m == "TobitGE-BO" else c)
        ax.barh(
            yp[idx_b], v, xerr=e, height=0.68,
            color=_soft_tint(c, 0.90 if is_ours else 0.76),
            edgecolor=ec, linewidth=1.1 if is_ours else 0.65,
            error_kw=err_kw, zorder=3,
        )
        ax.text(
            v + e + 0.012, idx_b, f"{v:.3f}", va="center", fontsize=7.5,
            fontweight="bold" if (is_ours or idx_b == len(methods_d) - 1) else "normal",
            color=INK if (is_ours or idx_b == len(methods_d) - 1) else SUB_INK,
        )

    ax.set_yticks(yp)
    ax.set_yticklabels(methods_d, fontsize=7.9)
    for lbl in ax.get_yticklabels():
        if lbl.get_text() in ("TobitGE-BO (ESM-2)", "TobitGE-BO"):
            lbl.set_fontweight("bold")
            lbl.set_color(C_CRIMSON_DK if "ESM-2" in lbl.get_text() else C_AMBER_DK)
    ax.set_xlabel("Mean Top-10 Fitness (± SEM)")
    ax.set_xlim(0, min(0.82, float(agg["mean"].max()) + 0.19))
    ax.set_title(f"({chr(97 + len(datasets))}) Full-Length Top-10 Quality", fontsize=9.8)

    handles_map = dict(zip(*reversed(axes[0].get_legend_handles_labels())))
    handles = [handles_map[m] for m in present if m in handles_map]
    labels = [m for m in present if m in handles_map]
    _legend_box(
        fig, handles, labels,
        loc="upper center", bbox_to_anchor=(0.5, 1.045),
        ncol=min(6, len(labels)), fontsize=8.1, columnspacing=1.1, handletextpad=0.5,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.89], w_pad=1.4)
    _save(fig, out_dir, "fig6_proteingym_fulllength")


def plot_fig7_sensitivity_and_complexity(sens_dir: Path, out_dir: Path) -> None:
    miss_csv = sens_dir / "threshold_misspec.csv"
    sweep_csv = sens_dir / "hyperparam_batch_sweep.csv"
    comp_csv = sens_dir / "complexity_newton_profile.csv"
    if not (miss_csv.exists() and sweep_csv.exists() and comp_csv.exists()):
        return

    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.15))

    # Panel (a): Threshold misspecification robustness (±50%) — zero legend overlap!
    ax = axes[0]
    _style_ax(ax, grid_axis="both")
    df_m = pd.read_csv(miss_csv)
    ax.axvline(1.0, color="#94A3B8", linestyle="-.", linewidth=0.95, alpha=0.8, zorder=1)
    ax.text(1.015, 0.453, "Exact (1.0×)", fontsize=7.3, color=SUB_INK, va="bottom")

    for regime, col, mk, lbl in [
        ("lod_misspec", C_CRIMSON, "o", "LOD (true=0.05)"),
        ("ceil_misspec", C_BLUE, "s", "Ceiling (true=0.35)"),
    ]:
        sub = df_m[(df_m["regime"] == regime) & (df_m["factor"].notna())]
        if len(sub) == 0:
            continue
        st = sub.groupby("factor")["final_top10"].agg(["mean", "sem"]).reset_index()
        ax.fill_between(st["factor"], st["mean"] - st["sem"], st["mean"] + st["sem"], color=col, alpha=0.14, linewidth=0, zorder=2)
        ax.plot(
            st["factor"], st["mean"], marker=mk, markersize=5.5, linewidth=2.2, color=col,
            markeredgecolor="#FFFFFF", markeredgewidth=0.9, label=lbl, zorder=5,
        )
        std_base = float(df_m[(df_m["regime"] == regime) & (df_m["setting"] == "StdGP-UCB")]["final_top10"].mean())
        ax.axhline(std_base, color=col, linestyle=":", linewidth=1.35, alpha=0.8, label=f"StdGP ({regime.split('_')[0].upper()})", zorder=3)

    ax.set_xticks([0.50, 0.75, 1.00, 1.25, 1.50])
    ax.set_xticklabels(["0.50×", "0.75×", "1.00×", "1.25×", "1.50×"])
    ax.set_xlim(0.45, 1.55)
    ax.set_ylim(0.44, 0.78)
    ax.set_xlabel("Assumed / True Threshold Factor")
    ax.set_ylabel("Mean Top-10 True Fitness (± SEM)")
    ax.set_title("(a) Threshold Misspecification (±50%)")
    _legend_box(ax, loc="upper center", ncol=2, fontsize=7.3, columnspacing=1.1, handlelength=1.5, handletextpad=0.45)

    # Panel (b): Batch size B scaling at fixed budget = 160
    ax = axes[1]
    _style_ax(ax, grid_axis="both")
    df_s = pd.read_csv(sweep_csv)
    sub_b = df_s[df_s["sweep"] == "batch_size_fixed_budget"]
    curves_b = {}
    for mname, col, mk, ls in [("TobitGE-BO", C_CRIMSON, "o", "-"), ("StdGP-UCB", C_BLUE, "^", "--")]:
        ms = sub_b[sub_b["method"] == mname]
        if len(ms) == 0:
            continue
        st = ms.groupby("param_val")["final_top10"].agg(["mean", "sem"]).reset_index()
        curves_b[mname] = st
        ax.fill_between(st["param_val"], st["mean"] - st["sem"], st["mean"] + st["sem"], color=col, alpha=0.14, linewidth=0, zorder=2)
        ax.plot(
            st["param_val"], st["mean"], marker=mk, markersize=5.6, linestyle=ls, linewidth=2.2, color=col,
            markeredgecolor="#FFFFFF", markeredgewidth=0.9, label=mname, zorder=5,
        )
    if "TobitGE-BO" in curves_b and "StdGP-UCB" in curves_b:
        c1, c2 = curves_b["TobitGE-BO"], curves_b["StdGP-UCB"]
        if len(c1) == len(c2):
            ax.fill_between(c1["param_val"], c2["mean"], c1["mean"], color=C_CRIMSON, alpha=0.06, zorder=1)
    ax.set_xticks([8, 16, 32, 64])
    ax.set_xlim(4, 68)
    ax.set_ylim(0.39, 0.68)
    ax.set_xlabel("Batch Size B (Fixed Total Budget = 160)")
    ax.set_ylabel("Mean Top-10 True Fitness (± SEM)")
    ax.set_title("(b) Batch-Size Throughput Scaling")
    _legend_box(ax, loc="upper right", fontsize=8.0)

    # Panel (c): Newton convergence & runtime scaling on 149k GB1 (Vivid dual-axis style)
    ax = axes[2]
    _style_ax(ax, grid_axis="both")
    df_c = pd.read_csv(comp_csv)
    st_c = df_c.groupby("n_train").agg(
        total_sec=("total_sec", "mean"),
        fit_sec=("fit_sec", "mean"),
        acq_sec=("acq_sec_149k", "mean"),
        newton=("newton_steps", "mean"),
    ).reset_index()

    ax.fill_between(st_c["n_train"], 0, st_c["fit_sec"], color=C_CRIMSON, alpha=0.07, zorder=1)
    ax.fill_between(st_c["n_train"], 0, st_c["acq_sec"], color=C_TEAL, alpha=0.09, zorder=1)
    ax.plot(
        st_c["n_train"], st_c["fit_sec"], marker="o", markersize=5.4, linewidth=2.2, color=C_CRIMSON,
        markeredgecolor="#FFFFFF", markeredgewidth=0.9, label="Laplace Fit Time (s)", zorder=5,
    )
    ax.plot(
        st_c["n_train"], st_c["acq_sec"], marker="s", markersize=5.0, linewidth=2.0, color=C_TEAL,
        markeredgecolor="#FFFFFF", markeredgewidth=0.9, label="149k Pool GP-BUCB (s)", zorder=5,
    )
    ax.set_xlabel("Cumulative Training Set Size N")
    ax.set_ylabel("CPU Wall-Clock Time (seconds)")
    ax.set_ylim(0, max(11.2, float(st_c["fit_sec"].max()) * 1.12))
    ax.set_title("(c) Runtime & Newton Convergence")

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["left"].set_visible(False)
    ax2.spines["right"].set_color(C_BLUE)
    ax2.spines["right"].set_linewidth(0.9)
    ax2.grid(False)
    ax2.axhspan(7.0, 9.0, color=C_BLUE, alpha=0.07, zorder=0)
    ax2.plot(
        st_c["n_train"], st_c["newton"], marker="^", markersize=5.2, linestyle="--", linewidth=1.8, color=C_BLUE,
        markeredgecolor="#FFFFFF", markeredgewidth=0.85, label="Inner Newton Steps", zorder=4,
    )
    ax2.set_ylabel("Inner Newton Steps (tol = 1e-9)", color=C_BLUE_DK)
    ax2.tick_params(axis="y", colors=C_BLUE_DK)
    ax2.set_ylim(0, max(12.5, float(st_c["newton"].max()) + 3.5))
    ax2.text(
        265, 9.35, "7–9 iters (strictly concave)",
        fontsize=7.2, color=C_BLUE_DK, fontweight="bold", ha="center", va="bottom",
        bbox=dict(boxstyle="round,pad=0.16", facecolor="#FFFFFF", edgecolor="#BFD7F2", linewidth=0.65, alpha=0.92),
    )

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    _legend_box(ax, h1 + h2, l1 + l2, loc="upper left", fontsize=7.4)

    fig.tight_layout(w_pad=1.8)
    _save(fig, out_dir, "fig7_sensitivity_and_complexity")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate all publication figures.")
    parser.add_argument("--data_dir", type=Path, default=Path("data/landscapes"))
    parser.add_argument("--results_dir", type=Path, default=Path("results"))
    parser.add_argument("--fig_dir", type=Path, default=Path("results/figures"))
    parser.add_argument("--landscapes", nargs="+", default=None)
    args = parser.parse_args()

    print("[generate_figures] Generating figures...")
    summary_csv = args.data_dir / "landscape_summary.csv"
    warping_csv = args.results_dir / "ablations" / "learned_warping_curves.csv"
    if summary_csv.exists():
        plot_fig1_landscape_and_warping(summary_csv, warping_csv, args.fig_dir, args.landscapes)

    traj_csv = args.results_dir / "main_benchmark" / "trajectories.csv"
    if traj_csv.exists():
        plot_fig2_main_trajectories(traj_csv, args.fig_dir)

    raw_csv = args.results_dir / "main_benchmark" / "raw_runs.csv"
    if raw_csv.exists():
        plot_fig3_overall_summary(raw_csv, args.fig_dir)

    stress_csv = args.results_dir / "stress_tests" / "stress_raw.csv"
    if stress_csv.exists():
        plot_fig4_wetlab_stress_tests(stress_csv, args.fig_dir)

    ab_csv = args.results_dir / "ablations" / "ablation_raw.csv"
    off_csv = args.results_dir / "ablations" / "offline_surrogate_raw.csv"
    if ab_csv.exists():
        plot_fig5_ablations_and_offline(ab_csv, off_csv, args.fig_dir)

    dms_t = args.results_dir / "proteingym_dms" / "dms_trajectories.csv"
    dms_r = args.results_dir / "proteingym_dms" / "dms_raw_runs.csv"
    if dms_t.exists() and dms_r.exists():
        plot_fig6_proteingym_fulllength(dms_t, dms_r, args.fig_dir)

    sens_dir = args.results_dir / "sensitivity"
    if sens_dir.exists():
        plot_fig7_sensitivity_and_complexity(sens_dir, args.fig_dir)

    print("[generate_figures] Done.")


if __name__ == "__main__":
    main()
