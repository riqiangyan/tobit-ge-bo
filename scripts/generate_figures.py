"""Generate publication-quality figures (300 DPI PNG + PDF) for TobitGE-BO.

Produces:
  - fig1_landscape_and_warping: Landscape censoring diagnostics + learned global-epistasis curves
  - fig2_main_trajectories: Multi-round ALDE optimization trajectories across real protein landscapes
  - fig3_overall_summary: Aggregated performance, sufficiency hit rates, and paired gains
  - fig4_wetlab_stress_tests: Performance under realistic wet-lab censoring, saturation, noise, & batch drift
  - fig5_ablations_and_offline: Step-by-step component ablation + offline low-N ranking diagnostics
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import wilcoxon

# Clean Nature/NeurIPS visual style
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

METHOD_COLORS = {
    "TobitGE-BO": "#D55E00",     # Vermilion
    "TobitGE-TS": "#E69F00",     # Amber-Orange
    "StdGP-UCB": "#0072B2",      # Deep Blue
    "StdGP-TS": "#56B4E9",       # Sky Blue
    "LogGP-UCB": "#009E73",      # Teal Green
    "DNN-Ens-TS": "#CC79A7",     # Purple/Pink
    "RankMLP-UCB": "#882255",    # Wine
    "Boost-Ens-TS": "#666666",   # Dark Gray
    "Random": "#BBBBBB",         # Light Gray
}

METHOD_STYLES = {
    "TobitGE-BO": ("-", 2.4, "o"),
    "TobitGE-TS": ("-", 2.0, "s"),
    "StdGP-UCB": ("--", 1.7, "^"),
    "StdGP-TS": (":", 1.5, "v"),
    "LogGP-UCB": ("-.", 1.7, "D"),
    "DNN-Ens-TS": ("--", 1.5, "P"),
    "RankMLP-UCB": ("-.", 1.5, "X"),
    "Boost-Ens-TS": (":", 1.5, "*"),
    "Random": (":", 1.2, None),
}


def _save(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.png", dpi=300)
    fig.savefig(out_dir / f"{stem}.pdf")
    plt.close(fig)
    print(f"  Saved {out_dir / (stem + '.png')}")


def plot_fig1_landscape_and_warping(
    summary_csv: Path,
    warping_csv: Path,
    out_dir: Path,
    selected_landscapes: list[str] | None = None,
) -> None:
    df_ls = pd.read_csv(summary_csv)
    if selected_landscapes:
        df_ls = df_ls[df_ls["landscape"].isin(selected_landscapes)].copy()
    df_ls = df_ls.sort_values("frac_near_zero_01", ascending=False)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))

    # Panel A: Zero-inflation & Epistasis diagnostics
    ax = axes[0]
    x = np.arange(len(df_ls))
    w = 0.36
    ax.bar(x - w / 2, df_ls["frac_near_zero_01"] * 100.0, width=w, color="#D55E00", alpha=0.88, label=r"Near-Zero / Dead ($y \leq 0.01$)")
    ax.bar(x + w / 2, df_ls["epistasis_fraction"] * 100.0, width=w, color="#0072B2", alpha=0.82, label=r"Non-Additive Epistasis ($1 - R^2_{\mathrm{add}}$)")
    ax.set_xticks(x)
    ax.set_xticklabels(df_ls["landscape"], rotation=25, ha="right")
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, 108)
    ax.set_title("(a) Severe Zero-Inflation & Epistasis in Real Landscapes")
    ax.legend(frameon=False, loc="upper right")

    for i, (_, row) in enumerate(df_ls.iterrows()):
        ax.text(i - w / 2, row["frac_near_zero_01"] * 100 + 1.5, f"{row['frac_near_zero_01']*100:.0f}%", ha="center", va="bottom", fontsize=7.5)

    # Panel B: Learned Global-Epistasis Warping Curves
    ax = axes[1]
    if warping_csv.exists():
        df_w = pd.read_csv(warping_csv)
        ax.plot([0, 1], [0, 1], color="#999999", linestyle="--", linewidth=1.3, label="Identity (Standard GP)")
        palette = sns.color_palette("colorblind", n_colors=df_w["landscape"].nunique())
        for color, (lname, grp) in zip(palette, df_w.groupby("landscape")):
            ax.plot(grp["y_observed"], grp["w_normalized"], linewidth=2.2, color=color, label=lname)
        ax.set_xlabel(r"Observed Normalized Fitness $y$")
        ax.set_ylabel(r"Canonical Learned Latent Scale $\tilde{w}_\psi(y)$")
        ax.set_title(r"(b) Learned Global-Epistasis Warping Curves ($N = 96$)")
        ax.legend(frameon=False, loc="lower right")
    else:
        ax.text(0.5, 0.5, "Warping curves not found", ha="center", va="center")

    fig.tight_layout()
    _save(fig, out_dir, "fig1_landscape_and_warping")


def plot_fig2_main_trajectories(traj_csv: Path, out_dir: Path) -> None:
    df = pd.read_csv(traj_csv)
    landscapes = sorted(df["landscape"].unique())
    n_ls = len(landscapes)
    ncols = min(3, n_ls)
    nrows = int(np.ceil(n_ls / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(4.3 * ncols, 3.6 * nrows), squeeze=False)
    plot_order = [
        "TobitGE-BO", "TobitGE-TS", "StdGP-UCB", "LogGP-UCB",
        "DNN-Ens-TS", "RankMLP-UCB", "Boost-Ens-TS", "Random",
    ]
    present_methods = [m for m in plot_order if m in df["method"].unique()]

    for idx, lname in enumerate(landscapes):
        ax = axes[idx // ncols][idx % ncols]
        sub = df[df["landscape"] == lname]
        for m in present_methods:
            msub = sub[sub["method"] == m]
            stats = msub.groupby("n_eval")["max_fitness"].agg(["mean", "sem"]).reset_index()
            ls_style, lw, mk = METHOD_STYLES.get(m, ("-", 1.5, None))
            color = METHOD_COLORS.get(m, "#333333")
            ax.plot(
                stats["n_eval"], stats["mean"],
                label=m, color=color, linestyle=ls_style, linewidth=lw,
                marker=mk, markersize=4.5 if mk else 0,
            )
            ax.fill_between(
                stats["n_eval"],
                stats["mean"] - stats["sem"],
                stats["mean"] + stats["sem"],
                color=color, alpha=0.12,
            )
        ax.set_title(lname)
        ax.set_xlabel("Cumulative Variants Screened")
        if idx % ncols == 0:
            ax.set_ylabel("Best Normalized Fitness Found")
        ax.set_ylim(0.0, 1.05)

    for idx in range(n_ls, nrows * ncols):
        axes[idx // ncols][idx % ncols].axis("off")

    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.04), ncol=4, frameon=False)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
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
    )

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4))

    # Panel A: Final Max Fitness
    ax = axes[0]
    y_pos = np.arange(len(agg))
    colors = [METHOD_COLORS.get(m, "#555555") for m in agg["method"]]
    ax.barh(y_pos, agg["final_max"], xerr=agg["final_max_sem"], color=colors, alpha=0.9, capsize=3)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(agg["method"])
    ax.set_xlabel("Mean Best Fitness (± SEM)")
    ax.set_xlim(0, 0.85)
    ax.set_title("(a) Final Best Fitness Across Landscapes")
    for i, (v, e) in enumerate(zip(agg["final_max"], agg["final_max_sem"])):
        ax.text(v + e + 0.015, i, f"{v:.3f}", va="center", fontsize=8.5)

    # Panel B: Top-10 Mean Fitness
    ax = axes[1]
    ax.barh(y_pos, agg["top10"], xerr=agg["top10_sem"], color=colors, alpha=0.9, capsize=3)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([])
    ax.set_xlabel("Mean Top-10 Fitness (± SEM)")
    ax.set_xlim(0, 0.62)
    ax.set_title("(b) Top-10 Discovered Variant Quality")
    for i, (v, e) in enumerate(zip(agg["top10"], agg["top10_sem"])):
        ax.text(v + e + 0.012, i, f"{v:.3f}", va="center", fontsize=8.5)

    # Panel C: Sufficiency Probability (Hit >= 80% and >= 90%)
    ax = axes[2]
    h = 0.36
    ax.barh(y_pos + h / 2, agg["hit80"] * 100.0, height=h, color="#009E73", alpha=0.85, label="Hit ≥ 80% Global Opt.")
    ax.barh(y_pos - h / 2, agg["hit90"] * 100.0, height=h, color="#D55E00", alpha=0.88, label="Hit ≥ 90% Global Opt.")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([])
    ax.set_xlabel("Sufficiency Hit Rate (%)")
    ax.set_xlim(0, 50)
    ax.set_title("(c) Sufficiency Probability Within Budget")
    ax.legend(frameon=False, loc="lower right")

    n_ls = df["landscape"].nunique()
    n_tot = len(df)
    fig.suptitle(
        f"Overall Multi-Landscape Benchmark Summary ({n_ls} Real SSMuLA Landscapes, {n_tot} Paired Campaigns)",
        fontsize=11.5, fontweight="bold", y=1.03,
    )

    fig.tight_layout()
    _save(fig, out_dir, "fig3_overall_summary")


def plot_fig4_wetlab_stress_tests(stress_raw_csv: Path, out_dir: Path) -> None:
    df = pd.read_csv(stress_raw_csv)
    assays = ["high_lod_0.05", "ceiling_sat_0.35", "wetlab_combined"]
    assays = [a for a in assays if a in df["assay"].unique()]
    titles = {
        "high_lod_0.05": "(a) High Detection Limit\n(Left-Censored LOD = 0.05)",
        "ceiling_sat_0.35": "(b) Assay Ceiling Saturation\n(Right-Censored Ceiling = 0.35)",
        "wetlab_combined": "(c) Combined Wet-Lab Artifacts\n(LOD + Ceiling + 15% Noise + Batch Drift)",
    }

    method_order = ["TobitGE-BO", "StdGP-UCB", "LogGP-UCB", "DNN-Ens-TS", "RankMLP-UCB", "Boost-Ens-TS", "Random"]
    present = [m for m in method_order if m in df["method"].unique()]

    fig, axes = plt.subplots(2, len(assays), figsize=(4.5 * len(assays), 7.4), sharey="row")
    if len(assays) == 1:
        axes = axes[:, None]

    row_specs = [
        ("final_max", "Mean True Best Fitness (± SEM)", 1.06),
        ("final_top10", "Mean Top-10 True Fitness (± SEM)", 0.85),
    ]

    for r_i, (col, ylabel, ymax) in enumerate(row_specs):
        for c_i, assay_name in enumerate(assays):
            ax = axes[r_i, c_i]
            sub = df[df["assay"] == assay_name]
            agg = sub.groupby("method")[col].agg(["mean", "sem"]).reindex(present)
            x = np.arange(len(present))
            colors = [METHOD_COLORS.get(m, "#555555") for m in present]
            bars = ax.bar(x, agg["mean"], yerr=agg["sem"], color=colors, alpha=0.9, capsize=3)
            bars[0].set_edgecolor("#000000")
            bars[0].set_linewidth(1.3)
            ax.set_xticks(x)
            if r_i == 1:
                ax.set_xticklabels(present, rotation=32, ha="right")
            else:
                ax.set_xticklabels([])
                ax.set_title(titles.get(assay_name, assay_name))
            ax.set_ylim(0, ymax)
            for i, (v, e) in enumerate(zip(agg["mean"], agg["sem"])):
                ax.text(i, v + e + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)
        axes[r_i, 0].set_ylabel(ylabel)

    fig.tight_layout()
    _save(fig, out_dir, "fig4_wetlab_stress_tests")


def plot_fig5_ablations_and_offline(
    ablation_raw_csv: Path,
    offline_raw_csv: Path,
    out_dir: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5))

    # Panel A: Component ablation
    ax = axes[0]
    df_ab = pd.read_csv(ablation_raw_csv)
    label_map = {
        "1_StdGP_RBF_UCB": "StdGP (RBF + UCB)",
        "2_CompGP_UCB": "+ Composite Kernel",
        "3_WarpedOnly_UCB": "+ Warping Only",
        "4_TobitOnly_UCB": "+ Tobit Only",
        "5_TobitBoxCox_UCB": "+ Tobit + BoxCox (UCB)",
        "6_TobitGE_Tanh_BUCB": "+ Tobit + BoxCox-Tanh (BUCB)",
        "7_TobitGE_BUCB_Full": "+ Tobit + BoxCox + BUCB (Full)",
        "8_TobitGE_TS": "+ Tobit + BoxCox + Joint TS",
    }
    order = [k for k in label_map if k in df_ab["method"].unique()]
    agg = df_ab.groupby("method")["final_max"].agg(["mean", "sem"]).reindex(order)
    y = np.arange(len(order))
    bar_colors = ["#0072B2", "#56B4E9", "#009E73", "#CC79A7", "#E69F00", "#F0A830", "#D55E00", "#B84A00"][: len(order)]
    ax.barh(y, agg["mean"], xerr=agg["sem"], color=bar_colors, alpha=0.9, capsize=3)
    ax.set_yticks(y)
    ax.set_yticklabels([label_map[k] for k in order])
    ax.invert_yaxis()
    ax.set_xlabel("Mean Final Best Fitness (± SEM)")
    ax.set_xlim(0, 1.05)
    ax.set_title("(a) Controlled Component Ablation (Closed-Loop BO)")
    for i, v in enumerate(agg["mean"]):
        ax.text(v + agg["sem"].iloc[i] + 0.012, i, f"{v:.3f}", va="center", fontsize=8)

    # Panel B: Offline low-N surrogate ranking diagnostic
    ax = axes[1]
    if offline_raw_csv.exists():
        df_off = pd.read_csv(offline_raw_csv)
        m_order = ["StdGP", "LogGP", "WarpedOnly", "TobitOnly", "TobitGE-GP"]
        m_order = [m for m in m_order if m in df_off["model"].unique()]
        agg_off = df_off.groupby("model")[["spearman_all", "spearman_active", "top1_in_5_recall"]].mean().reindex(m_order)
        x = np.arange(len(m_order))
        w = 0.26
        b1 = ax.bar(x - w, agg_off["spearman_all"], width=w, color="#56B4E9", label=r"All Spearman $\rho$")
        b2 = ax.bar(x, agg_off["spearman_active"], width=w, color="#0072B2", label=r"Active Spearman $\rho$")
        b3 = ax.bar(x + w, agg_off["top1_in_5_recall"], width=w, color="#D55E00", label="Top-1% in Top-5% Recall")
        for bars in (b1, b2, b3):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.006, f"{h:.2f}", ha="center", va="bottom", fontsize=7.2)
        ax.set_xticks(x)
        ax.set_xticklabels(m_order, rotation=20, ha="right")
        ax.set_ylabel(r"Held-Out Score ($N_{\mathrm{train}} = 96$)")
        ax.set_ylim(0, 0.34)
        ax.set_title("(b) Offline Low-N Surrogate Ranking Diagnostic")
        ax.legend(frameon=False, loc="upper left")

    fig.tight_layout()
    _save(fig, out_dir, "fig5_ablations_and_offline")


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

    print("[generate_figures] Done.")


if __name__ == "__main__":
    main()
