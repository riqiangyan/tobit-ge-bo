"""Generate publication-quality figures (300 DPI PNG + PDF) for TobitGE-BO.

Produces up to 7 figures:
  - fig1_landscape_and_warping: Landscape censoring diagnostics + learned global-epistasis curves
  - fig2_main_trajectories: Multi-round ALDE trajectories across combinatorial landscapes
  - fig3_overall_summary: Aggregated performance, Top-10 quality, and sufficiency hit rates
  - fig4_wetlab_stress_tests: Performance under wet-lab censoring, saturation, noise, & batch drift
  - fig5_ablations_and_offline: Step-by-step component + PLM ablation + offline low-N diagnostics
  - fig6_proteingym_fulllength: Full-length multi-mutant ProteinGym DMS benchmarks (avGFP, AAV2, Pab1)
  - fig7_sensitivity_and_complexity: Threshold misspecification, beta/batch sensitivity, & Newton scaling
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

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.2,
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
    "TobitGE-BO (ESM-2)": "#B22222",  # Crimson Red
    "TobitGE-BO": "#D55E00",          # Vermilion
    "TobitGE-TS": "#E69F00",          # Amber-Orange
    "StdGP-UCB (ESM-2)": "#1B4F72",   # Navy Blue
    "StdGP-UCB": "#0072B2",           # Deep Blue
    "StdGP-TS": "#56B4E9",            # Sky Blue
    "LogGP-UCB": "#009E73",           # Teal Green
    "DNN-Ens-TS": "#CC79A7",          # Purple/Pink
    "RankMLP-UCB": "#882255",         # Wine
    "Boost-Ens-TS": "#666666",        # Dark Gray
    "AdaLead": "#8C564B",             # Chestnut Brown
    "Tournament-GA": "#9467BD",       # Violet
    "ESM2-ZeroShot": "#BCBD22",       # Olive
    "Random": "#BBBBBB",              # Light Gray
}

METHOD_STYLES = {
    "TobitGE-BO (ESM-2)": ("-", 2.6, "o"),
    "TobitGE-BO": ("-", 2.3, "s"),
    "TobitGE-TS": ("-", 1.9, "d"),
    "StdGP-UCB (ESM-2)": ("--", 1.9, "^"),
    "StdGP-UCB": ("--", 1.7, "v"),
    "StdGP-TS": (":", 1.5, "<"),
    "LogGP-UCB": ("-.", 1.7, "D"),
    "DNN-Ens-TS": ("--", 1.5, "P"),
    "RankMLP-UCB": ("-.", 1.5, "X"),
    "Boost-Ens-TS": (":", 1.5, "*"),
    "AdaLead": ("-.", 1.7, "h"),
    "Tournament-GA": (":", 1.5, "+"),
    "ESM2-ZeroShot": (":", 1.5, "x"),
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

    fig, axes = plt.subplots(nrows, ncols, figsize=(4.4 * ncols, 3.7 * nrows), squeeze=False)
    plot_order = [
        "TobitGE-BO (ESM-2)", "TobitGE-BO", "StdGP-UCB (ESM-2)", "StdGP-UCB",
        "LogGP-UCB", "DNN-Ens-TS", "RankMLP-UCB", "Boost-Ens-TS",
        "AdaLead", "Tournament-GA", "Random",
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
                marker=mk, markersize=4.2 if mk else 0,
            )
            ax.fill_between(
                stats["n_eval"],
                stats["mean"] - stats["sem"],
                stats["mean"] + stats["sem"],
                color=color, alpha=0.11,
            )
        ax.set_title(lname)
        ax.set_xlabel("Cumulative Variants Screened")
        if idx % ncols == 0:
            ax.set_ylabel("Best Normalized Fitness Found")
        ax.set_ylim(0.0, 1.05)

    for idx in range(n_ls, nrows * ncols):
        axes[idx // ncols][idx % ncols].axis("off")

    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.06), ncol=min(6, len(labels)), frameon=False)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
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

    fig, axes = plt.subplots(1, 3, figsize=(14.0, max(4.5, 0.42 * len(agg))))

    ax = axes[0]
    y_pos = np.arange(len(agg))
    colors = [METHOD_COLORS.get(m, "#555555") for m in agg["method"]]
    ax.barh(y_pos, agg["final_max"], xerr=agg["final_max_sem"], color=colors, alpha=0.9, capsize=3)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(agg["method"])
    ax.set_xlabel("Mean Best Fitness (± SEM)")
    ax.set_xlim(0, min(1.05, float(agg["final_max"].max()) + 0.22))
    ax.set_title("(a) Final Best Fitness Across Landscapes")
    for i, (v, e) in enumerate(zip(agg["final_max"], agg["final_max_sem"])):
        ax.text(v + e + 0.012, i, f"{v:.3f}", va="center", fontsize=8)

    ax = axes[1]
    ax.barh(y_pos, agg["top10"], xerr=agg["top10_sem"], color=colors, alpha=0.9, capsize=3)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([])
    ax.set_xlabel("Mean Top-10 Fitness (± SEM)")
    ax.set_xlim(0, min(1.0, float(agg["top10"].max()) + 0.20))
    ax.set_title("(b) Top-10 Discovered Variant Quality")
    for i, (v, e) in enumerate(zip(agg["top10"], agg["top10_sem"])):
        ax.text(v + e + 0.010, i, f"{v:.3f}", va="center", fontsize=8)

    ax = axes[2]
    h = 0.36
    ax.barh(y_pos + h / 2, agg["hit80"] * 100.0, height=h, color="#009E73", alpha=0.85, label="Hit ≥ 80% Global Opt.")
    ax.barh(y_pos - h / 2, agg["hit90"] * 100.0, height=h, color="#D55E00", alpha=0.88, label="Hit ≥ 90% Global Opt.")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([])
    ax.set_xlabel("Sufficiency Hit Rate (%)")
    ax.set_xlim(0, max(55.0, float(agg["hit80"].max() * 100.0) + 15.0))
    ax.set_title("(c) Sufficiency Probability Within Budget")
    ax.legend(frameon=False, loc="lower right")

    n_ls = df["landscape"].nunique()
    n_tot = len(df)
    fig.suptitle(
        f"Overall Multi-Landscape Benchmark Summary ({n_ls} SSMuLA Landscapes, {n_tot} Paired Campaigns)",
        fontsize=11.5, fontweight="bold", y=1.02,
    )
    fig.tight_layout()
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

    fig, axes = plt.subplots(2, len(assays), figsize=(4.8 * len(assays), 7.6), sharey="row")
    if len(assays) == 1:
        axes = axes[:, None]

    row_specs = [
        ("final_max", "Mean True Best Fitness (± SEM)", 1.08),
        ("final_top10", "Mean Top-10 True Fitness (± SEM)", 0.88),
    ]

    for r_i, (col, ylabel, ymax) in enumerate(row_specs):
        for c_i, assay_name in enumerate(assays):
            ax = axes[r_i, c_i]
            sub = df[df["assay"] == assay_name]
            agg = sub.groupby("method")[col].agg(["mean", "sem"]).reindex(present)
            x = np.arange(len(present))
            colors = [METHOD_COLORS.get(m, "#555555") for m in present]
            bars = ax.bar(x, agg["mean"], yerr=agg["sem"], color=colors, alpha=0.9, capsize=2.5)
            for bi, m in enumerate(present):
                if m.startswith("TobitGE-BO"):
                    bars[bi].set_edgecolor("#000000")
                    bars[bi].set_linewidth(1.2)
            ax.set_xticks(x)
            if r_i == 1:
                ax.set_xticklabels(present, rotation=35, ha="right")
            else:
                ax.set_xticklabels([])
                ax.set_title(titles.get(assay_name, assay_name))
            ax.set_ylim(0, ymax)
            for i, (v, e) in enumerate(zip(agg["mean"], agg["sem"])):
                ax.text(i, v + e + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.0)
        axes[r_i, 0].set_ylabel(ylabel)

    fig.tight_layout()
    _save(fig, out_dir, "fig4_wetlab_stress_tests")


def plot_fig5_ablations_and_offline(
    ablation_raw_csv: Path,
    offline_raw_csv: Path,
    out_dir: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.7))

    ax = axes[0]
    df_ab = pd.read_csv(ablation_raw_csv)
    label_map = {
        "1_StdGP_RBF_UCB": "StdGP (RBF + UCB)",
        "2_CompGP_UCB": "+ Composite Kernel",
        "3_WarpedOnly_UCB": "+ Warping Only",
        "4_TobitOnly_UCB": "+ Tobit Only",
        "5_TobitBoxCox_UCB": "+ Tobit + BoxCox (UCB)",
        "6_TobitGE_Tanh_BUCB": "+ Tobit + BoxCox-Tanh (BUCB)",
        "7_TobitGE_BUCB_Full": "+ Tobit + BoxCox + BUCB (Seq)",
        "7_TobitGE_BUCB_Seq": "+ Tobit + BoxCox + BUCB (Seq)",
        "8_TobitGE_TS": "+ Tobit + BoxCox + Joint TS",
        "9_TobitGE_ESM2_Full": "+ ESM-2 Prior & Emb (Full)",
    }
    order = [k for k in label_map if k in df_ab["method"].unique()]
    agg = df_ab.groupby("method")["final_max"].agg(["mean", "sem"]).reindex(order)
    y = np.arange(len(order))
    palette = ["#0072B2", "#56B4E9", "#009E73", "#CC79A7", "#E69F00", "#F0A830", "#D55E00", "#8C564B", "#B22222"]
    ax.barh(y, agg["mean"], xerr=agg["sem"], color=palette[: len(order)], alpha=0.9, capsize=3)
    ax.set_yticks(y)
    ax.set_yticklabels([label_map[k] for k in order])
    ax.invert_yaxis()
    ax.set_xlabel("Mean Final Best Fitness (± SEM)")
    ax.set_xlim(0, 1.05)
    ax.set_title("(a) Controlled Component & PLM Ablation")
    for i, v in enumerate(agg["mean"]):
        ax.text(v + agg["sem"].iloc[i] + 0.012, i, f"{v:.3f}", va="center", fontsize=8)

    ax = axes[1]
    if offline_raw_csv.exists():
        df_off = pd.read_csv(offline_raw_csv)
        m_order = [m for m in ["StdGP", "LogGP", "WarpedOnly", "TobitOnly", "TobitGE-GP"] if m in df_off["model"].unique()]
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
        ax.set_ylim(0, max(0.36, float(agg_off.to_numpy().max()) + 0.08))
        ax.set_title("(b) Offline Low-N Surrogate Ranking Diagnostic")
        ax.legend(frameon=False, loc="upper left")

    fig.tight_layout()
    _save(fig, out_dir, "fig5_ablations_and_offline")


def plot_fig6_proteingym_fulllength(dms_traj_csv: Path, dms_raw_csv: Path, out_dir: Path) -> None:
    df_t = pd.read_csv(dms_traj_csv)
    df_r = pd.read_csv(dms_raw_csv)
    datasets = [d for d in ["avGFP", "AAV2", "Pab1"] if d in df_t["landscape"].unique()]
    if not datasets:
        datasets = sorted(df_t["landscape"].unique())

    fig, axes = plt.subplots(1, len(datasets) + 1, figsize=(4.1 * (len(datasets) + 1), 3.9))
    plot_order = [
        "TobitGE-BO (ESM-2)", "TobitGE-BO", "StdGP-UCB (ESM-2)", "StdGP-UCB",
        "LogGP-UCB", "DNN-Ens-TS", "RankMLP-UCB", "AdaLead", "Tournament-GA", "ESM2-ZeroShot", "Random",
    ]
    present = [m for m in plot_order if m in df_t["method"].unique()]

    ds_titles = {
        "avGFP": "avGFP (L=238, N=51.7k)",
        "AAV2": "AAV2 Capsid (L=735, N=42.3k)",
        "Pab1": "Pab1 RRM2 (L=577, N=37.7k)",
    }

    for i, dname in enumerate(datasets):
        ax = axes[i]
        sub = df_t[df_t["landscape"] == dname]
        for m in present:
            msub = sub[sub["method"] == m]
            stats = msub.groupby("n_eval")["max_fitness"].agg(["mean", "sem"]).reset_index()
            ls_s, lw, mk = METHOD_STYLES.get(m, ("-", 1.5, None))
            col = METHOD_COLORS.get(m, "#333333")
            ax.plot(stats["n_eval"], stats["mean"], label=m, color=col, linestyle=ls_s, linewidth=lw, marker=mk, markersize=4 if mk else 0)
            ax.fill_between(stats["n_eval"], stats["mean"] - stats["sem"], stats["mean"] + stats["sem"], color=col, alpha=0.10)
        ax.set_title(f"({chr(97+i)}) {ds_titles.get(dname, dname)}")
        ax.set_xlabel("Cumulative Variants Screened")
        if i == 0:
            ax.set_ylabel("Best Normalized Fitness Found")
        ax.set_ylim(0, 1.06)

    # Last panel: Overall Top-10 Mean across full-length DMS benchmarks
    ax = axes[-1]
    agg = df_r.groupby("method")["final_top10"].agg(["mean", "sem"]).sort_values("mean", ascending=True)
    yp = np.arange(len(agg))
    cols = [METHOD_COLORS.get(m, "#555555") for m in agg.index]
    ax.barh(yp, agg["mean"], xerr=agg["sem"], color=cols, alpha=0.9, capsize=2.5)
    ax.set_yticks(yp)
    ax.set_yticklabels(agg.index, fontsize=8)
    ax.set_xlabel("Mean Top-10 Fitness (± SEM)")
    ax.set_xlim(0, min(1.05, float(agg["mean"].max()) + 0.20))
    ax.set_title(f"({chr(97+len(datasets))}) Full-Length Top-10 Quality")
    for idx_b, (v, e) in enumerate(zip(agg["mean"], agg["sem"])):
        ax.text(v + e + 0.01, idx_b, f"{v:.3f}", va="center", fontsize=7.5)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=min(6, len(labels)), frameon=False)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    _save(fig, out_dir, "fig6_proteingym_fulllength")


def plot_fig7_sensitivity_and_complexity(sens_dir: Path, out_dir: Path) -> None:
    miss_csv = sens_dir / "threshold_misspec.csv"
    sweep_csv = sens_dir / "hyperparam_batch_sweep.csv"
    comp_csv = sens_dir / "complexity_newton_profile.csv"
    if not (miss_csv.exists() and sweep_csv.exists() and comp_csv.exists()):
        return

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.1))

    # Panel A: Threshold misspecification robustness
    ax = axes[0]
    df_m = pd.read_csv(miss_csv)
    for regime, col, lbl in [("lod_misspec", "#D55E00", "LOD Perturbation (true=0.05)"), ("ceil_misspec", "#0072B2", "Ceiling Perturbation (true=0.35)")]:
        sub = df_m[(df_m["regime"] == regime) & (df_m["factor"].notna())]
        if len(sub) == 0:
            continue
        st = sub.groupby("factor")["final_top10"].agg(["mean", "sem"]).reset_index()
        ax.errorbar(st["factor"], st["mean"], yerr=st["sem"], marker="o", linewidth=2.0, color=col, capsize=3, label=lbl)
        std_base = df_m[(df_m["regime"] == regime) & (df_m["setting"] == "StdGP-UCB")]["final_top10"].mean()
        ax.axhline(std_base, color=col, linestyle=":", alpha=0.65, label=f"StdGP ({regime.split('_')[0].upper()})")
    ax.set_xlabel("Assumed / True Threshold Factor")
    ax.set_ylabel("Mean Top-10 True Fitness")
    ax.set_title("(a) Threshold Misspecification (±50%)")
    ax.legend(frameon=False, fontsize=7.5)

    # Panel B: Batch size B scaling at fixed budget = 160
    ax = axes[1]
    df_s = pd.read_csv(sweep_csv)
    sub_b = df_s[df_s["sweep"] == "batch_size_fixed_budget"]
    for mname, col, mk in [("TobitGE-BO", "#D55E00", "o"), ("StdGP-UCB", "#0072B2", "^")]:
        ms = sub_b[sub_b["method"] == mname]
        if len(ms) == 0:
            continue
        st = ms.groupby("param_val")["final_top10"].agg(["mean", "sem"]).reset_index()
        ax.errorbar(st["param_val"], st["mean"], yerr=st["sem"], marker=mk, linewidth=2.1, color=col, capsize=3, label=mname)
    ax.set_xlabel("Batch Size B (Fixed Total Budget = 160)")
    ax.set_ylabel("Mean Top-10 True Fitness")
    ax.set_title("(b) Batch-Size Throughput Scaling")
    ax.legend(frameon=False)

    # Panel C: Newton convergence & runtime scaling on 149k GB1
    ax = axes[2]
    df_c = pd.read_csv(comp_csv)
    st_c = df_c.groupby("n_train").agg(
        total_sec=("total_sec", "mean"),
        fit_sec=("fit_sec", "mean"),
        acq_sec=("acq_sec_149k", "mean"),
        newton=("newton_steps", "mean"),
    ).reset_index()
    ax.plot(st_c["n_train"], st_c["fit_sec"], marker="o", linewidth=2.0, color="#D55E00", label="Laplace Fit Time (s)")
    ax.plot(st_c["n_train"], st_c["acq_sec"], marker="s", linewidth=1.8, color="#009E73", label="149k Pool GP-BUCB (s)")
    ax.set_xlabel("Cumulative Training Set Size N")
    ax.set_ylabel("CPU Wall-Clock Time (seconds)")
    ax.set_title("(c) Runtime & Newton Convergence")

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(st_c["n_train"], st_c["newton"], marker="^", linestyle="--", linewidth=1.6, color="#0072B2", label="Final Newton Steps")
    ax2.set_ylabel("Inner Newton Steps (tol=1e-9)", color="#0072B2")
    ax2.set_ylim(0, max(12.0, float(st_c["newton"].max()) + 3.0))

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=False, loc="upper left", fontsize=7.5)

    fig.tight_layout()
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
