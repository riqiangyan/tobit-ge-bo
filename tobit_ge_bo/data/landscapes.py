"""Unified loader and diagnostic analyzer for combinatorially complete protein fitness landscapes.

Supports the official SSMuLA / ALDE combinatorially complete landscapes
(GB1, TrpB, DHFR, ParD2, ParD3, T7, TEV) extracted from Caltech's SSMuLA
Zenodo archive (doi:10.5281/zenodo.13910506).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import skew

from .encodings import AMINO_ACIDS, encode_sequences

_VALID_AA_SET = set(AMINO_ACIDS)


@dataclass
class ProteinLandscape:
    """Container for a combinatorially complete protein fitness landscape."""

    name: str
    seqs: List[str]
    y_true: np.ndarray          # Normalized true fitness in [0, 1] (max = 1.0)
    n_sites: int
    zs_scores: Optional[np.ndarray] = None
    metadata: Optional[Dict[str, float]] = None

    def encode(self, encoding: str = "onehot_georgiev") -> Tuple[np.ndarray, int]:
        return encode_sequences(self.seqs, encoding=encoding)


def _find_columns(df: pd.DataFrame) -> Tuple[str, str]:
    """Identify sequence combo column and fitness column across SSMuLA / ALDE CSV formats."""
    seq_candidates = ["AAs", "Combo", "combo", "Variants", "variants", "mutant", "sequence", "seq"]
    fit_candidates = ["fitness", "Fitness", "scale2max", "y", "score", "Activity", "activity"]

    seq_col = None
    for c in seq_candidates:
        if c in df.columns:
            seq_col = c
            break
    if seq_col is None:
        # Fallback: first string column
        for c in df.columns:
            if df[c].dtype == object:
                seq_col = c
                break

    fit_col = None
    for c in fit_candidates:
        if c in df.columns:
            fit_col = c
            break
    if fit_col is None:
        # Fallback: last numeric column
        num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
        if num_cols:
            fit_col = num_cols[-1]

    if seq_col is None or fit_col is None:
        raise ValueError(f"Could not infer sequence/fitness columns from {list(df.columns)}")
    return seq_col, fit_col


def compute_landscape_diagnostics(seqs: List[str], y: np.ndarray) -> Dict[str, float]:
    """Compute zero-inflation, skewness, and non-additive epistasis statistics."""
    n = len(y)
    L = len(seqs[0])
    frac_zero = float(np.mean(y <= 1e-6))
    frac_lt_01 = float(np.mean(y <= 0.01))
    frac_lt_05 = float(np.mean(y <= 0.05))
    active = y[y > 0.01]
    y_skew = float(skew(y))
    top1_thresh = float(np.quantile(y, 0.99))
    mean_fit = float(np.mean(y))

    # Measure empirical epistasis = 1 - R^2 of an additive site-independent OLS model
    # (computed on a fast deterministic subsample if N > 25,000)
    if n > 25000:
        rng = np.random.default_rng(0)
        sub = rng.choice(n, size=25000, replace=False)
        X_oh, _ = encode_sequences([seqs[i] for i in sub], "onehot")
        y_sub = y[sub]
    else:
        X_oh, _ = encode_sequences(seqs, "onehot")
        y_sub = y

    X_aug = np.hstack([X_oh, np.ones((len(y_sub), 1))])
    coef, *_ = np.linalg.lstsq(X_aug, y_sub, rcond=None)
    y_hat = X_aug @ coef
    ss_res = float(np.sum((y_sub - y_hat) ** 2))
    ss_tot = float(np.sum((y_sub - y_sub.mean()) ** 2))
    r2_add = max(0.0, 1.0 - ss_res / max(ss_tot, 1e-12))
    epistasis_index = 1.0 - r2_add

    return {
        "n_variants": float(n),
        "n_sites": float(L),
        "completeness": float(n / (20 ** L)),
        "frac_exact_zero": frac_zero,
        "frac_near_zero_01": frac_lt_01,
        "frac_near_zero_05": frac_lt_05,
        "n_active_gt_01": float(len(active)),
        "mean_fitness": mean_fit,
        "q99_fitness": top1_thresh,
        "skewness": y_skew,
        "additive_r2": r2_add,
        "epistasis_fraction": epistasis_index,
    }


def load_landscape_csv(
    csv_path: str | Path,
    name: Optional[str] = None,
    max_variants: Optional[int] = None,
    seed: int = 0,
) -> ProteinLandscape:
    """Load and clean a single combinatorial protein landscape CSV."""
    path = Path(csv_path)
    df = pd.read_csv(path)
    seq_col, fit_col = _find_columns(df)

    # Clean sequences: uppercase, canonical 20 AAs, uniform length, finite fitness
    raw_seqs = df[seq_col].astype(str).str.strip().str.upper()
    raw_y = pd.to_numeric(df[fit_col], errors="coerce")

    valid_mask = raw_y.notna() & np.isfinite(raw_y)
    # Determine modal sequence length
    lengths = raw_seqs[valid_mask].str.len()
    modal_len = int(lengths.mode().iloc[0])

    canonical_mask = valid_mask & (raw_seqs.str.len() == modal_len) & raw_seqs.apply(
        lambda s: all(ch in _VALID_AA_SET for ch in s)
    )

    df_clean = pd.DataFrame({
        "seq": raw_seqs[canonical_mask].values,
        "y": raw_y[canonical_mask].values.astype(np.float64),
    })

    # Deduplicate if any repeated combos exist (average fitness)
    if df_clean["seq"].duplicated().any():
        df_clean = df_clean.groupby("seq", as_index=False)["y"].mean()

    # Clamp negative measurement noise to 0 and normalize max to 1.0
    y = np.clip(df_clean["y"].values, 0.0, None)
    y_max = float(y.max())
    if y_max > 0:
        y = y / y_max
    seqs = df_clean["seq"].tolist()

    # Optional stratified cap for fast prototyping (preserves global optimum and top tail)
    if max_variants is not None and len(seqs) > max_variants:
        rng = np.random.default_rng(seed)
        top_k = min(500, max_variants // 10)
        top_idx = np.argsort(y)[-top_k:]
        rest_idx = np.setdiff1d(np.arange(len(seqs)), top_idx)
        pick_rest = rng.choice(rest_idx, size=max_variants - len(top_idx), replace=False)
        keep = np.sort(np.concatenate([top_idx, pick_rest]))
        seqs = [seqs[i] for i in keep]
        y = y[keep]

    diag = compute_landscape_diagnostics(seqs, y)
    lname = name if name is not None else path.stem
    return ProteinLandscape(
        name=lname,
        seqs=seqs,
        y_true=y,
        n_sites=modal_len,
        zs_scores=None,
        metadata=diag,
    )


def discover_processed_landscapes(data_dir: str | Path) -> Dict[str, Path]:
    """Discover all prepared landscape CSVs in `data_dir`."""
    root = Path(data_dir)
    found: Dict[str, Path] = {}
    if not root.exists():
        return found
    for p in sorted(root.glob("*.csv")):
        if p.name.startswith("landscape_summary"):
            continue
        found[p.stem] = p
    return found
