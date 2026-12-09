"""Loaders for full-length multi-mutant ProteinGym DMS benchmarks and WT contexts.

Provides:
  1. Wild-type sequence & 0-based mutated position resolution for all Caltech
     SSMuLA combinatorial landscapes (GB1, TrpB4, TEV, T7, TrpB3A-D, DHFR, ParD2-3).
  2. Official HuggingFace ProteinGym multi-mutant full-length experimental DMS
     benchmarks (`avGFP`, `AAV2`, `Pab1`) normalized onto the physical non-negative
     `scale2max` fitness scale (with optional cached ESM-2 embeddings & zero-shot
     log-likelihood priors).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import requests
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD

from .encodings import AA_TO_IDX, AMINO_ACIDS, _GEORGIEV_NORM, encode_sequences
from .landscapes import ProteinLandscape, compute_landscape_diagnostics, load_landscape_csv

PROTEINGYM_BASE_URL = (
    "https://huggingface.co/datasets/ICML2022/ProteinGym/resolve/main"
)
PROTEINGYM_REF_URL = f"{PROTEINGYM_BASE_URL}/ProteinGym_reference_file_substitutions.csv"

# Flagship multi-mutant full-length DMS datasets (matching protein engineering literature)
PROTEINGYM_BENCHMARKS: Dict[str, Dict[str, object]] = {
    "avGFP": {
        "dms_id": "GFP_AEQVI_Sarkisyan_2016",
        "transform": "exp10_bg",  # Sarkisyan DMS_score is log10(fluorescence), bg floor = 2.5 (binarization cutoff)
        "bg_cutoff": 2.0,         # Dark autofluorescence gate; ~40% non-fluorescent dead variants
        "description": "Aequorea victoria GFP fluorescence (L=238, N=51,714, up to 15 mutations)",
    },
    "AAV2": {
        "dms_id": "CAPSD_AAV2S_Sinai_substitutions_2021",
        "transform": "linear_bg",  # Log2 viral packaging viability above non-viable dropout floor (-1.2)
        "bg_cutoff": -1.2,
        "description": "AAV2 VP1 capsid packaging viability (L=735, 28 mutated sites, N=42,328)",
    },
    "Pab1": {
        "dms_id": "PABP_YEAST_Melamed_2013",
        "transform": "linear_bg",  # mRNA binding enrichment ratio above non-functional cutoff (0.3)
        "bg_cutoff": 0.3,
        "description": "Yeast Pab1 RRM2 mRNA binding (L=577, 75 mutated sites, N=37,708)",
    },
}

# Canonical wild-type FASTA mapping and exact 0-based mutated positions for SSMuLA landscapes
SSMU_WT_SPECS: Dict[str, Tuple[str, List[int]]] = {
    "GB1": ("GB1", [38, 39, 40, 53]),          # V39, D40, G41, V54 (1-based)
    "TEV": ("TEV", [145, 147, 166, 169]),      # T146, D148, H167, S170
    "TrpB4": ("TrpB", [182, 183, 226, 227]),   # V183, F184, V227, S228
    "TrpB3A": ("TrpB", [103, 104, 105]),       # A104, E105, T106
    "TrpB3B": ("TrpB", [104, 105, 106]),       # E105, T106, G107
    "TrpB3C": ("TrpB", [105, 106, 107]),       # T106, G107, A108
    "TrpB3D": ("TrpB", [116, 117, 118]),       # T117, A118, A119
    "T7": ("T7", [747, 755, 757]),             # N748, R756, Q758
}

_MUT_TOKEN_RE = re.compile(r"^([A-Z])(\d+)([A-Z\*])$")


@dataclass
class WildTypeContext:
    """Wild-type full sequence and 0-based mutated residue positions."""

    name: str
    wt_seq: str
    mut_positions_0based: Optional[List[int]] = None  # Fixed positions for combinatorial libraries; None for general DMS


def read_fasta_sequence(fasta_path: str | Path) -> str:
    lines = Path(fasta_path).read_text(encoding="utf-8").strip().splitlines()
    return "".join(line.strip() for line in lines if not line.startswith(">"))


def download_proteingym_files(
    out_dir: str | Path = "data/proteingym",
    names: Sequence[str] = ("avGFP", "AAV2", "Pab1"),
) -> Dict[str, Path]:
    """Download official ProteinGym reference CSV and requested DMS substitution CSVs."""
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    sess = requests.Session()

    ref_path = root / "reference_substitutions.csv"
    if not ref_path.exists():
        r = sess.get(PROTEINGYM_REF_URL, timeout=45)
        r.raise_for_status()
        ref_path.write_bytes(r.content)

    paths: Dict[str, Path] = {}
    for short in names:
        if short not in PROTEINGYM_BENCHMARKS:
            raise ValueError(f"Unknown ProteinGym benchmark alias: {short}")
        dms_id = str(PROTEINGYM_BENCHMARKS[short]["dms_id"])
        target = root / f"{short}.csv"
        if not target.exists():
            url = f"{PROTEINGYM_BASE_URL}/ProteinGym_substitutions/{dms_id}.csv"
            r = sess.get(url, timeout=90)
            r.raise_for_status()
            target.write_bytes(r.content)
        paths[short] = target
    return paths


def get_proteingym_wt_sequence(
    short_name: str,
    proteingym_dir: str | Path = "data/proteingym",
) -> str:
    ref_path = Path(proteingym_dir) / "reference_substitutions.csv"
    if not ref_path.exists():
        download_proteingym_files(proteingym_dir, names=[])
    df_ref = pd.read_csv(ref_path)
    dms_id = str(PROTEINGYM_BENCHMARKS[short_name]["dms_id"])
    row = df_ref[df_ref["DMS_id"] == dms_id].iloc[0]
    return str(row["target_seq"]).strip().upper()


def parse_mutation_tuples(mutant_str: str) -> List[Tuple[int, str]]:
    """Parse 'K3R:V55A' into list of (0-based position, mutant_aa)."""
    if not mutant_str or mutant_str == "WT":
        return []
    out: List[Tuple[int, str]] = []
    for tok in mutant_str.split(":"):
        m = _MUT_TOKEN_RE.match(tok.strip())
        if m is None:
            continue
        _wt, pos_s, mut_aa = m.groups()
        out.append((int(pos_s) - 1, mut_aa))
    return out


def encode_dms_polymorphic(
    wt_seq: str,
    mutant_strings: Sequence[str],
    svd_dim: int = 96,
) -> Tuple[np.ndarray, int, List[str], List[int]]:
    """Compact biophysical encoding for full-length multi-mutant DMS datasets.

    Returns:
        X: (N, D) float64 feature matrix `[X_add | X_phys]`
        oh_dim: leading additive block dimension
        poly_seqs: list of length-P polymorphic amino-acid strings (for Hamming & EA ops)
        poly_positions: sorted list of 0-based polymorphic positions in `wt_seq`
    """
    n = len(mutant_strings)
    parsed = [parse_mutation_tuples(m) for m in mutant_strings]
    pos_set = sorted({pos for muts in parsed for (pos, aa) in muts if aa in AA_TO_IDX and 0 <= pos < len(wt_seq)})
    pos_to_col = {p: j for j, p in enumerate(pos_set)}
    P = len(pos_set)

    wt_poly = np.array([AA_TO_IDX[wt_seq[p]] for p in pos_set], dtype=np.int32)
    poly_idx = np.tile(wt_poly[None, :], (n, 1))
    for i, muts in enumerate(parsed):
        for pos, aa in muts:
            col = pos_to_col.get(pos)
            if col is not None and aa in AA_TO_IDX:
                poly_idx[i, col] = AA_TO_IDX[aa]

    aa_arr = np.array(list(AMINO_ACIDS))
    poly_seqs = ["".join(aa_arr[row]) for row in poly_idx]

    # When P <= 32 (e.g. AAV2 with P = 28), exact [One-Hot | Georgiev] is already compact!
    if P <= 32:
        X, oh_dim = encode_sequences(poly_seqs, encoding="onehot_georgiev")
        return X, oh_dim, poly_seqs, pos_set

    # For wide full-length proteins (e.g. Pab1 P=75, avGFP P=233):
    # 1. Sparse mutation One-Hot indicator -> exact orthonormal TruncatedSVD additive basis
    rows_sp: List[int] = []
    cols_sp: List[int] = []
    for i, muts in enumerate(parsed):
        for pos, aa in muts:
            col = pos_to_col.get(pos)
            if col is not None and aa in AA_TO_IDX:
                rows_sp.append(i)
                cols_sp.append(col * 20 + AA_TO_IDX[aa])
    vals_sp = np.ones(len(rows_sp), dtype=np.float32)
    X_sp = csr_matrix((vals_sp, (rows_sp, cols_sp)), shape=(n, P * 20), dtype=np.float32)

    k_svd = min(svd_dim, X_sp.shape[1] - 1, n - 1)
    svd = TruncatedSVD(n_components=k_svd, random_state=0)
    X_add = svd.fit_transform(X_sp).astype(np.float64)

    # 2. Global + 4-segment structural-region Georgiev physicochemical delta descriptors (5 * 19 = 95D)
    wt_g = _GEORGIEV_NORM[wt_poly]  # (P, 19)
    # Vectorized delta accumulation per variant
    delta_global = np.zeros((n, 19), dtype=np.float64)
    n_bins = 4
    delta_bins = np.zeros((n, n_bins, 19), dtype=np.float64)
    for i, muts in enumerate(parsed):
        for pos, aa in muts:
            col = pos_to_col.get(pos)
            if col is not None and aa in AA_TO_IDX:
                dg = _GEORGIEV_NORM[AA_TO_IDX[aa]] - wt_g[col]
                delta_global[i] += dg
                b_idx = min(n_bins - 1, (col * n_bins) // max(P, 1))
                delta_bins[i, b_idx] += dg

    X_phys = np.hstack([
        delta_global / np.sqrt(19.0),
        delta_bins.reshape(n, n_bins * 19) / np.sqrt(19.0),
    ])
    X = np.hstack([X_add, X_phys])
    return X, k_svd, poly_seqs, pos_set


def load_proteingym_landscape(
    short_name: str,
    proteingym_dir: str | Path = "data/proteingym",
    plm_cache_dir: Optional[str | Path] = "data/plm_features",
    use_plm_embeddings: bool = True,
    max_variants: Optional[int] = None,
    seed: int = 0,
) -> Tuple[ProteinLandscape, np.ndarray, int]:
    """Load a full-length ProteinGym DMS dataset as `(ProteinLandscape, X_features, oh_dim)`."""
    spec = PROTEINGYM_BENCHMARKS[short_name]
    csv_path = Path(proteingym_dir) / f"{short_name}.csv"
    if not csv_path.exists():
        download_proteingym_files(proteingym_dir, names=[short_name])

    wt_seq = get_proteingym_wt_sequence(short_name, proteingym_dir)
    df = pd.read_csv(csv_path)
    df = df[df["DMS_score"].notna()].reset_index(drop=True)

    raw_s = df["DMS_score"].values.astype(np.float64)
    bg = float(spec["bg_cutoff"])
    mode = str(spec["transform"])

    if mode == "exp10_bg":
        # Convert log10 fluorescence to physical linear brightness above dark background gate
        lin = np.power(10.0, raw_s) - (10.0 ** bg)
        y = np.clip(lin, 0.0, None)
    else:
        y = np.clip(raw_s - bg, 0.0, None)

    if y.max() > 0:
        y = y / float(y.max())

    mutant_strs = df["mutant"].astype(str).tolist()

    # Optional stratified subsample for fast debugging while keeping top tail & index correspondence
    keep_idx = np.arange(len(y))
    if max_variants is not None and len(y) > max_variants:
        rng = np.random.default_rng(seed)
        top_k = min(500, max_variants // 10)
        top_idx = np.argsort(y)[-top_k:]
        rest_idx = np.setdiff1d(np.arange(len(y)), top_idx)
        pick_rest = rng.choice(rest_idx, size=max_variants - len(top_idx), replace=False)
        keep_idx = np.sort(np.concatenate([top_idx, pick_rest]))
        mutant_strs = [mutant_strs[i] for i in keep_idx]
        y = y[keep_idx]

    X_base, oh_dim, poly_seqs, poly_pos = encode_dms_polymorphic(wt_seq, mutant_strs)

    zs_scores: Optional[np.ndarray] = None
    if plm_cache_dir is not None:
        npz_path = Path(plm_cache_dir) / f"{short_name}_esm2.npz"
        if npz_path.exists():
            npz = np.load(npz_path)
            zs_all = npz["zs_scores"].astype(np.float64)
            zs_scores = zs_all[keep_idx] if len(zs_all) >= keep_idx[-1] + 1 else None
            if use_plm_embeddings and "embeddings" in npz:
                emb_all = npz["embeddings"].astype(np.float64)
                if len(emb_all) >= keep_idx[-1] + 1:
                    emb = emb_all[keep_idx]
                    # Balance embedding L2 norm cleanly with base sequence features
                    emb_std = np.std(emb, axis=0, keepdims=True) + 1e-8
                    emb_scaled = (emb - emb.mean(axis=0, keepdims=True)) / (emb_std * np.sqrt(emb.shape[1]) * 0.5)
                    X_base = np.hstack([X_base, emb_scaled])

    diag = {
        "n_variants": float(len(y)),
        "n_sites": float(len(poly_pos)),
        "wt_length": float(len(wt_seq)),
        "frac_exact_zero": float(np.mean(y <= 1e-6)),
        "frac_near_zero_01": float(np.mean(y <= 0.01)),
        "frac_near_zero_05": float(np.mean(y <= 0.05)),
        "mean_fitness": float(np.mean(y)),
    }
    landscape = ProteinLandscape(
        name=short_name,
        seqs=poly_seqs,
        y_true=y,
        n_sites=len(poly_pos),
        zs_scores=zs_scores,
        metadata=diag,
    )
    return landscape, X_base, oh_dim


def load_ssmula_with_plm(
    csv_path: str | Path,
    name: Optional[str] = None,
    encoding: str = "onehot_georgiev",
    plm_cache_dir: Optional[str | Path] = "data/plm_features",
    use_plm_embeddings: bool = True,
    max_variants: Optional[int] = None,
    seed: int = 0,
) -> Tuple[ProteinLandscape, np.ndarray, int]:
    """Load an SSMuLA landscape and automatically fuse cached ESM-2 priors/embeddings if present."""
    ls = load_landscape_csv(csv_path, name=name, max_variants=max_variants, seed=seed)
    X, oh_dim = ls.encode(encoding=encoding)

    if plm_cache_dir is not None:
        npz_path = Path(plm_cache_dir) / f"{ls.name}_esm2.npz"
        if npz_path.exists():
            npz = np.load(npz_path)
            if "seqs" in npz:
                cached_seqs = [str(s) for s in npz["seqs"].tolist()]
                seq_map = {s: i for i, s in enumerate(cached_seqs)}
                idx_align = [seq_map.get(s, -1) for s in ls.seqs]
                if all(i >= 0 for i in idx_align):
                    arr_idx = np.array(idx_align, dtype=np.int64)
                    ls.zs_scores = npz["zs_scores"].astype(np.float64)[arr_idx]
                    if use_plm_embeddings and "embeddings" in npz:
                        emb = npz["embeddings"].astype(np.float64)[arr_idx]
                        emb_std = np.std(emb, axis=0, keepdims=True) + 1e-8
                        emb_scaled = (emb - emb.mean(axis=0, keepdims=True)) / (emb_std * np.sqrt(emb.shape[1]) * 0.5)
                        X = np.hstack([X, emb_scaled])
            elif len(npz["zs_scores"]) == len(ls.seqs):
                ls.zs_scores = npz["zs_scores"].astype(np.float64)
                if use_plm_embeddings and "embeddings" in npz:
                    emb = npz["embeddings"].astype(np.float64)
                    emb_std = np.std(emb, axis=0, keepdims=True) + 1e-8
                    emb_scaled = (emb - emb.mean(axis=0, keepdims=True)) / (emb_std * np.sqrt(emb.shape[1]) * 0.5)
                    X = np.hstack([X, emb_scaled])

    return ls, X, oh_dim
