"""Protein Language Model (ESM-2) zero-shot log-likelihood & embedding extractor.

Uses HuggingFace `transformers` (`EsmForMaskedLM`) to compute:
  1. Exact Wild-Type Masked-Marginal Evolutionary Log-Odds (`zs_scores`, shape `(N,)`),
     following Meier et al. (NeurIPS 2021, "Language models enable zero-shot prediction
     of the effects of mutations on protein function").
  2. Contextualized Per-Variant ESM-2 Hidden Representations (`embeddings`, shape `(N, pca_dim)`),
     pooled over mutated site tokens + sequence mean and compressed via orthonormal SVD.

Runs in `bfloat16`/`float16` on NVIDIA A100 GPUs (~2-3 minutes across all 10 datasets)
and also supports `facebook/esm2_t6_8M_UR50D` on CPU for fast unit testing.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import TruncatedSVD
from transformers import AutoTokenizer, EsmForMaskedLM

from .dms_loader import (
    PROTEINGYM_BENCHMARKS,
    SSMU_WT_SPECS,
    download_proteingym_files,
    get_proteingym_wt_sequence,
    parse_mutation_tuples,
    read_fasta_sequence,
)
from .encodings import AMINO_ACIDS
from .landscapes import load_landscape_csv


class ESM2FeatureExtractor:
    """Extracts masked-marginal zero-shot priors and contextualized embeddings from ESM-2."""

    def __init__(
        self,
        model_name: str = "facebook/esm2_t33_650M_UR50D",
        device: Optional[str] = None,
        use_amp: bool = True,
    ) -> None:
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        if self.device.type == "cuda" and use_amp:
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            dtype = torch.float32
        self.dtype = dtype

        self.model = EsmForMaskedLM.from_pretrained(model_name, torch_dtype=dtype)
        self.model.to(self.device)
        self.model.eval()

        # Precompute token IDs for the 20 canonical amino acids
        self.aa_list = list(AMINO_ACIDS)
        self.aa_to_col = {aa: i for i, aa in enumerate(self.aa_list)}
        self.aa_token_ids = [int(self.tokenizer.convert_tokens_to_ids(aa)) for aa in self.aa_list]
        self.mask_token_id = int(self.tokenizer.mask_token_id)

    @torch.no_grad()
    def compute_wt_masked_marginal_table(
        self,
        wt_seq: str,
        positions_0based: Sequence[int],
        batch_size: int = 64,
    ) -> Dict[int, np.ndarray]:
        """Compute exact log P(aa | wt_{-p}) - log P(wt_p | wt_{-p}) for each 0-based position p.

        Returns:
            dict mapping `pos_0based -> (20,) float64 array` in `AMINO_ACIDS` order.
        """
        unique_pos = sorted(set(int(p) for p in positions_0based if 0 <= int(p) < len(wt_seq)))
        encoded = self.tokenizer(wt_seq, return_tensors="pt", add_special_tokens=True)
        base_ids = encoded["input_ids"][0]  # (L + 2,) with <cls> at 0, sequence at 1..L, <eos> at L+1

        table: Dict[int, np.ndarray] = {}
        aa_ids_t = torch.tensor(self.aa_token_ids, dtype=torch.long, device=self.device)

        for start in range(0, len(unique_pos), batch_size):
            chunk_pos = unique_pos[start : start + batch_size]
            batch_ids = base_ids.unsqueeze(0).repeat(len(chunk_pos), 1).to(self.device)
            for bi, pos in enumerate(chunk_pos):
                batch_ids[bi, pos + 1] = self.mask_token_id  # +1 for <cls> token

            outputs = self.model(input_ids=batch_ids)
            logits = outputs.logits.to(dtype=torch.float32)  # (B, L+2, V)
            for bi, pos in enumerate(chunk_pos):
                log_probs = torch.log_softmax(logits[bi, pos + 1], dim=-1)
                aa_lp = log_probs[aa_ids_t].cpu().numpy().astype(np.float64)
                wt_aa = wt_seq[pos]
                wt_lp = aa_lp[self.aa_to_col[wt_aa]] if wt_aa in self.aa_to_col else float(np.mean(aa_lp))
                table[pos] = aa_lp - wt_lp

        return table

    def score_combinatorial_variants(
        self,
        wt_seq: str,
        mut_positions_0based: Sequence[int],
        combo_seqs: Sequence[str],
    ) -> np.ndarray:
        """Score combinatorial library strings (e.g., 'VDGV') via exact WT masked marginals."""
        mm_table = self.compute_wt_masked_marginal_table(wt_seq, mut_positions_0based)
        scores = np.zeros(len(combo_seqs), dtype=np.float64)
        pos_tables = [mm_table[int(p)] for p in mut_positions_0based]

        for j, tbl in enumerate(pos_tables):
            col_chars = [s[j] for s in combo_seqs]
            col_idx = np.array([self.aa_to_col.get(ch, -1) for ch in col_chars], dtype=np.int32)
            valid = col_idx >= 0
            scores[valid] += tbl[col_idx[valid]]
            scores[~valid] -= 15.0  # Stop codon penalty
        return scores.astype(np.float32)

    def score_dms_mutants(
        self,
        wt_seq: str,
        mutant_strings: Sequence[str],
    ) -> np.ndarray:
        """Score arbitrary multi-mutant strings ('K3R:V55A') via exact WT masked marginals."""
        parsed = [parse_mutation_tuples(m) for m in mutant_strings]
        all_pos = sorted({p for muts in parsed for (p, _aa) in muts if 0 <= p < len(wt_seq)})
        mm_table = self.compute_wt_masked_marginal_table(wt_seq, all_pos)

        scores = np.zeros(len(mutant_strings), dtype=np.float64)
        for i, muts in enumerate(parsed):
            s = 0.0
            for pos, aa in muts:
                if pos in mm_table and aa in self.aa_to_col:
                    s += float(mm_table[pos][self.aa_to_col[aa]])
                else:
                    s -= 15.0
            scores[i] = s
        return scores.astype(np.float32)

    @torch.no_grad()
    def extract_contextual_embeddings_pca(
        self,
        full_or_window_seqs: Sequence[str],
        tracked_local_positions: Optional[Sequence[int]] = None,
        batch_size: int = 256,
        pca_dim: int = 32,
    ) -> np.ndarray:
        """Extract last-layer ESM-2 hidden representations and project to orthonormal SVD basis."""
        n = len(full_or_window_seqs)
        raw_feats: Optional[np.ndarray] = None

        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            batch_seqs = list(full_or_window_seqs[start:end])
            enc = self.tokenizer(
                batch_seqs,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=1024,
            )
            input_ids = enc["input_ids"].to(self.device)
            attn_mask = enc["attention_mask"].to(self.device)

            out = self.model.esm(input_ids=input_ids, attention_mask=attn_mask)
            hidden = out.last_hidden_state.to(dtype=torch.float32)  # (B, L_pad, H)

            # Sequence mean pooling (excluding <cls> at 0 and <eos>/pad)
            seq_lens = attn_mask.sum(dim=1) - 2  # true AA length
            B_cur, L_pad, H = hidden.shape
            pos_grid = torch.arange(L_pad, device=self.device).unsqueeze(0)
            aa_mask = (pos_grid >= 1) & (pos_grid <= seq_lens.unsqueeze(1))
            aa_mask_f = aa_mask.unsqueeze(-1).to(dtype=torch.float32)
            mean_pool = (hidden * aa_mask_f).sum(dim=1) / seq_lens.clamp(min=1).unsqueeze(-1).to(torch.float32)

            if tracked_local_positions is not None and len(tracked_local_positions) > 0:
                t_idx = torch.tensor([p + 1 for p in tracked_local_positions], dtype=torch.long, device=self.device)
                site_pool = hidden[:, t_idx, :].mean(dim=1)
                feat = torch.cat([site_pool, mean_pool], dim=-1)
            else:
                feat = mean_pool

            feat_np = feat.cpu().numpy()
            if raw_feats is None:
                raw_feats = np.empty((n, feat_np.shape[1]), dtype=np.float32)
            raw_feats[start:end] = feat_np

        assert raw_feats is not None
        centered = raw_feats - raw_feats.mean(axis=0, keepdims=True)
        k = min(pca_dim, centered.shape[1] - 1, centered.shape[0] - 1)
        if k < 1:
            return centered
        svd = TruncatedSVD(n_components=k, random_state=0)
        return svd.fit_transform(centered).astype(np.float32)


def _crop_structural_window(
    wt_seq: str,
    positions_0based: Sequence[int],
    window_size: int = 192,
) -> Tuple[int, int, List[int]]:
    """Crop a structural context window centered on mutated sites for fast batched GPU inference."""
    L = len(wt_seq)
    if L <= window_size or len(positions_0based) == 0:
        return 0, L, [int(p) for p in positions_0based]
    p_min, p_max = min(positions_0based), max(positions_0based)
    span = p_max - p_min + 1
    if span >= window_size:
        return 0, L, [int(p) for p in positions_0based]
    center = (p_min + p_max) // 2
    lo = max(0, center - window_size // 2)
    hi = min(L, lo + window_size)
    lo = max(0, hi - window_size)
    return lo, hi, [int(p) - lo for p in positions_0based]


def extract_and_save_ssmula_esm2(
    extractor: ESM2FeatureExtractor,
    landscape_name: str,
    csv_path: str | Path,
    fasta_dir: str | Path,
    out_dir: str | Path,
    batch_size: int = 512,
    pca_dim: int = 32,
) -> Path:
    """Extract & save `(seqs, zs_scores, embeddings)` `.npz` for one SSMuLA landscape."""
    t0 = time.perf_counter()
    fasta_key, mut_pos = SSMU_WT_SPECS[landscape_name]
    wt_seq = read_fasta_sequence(Path(fasta_dir) / f"{fasta_key}.fasta")
    ls = load_landscape_csv(csv_path, name=landscape_name)

    zs = extractor.score_combinatorial_variants(wt_seq, mut_pos, ls.seqs)

    lo, hi, local_pos = _crop_structural_window(wt_seq, mut_pos, window_size=192)
    wt_win = list(wt_seq[lo:hi])
    win_seqs: List[str] = []
    for combo in ls.seqs:
        chars = wt_win.copy()
        for j, lp in enumerate(local_pos):
            chars[lp] = combo[j] if combo[j] in AMINO_ACIDS else wt_win[lp]
        win_seqs.append("".join(chars))

    emb = extractor.extract_contextual_embeddings_pca(
        win_seqs,
        tracked_local_positions=local_pos,
        batch_size=batch_size,
        pca_dim=pca_dim,
    )

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    out_path = out_root / f"{landscape_name}_esm2.npz"
    np.savez_compressed(
        out_path,
        seqs=np.array(ls.seqs),
        zs_scores=zs,
        embeddings=emb,
        model_name=np.array(extractor.model_name),
    )
    print(
        f"  [ESM-2] {landscape_name}: N={len(ls.seqs)}, emb={emb.shape}, "
        f"time={time.perf_counter() - t0:.1f}s -> {out_path}"
    )
    return out_path


def extract_and_save_proteingym_esm2(
    extractor: ESM2FeatureExtractor,
    short_name: str,
    proteingym_dir: str | Path,
    out_dir: str | Path,
    batch_size: int = 512,
    pca_dim: int = 32,
) -> Path:
    """Extract & save `(zs_scores, embeddings)` `.npz` for one full-length ProteinGym DMS dataset."""
    t0 = time.perf_counter()
    csv_path = Path(proteingym_dir) / f"{short_name}.csv"
    if not csv_path.exists():
        download_proteingym_files(proteingym_dir, names=[short_name])
    wt_seq = get_proteingym_wt_sequence(short_name, proteingym_dir)
    df = pd.read_csv(csv_path)
    df = df[df["DMS_score"].notna()].reset_index(drop=True)
    mutant_strs = df["mutant"].astype(str).tolist()

    zs = extractor.score_dms_mutants(wt_seq, mutant_strs)

    parsed = [parse_mutation_tuples(m) for m in mutant_strs]
    all_pos = sorted({p for muts in parsed for (p, _aa) in muts if 0 <= p < len(wt_seq)})
    lo, hi, local_tracked = _crop_structural_window(wt_seq, all_pos, window_size=240)
    wt_win = list(wt_seq[lo:hi])

    win_seqs: List[str] = []
    for muts in parsed:
        chars = wt_win.copy()
        for pos, aa in muts:
            if lo <= pos < hi and aa in AMINO_ACIDS:
                chars[pos - lo] = aa
        win_seqs.append("".join(chars))

    # Only pass tracked_local_positions if localized (<= 32 positions, e.g. AAV2)
    tracked = local_tracked if len(local_tracked) <= 32 else None
    emb = extractor.extract_contextual_embeddings_pca(
        win_seqs,
        tracked_local_positions=tracked,
        batch_size=batch_size,
        pca_dim=pca_dim,
    )

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    out_path = out_root / f"{short_name}_esm2.npz"
    np.savez_compressed(
        out_path,
        zs_scores=zs,
        embeddings=emb,
        model_name=np.array(extractor.model_name),
    )
    print(
        f"  [ESM-2] {short_name}: N={len(mutant_strs)}, emb={emb.shape}, "
        f"time={time.perf_counter() - t0:.1f}s -> {out_path}"
    )
    return out_path
