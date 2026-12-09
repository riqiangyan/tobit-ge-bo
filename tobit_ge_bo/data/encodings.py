"""Protein sequence encodings for combinatorial directed evolution benchmarks.

Includes:
  - One-Hot encoding (20 * L)
  - Georgiev 19D orthogonal physicochemical descriptors (standard in ALDE & MLDE)
  - BLOSUM62 substitution profile encoding (20 * L)
  - Composite encoding: [One-Hot | Georgiev] designed to pair naturally with
    EpistaticCompositeKernel (additive linear kernel on One-Hot + smooth
    Matérn-5/2 kernel on physicochemical + sequence space).
"""

from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX: Dict[str, int] = {aa: i for i, aa in enumerate(AMINO_ACIDS)}

# Standard 19-dimensional Georgiev (2009) orthonormal physicochemical descriptors
# (extracted from AAindex via Varimax PCA, widely used in MLDE / ALDE benchmarks).
# Rows follow alphabetical AMINO_ACIDS order: A C D E F G H I K L M N P Q R S T V W Y
_GEORGIEV_TABLE = np.array(
    [
        # A
        [0.57, 0.34, -0.49, 0.38, -0.71, -0.60, 0.14, -0.27, 0.51, -0.17, 0.08, -0.21, 0.13, 0.01, -0.26, -0.30, 0.25, -0.05, 0.16],
        # C
        [0.09, -0.82, 0.65, -0.74, -0.79, 0.42, 0.34, 0.44, -0.12, -0.10, -0.18, 0.23, 0.31, -0.45, -0.13, 0.30, 0.09, 0.27, 0.01],
        # D
        [-0.89, 0.72, -0.46, -0.35, -0.04, 0.05, -0.58, -0.05, -0.25, -0.43, 0.34, -0.08, 0.27, -0.22, -0.06, -0.11, -0.14, 0.21, -0.25],
        # E
        [-0.72, 1.07, -0.10, 0.21, -0.19, -0.30, -0.29, -0.39, 0.25, -0.23, 0.17, 0.12, -0.32, 0.09, 0.27, 0.29, -0.10, -0.25, 0.27],
        # F
        [0.98, -0.79, 0.62, 0.41, 0.33, 0.18, -0.05, -0.16, 0.27, -0.25, -0.15, -0.44, 0.14, -0.09, 0.16, 0.11, -0.19, -0.19, 0.07],
        # G
        [-0.47, -0.21, -1.24, -0.79, -0.31, -0.19, 0.73, 0.43, -0.46, 0.29, -0.15, 0.02, -0.33, 0.24, -0.05, -0.11, -0.05, -0.07, -0.03],
        # H
        [-0.24, -0.03, 0.41, 0.11, 0.12, 0.68, -0.10, -0.36, 0.34, 0.49, -0.16, 0.29, -0.27, -0.26, -0.31, -0.04, 0.01, -0.14, -0.30],
        # I
        [1.11, -0.60, 0.20, 0.31, -0.35, -0.28, -0.25, 0.09, -0.28, -0.05, -0.39, 0.24, -0.01, 0.25, -0.26, 0.04, -0.29, 0.10, -0.09],
        # K
        [-0.86, 0.73, 0.33, 0.49, -0.26, -0.01, 0.23, 0.11, -0.26, 0.17, 0.29, 0.13, -0.07, 0.21, -0.05, -0.06, 0.29, 0.17, -0.16],
        # L
        [1.06, -0.41, 0.23, 0.63, -0.44, -0.37, 0.02, -0.14, 0.25, 0.13, -0.14, 0.13, 0.15, 0.09, -0.09, 0.05, 0.20, 0.04, 0.02],
        # M
        [0.84, -0.28, 0.48, 0.56, -0.39, 0.05, 0.18, -0.24, 0.23, 0.15, 0.23, 0.20, 0.33, 0.13, 0.38, -0.03, -0.27, -0.21, -0.19],
        # N
        [-0.78, 0.31, -0.35, -0.49, 0.19, 0.23, -0.25, 0.07, -0.24, 0.10, -0.28, -0.08, 0.22, -0.02, 0.20, -0.18, -0.06, -0.11, 0.38],
        # P
        [-0.65, -0.24, -0.60, -0.78, 0.51, -0.58, -0.39, 0.41, 0.49, 0.12, -0.07, 0.04, -0.03, 0.03, 0.02, 0.16, 0.04, -0.11, -0.05],
        # Q
        [-0.54, 0.55, 0.09, 0.12, -0.03, 0.08, 0.06, -0.28, -0.06, -0.05, -0.14, -0.06, 0.09, 0.13, 0.18, 0.22, 0.18, 0.30, 0.01],
        # R
        [-0.77, 0.45, 0.67, 0.42, 0.12, 0.49, 0.36, 0.19, -0.27, 0.07, 0.08, -0.09, -0.04, -0.16, -0.13, -0.15, 0.07, -0.25, 0.16],
        # S
        [-0.35, 0.08, -0.67, -0.35, -0.19, 0.05, 0.13, -0.19, -0.18, -0.31, -0.10, -0.17, -0.32, -0.16, 0.10, 0.05, 0.27, 0.08, -0.19],
        # T
        [-0.17, -0.03, -0.39, -0.29, -0.13, -0.12, -0.14, -0.20, -0.34, 0.09, 0.23, 0.01, 0.01, -0.14, -0.07, 0.23, -0.18, -0.07, -0.14],
        # V
        [0.98, -0.54, -0.05, 0.07, -0.45, -0.34, -0.34, 0.19, -0.33, -0.09, -0.16, 0.18, -0.10, 0.14, -0.19, -0.07, -0.09, -0.03, 0.07],
        # W
        [0.72, -0.78, 1.07, 0.29, 1.17, -0.24, 0.28, 0.39, 0.30, -0.22, 0.14, 0.27, -0.09, -0.13, 0.08, -0.28, 0.03, 0.12, 0.05],
        # Y
        [0.24, -0.56, 0.72, -0.04, 0.90, 0.13, -0.13, -0.10, -0.02, 0.20, 0.17, -0.47, 0.05, 0.26, -0.07, 0.15, 0.09, 0.20, 0.10],
    ],
    dtype=np.float64,
)

# Normalize each Georgiev dimension to zero mean and unit variance across the 20 amino acids
_GEORGIEV_NORM = (_GEORGIEV_TABLE - _GEORGIEV_TABLE.mean(axis=0, keepdims=True)) / (
    _GEORGIEV_TABLE.std(axis=0, keepdims=True) + 1e-8
)

# Standard BLOSUM62 matrix in alphabetical order A C D E F G H I K L M N P Q R S T V W Y
_BLOSUM62 = np.array(
    [
        [ 4,  0, -2, -1, -2,  0, -2, -1, -1, -1, -1, -2, -1, -1, -1,  1,  0,  0, -3, -2],  # A
        [ 0,  9, -3, -4, -2, -3, -3, -1, -3, -1, -1, -3, -3, -3, -3, -1, -1, -1, -2, -2],  # C
        [-2, -3,  6,  2, -3, -1, -1, -3, -1, -4, -3,  1, -1,  0, -2,  0, -1, -3, -4, -3],  # D
        [-1, -4,  2,  5, -3, -2,  0, -3,  1, -3, -2,  0, -1,  2,  0,  0, -1, -2, -3, -2],  # E
        [-2, -2, -3, -3,  6, -3, -1,  0, -3,  0,  0, -3, -4, -3, -3, -2, -2, -1,  1,  3],  # F
        [ 0, -3, -1, -2, -3,  6, -2, -4, -2, -4, -3,  0, -2, -2, -2,  0, -2, -3, -2, -3],  # G
        [-2, -3, -1,  0, -1, -2,  8, -3, -1, -3, -2,  1, -2,  0,  0, -1, -2, -3, -2,  2],  # H
        [-1, -1, -3, -3,  0, -4, -3,  4, -3,  2,  1, -3, -3, -3, -3, -2, -1,  3, -3, -1],  # I
        [-1, -3, -1,  1, -3, -2, -1, -3,  5, -2, -1,  0, -1,  1,  2,  0, -1, -2, -3, -2],  # K
        [-1, -1, -4, -3,  0, -4, -3,  2, -2,  4,  2, -3, -3, -2, -2, -2, -1,  1, -2, -1],  # L
        [-1, -1, -3, -2,  0, -3, -2,  1, -1,  2,  5, -2, -2,  0, -1, -1, -1,  1, -1, -1],  # M
        [-2, -3,  1,  0, -3,  0,  1, -3,  0, -3, -2,  6, -2,  0,  0,  1,  0, -3, -4, -2],  # N
        [-1, -3, -1, -1, -4, -2, -2, -3, -1, -3, -2, -2,  7, -1, -2, -1, -1, -2, -4, -3],  # P
        [-1, -3,  0,  2, -3, -2,  0, -3,  1, -2,  0,  0, -1,  5,  1,  0, -1, -2, -2, -1],  # Q
        [-1, -3, -2,  0, -3, -2,  0, -3,  2, -2, -1,  0, -2,  1,  5, -1, -1, -3, -3, -2],  # R
        [ 1, -1,  0,  0, -2,  0, -1, -2,  0, -2, -1,  1, -1,  0, -1,  4,  1, -2, -3, -2],  # S
        [ 0, -1, -1, -1, -2, -2, -2, -1, -1, -1, -1,  0, -1, -1, -1,  1,  5,  0, -2, -2],  # T
        [ 0, -1, -3, -2, -1, -3, -3,  3, -2,  1,  1, -3, -2, -2, -3, -2,  0,  4, -3, -1],  # V
        [-3, -2, -4, -3,  1, -2, -2, -3, -3, -2, -1, -4, -4, -2, -3, -3, -2, -3, 11,  2],  # W
        [-2, -2, -3, -2,  3, -3,  2, -1, -2, -1, -1, -2, -3, -1, -2, -2, -2, -1,  2,  7],  # Y
    ],
    dtype=np.float64,
)
_BLOSUM62_NORM = _BLOSUM62 / 4.0


def sequences_to_indices(seqs: Sequence[str]) -> np.ndarray:
    """Convert equal-length amino-acid combo strings to integer array (N, L)."""
    n = len(seqs)
    if n == 0:
        raise ValueError("Empty sequence list.")
    L = len(seqs[0])
    idx = np.empty((n, L), dtype=np.int32)
    for i, s in enumerate(seqs):
        for j, ch in enumerate(s):
            idx[i, j] = AA_TO_IDX[ch]
    return idx


def encode_sequences(seqs: Sequence[str], encoding: str = "onehot_georgiev") -> Tuple[np.ndarray, int]:
    """Encode protein combo strings into feature matrix X and return (X, oh_dim).

    Supported encodings:
      - 'onehot': (N, 20*L)
      - 'georgiev': (N, 19*L)
      - 'blosum62': (N, 20*L)
      - 'onehot_georgiev': [One-Hot | scaled Georgiev] (N, 39*L), oh_dim = 20*L
      - 'onehot_blosum': [One-Hot | scaled BLOSUM62] (N, 40*L), oh_dim = 20*L
    """
    idx = sequences_to_indices(seqs)
    n, L = idx.shape
    enc = encoding.lower()

    if enc == "onehot":
        oh = np.eye(20, dtype=np.float64)[idx].reshape(n, 20 * L)
        return oh, 20 * L

    if enc == "georgiev":
        g = _GEORGIEV_NORM[idx].reshape(n, 19 * L)
        return g, 19 * L

    if enc == "blosum62":
        b = _BLOSUM62_NORM[idx].reshape(n, 20 * L)
        return b, 20 * L

    if enc == "onehot_georgiev":
        oh = np.eye(20, dtype=np.float64)[idx].reshape(n, 20 * L)
        # Scale Georgiev block so per-site L2 norm is balanced with One-Hot
        g = (_GEORGIEV_NORM[idx] / np.sqrt(19.0)).reshape(n, 19 * L)
        return np.concatenate([oh, g], axis=1), 20 * L

    if enc == "onehot_blosum":
        oh = np.eye(20, dtype=np.float64)[idx].reshape(n, 20 * L)
        b = (_BLOSUM62_NORM[idx] / np.sqrt(20.0)).reshape(n, 20 * L)
        return np.concatenate([oh, b], axis=1), 20 * L

    raise ValueError(f"Unknown encoding: {encoding}")
