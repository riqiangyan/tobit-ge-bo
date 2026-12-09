"""Realistic wet-lab assay corruption simulator for MLDE stress testing.

Models four pervasive experimental artifacts encountered in directed evolution:
  1. Left-censoring (Lower Limit of Detection / LOD): dead & weak variants clip to `lod`.
  2. Right-censoring (Assay Ceiling / Saturation): top variants saturate at `ceiling`.
  3. Multiplicative / heteroscedastic measurement noise.
  4. Round-to-round systematic batch drift (multiplicative scale + additive shift).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class AssayConfig:
    """Configuration for experimental observation model."""

    name: str = "clean"
    lod: Optional[float] = 0.0           # Lower detection limit (left-censoring)
    ceiling: Optional[float] = None      # Upper saturation limit (right-censoring)
    noise_std: float = 0.0               # Additive homoscedastic noise
    rel_noise: float = 0.0               # Multiplicative/heteroscedastic relative noise
    batch_shift_std: float = 0.0         # Per-round additive batch drift std
    batch_scale_std: float = 0.0         # Per-round multiplicative batch drift std (log-normal)


class AssaySimulator:
    """Simulates noisy, censored, batch-drifted wet-lab measurements around true fitness."""

    def __init__(self, config: AssayConfig, seed: int = 0) -> None:
        self.config = config
        self.rng = np.random.default_rng(seed)
        self._round_shifts: dict[int, float] = {}
        self._round_scales: dict[int, float] = {}

    def _get_batch_params(self, round_idx: int) -> tuple[float, float]:
        if round_idx not in self._round_shifts:
            shift = float(self.rng.normal(0.0, self.config.batch_shift_std)) if self.config.batch_shift_std > 0 else 0.0
            scale = (
                float(np.exp(self.rng.normal(0.0, self.config.batch_scale_std)))
                if self.config.batch_scale_std > 0
                else 1.0
            )
            self._round_shifts[round_idx] = shift
            self._round_scales[round_idx] = scale
        return self._round_scales[round_idx], self._round_shifts[round_idx]

    def measure(self, y_true: np.ndarray, round_idx: int = 0) -> np.ndarray:
        """Apply realistic assay distortions to true fitness values for a given round."""
        y = np.asarray(y_true, dtype=np.float64).copy()
        cfg = self.config

        # 1. Batch drift (applied to active scale)
        scale, shift = self._get_batch_params(round_idx)
        y = y * scale + shift

        # 2. Heteroscedastic + homoscedastic assay noise
        if cfg.rel_noise > 0.0:
            y = y * (1.0 + self.rng.normal(0.0, cfg.rel_noise, size=y.shape))
        if cfg.noise_std > 0.0:
            y = y + self.rng.normal(0.0, cfg.noise_std, size=y.shape)

        # 3. Censoring at LOD (left) and saturation ceiling (right)
        if cfg.lod is not None:
            y = np.maximum(y, cfg.lod)
        if cfg.ceiling is not None:
            y = np.minimum(y, cfg.ceiling)

        return y
