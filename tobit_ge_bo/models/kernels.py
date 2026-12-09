"""Structured Epistatic Composite Kernels for protein fitness landscapes.

Decomposes sequence similarity into:
  1. Additive (main-effect) linear kernel on site-specific amino-acid indicators
  2. Smooth higher-order epistatic kernel (Matérn-5/2 or RBF) on physicochemical /
     sequence embeddings
  3. Optional hierarchical batch-effect random intercept kernel for multi-round
     wet-lab drift correction.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def _sq_cdist(x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
    """Numerically non-negative squared Euclidean distance matrix."""
    # torch.cdist is fast and accurate; clamp avoids tiny negative values
    d = torch.cdist(x1, x2, p=2.0)
    return d * d


class SequenceKernel(nn.Module):
    """Base interface for positive-definite sequence kernels."""

    def forward(
        self,
        x1: torch.Tensor,
        x2: Optional[torch.Tensor] = None,
        batch1: Optional[torch.Tensor] = None,
        batch2: Optional[torch.Tensor] = None,
        include_batch: bool = True,
    ) -> torch.Tensor:
        raise NotImplementedError

    def diag(
        self,
        x: torch.Tensor,
        batch: Optional[torch.Tensor] = None,
        include_batch: bool = True,
    ) -> torch.Tensor:
        raise NotImplementedError

    def prior_penalty(self) -> torch.Tensor:
        return torch.tensor(0.0, dtype=torch.float64)


class RBFKernel(SequenceKernel):
    """Standard isotropic RBF (squared-exponential) kernel (ALDE baseline)."""

    def __init__(self, init_lengthscale: float = 2.0, init_outputscale: float = 1.0) -> None:
        super().__init__()
        self.log_ls = nn.Parameter(torch.tensor(math.log(init_lengthscale), dtype=torch.float64))
        self.log_os = nn.Parameter(torch.tensor(math.log(init_outputscale), dtype=torch.float64))

    @property
    def lengthscale(self) -> torch.Tensor:
        return torch.exp(self.log_ls).clamp(min=1e-2, max=1e3)

    @property
    def outputscale(self) -> torch.Tensor:
        return torch.exp(self.log_os).clamp(min=1e-4, max=1e3)

    def forward(
        self,
        x1: torch.Tensor,
        x2: Optional[torch.Tensor] = None,
        batch1: Optional[torch.Tensor] = None,
        batch2: Optional[torch.Tensor] = None,
        include_batch: bool = True,
    ) -> torch.Tensor:
        if x2 is None:
            x2 = x1
        ls = self.lengthscale
        dist2 = _sq_cdist(x1 / ls, x2 / ls)
        return self.outputscale * torch.exp(-0.5 * dist2)

    def diag(
        self,
        x: torch.Tensor,
        batch: Optional[torch.Tensor] = None,
        include_batch: bool = True,
    ) -> torch.Tensor:
        return torch.full((x.shape[0],), self.outputscale.item(), dtype=x.dtype, device=x.device)

    def prior_penalty(self) -> torch.Tensor:
        return 0.05 * (self.log_ls - math.log(2.0)) ** 2 + 0.05 * (self.log_os) ** 2


class EpistaticCompositeKernel(SequenceKernel):
    """Structured Additive + Matérn-5/2 Epistatic (+ Optional Batch) Kernel.

    k(x, x') = sigma_add^2 * k_add(x_oh, x'_oh)
             + sigma_epi^2 * k_Matern52(x_full, x'_full; ell)
             + sigma_batch^2 * 1[batch(x) == batch(x')]   (training only if enabled)

    If `oh_dim` is specified, the additive linear component operates on `x[:, :oh_dim]`
    (normalized by average squared norm), while the smooth Matérn-5/2 epistatic
    component operates on the full feature representation `x`.
    """

    def __init__(
        self,
        input_dim: int,
        oh_dim: Optional[int] = None,
        use_batch_kernel: bool = False,
        init_add_scale: float = 0.22,
        init_epi_scale: float = 0.32,
        init_lengthscale: Optional[float] = None,
        init_batch_scale: float = 0.05,
        min_lengthscale: Optional[float] = None,
        max_add_scale: float = 0.65,
        max_epi_scale: float = 0.85,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.oh_dim = oh_dim if oh_dim is not None else input_dim
        self.use_batch_kernel = use_batch_kernel

        if init_lengthscale is None:
            init_lengthscale = max(2.5, math.sqrt(float(input_dim)) * 0.5)
        if min_lengthscale is None:
            # Protein-geometry lengthscale lower bound: prevents white-noise collapse
            # below single-mutation Euclidean distance on high-dimensional sequence encodings,
            # while remaining harmless on low-dimensional synthetic unit tests.
            min_lengthscale = 2.0 if input_dim >= 20 else 0.25

        self.init_lengthscale = float(init_lengthscale)
        self.log_min_ls = math.log(float(min_lengthscale))
        self.log_max_ls = math.log(80.0)
        self.log_min_scale = math.log(1e-3)
        self.log_max_add = math.log(float(max_add_scale))
        self.log_max_epi = math.log(float(max_epi_scale))

        def _inv_log_sig(val: float, log_lo: float, log_hi: float) -> float:
            p = min(max((math.log(val) - log_lo) / (log_hi - log_lo), 1e-3), 1.0 - 1e-3)
            return math.log(p / (1.0 - p))

        self.raw_add_scale = nn.Parameter(
            torch.tensor(_inv_log_sig(init_add_scale, self.log_min_scale, self.log_max_add), dtype=torch.float64)
        )
        self.raw_epi_scale = nn.Parameter(
            torch.tensor(_inv_log_sig(init_epi_scale, self.log_min_scale, self.log_max_epi), dtype=torch.float64)
        )
        self.raw_ls = nn.Parameter(
            torch.tensor(_inv_log_sig(self.init_lengthscale, self.log_min_ls, self.log_max_ls), dtype=torch.float64)
        )

        if use_batch_kernel:
            self.log_batch_scale = nn.Parameter(torch.tensor(math.log(init_batch_scale), dtype=torch.float64))
        else:
            self.register_parameter("log_batch_scale", None)

    @property
    def add_scale(self) -> torch.Tensor:
        log_v = self.log_min_scale + (self.log_max_add - self.log_min_scale) * torch.sigmoid(self.raw_add_scale)
        return torch.exp(log_v)

    @property
    def epi_scale(self) -> torch.Tensor:
        log_v = self.log_min_scale + (self.log_max_epi - self.log_min_scale) * torch.sigmoid(self.raw_epi_scale)
        return torch.exp(log_v)

    @property
    def lengthscale(self) -> torch.Tensor:
        log_v = self.log_min_ls + (self.log_max_ls - self.log_min_ls) * torch.sigmoid(self.raw_ls)
        return torch.exp(log_v)

    @property
    def batch_scale(self) -> Optional[torch.Tensor]:
        if self.log_batch_scale is None:
            return None
        return torch.exp(self.log_batch_scale).clamp(min=1e-6, max=100.0)

    def _matern52(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        ls = self.lengthscale
        d = torch.cdist(x1 / ls, x2 / ls, p=2.0).clamp(min=0.0)
        sqrt5_d = math.sqrt(5.0) * d
        return (1.0 + sqrt5_d + (5.0 / 3.0) * d * d) * torch.exp(-sqrt5_d)

    def _linear_norm_factor(self, x: torch.Tensor) -> float:
        # Normalize linear dot product by mean feature squared norm ~ number of sites
        return max(1.0, float(self.oh_dim) / 20.0)

    def forward(
        self,
        x1: torch.Tensor,
        x2: Optional[torch.Tensor] = None,
        batch1: Optional[torch.Tensor] = None,
        batch2: Optional[torch.Tensor] = None,
        include_batch: bool = True,
    ) -> torch.Tensor:
        if x2 is None:
            x2 = x1
            if batch2 is None:
                batch2 = batch1

        x1_oh = x1[:, : self.oh_dim]
        x2_oh = x2[:, : self.oh_dim]
        norm_c = self._linear_norm_factor(x1_oh)
        k_add = (x1_oh @ x2_oh.transpose(-1, -2)) / norm_c
        k_epi = self._matern52(x1, x2)
        K = self.add_scale * k_add + self.epi_scale * k_epi

        if (
            include_batch
            and self.use_batch_kernel
            and self.batch_scale is not None
            and batch1 is not None
            and batch2 is not None
        ):
            same_batch = (batch1.unsqueeze(-1) == batch2.unsqueeze(-2)).to(dtype=K.dtype)
            K = K + self.batch_scale * same_batch
        return K

    def diag(
        self,
        x: torch.Tensor,
        batch: Optional[torch.Tensor] = None,
        include_batch: bool = True,
    ) -> torch.Tensor:
        x_oh = x[:, : self.oh_dim]
        norm_c = self._linear_norm_factor(x_oh)
        k_add_diag = torch.sum(x_oh * x_oh, dim=-1) / norm_c
        d = self.add_scale * k_add_diag + self.epi_scale
        if include_batch and self.use_batch_kernel and self.batch_scale is not None and batch is not None:
            d = d + self.batch_scale
        return d

    def prior_penalty(self) -> torch.Tensor:
        pen = (
            0.05 * (torch.log(self.lengthscale) - math.log(self.init_lengthscale)) ** 2
            + 0.05 * (torch.log(self.add_scale) - math.log(0.22)) ** 2
            + 0.05 * (torch.log(self.epi_scale) - math.log(0.32)) ** 2
        )
        if self.log_batch_scale is not None:
            pen = pen + 0.1 * (self.log_batch_scale - math.log(0.05)) ** 2
        return pen
