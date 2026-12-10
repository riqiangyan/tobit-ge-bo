"""Strictly monotonic Global Epistasis observation warping functions.

All warping functions w_psi: R_+ -> R satisfy w'_psi(y) > 0 strictly for all
valid y, so that:
  1. Latent fitness ordering is preserved: argmax_x y(x) == argmax_x f(x).
  2. Left/right censoring thresholds transform cleanly:
       y <= c_L  <=>  w(y) <= w(c_L)
       y >= c_U  <=>  w(y) >= w(c_U)
  3. The exact change-of-variables Jacobian log(w'(y)) enters the Warped Tobit
     GP marginal likelihood, making the warping parameters identifiable.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class MonotonicWarping(nn.Module, ABC):
    """Base class for strictly increasing differentiable warping functions."""

    @abstractmethod
    def forward_with_log_deriv(self, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute (w(y), log(dw/dy)) simultaneously."""

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        w, _ = self.forward_with_log_deriv(y)
        return w

    def log_deriv(self, y: torch.Tensor) -> torch.Tensor:
        _, ld = self.forward_with_log_deriv(y)
        return ld

    def prior_penalty(self) -> torch.Tensor:
        """Weak smooth regularization on warping parameters to avoid extreme collapse."""
        return torch.tensor(0.0, dtype=torch.float64)

    @torch.no_grad()
    def inverse(self, z: torch.Tensor, y_min: float = 0.0, y_max: float = 1e3, n_iter: int = 40) -> torch.Tensor:
        """Invert w(y) = z via monotone bisection (exact for any monotonic w)."""
        z_t = z.to(dtype=torch.float64)
        lo = torch.full_like(z_t, float(y_min))
        hi = torch.full_like(z_t, float(y_max))
        # Expand upper bracket if needed
        for _ in range(10):
            need_expand = self.forward(hi) < z_t
            if not torch.any(need_expand):
                break
            hi = torch.where(need_expand, hi * 2.0 + 1.0, hi)
        for _ in range(n_iter):
            mid = 0.5 * (lo + hi)
            w_mid = self.forward(mid)
            lo = torch.where(w_mid < z_t, mid, lo)
            hi = torch.where(w_mid < z_t, hi, mid)
        return 0.5 * (lo + hi)


class IdentityWarping(MonotonicWarping):
    """Identity warping w(y) = y (used for ablation & exact GP reduction checks)."""

    def forward_with_log_deriv(self, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return y, torch.zeros_like(y)


class BoxCoxWarping(MonotonicWarping):
    """Shifted Box-Cox warping:
        w(y) = ((y + delta)^lambda - 1) / lambda   (limit: log(y + delta) as lambda -> 0)
    Smoothly interpolates between logarithmic (multiplicative epistasis, lambda=0),
    square-root (lambda=0.5), linear (lambda=1), and convex power-law (lambda>1).
    """

    def __init__(
        self,
        init_lam: float = 0.15,
        init_delta: float = 0.04,
        min_delta: float = 0.015,
        max_delta: float = 0.5,
        lam_bounds: Tuple[float, float] = (0.0, 1.5),
    ) -> None:
        super().__init__()
        self.min_delta = min_delta
        self.max_delta = max_delta
        self.lam_lo, self.lam_hi = lam_bounds

        # Bounded logit parameterization for stability on small-N datasets
        p_lam = (init_lam - self.lam_lo) / (self.lam_hi - self.lam_lo)
        p_lam = min(max(p_lam, 1e-3), 1.0 - 1e-3)
        self.raw_lam = nn.Parameter(torch.tensor(math.log(p_lam / (1.0 - p_lam)), dtype=torch.float64))

        p_del = (init_delta - min_delta) / (max_delta - min_delta)
        p_del = min(max(p_del, 1e-3), 1.0 - 1e-3)
        self.raw_delta = nn.Parameter(torch.tensor(math.log(p_del / (1.0 - p_del)), dtype=torch.float64))

    @property
    def lam(self) -> torch.Tensor:
        return self.lam_lo + (self.lam_hi - self.lam_lo) * torch.sigmoid(self.raw_lam)

    @property
    def delta(self) -> torch.Tensor:
        return self.min_delta + (self.max_delta - self.min_delta) * torch.sigmoid(self.raw_delta)

    def _raw_forward_with_log_deriv(self, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        lam = self.lam
        delta = self.delta
        yp = torch.clamp(y, min=0.0) + delta
        log_yp = torch.log(yp)

        # Numerically smooth Box-Cox around lam -> 0 using expm1(lam * log_yp) / lam
        lam_log = lam * log_yp
        small = torch.abs(lam) < 1e-5
        safe_lam = torch.where(small, torch.ones_like(lam), lam)
        bc = torch.expm1(lam_log) / safe_lam
        bc_small = log_yp * (1.0 + 0.5 * lam_log + (1.0 / 6.0) * lam_log * lam_log)
        w = torch.where(small, bc_small, bc)

        # dw/dy = (y + delta)^(lam - 1) => log(dw/dy) = (lam - 1) * log(y + delta)
        log_d = (lam - 1.0) * log_yp
        return w, log_d

    def forward_with_log_deriv(self, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Canonical range-normalized Box-Cox warping mapping [0, 1] -> [0, 1] strictly."""
        w_raw, log_d_raw = self._raw_forward_with_log_deriv(y)
        endpoints = torch.tensor([0.0, 1.0], dtype=torch.float64, device=y.device)
        w_end, _ = self._raw_forward_with_log_deriv(endpoints)
        span = (w_end[1] - w_end[0]).clamp(min=1e-8)
        w = (w_raw - w_end[0]) / span
        log_d = log_d_raw - torch.log(span)
        return w, log_d

    def prior_penalty(self) -> torch.Tensor:
        # Gentle Gaussian prior favoring plausible biophysical curvature
        lam = self.lam
        delta = self.delta
        return 0.25 * (lam - 0.3) ** 2 + 0.1 * (torch.log(delta) - math.log(0.05)) ** 2


class BoxCoxTanhWarping(MonotonicWarping):
    """Global-Epistasis Box-Cox + Positive-Slope Tanh Warping.

    Combines a shifted Box-Cox base u(y) with K strictly increasing tanh basis
    components:
        w(y) = u(y) + sum_{k=1}^K c_k * tanh(d_k * (u(y) - e_k))
    with c_k >= 0, d_k > 0. This captures both multiplicative power-law skew
    and Boltzmann S-curve / diminishing-returns global epistasis while keeping
    dw/dy = u'(y) * (1 + sum_k c_k d_k sech^2(...)) > 0 everywhere.
    """

    def __init__(
        self,
        n_tanh: int = 2,
        init_lam: float = 0.15,
        init_delta: float = 0.04,
    ) -> None:
        super().__init__()
        self.base = BoxCoxWarping(init_lam=init_lam, init_delta=init_delta)
        self.n_tanh = n_tanh
        # Initialize c_k small so the model starts near clean Box-Cox on [0, 1]
        self.raw_c = nn.Parameter(torch.full((n_tanh,), -2.5, dtype=torch.float64))
        self.raw_d = nn.Parameter(torch.full((n_tanh,), 0.5, dtype=torch.float64))
        init_e = torch.linspace(0.25, 0.75, n_tanh, dtype=torch.float64) if n_tanh > 1 else torch.tensor([0.5], dtype=torch.float64)
        self.e = nn.Parameter(init_e)

    def _unnormalized_forward_with_log_deriv(self, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        u, log_du = self.base.forward_with_log_deriv(y)
        c = F.softplus(self.raw_c)  # >= 0
        d = F.softplus(self.raw_d) + 0.1  # > 0.1

        arg = d * (u.unsqueeze(-1) - self.e)
        th = torch.tanh(arg)
        sech2 = 1.0 - th * th

        w = u + torch.sum(c * th, dim=-1)
        dw_du = 1.0 + torch.sum(c * d * sech2, dim=-1)
        log_d = log_du + torch.log(dw_du)
        return w, log_d

    def forward_with_log_deriv(self, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Canonical range-normalized Global-Epistasis warping mapping [0, 1] -> [0, 1]."""
        w_raw, log_d_raw = self._unnormalized_forward_with_log_deriv(y)
        endpoints = torch.tensor([0.0, 1.0], dtype=torch.float64, device=y.device)
        w_end, _ = self._unnormalized_forward_with_log_deriv(endpoints)
        span = (w_end[1] - w_end[0]).clamp(min=1e-8)
        w = (w_raw - w_end[0]) / span
        log_d = log_d_raw - torch.log(span)
        return w, log_d

    def prior_penalty(self) -> torch.Tensor:
        c = F.softplus(self.raw_c)
        d = F.softplus(self.raw_d) + 0.1
        return (
            self.base.prior_penalty()
            + 0.5 * torch.sum(c * c)
            + 0.1 * torch.sum((d - 1.0) ** 2)
            + 0.05 * torch.sum(self.e * self.e)
        )


def build_warping(name: str = "boxcox_tanh", **kwargs) -> MonotonicWarping:
    """Factory for warping modules."""
    name_l = name.lower()
    if name_l == "identity":
        return IdentityWarping()
    if name_l == "boxcox":
        return BoxCoxWarping(**kwargs)
    if name_l in ("boxcox_tanh", "global_epistasis", "ge"):
        return BoxCoxTanhWarping(**kwargs)
    raise ValueError(f"Unknown warping type: {name}")
