"""Strong MLDE / ALDE surrogate baselines for fair benchmark comparison.

Implements:
  - StandardExactGP: RBF kernel + Gaussian likelihood (ALDE GP_BOTORCH baseline)
  - LogExactGP: RBF kernel + log(y + eps) heuristic transform
  - CompositeExactGP: EpistaticCompositeKernel + Gaussian likelihood (ablation)
  - DNNEnsembleBaseline: PyTorch MLP ensemble (ALDE DNN_ENSEMBLE baseline)
  - BoostingEnsembleBaseline: Bagged HistGradientBoosting ensemble (ALDE BOOSTING baseline)
  - RankingMLPBaseline: Pairwise Bradley-Terry ranking loss MLP ensemble
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import HistGradientBoostingRegressor

from .tobit_gp import WarpedTobitGP


class StandardExactGP(WarpedTobitGP):
    """Standard Gaussian Process with RBF kernel and Gaussian likelihood."""

    def __init__(self, input_dim: int, oh_dim: Optional[int] = None, **kwargs) -> None:
        super().__init__(
            input_dim=input_dim,
            oh_dim=oh_dim,
            kernel_type="rbf",
            warping_type="identity",
            use_tobit=False,
            use_zero_shot_mean=kwargs.get("use_zero_shot_mean", False),
            use_batch_kernel=kwargs.get("use_batch_kernel", False),
            lower_bound=None,
            upper_bound=None,
            min_noise_std=0.02,
        )


class LogExactGP(WarpedTobitGP):
    """Exact GP fitted on fixed log(y + eps) transformed targets (standard heuristic)."""

    def __init__(self, input_dim: int, oh_dim: Optional[int] = None, eps: float = 1e-2, **kwargs) -> None:
        self.eps = eps
        super().__init__(
            input_dim=input_dim,
            oh_dim=oh_dim,
            kernel_type=kwargs.get("kernel_type", "rbf"),
            warping_type="identity",
            use_tobit=False,
            use_zero_shot_mean=kwargs.get("use_zero_shot_mean", False),
            use_batch_kernel=kwargs.get("use_batch_kernel", False),
            lower_bound=None,
            upper_bound=None,
            min_noise_std=0.02,
        )

    def fit(self, X, y, batch_ids=None, zs=None, n_steps: int = 80, lr: float = 0.08) -> Dict[str, float]:
        y_arr = np.asarray(y, dtype=np.float64)
        y_log = np.log(np.clip(y_arr, 0.0, None) + self.eps)
        return super().fit(X, y_log, batch_ids=batch_ids, zs=zs, n_steps=n_steps, lr=lr)


class _MLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LeakyReLU(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.1),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class DNNEnsembleBaseline:
    """Deep Ensemble of MLPs matching ALDE's DNN_ENSEMBLE baseline."""

    def __init__(
        self,
        input_dim: int,
        n_members: int = 5,
        hidden_dim: int = 64,
        lr: float = 3e-3,
        weight_decay: float = 1e-3,
        epochs: int = 120,
        seed: int = 0,
        ranking_loss: bool = False,
    ) -> None:
        self.input_dim = input_dim
        self.n_members = n_members
        self.hidden_dim = hidden_dim
        self.lr = lr
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.seed = seed
        self.ranking_loss = ranking_loss
        self.models: list[_MLP] = []
        self._y_mean: float = 0.0
        self._y_std: float = 1.0

    def fit(self, X, y, batch_ids=None, zs=None, **kwargs) -> Dict[str, float]:
        X_np = np.asarray(X, dtype=np.float32)
        y_np = np.asarray(y, dtype=np.float32).reshape(-1)
        self._y_mean = float(y_np.mean())
        self._y_std = max(float(y_np.std()), 1e-6)
        y_norm = (y_np - self._y_mean) / self._y_std

        X_t = torch.from_numpy(X_np)
        y_t = torch.from_numpy(y_norm)
        n = X_t.shape[0]
        rng = np.random.default_rng(self.seed)

        self.models = []
        for m in range(self.n_members):
            torch.manual_seed(self.seed * 100 + m)
            model = _MLP(self.input_dim, self.hidden_dim)
            opt = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=self.weight_decay)

            # Bootstrap resampling across ensemble members for epistemic diversity
            if n >= 16:
                idx = rng.choice(n, size=n, replace=True)
                Xm, ym = X_t[idx], y_t[idx]
            else:
                Xm, ym = X_t, y_t

            model.train()
            for _ in range(self.epochs):
                opt.zero_grad()
                pred = model(Xm)
                if self.ranking_loss:
                    # Pairwise Bradley-Terry ranking loss on informative pairs
                    diff_y = ym.unsqueeze(1) - ym.unsqueeze(0)
                    diff_p = pred.unsqueeze(1) - pred.unsqueeze(0)
                    valid = diff_y > 1e-4
                    if torch.any(valid):
                        loss_rank = torch.nn.functional.softplus(-diff_p[valid]).mean()
                        # Tiny MSE anchor prevents arbitrary scale/shift drift
                        loss = loss_rank + 0.05 * torch.mean((pred - ym) ** 2)
                    else:
                        loss = torch.mean((pred - ym) ** 2)
                else:
                    loss = torch.mean((pred - ym) ** 2)
                loss.backward()
                opt.step()

            model.eval()
            self.models.append(model)

        return {"n_members": float(self.n_members)}

    @torch.no_grad()
    def predict_members(self, X_cand, chunk_size: int = 16384) -> np.ndarray:
        """Return (n_members, M) predictions."""
        X_np = np.asarray(X_cand, dtype=np.float32)
        M = X_np.shape[0]
        out = np.empty((self.n_members, M), dtype=np.float64)
        for start in range(0, M, chunk_size):
            end = min(start + chunk_size, M)
            Xc = torch.from_numpy(X_np[start:end])
            for m, model in enumerate(self.models):
                p = model(Xc).numpy().astype(np.float64)
                if not self.ranking_loss:
                    p = p * self._y_std + self._y_mean
                out[m, start:end] = p
        return out

    def predict_latent(self, X_cand, zs_cand=None, return_cov: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        preds = self.predict_members(X_cand)
        mu = preds.mean(axis=0)
        var = preds.var(axis=0) + 1e-6
        if return_cov:
            centered = preds - mu[None, :]
            cov = (centered.T @ centered) / max(self.n_members - 1, 1) + 1e-6 * np.eye(len(mu))
            return mu, cov
        return mu, var


class BoostingEnsembleBaseline:
    """Bagged Gradient Boosting Ensemble matching ALDE's BOOSTING_ENSEMBLE baseline."""

    def __init__(self, n_members: int = 5, max_iter: int = 60, max_depth: int = 4, seed: int = 0) -> None:
        self.n_members = n_members
        self.max_iter = max_iter
        self.max_depth = max_depth
        self.seed = seed
        self.models: list[HistGradientBoostingRegressor] = []

    def fit(self, X, y, batch_ids=None, zs=None, **kwargs) -> Dict[str, float]:
        X_np = np.asarray(X, dtype=np.float32)
        y_np = np.asarray(y, dtype=np.float64).reshape(-1)
        n = X_np.shape[0]
        rng = np.random.default_rng(self.seed)

        self.models = []
        for m in range(self.n_members):
            idx = rng.choice(n, size=n, replace=True) if n >= 16 else np.arange(n)
            reg = HistGradientBoostingRegressor(
                max_iter=self.max_iter,
                max_depth=self.max_depth,
                min_samples_leaf=max(2, min(10, n // 12)),
                l2_regularization=1.0,
                random_state=self.seed * 100 + m,
            )
            reg.fit(X_np[idx], y_np[idx])
            self.models.append(reg)
        return {"n_members": float(self.n_members)}

    def predict_members(self, X_cand) -> np.ndarray:
        X_np = np.asarray(X_cand, dtype=np.float32)
        return np.stack([m.predict(X_np) for m in self.models], axis=0)

    def predict_latent(self, X_cand, zs_cand=None, return_cov: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        preds = self.predict_members(X_cand)
        mu = preds.mean(axis=0)
        var = preds.var(axis=0) + 1e-6
        if return_cov:
            centered = preds - mu[None, :]
            cov = (centered.T @ centered) / max(self.n_members - 1, 1) + 1e-6 * np.eye(len(mu))
            return mu, cov
        return mu, var
