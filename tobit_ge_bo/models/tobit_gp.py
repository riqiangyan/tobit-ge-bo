"""Global-Epistasis Warped Tobit Gaussian Process (WarpedTobitGP).

Models protein fitness observations with:
  1. Zero-shot evolutionary prior mean: m(x) = beta_0 + beta_1 * z_zs(x)
  2. Structured epistatic composite kernel (+ optional batch-effect kernel)
  3. Strictly monotonic Global Epistasis warping w_psi(y) with exact Jacobian
  4. Exact Tobit censoring likelihoods for left-censored (dead / < LOD) and
     right-censored (assay-saturated / > ceiling) measurements
  5. Globally strictly concave damped Newton-Raphson Laplace inference with
     exact implicit differentiation of the Laplace log marginal likelihood.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from .kernels import EpistaticCompositeKernel, RBFKernel, SequenceKernel
from .warping import MonotonicWarping, build_warping

_LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)


def normal_log_cdf_mills_curv(u: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Numerically exact (log Phi(u), r(u), h(u)) for ALL u in (-inf, +inf).

    Here:
      - log_phi_cdf = log Phi(u)
      - r(u) = phi(u) / Phi(u) > 0              (inverse Mills ratio)
      - h(u) = -d^2/du^2 log Phi(u) = r(u) * (u + r(u)) in (0, 1)

    For u < -8, evaluates Laplace's continued fraction for the Mills ratio
        q(t) = r(-t) - t = 1 / (t + 2 / (t + 3 / (t + ...)))
    which eliminates catastrophic cancellation in (u + r(u)) and maintains
    full float64 precision and smooth autograd gradients even at u = -1000.
    """
    u = u.to(dtype=torch.float64)
    neg_mask = u < -8.0

    # --- Stable branch for u >= -8 ---
    u_safe = torch.where(neg_mask, torch.zeros_like(u), u)
    log_cdf_pos = torch.special.log_ndtr(u_safe)
    log_pdf_pos = -_LOG_SQRT_2PI - 0.5 * u_safe * u_safe
    r_pos = torch.exp(log_pdf_pos - log_cdf_pos)
    h_pos = (r_pos * (u_safe + r_pos)).clamp(min=1e-15, max=1.0 - 1e-15)

    # --- Continued-fraction branch for u < -8 (t = -u > 8) ---
    t = torch.where(neg_mask, -u, torch.full_like(u, 10.0))
    # Depth-16 continued fraction: tail starts at k / t
    # M(t) = 1 / (t + 1 / (t + 2 / (t + ...))) => r(-t) = t + q(t)
    # where q(t) = 1 / (t + 2 / (t + 3 / (t + ...)))
    cf = torch.zeros_like(t)
    for k in range(16, 1, -1):
        cf = float(k) / (t + cf)
    q = 1.0 / (t + cf)  # exact r(-t) - t > 0
    r_neg = t + q
    h_neg = (r_neg * q).clamp(min=1e-15, max=1.0 - 1e-15)
    log_cdf_neg = -_LOG_SQRT_2PI - 0.5 * t * t - torch.log(r_neg)

    log_cdf = torch.where(neg_mask, log_cdf_neg, log_cdf_pos)
    r = torch.where(neg_mask, r_neg, r_pos)
    h = torch.where(neg_mask, h_neg, h_pos)
    return log_cdf, r, h


class WarpedTobitGP(nn.Module):
    """Global-Epistasis Warped Tobit Gaussian Process surrogate model."""

    def __init__(
        self,
        input_dim: int,
        oh_dim: Optional[int] = None,
        kernel_type: str = "composite",
        warping_type: str = "boxcox_tanh",
        use_tobit: bool = True,
        use_zero_shot_mean: bool = False,
        use_batch_kernel: bool = False,
        lower_bound: Optional[float] = 0.0,
        upper_bound: Optional[float] = None,
        censor_tol: float = 1e-6,
        init_noise_std: float = 0.16,
        min_noise_std: float = 0.065,
        auto_bg_floor: bool = True,
        jitter: float = 1e-6,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.oh_dim = oh_dim
        self.kernel_type = kernel_type
        self.warping_type = warping_type
        self.use_tobit = use_tobit
        self.use_zero_shot_mean = use_zero_shot_mean
        self.use_batch_kernel = use_batch_kernel
        self.lower_bound = lower_bound
        self.upper_bound = upper_bound
        self.censor_tol = censor_tol
        self.min_noise_std = min_noise_std
        self.auto_bg_floor = auto_bg_floor
        self.jitter = jitter

        if kernel_type == "composite":
            self.kernel: SequenceKernel = EpistaticCompositeKernel(
                input_dim=input_dim,
                oh_dim=oh_dim,
                use_batch_kernel=use_batch_kernel,
            )
        elif kernel_type == "rbf":
            self.kernel = RBFKernel(init_lengthscale=max(1.0, math.sqrt(float(input_dim)) * 0.5))
        else:
            raise ValueError(f"Unknown kernel_type: {kernel_type}")

        self.warping: MonotonicWarping = build_warping(warping_type)

        # Prior mean: m(x) = beta_0 + beta_1 * z_zs(x)
        self.beta_0 = nn.Parameter(torch.tensor(0.0, dtype=torch.float64))
        if use_zero_shot_mean:
            self.beta_1 = nn.Parameter(torch.tensor(0.2, dtype=torch.float64))
        else:
            self.register_parameter("beta_1", None)

        # Observation noise std in latent warped space
        self.log_noise = nn.Parameter(torch.tensor(math.log(max(init_noise_std, min_noise_std)), dtype=torch.float64))

        # Training-only target affine normalization (preserves exact censoring boundaries)
        self._y_shift: float = 0.0
        self._y_scale: float = 1.0
        self._scaled_lower: Optional[float] = lower_bound
        self._scaled_upper: Optional[float] = upper_bound
        self._beta0_init: float = 0.0

        # Cached posterior state after fit()
        self._X_train: Optional[torch.Tensor] = None
        self._batch_train: Optional[torch.Tensor] = None
        self._zs_train: Optional[torch.Tensor] = None
        self._f_hat: Optional[torch.Tensor] = None
        self._alpha: Optional[torch.Tensor] = None
        self._sqrt_W: Optional[torch.Tensor] = None
        self._L_B: Optional[torch.Tensor] = None
        self._zs_mean: float = 0.0
        self._zs_std: float = 1.0
        self._fitted: bool = False
        self.last_newton_steps: int = 0

    @property
    def noise_std(self) -> torch.Tensor:
        return torch.exp(self.log_noise).clamp(min=self.min_noise_std, max=10.0)

    def _prior_mean(self, n: int, zs: Optional[torch.Tensor] = None) -> torch.Tensor:
        m = self.beta_0.expand(n)
        if self.use_zero_shot_mean and self.beta_1 is not None and zs is not None:
            zs_norm = (zs.to(dtype=torch.float64) - self._zs_mean) / self._zs_std
            m = m + self.beta_1 * zs_norm
        return m

    def _classify_observations(
        self, y: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return boolean masks (is_uncens, is_left, is_right)."""
        if not self.use_tobit:
            is_left = torch.zeros_like(y, dtype=torch.bool)
            is_right = torch.zeros_like(y, dtype=torch.bool)
            is_uncens = torch.ones_like(y, dtype=torch.bool)
            return is_uncens, is_left, is_right

        if self._scaled_lower is not None:
            is_left = y <= (self._scaled_lower + self.censor_tol)
        else:
            is_left = torch.zeros_like(y, dtype=torch.bool)

        if self._scaled_upper is not None:
            is_right = (y >= (self._scaled_upper - self.censor_tol)) & (~is_left)
        else:
            is_right = torch.zeros_like(y, dtype=torch.bool)

        is_uncens = (~is_left) & (~is_right)
        return is_uncens, is_left, is_right

    def _obs_log_lik_derivs(
        self,
        f: torch.Tensor,
        y: torch.Tensor,
        is_uncens: torch.Tensor,
        is_left: torch.Tensor,
        is_right: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute per-point (log_lik, g = d ll / df, W = -d^2 ll / df^2)."""
        sigma = self.noise_std
        inv_sigma = 1.0 / sigma
        inv_var = inv_sigma * inv_sigma

        # Warp uncensored values (safe clamp on y to avoid boundary NaNs for censored slots)
        y_eval = y
        if self._scaled_lower is not None:
            y_eval = torch.clamp(y_eval, min=self._scaled_lower)
        z, log_dw = self.warping.forward_with_log_deriv(y_eval)

        # Uncensored Gaussian + exact change-of-variables Jacobian
        resid = z - f
        ll_o = -_LOG_SQRT_2PI - torch.log(sigma) - 0.5 * (resid * resid) * inv_var + log_dw
        g_o = resid * inv_var
        W_o = torch.full_like(f, inv_var.item()) * 0.0 + inv_var  # preserves autograd

        ll = ll_o
        g = g_o
        W = W_o

        # Left-censored: P(y <= c_L | f) = Phi((w(c_L) - f) / sigma)
        if torch.any(is_left):
            c_L = torch.tensor(float(self._scaled_lower), dtype=torch.float64, device=f.device)
            tau_L = self.warping(c_L)
            u = (tau_L - f) * inv_sigma
            lc_l, r_l, h_l = normal_log_cdf_mills_curv(u)
            g_l = -r_l * inv_sigma
            W_l = h_l * inv_var
            ll = torch.where(is_left, lc_l, ll)
            g = torch.where(is_left, g_l, g)
            W = torch.where(is_left, W_l, W)

        # Right-censored: P(y >= c_U | f) = Phi((f - w(c_U)) / sigma)
        if torch.any(is_right):
            c_U = torch.tensor(float(self._scaled_upper), dtype=torch.float64, device=f.device)
            tau_U = self.warping(c_U)
            v = (f - tau_U) * inv_sigma
            lc_u, r_u, h_u = normal_log_cdf_mills_curv(v)
            g_u = r_u * inv_sigma
            W_u = h_u * inv_var
            ll = torch.where(is_right, lc_u, ll)
            g = torch.where(is_right, g_u, g)
            W = torch.where(is_right, W_u, W)

        return ll, g, W

    def _safe_cholesky(self, A: torch.Tensor) -> torch.Tensor:
        """Cholesky with adaptive diagonal jitter fallback."""
        n = A.shape[0]
        eye = torch.eye(n, dtype=A.dtype, device=A.device)
        jit = self.jitter
        for _ in range(6):
            try:
                return torch.linalg.cholesky(A + jit * eye)
            except RuntimeError:
                jit *= 10.0
        # Eigendecomposition fallback (extremely rare)
        evals, evecs = torch.linalg.eigh(A)
        evals = evals.clamp(min=1e-6)
        return torch.linalg.cholesky((evecs * evals.unsqueeze(0)) @ evecs.T + 1e-6 * eye)

    @torch.no_grad()
    def _find_map_mode(
        self,
        K: torch.Tensor,
        L_K: torch.Tensor,
        m: torch.Tensor,
        y: torch.Tensor,
        is_uncens: torch.Tensor,
        is_left: torch.Tensor,
        is_right: torch.Tensor,
        f_init: Optional[torch.Tensor] = None,
        max_iter: int = 30,
        tol: float = 1e-9,
    ) -> torch.Tensor:
        """Globally convergent damped Newton-Raphson for unique concave MAP mode."""
        n = K.shape[0]
        eye = torch.eye(n, dtype=torch.float64, device=K.device)
        f = m.clone() if f_init is None else f_init.clone()

        def joint_obj(f_vec: torch.Tensor) -> torch.Tensor:
            ll, _, _ = self._obs_log_lik_derivs(f_vec, y, is_uncens, is_left, is_right)
            d = (f_vec - m).unsqueeze(-1)
            k_inv_d = torch.cholesky_solve(d, L_K).squeeze(-1)
            return torch.sum(ll) - 0.5 * torch.dot(f_vec - m, k_inv_d)

        cur_obj = joint_obj(f)
        steps_used = 0

        for it in range(max_iter):
            steps_used = it + 1
            _, g, W = self._obs_log_lik_derivs(f, y, is_uncens, is_left, is_right)
            s = torch.sqrt(W.clamp(min=1e-15))
            # B = I + diag(s) K diag(s), all eigenvalues >= 1
            B = eye + (s.unsqueeze(1) * K) * s.unsqueeze(0)
            L_B = torch.linalg.cholesky(B)

            b = W * (f - m) + g
            Kb = K @ b
            rhs = (s * Kb).unsqueeze(-1)
            a = b - s * torch.cholesky_solve(rhs, L_B).squeeze(-1)
            f_newton = m + K @ a
            step = f_newton - f

            if torch.max(torch.abs(step)).item() < tol:
                f = f_newton
                break

            # Backtracking line search for guaranteed monotonic ascent
            alpha = 1.0
            accepted = False
            for _ in range(15):
                f_try = f + alpha * step
                obj_try = joint_obj(f_try)
                if torch.isfinite(obj_try) and obj_try >= cur_obj - 1e-12:
                    f = f_try
                    cur_obj = obj_try
                    accepted = True
                    break
                alpha *= 0.5
            if not accepted:
                break

        if f_init is None:
            self.last_newton_steps = steps_used
        return f

    def laplace_log_marginal_likelihood(
        self,
        X: torch.Tensor,
        y: torch.Tensor,
        batch_ids: Optional[torch.Tensor] = None,
        zs: Optional[torch.Tensor] = None,
        f_init: Optional[torch.Tensor] = None,
        include_priors: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute exact Laplace LML with implicit differentiation through mode f_hat.

        Returns:
            (lml_scalar, f_hat_detached)
        """
        n = X.shape[0]
        eye = torch.eye(n, dtype=torch.float64, device=X.device)
        is_uncens, is_left, is_right = self._classify_observations(y)

        K = self.kernel(X, X, batch1=batch_ids, batch2=batch_ids, include_batch=True)
        K_jit = K + self.jitter * eye
        L_K = self._safe_cholesky(K)
        m = self._prior_mean(n, zs=zs)

        # 1. Exact inner MAP mode (detached, globally concave)
        f0 = self._find_map_mode(
            K_jit.detach(),
            L_K.detach(),
            m.detach(),
            y,
            is_uncens,
            is_left,
            is_right,
            f_init=f_init,
        )

        # 2. One differentiable Newton fixed-point step => EXACT implicit derivative df_hat / d(theta, psi)
        _, g0, W0 = self._obs_log_lik_derivs(f0, y, is_uncens, is_left, is_right)
        s0 = torch.sqrt(W0.clamp(min=1e-15))
        B0 = eye + (s0.unsqueeze(1) * K_jit) * s0.unsqueeze(0)
        L_B0 = torch.linalg.cholesky(B0)
        b0 = W0 * (f0 - m) + g0
        Kb0 = K_jit @ b0
        a0 = b0 - s0 * torch.cholesky_solve((s0 * Kb0).unsqueeze(-1), L_B0).squeeze(-1)
        f1 = m + K_jit @ a0

        # 3. Evaluate Laplace LML at f1 (carries exact explicit + implicit gradients)
        ll1, _, W1 = self._obs_log_lik_derivs(f1, y, is_uncens, is_left, is_right)
        s1 = torch.sqrt(W1.clamp(min=1e-15))
        B1 = eye + (s1.unsqueeze(1) * K_jit) * s1.unsqueeze(0)
        L_B1 = torch.linalg.cholesky(B1)

        d1 = (f1 - m).unsqueeze(-1)
        quad = torch.dot(f1 - m, torch.cholesky_solve(d1, L_K).squeeze(-1))
        log_det_B = 2.0 * torch.sum(torch.log(torch.diagonal(L_B1)))

        lml = torch.sum(ll1) - 0.5 * quad - 0.5 * log_det_B
        if include_priors:
            # Weak hyperpriors stabilize Small-N (N=24..96) optimization on canonical [0, 1] latent scale
            noise_pen = 0.35 * (self.log_noise - math.log(0.11)) ** 2
            beta_pen = 0.005 * (self.beta_0 - self._beta0_init) ** 2
            if self.beta_1 is not None:
                beta_pen = beta_pen + 0.05 * self.beta_1 ** 2
            lml = lml - (self.kernel.prior_penalty() + self.warping.prior_penalty() + noise_pen + beta_pen)

        return lml, f0

    def fit(
        self,
        X: np.ndarray | torch.Tensor,
        y: np.ndarray | torch.Tensor,
        batch_ids: Optional[np.ndarray | torch.Tensor] = None,
        zs: Optional[np.ndarray | torch.Tensor] = None,
        n_steps: int = 80,
        lr: float = 0.08,
        normalize_y: bool = True,
    ) -> Dict[str, float]:
        """Fit hyperparameters by maximizing regularized Laplace LML and cache posterior."""
        X_t = torch.as_tensor(X, dtype=torch.float64)
        y_raw = torch.as_tensor(y, dtype=torch.float64).reshape(-1)
        b_t = torch.as_tensor(batch_ids, dtype=torch.long).reshape(-1) if batch_ids is not None else None
        zs_t = torch.as_tensor(zs, dtype=torch.float64).reshape(-1) if zs is not None else None

        # Training-only affine normalization mapping observed dynamic range cleanly to [0, 1]
        # (preserves censoring structure and makes kernel/warping priors scale-invariant across assays).
        if normalize_y and n_steps > 0:
            has_left_hit = (
                self.use_tobit
                and self.lower_bound is not None
                and bool(torch.any(y_raw <= self.lower_bound + self.censor_tol).item())
            )
            y_lo = float(self.lower_bound) if has_left_hit else float(y_raw.min().item())
            y_hi = float(y_raw.max().item())
            y_scale = max(y_hi - y_lo, 1e-3)
            self._y_shift = y_lo
            self._y_scale = y_scale
            y_t = (y_raw - y_lo) / y_scale
            self._scaled_lower = (
                (float(self.lower_bound) - y_lo) / y_scale if self.lower_bound is not None else None
            )
            self._scaled_upper = (
                (float(self.upper_bound) - y_lo) / y_scale if self.upper_bound is not None else None
            )
            # Adaptive assay background noise-floor censoring for heavily zero-inflated screens:
            # prevents residual sequencing/spectrophotometric dead-variant noise (e.g. <= 2.5% of range)
            # from distorting concave Box-Cox Jacobians when nominal lower_bound is 0.
            if (
                self.use_tobit
                and self.auto_bg_floor
                and self._scaled_lower is not None
                and self._scaled_lower <= 0.025
                and len(y_t) >= 16
                and float((y_t <= 0.06).to(torch.float64).mean().item()) >= 0.45
            ):
                self._scaled_lower = max(float(self._scaled_lower), 0.025)
        else:
            self._y_shift = 0.0
            self._y_scale = 1.0
            y_t = y_raw
            self._scaled_lower = self.lower_bound
            self._scaled_upper = self.upper_bound

        if zs_t is not None and self.use_zero_shot_mean:
            self._zs_mean = float(zs_t.mean().item())
            self._zs_std = max(float(zs_t.std().item()), 1e-6)

        is_uncens, is_left, is_right = self._classify_observations(y_t)
        n_uncens = int(is_uncens.sum().item())
        n_left = int(is_left.sum().item())

        # Probit-centered initialization of global prior mean beta_0:
        # Keeps beta_0 moderately below tau_L so left-censored dead variants remain
        # informative boundary constraints (u ~ 1..2.5) without vanishing curvature.
        with torch.no_grad():
            if self.use_tobit and n_left > 0 and self._scaled_lower is not None:
                from scipy.stats import norm as _sp_norm

                c_L = torch.tensor(float(self._scaled_lower), dtype=torch.float64)
                tau_L = float(self.warping(c_L).item())
                p_dead = (n_left + 0.5) / (len(y_t) + 1.0)
                b0 = max(tau_L - 0.45, tau_L - float(_sp_norm.ppf(p_dead)) * 0.28)
                self._beta0_init = b0
                self.beta_0.fill_(b0)
            elif n_uncens >= 2:
                w_obs = self.warping(y_t[is_uncens])
                b0 = float(w_obs.median().item())
                self._beta0_init = b0
                self.beta_0.fill_(b0)
            else:
                self._beta0_init = 0.0
                self.beta_0.fill_(0.0)

        # Only optimize warping parameters if we have enough uncensored points to identify curvature
        opt_params = []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if name.startswith("warping.") and n_uncens < 6:
                continue
            opt_params.append(p)

        if opt_params and n_steps > 0:
            optimizer = torch.optim.Adam(opt_params, lr=lr)
            best_lml = -float("inf")
            best_state = {k: v.detach().clone() for k, v in self.state_dict().items()}
            f_warm: Optional[torch.Tensor] = None
            stale = 0

            for step in range(n_steps):
                optimizer.zero_grad()
                try:
                    lml, f_warm = self.laplace_log_marginal_likelihood(
                        X_t, y_t, batch_ids=b_t, zs=zs_t, f_init=f_warm, include_priors=True
                    )
                    loss = -lml
                    if not torch.isfinite(loss):
                        break
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(opt_params, max_norm=5.0)
                    optimizer.step()
                    lml_val = float(lml.item())
                    if lml_val > best_lml + 1e-4:
                        best_lml = lml_val
                        best_state = {k: v.detach().clone() for k, v in self.state_dict().items()}
                        stale = 0
                    else:
                        stale += 1
                        if step >= 20 and stale >= 10:
                            break
                except RuntimeError:
                    f_warm = None
                    continue

            self.load_state_dict(best_state)

        # Cache exact posterior quantities at final hyperparameters
        with torch.no_grad():
            n = X_t.shape[0]
            eye = torch.eye(n, dtype=torch.float64)
            K = self.kernel(X_t, X_t, batch1=b_t, batch2=b_t, include_batch=True)
            K_jit = K + self.jitter * eye
            L_K = self._safe_cholesky(K)
            m = self._prior_mean(n, zs=zs_t)
            f_hat = self._find_map_mode(K_jit, L_K, m, y_t, is_uncens, is_left, is_right)
            _, _, W = self._obs_log_lik_derivs(f_hat, y_t, is_uncens, is_left, is_right)
            s = torch.sqrt(W.clamp(min=1e-15))
            B = eye + (s.unsqueeze(1) * K_jit) * s.unsqueeze(0)
            L_B = torch.linalg.cholesky(B)
            alpha = torch.cholesky_solve((f_hat - m).unsqueeze(-1), L_K).squeeze(-1)

            self._X_train = X_t
            self._batch_train = b_t
            self._zs_train = zs_t
            self._f_hat = f_hat
            self._alpha = alpha
            self._sqrt_W = s
            self._L_B = L_B
            self._fitted = True

            final_lml, _ = self.laplace_log_marginal_likelihood(
                X_t, y_t, batch_ids=b_t, zs=zs_t, f_init=f_hat, include_priors=False
            )

        return {
            "lml": float(final_lml.item()),
            "noise_std": float(self.noise_std.item()),
            "n_uncensored": float(n_uncens),
            "n_left_censored": float(is_left.sum().item()),
            "n_right_censored": float(is_right.sum().item()),
        }

    @torch.no_grad()
    def predict_latent(
        self,
        X_cand: np.ndarray | torch.Tensor,
        zs_cand: Optional[np.ndarray | torch.Tensor] = None,
        return_cov: bool = False,
        chunk_size: int = 8192,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Predict latent biophysical fitness posterior (mean, var or cov).

        Projects out training batch nuisance effects (`include_batch=False`) so
        predictions reflect pure biological sequence fitness.
        """
        if not self._fitted or self._X_train is None:
            raise RuntimeError("Model must be fitted before calling predict_latent().")

        zs_c = torch.as_tensor(zs_cand, dtype=torch.float64).reshape(-1) if zs_cand is not None else None
        M = len(X_cand)

        if return_cov:
            X_c = torch.as_tensor(X_cand, dtype=torch.float64)
            K_cx = self.kernel(X_c, self._X_train, include_batch=False)
            K_cc = self.kernel(X_c, X_c, include_batch=False)
            m_c = self._prior_mean(M, zs=zs_c)
            mu = m_c + K_cx @ self._alpha
            # V = L_B^{-1} (sqrt_W[:, None] * K_xc)
            rhs = self._sqrt_W.unsqueeze(1) * K_cx.T  # (N, M)
            V = torch.linalg.solve_triangular(self._L_B, rhs, upper=False)
            cov = K_cc - V.T @ V
            cov = 0.5 * (cov + cov.T)
            return mu.numpy(), cov.numpy()

        # Chunked vectorized diagonal variance prediction (uses fast float32 BLAS for huge pools M > 4096)
        mu_out = np.empty(M, dtype=np.float64)
        var_out = np.empty(M, dtype=np.float64)
        use_fast32 = M > 4096

        if use_fast32:
            X_tr_32 = self._X_train.to(dtype=torch.float32)
            alpha_32 = self._alpha.to(dtype=torch.float32)
            sqrt_W_32 = self._sqrt_W.to(dtype=torch.float32)
            L_B_32 = self._L_B.to(dtype=torch.float32)
            X_c_32 = torch.as_tensor(X_cand, dtype=torch.float32)
            # Precompute training squared norms for fast GEMM Euclidean distances
            is_comp = isinstance(self.kernel, EpistaticCompositeKernel)
            ls_32 = float(self.kernel.lengthscale.item())
            X_tr_scaled = X_tr_32 / ls_32
            tr_sq = torch.sum(X_tr_scaled * X_tr_scaled, dim=1)  # (N,)
            if is_comp:
                oh_d = self.kernel.oh_dim
                norm_c = self.kernel._linear_norm_factor(X_tr_32[:, :oh_d])
                add_s = float(self.kernel.add_scale.item()) / norm_c
                epi_s = float(self.kernel.epi_scale.item())
                X_tr_oh_T = X_tr_32[:, :oh_d].T.contiguous()
            else:
                os_s = float(self.kernel.outputscale.item())

            for start in range(0, M, chunk_size):
                end = min(start + chunk_size, M)
                Xc = X_c_32[start:end]
                Xc_scaled = Xc / ls_32
                xc_sq = torch.sum(Xc_scaled * Xc_scaled, dim=1, keepdim=True)
                dist2 = (xc_sq + tr_sq.unsqueeze(0) - 2.0 * (Xc_scaled @ X_tr_scaled.T)).clamp(min=0.0)
                if is_comp:
                    d = torch.sqrt(dist2 + 1e-12)
                    s5d = math.sqrt(5.0) * d
                    k_epi = (1.0 + s5d + (5.0 / 3.0) * dist2) * torch.exp(-s5d)
                    Xc_oh = Xc[:, :oh_d]
                    K_cx = add_s * (Xc_oh @ X_tr_oh_T) + epi_s * k_epi
                    k_diag = add_s * torch.sum(Xc_oh * Xc_oh, dim=1) + epi_s
                else:
                    K_cx = os_s * torch.exp(-0.5 * dist2)
                    k_diag = torch.full((end - start,), os_s, dtype=torch.float32)

                zsc = zs_c[start:end] if zs_c is not None else None
                m_c = self._prior_mean(end - start, zs=zsc).to(dtype=torch.float32)
                mu = m_c + K_cx @ alpha_32
                rhs = sqrt_W_32.unsqueeze(1) * K_cx.T
                V = torch.linalg.solve_triangular(L_B_32, rhs, upper=False)
                var = (k_diag - torch.sum(V * V, dim=0)).clamp(min=1e-9)

                mu_out[start:end] = mu.numpy()
                var_out[start:end] = var.numpy()
            return mu_out, var_out

        X_c = torch.as_tensor(X_cand, dtype=torch.float64)
        for start in range(0, M, chunk_size):
            end = min(start + chunk_size, M)
            Xc = X_c[start:end]
            zsc = zs_c[start:end] if zs_c is not None else None
            K_cx = self.kernel(Xc, self._X_train, include_batch=False)
            k_diag = self.kernel.diag(Xc, include_batch=False)
            m_c = self._prior_mean(end - start, zs=zsc)
            mu = m_c + K_cx @ self._alpha

            rhs = self._sqrt_W.unsqueeze(1) * K_cx.T  # (N, chunk)
            V = torch.linalg.solve_triangular(self._L_B, rhs, upper=False)
            var = (k_diag - torch.sum(V * V, dim=0)).clamp(min=1e-9)

            mu_out[start:end] = mu.numpy()
            var_out[start:end] = var.numpy()

        return mu_out, var_out
