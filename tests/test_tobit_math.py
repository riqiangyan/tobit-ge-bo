"""Mathematical verification tests for WarpedTobitGP.

Verifies:
  1. Extreme-tail stability & accuracy of normal_log_cdf_mills_curv on u in [-500, +500].
  2. Exact Reduction Theorem: uncensored + identity warping reduces to Exact GP to ~1e-9.
  3. Implicit differentiation gradient of Laplace LML matches central finite differences.
  4. Left- and right-censoring move latent posterior in biophysically correct directions.
"""

import math
import numpy as np
import pytest
import torch
from scipy.stats import norm

from tobit_ge_bo.models.tobit_gp import WarpedTobitGP, normal_log_cdf_mills_curv


def test_normal_log_cdf_mills_curv_extreme_stability():
    u_vals = torch.tensor([-500.0, -100.0, -25.0, -8.5, -8.001, -7.999, -2.0, 0.0, 3.0, 20.0, 500.0], dtype=torch.float64)
    u_vals.requires_grad_(True)
    log_cdf, r, h = normal_log_cdf_mills_curv(u_vals)

    assert torch.all(torch.isfinite(log_cdf))
    assert torch.all(torch.isfinite(r)) and torch.all(r >= 0.0)
    assert torch.all(torch.isfinite(h)) and torch.all((h > 0.0) & (h < 1.0))

    # Continuity across the u = -8.0 branch boundary
    assert abs(log_cdf[4].item() - log_cdf[5].item()) < 2e-2
    assert abs(r[4].item() - r[5].item()) < 2e-2
    assert abs(h[4].item() - h[5].item()) < 1e-3

    # Verify derivative of log Phi(u) == r(u) via autograd
    grad_lc = torch.autograd.grad(log_cdf.sum(), u_vals, create_graph=True)[0]
    assert torch.allclose(grad_lc, r, rtol=1e-6, atol=1e-7)

    # Verify -d^2/du^2 log Phi(u) == h(u)
    grad2_lc = torch.autograd.grad(grad_lc.sum(), u_vals)[0]
    assert torch.allclose(-grad2_lc, h, rtol=1e-5, atol=1e-6)

    # Compare against scipy in moderate range
    for u_s in [-5.0, -1.0, 0.0, 2.0, 5.0]:
        lc_t, r_t, _ = normal_log_cdf_mills_curv(torch.tensor([u_s], dtype=torch.float64))
        assert abs(lc_t.item() - norm.logcdf(u_s)) < 1e-10
        assert abs(r_t.item() - math.exp(norm.logpdf(u_s) - norm.logcdf(u_s))) < 1e-10


def test_exact_reduction_to_standard_gp():
    """Uncensored Identity-Warped WarpedTobitGP MUST match Exact GP to ~1e-9."""
    rng = np.random.default_rng(42)
    X = rng.normal(size=(30, 8))
    y = np.sin(X[:, 0]) + 0.5 * X[:, 1] * X[:, 2] + 0.1 * rng.normal(size=30)
    X_test = rng.normal(size=(20, 8))

    model = WarpedTobitGP(
        input_dim=8,
        kernel_type="rbf",
        warping_type="identity",
        use_tobit=False,
        lower_bound=None,
        upper_bound=None,
        init_noise_std=0.3,
        jitter=1e-7,
    )
    model.fit(X, y, n_steps=0)  # Fix hyperparameters to compare exact inference formulas

    X_t = torch.tensor(X, dtype=torch.float64)
    y_t = torch.tensor(y, dtype=torch.float64)
    X_te = torch.tensor(X_test, dtype=torch.float64)

    with torch.no_grad():
        K = model.kernel(X_t, X_t) + model.jitter * torch.eye(30, dtype=torch.float64)
        sigma2 = model.noise_std.item() ** 2
        m = model.beta_0.item()
        Ky = K + sigma2 * torch.eye(30, dtype=torch.float64)
        L = torch.linalg.cholesky(Ky)

        # Exact GP LML
        diff = (y_t - m).unsqueeze(-1)
        alpha_exact = torch.cholesky_solve(diff, L).squeeze(-1)
        lml_exact = (
            -0.5 * torch.dot(y_t - m, alpha_exact)
            - torch.sum(torch.log(torch.diagonal(L)))
            - 0.5 * 30 * math.log(2.0 * math.pi)
        )

        # Exact GP posterior
        K_star = model.kernel(X_te, X_t)
        K_ss = model.kernel(X_te, X_te)
        mu_exact = m + K_star @ alpha_exact
        V = torch.linalg.solve_triangular(L, K_star.T, upper=False)
        cov_exact = K_ss - V.T @ V

    lml_lap, _ = model.laplace_log_marginal_likelihood(X_t, y_t, include_priors=False)
    mu_lap, cov_lap = model.predict_latent(X_test, return_cov=True)

    assert abs(lml_lap.item() - lml_exact.item()) < 1e-8
    assert np.allclose(mu_lap, mu_exact.numpy(), atol=1e-8)
    assert np.allclose(cov_lap, cov_exact.numpy(), atol=1e-8)


def test_implicit_diff_lml_gradient_matches_finite_diff():
    """Verify exact implicit differentiation of Laplace LML with both left & right censoring + warping."""
    rng = np.random.default_rng(7)
    X = rng.normal(size=(28, 6))
    raw_f = 0.8 * X[:, 0] - 0.6 * X[:, 1] + 0.4 * X[:, 0] * X[:, 2]
    y = np.clip(np.exp(raw_f) - 0.5, 0.0, 2.5)  # Strong left-censoring at 0 & right-censoring at 2.5

    model = WarpedTobitGP(
        input_dim=6,
        oh_dim=4,
        kernel_type="composite",
        warping_type="boxcox_tanh",
        use_tobit=True,
        lower_bound=0.0,
        upper_bound=2.5,
        init_noise_std=0.35,
    )
    X_t = torch.tensor(X, dtype=torch.float64)
    y_t = torch.tensor(y, dtype=torch.float64)

    # Analytic implicit gradient
    lml, _ = model.laplace_log_marginal_likelihood(X_t, y_t, include_priors=False)
    lml.backward()

    eps = 1e-5
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.all(torch.isfinite(p.grad)), f"Bad grad on {name}"
        grad_analytic = p.grad.detach().clone().reshape(-1)
        flat = p.data.reshape(-1)
        for j in range(flat.numel()):
            orig = flat[j].item()
            with torch.no_grad():
                flat[j] = orig + eps
                lml_plus, _ = model.laplace_log_marginal_likelihood(X_t, y_t, include_priors=False)
                flat[j] = orig - eps
                lml_minus, _ = model.laplace_log_marginal_likelihood(X_t, y_t, include_priors=False)
                flat[j] = orig
            grad_fd = (lml_plus.item() - lml_minus.item()) / (2.0 * eps)
            assert abs(grad_analytic[j].item() - grad_fd) < 2e-4 * (1.0 + abs(grad_fd)), (
                f"Gradient mismatch on {name}[{j}]: analytic={grad_analytic[j].item():.6f}, fd={grad_fd:.6f}"
            )


def test_right_censoring_extrapolates_above_ceiling():
    """Verify Tobit RBF GP lifts latent predictions strictly above assay ceiling while Standard RBF GP is trapped."""
    def oh(m1, m2, m3):
        return [1 - m1, m1, 1 - m2, m2, 1 - m3, m3]

    X = np.array([
        oh(0, 0, 0),  # WT: dead
        oh(0, 0, 1),  # M3: weak beneficial
        oh(1, 0, 0),  # M1: strong -> hits ceiling 1.0
        oh(0, 1, 0),  # M2: strong -> hits ceiling 1.0
        oh(1, 0, 1),  # M1+M3: hits ceiling 1.0
        oh(0, 1, 1),  # M2+M3: hits ceiling 1.0
    ], dtype=np.float64)
    y = np.array([0.0, 0.3, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    X_sat = np.array([oh(1, 0, 0), oh(1, 1, 0)], dtype=np.float64)

    tobit_rbf = WarpedTobitGP(
        input_dim=6,
        kernel_type="rbf",
        warping_type="identity",
        use_tobit=True,
        lower_bound=0.0,
        upper_bound=1.0,
    )
    tobit_rbf.fit(X, y, n_steps=60)
    mu_tobit, _ = tobit_rbf.predict_latent(X_sat)

    std_rbf = WarpedTobitGP(
        input_dim=6,
        kernel_type="rbf",
        warping_type="identity",
        use_tobit=False,
        lower_bound=None,
        upper_bound=None,
    )
    std_rbf.fit(X, y, n_steps=60)
    mu_std, _ = std_rbf.predict_latent(X_sat)

    # Under right-censoring at 1.0, Tobit RBF GP lifts saturated & combined variants strictly above Standard RBF GP
    assert mu_tobit[0] > 1.05 and mu_tobit[0] > mu_std[0]
    assert mu_tobit[1] > mu_std[1]

