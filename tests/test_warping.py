"""Unit tests for monotonic Global Epistasis warping functions."""

import numpy as np
import pytest
import torch

from tobit_ge_bo.models.warping import BoxCoxTanhWarping, BoxCoxWarping, IdentityWarping


@pytest.mark.parametrize("cls", [IdentityWarping, BoxCoxWarping, BoxCoxTanhWarping])
def test_strict_monotonicity_and_analytic_derivative(cls):
    w = cls()
    y = torch.linspace(0.0, 5.0, 200, dtype=torch.float64, requires_grad=True)
    z, log_dw = w.forward_with_log_deriv(y)

    # Strictly increasing
    diffs = z[1:] - z[:-1]
    assert torch.all(diffs > 0), f"{cls.__name__} failed strict monotonicity!"

    # Analytic log derivative matches autograd derivative to machine precision
    auto_dw = torch.autograd.grad(z.sum(), y)[0]
    analytic_dw = torch.exp(log_dw)
    assert torch.allclose(auto_dw, analytic_dw, rtol=1e-6, atol=1e-7), (
        f"Derivative mismatch in {cls.__name__}: max diff {(auto_dw - analytic_dw).abs().max().item()}"
    )


@pytest.mark.parametrize("cls", [IdentityWarping, BoxCoxWarping, BoxCoxTanhWarping])
def test_warping_inverse(cls):
    w = cls()
    y = torch.tensor([0.0, 0.05, 0.2, 0.5, 1.0, 2.5], dtype=torch.float64)
    z = w(y)
    y_rec = w.inverse(z, y_min=0.0, y_max=10.0)
    assert torch.allclose(y, y_rec, atol=1e-5, rtol=1e-4)


def test_boxcox_zero_lambda_smooth_limit():
    """Verify canonical range-normalized BoxCoxWarping matches normalized log(y + delta) as lambda -> 0."""
    w = BoxCoxWarping(init_lam=0.01, init_delta=0.05)
    with torch.no_grad():
        w.raw_lam.fill_(-25.0)
    y = torch.linspace(0.0, 2.0, 50, dtype=torch.float64)
    z, ld = w.forward_with_log_deriv(y)
    delta = w.delta.item()
    span = np.log(1.0 + delta) - np.log(delta)
    expected_z = (torch.log(y + delta) - np.log(delta)) / span
    expected_ld = -torch.log(y + delta) - np.log(span)
    assert torch.allclose(z, expected_z, atol=1e-5)
    assert torch.allclose(ld, expected_ld, atol=1e-5)
    # Canonical endpoints: w(0) == 0, w(1) == 1
    e0, e1 = w(torch.tensor([0.0, 1.0], dtype=torch.float64))
    assert abs(e0.item()) < 1e-12 and abs(e1.item() - 1.0) < 1e-12
