"""Additional mathematical tests for batch-effect correction, zero-shot prior mean, and acquisition diversity."""

import numpy as np
import torch

from tobit_ge_bo.acquisition.strategies import select_batch
from tobit_ge_bo.models.tobit_gp import WarpedTobitGP


def test_batch_kernel_projects_out_round_drift():
    """Verify hierarchical batch kernel separates systematic round drift from biological signal."""
    rng = np.random.default_rng(11)
    n_seq = 40
    X = rng.normal(size=(n_seq, 6))
    true_f = 1.2 * X[:, 0] - 0.8 * X[:, 1]
    batch_ids = np.array([0] * 20 + [1] * 20, dtype=np.int64)
    # Round 1 has huge +2.5 additive drift relative to Round 0
    y = true_f + np.where(batch_ids == 1, 2.5, 0.0) + 0.05 * rng.normal(size=n_seq)

    model = WarpedTobitGP(
        input_dim=6,
        oh_dim=6,
        kernel_type="composite",
        warping_type="identity",
        use_tobit=False,
        use_batch_kernel=True,
        lower_bound=None,
    )
    model.fit(X, y, batch_ids=batch_ids, n_steps=80)

    # Sequence-only prediction on held-out points should correlate tightly with true_f
    X_te = rng.normal(size=(50, 6))
    true_te = 1.2 * X_te[:, 0] - 0.8 * X_te[:, 1]
    mu_te, _ = model.predict_latent(X_te)
    corr = float(np.corrcoef(mu_te, true_te)[0, 1])
    assert corr > 0.85, f"Expected strong biological signal recovery under batch drift, got corr={corr:.3f}"


def test_zero_shot_prior_mean_learning():
    """Verify WarpedTobitGP learns positive weight beta_1 when zero-shot prior aligns with fitness."""
    rng = np.random.default_rng(19)
    X = rng.normal(size=(36, 8))
    zs = 1.5 * X[:, 0] + 0.5 * rng.normal(size=36)
    y = np.clip(np.exp(0.6 * zs + 0.2 * X[:, 1]) - 0.8, 0.0, None)

    model = WarpedTobitGP(
        input_dim=8,
        oh_dim=8,
        kernel_type="composite",
        warping_type="boxcox",
        use_tobit=True,
        use_zero_shot_mean=True,
        lower_bound=0.0,
    )
    model.fit(X, y, zs=zs, n_steps=70)
    assert model.beta_1 is not None and model.beta_1.item() > 0.1, (
        f"Expected positive learned zero-shot weight beta_1, got {model.beta_1.item():.4f}"
    )


def test_latent_bucb_increases_batch_diversity_over_marginal_ucb():
    """Verify Latent GP-BUCB (rank-1 Schur downdate) avoids redundant near-identical clones."""
    rng = np.random.default_rng(3)
    # Build two distinct clusters of high-potential candidates (cluster A near e_0, cluster B near e_1)
    X_tr = rng.normal(scale=0.3, size=(20, 6))
    y_tr = np.clip(X_tr[:, 0] + X_tr[:, 1] + 0.3, 0.0, None)

    cA = np.tile(np.array([2.0, 0.0, 0, 0, 0, 0]), (25, 1)) + rng.normal(scale=0.03, size=(25, 6))
    cB = np.tile(np.array([0.0, 1.95, 0, 0, 0, 0]), (25, 1)) + rng.normal(scale=0.03, size=(25, 6))
    X_pool = np.vstack([X_tr, cA, cB])
    seen = np.zeros(len(X_pool), dtype=bool)
    seen[:20] = True

    model = WarpedTobitGP(input_dim=6, oh_dim=6, kernel_type="composite", warping_type="identity", use_tobit=True, lower_bound=0.0)
    model.fit(X_tr, y_tr, n_steps=40)

    picks_ucb = select_batch(model, X_pool, seen, batch_size=8, strategy="ucb", beta=2.0, rng=rng)
    picks_bucb = select_batch(model, X_pool, seen, batch_size=8, strategy="latent_bucb", beta=2.0, rng=rng)

    def mean_dist(idx):
        pts = X_pool[idx]
        d = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
        return float(d[np.triu_indices(len(idx), k=1)].mean())

    assert mean_dist(picks_bucb) >= mean_dist(picks_ucb) - 1e-6
