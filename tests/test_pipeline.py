"""End-to-end smoke test on a synthetic global-epistasis censored combinatorial landscape."""

import numpy as np

from tobit_ge_bo.benchmark.runner import MethodSpec, run_single_campaign
from tobit_ge_bo.data.assay_simulator import AssayConfig
from tobit_ge_bo.data.encodings import AMINO_ACIDS, encode_sequences


def _make_synthetic_landscape(n_pool: int = 800, seed: int = 0):
    rng = np.random.default_rng(seed)
    L = 4
    seqs = []
    seen = set()
    while len(seqs) < n_pool:
        s = "".join(rng.choice(list(AMINO_ACIDS), size=L))
        if s not in seen:
            seen.add(s)
            seqs.append(s)

    X, oh_dim = encode_sequences(seqs, "onehot_georgiev")
    # Latent biophysical trait = additive + sparse pairwise epistasis
    w_add = rng.normal(0.0, 0.7, size=oh_dim)
    z = X[:, :oh_dim] @ w_add
    # Pairwise epistatic terms
    for _ in range(15):
        i, j = rng.integers(0, oh_dim, size=2)
        z = z + rng.normal(0.0, 1.2) * X[:, i] * X[:, j]
    # Global epistasis nonlinearity + threshold => ~85% dead variants at y = 0
    thresh = np.quantile(z, 0.82)
    y = np.maximum(0.0, np.expm1(np.clip((z - thresh) * 1.4, -5.0, 3.0)))
    y = y / max(y.max(), 1e-8)
    return seqs, X, oh_dim, y


def test_end_to_end_closed_loop_bo():
    seqs, X, oh_dim, y = _make_synthetic_landscape(n_pool=500, seed=123)
    assay = AssayConfig(name="lod_and_ceiling", lod=0.0, ceiling=0.7, noise_std=0.02)

    methods = [
        MethodSpec(name="TobitGE-BO", model_kind="tobit_ge_gp", acquisition="latent_bucb", fit_steps=30),
        MethodSpec(name="StdGP-UCB", model_kind="std_gp", acquisition="ucb", fit_steps=30),
        MethodSpec(name="LogGP-UCB", model_kind="log_gp", acquisition="ucb", fit_steps=30),
        MethodSpec(name="DNN-TS", model_kind="dnn", acquisition="ensemble_ts"),
        MethodSpec(name="Boost-TS", model_kind="boosting", acquisition="ensemble_ts"),
        MethodSpec(name="Random", model_kind="random", acquisition="random"),
    ]
    for spec in methods:
        res = run_single_campaign(
            X_pool=X,
            oh_dim=oh_dim,
            y_true=y,
            seqs=seqs,
            spec=spec,
            n_init=24,
            batch_size=16,
            n_rounds=2,
            seed=0,
            assay_cfg=assay,
        )
        assert 0.0 <= res["final_max"] <= 1.0 + 1e-9
        assert len(res["max_traj"]) == 3
        assert res["n_eval_traj"] == [24, 40, 56]
