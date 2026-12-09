"""Unit tests for evolutionary baselines, full-length DMS polymorphic encoding, and Newton tracking."""

import numpy as np

from tobit_ge_bo.acquisition.evolutionary import (
    PoolSequenceIndex,
    select_batch_adalead,
    select_batch_genetic_algorithm,
)
from tobit_ge_bo.acquisition.strategies import select_batch
from tobit_ge_bo.benchmark.runner import MethodSpec, run_single_campaign
from tobit_ge_bo.data.assay_simulator import AssayConfig
from tobit_ge_bo.data.dms_loader import encode_dms_polymorphic, parse_mutation_tuples
from tobit_ge_bo.data.encodings import AMINO_ACIDS, encode_sequences
from tobit_ge_bo.models.baselines import DNNEnsembleBaseline
from tobit_ge_bo.models.tobit_gp import WarpedTobitGP


def test_parse_and_encode_dms_polymorphic():
    wt = "M" + "A" * 59  # 60-aa synthetic protein
    muts = ["WT", "A2C", "A2C:A15W", "A40D:A55Y", "A10F:A20G:A30H"]
    parsed = parse_mutation_tuples("A2C:A15W")
    assert parsed == [(1, "C"), (14, "W")]

    X, oh_dim, poly_seqs, poly_pos = encode_dms_polymorphic(wt, muts)
    assert X.shape[0] == len(muts)
    assert oh_dim > 0 and oh_dim < X.shape[1]
    assert len(poly_seqs) == len(muts)
    assert len(poly_pos) == 7  # 7 distinct mutated sites across the 5 variants
    assert np.all(np.isfinite(X))


def test_evolutionary_baselines_ga_and_adalead_select_distinct_unseen():
    rng = np.random.default_rng(42)
    seqs = []
    seen_s = set()
    while len(seqs) < 240:
        s = "".join(rng.choice(list(AMINO_ACIDS[:8]), size=4))
        if s not in seen_s:
            seen_s.add(s)
            seqs.append(s)

    X, _ = encode_sequences(seqs, "onehot_georgiev")
    y = np.array([sum(ch in "AC" for ch in s) / 4.0 for s in seqs], dtype=np.float64)
    p_idx = PoolSequenceIndex(seqs)

    seen_mask = np.zeros(len(seqs), dtype=bool)
    train_idx = np.arange(24, dtype=np.int64)
    seen_mask[train_idx] = True
    train_y = y[train_idx]

    ga_picks = select_batch_genetic_algorithm(p_idx, train_idx, train_y, seen_mask, batch_size=16, rng=rng)
    assert len(ga_picks) == 16
    assert len(set(ga_picks.tolist())) == 16
    assert not np.any(seen_mask[ga_picks])

    surrogate = DNNEnsembleBaseline(input_dim=X.shape[1], n_members=3, epochs=30, seed=0)
    surrogate.fit(X[train_idx], train_y)
    ada_picks = select_batch_adalead(surrogate, X, p_idx, train_idx, train_y, seen_mask, batch_size=16, rng=rng)
    assert len(ada_picks) == 16
    assert len(set(ada_picks.tolist())) == 16
    assert not np.any(seen_mask[ada_picks])


def test_portfolio_bucb_anchors_posterior_mean_maximizer():
    """Verify slot 0 of Portfolio Latent GP-BUCB selects the highest latent mean peak."""
    rng = np.random.default_rng(9)
    X_tr = rng.normal(size=(24, 6))
    y_tr = np.clip(1.5 * X_tr[:, 0] - 0.5 * X_tr[:, 1], 0.0, None)
    X_pool = np.vstack([X_tr, rng.normal(size=(80, 6))])
    seen = np.zeros(len(X_pool), dtype=bool)
    seen[:24] = True

    model = WarpedTobitGP(input_dim=6, oh_dim=6, kernel_type="composite", warping_type="boxcox", use_tobit=True, lower_bound=0.0)
    model.fit(X_tr, y_tr, n_steps=40)
    assert model.last_newton_steps >= 1

    unseen_idx = np.flatnonzero(~seen)
    mu_u, _ = model.predict_latent(X_pool[unseen_idx])
    expected_best = int(unseen_idx[int(np.argmax(mu_u))])

    batch = select_batch(model, X_pool, seen, batch_size=12, strategy="latent_bucb", beta=2.0, rng=rng)
    assert int(batch[0]) == expected_best
    assert len(set(batch.tolist())) == 12


def test_runner_supports_ga_adalead_and_zeroshot():
    rng = np.random.default_rng(5)
    seqs = [f"{a}{b}{c}" for a in "ACDEFG" for b in "ACDEFG" for c in "ACDE"]
    X, oh_dim = encode_sequences(seqs, "onehot_georgiev")
    zs = np.array([float(s.count("A") - s.count("E")) for s in seqs], dtype=np.float64)
    y = np.clip(0.35 * zs + 0.2, 0.0, 1.0)
    p_idx = PoolSequenceIndex(seqs)

    for spec in [
        MethodSpec(name="GA", model_kind="ga", acquisition="ga"),
        MethodSpec(name="AdaLead", model_kind="dnn", acquisition="adalead"),
        MethodSpec(name="ZS", model_kind="zeroshot_only", acquisition="greedy"),
        MethodSpec(name="TobitESM", model_kind="tobit_boxcox_gp", acquisition="latent_bucb", use_zero_shot_mean=True, fit_steps=20),
    ]:
        res = run_single_campaign(
            X_pool=X, oh_dim=oh_dim, y_true=y, seqs=seqs, spec=spec,
            n_init=16, batch_size=8, n_rounds=2, seed=0,
            assay_cfg=AssayConfig(name="clean", lod=0.0),
            zs_pool=zs, pool_index=p_idx,
        )
        assert 0.0 <= res["final_max"] <= 1.0 + 1e-9
