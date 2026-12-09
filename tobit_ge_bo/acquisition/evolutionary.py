"""Evolutionary computation baselines for discrete protein sequence optimization.

Implements two standard evolutionary baselines for closed-loop directed evolution
over experimental sequence pools (both combinatorially complete libraries and
sparse multi-mutant full-length DMS datasets):

1. `select_batch_genetic_algorithm` (`GA`):
   Model-free Tournament Genetic Algorithm with elitist parent selection,
   uniform crossover, and polymorphic site mutation, projected onto unseen
   experimental pool sequences via exact hash match + Hamming-nearest fallback.

2. `select_batch_adalead` (`AdaLead`, Sinai et al., 2020):
   Model-guided adaptive greedy evolutionary recombination and mutation rollout
   using an ensemble surrogate model to filter and rank proposed recombinants
   and local neighbors around top-performing measured parents.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Set

import numpy as np


class PoolSequenceIndex:
    """Fast lookup and polymorphic-site Hamming matcher over a sequence pool."""

    def __init__(self, seqs: Sequence[str]) -> None:
        self.seqs = list(seqs)
        self.n = len(self.seqs)
        self.L = len(self.seqs[0])
        self.seq_to_idx: Dict[str, int] = {s: i for i, s in enumerate(self.seqs)}

        # Identify polymorphic positions across the pool for compact vectorized Hamming search
        arr = np.frombuffer("".join(self.seqs).encode("ascii"), dtype=np.uint8).reshape(self.n, self.L)
        first = arr[0:1, :]
        poly_mask = np.any(arr != first, axis=0)
        self.poly_positions = np.flatnonzero(poly_mask)
        if len(self.poly_positions) == 0:
            self.poly_positions = np.arange(self.L)
        self.poly_arr = arr[:, self.poly_positions]  # (N, P) uint8

        # Observed alphabet per polymorphic position
        self.site_alleles: List[np.ndarray] = [
            np.unique(self.poly_arr[:, j]) for j in range(len(self.poly_positions))
        ]
        self._base_chars = arr[0].copy()

    def encode_poly(self, seq: str) -> np.ndarray:
        b = np.frombuffer(seq.encode("ascii"), dtype=np.uint8)
        return b[self.poly_positions].copy()

    def decode_poly(self, poly_vec: np.ndarray) -> str:
        full = self._base_chars.copy()
        full[self.poly_positions] = poly_vec
        return full.tobytes().decode("ascii")

    def resolve_to_unseen(
        self,
        proposed_poly: np.ndarray,
        seen_mask: np.ndarray,
        taken_set: Set[int],
        unseen_idx: np.ndarray,
        unseen_poly: np.ndarray,
    ) -> Optional[int]:
        """Map a proposed polymorphic sequence vector to an available unseen pool index."""
        s = self.decode_poly(proposed_poly)
        exact = self.seq_to_idx.get(s)
        if exact is not None and (not seen_mask[exact]) and (exact not in taken_set):
            return exact

        # Fallback for sparse full-length DMS libraries: nearest unseen variant in Hamming distance
        if len(unseen_idx) == 0:
            return None
        dists = np.sum(unseen_poly != proposed_poly[None, :], axis=1)
        order = np.argsort(dists, kind="quicksort")
        for pos in order[:32]:
            cand = int(unseen_idx[pos])
            if cand not in taken_set:
                return cand
        for pos in order:
            cand = int(unseen_idx[pos])
            if cand not in taken_set:
                return cand
        return None


def _select_elite_parents(
    train_idx: np.ndarray,
    train_y: np.ndarray,
    threshold_tau: float = 0.05,
    min_parents: int = 6,
    max_parents: int = 32,
) -> np.ndarray:
    """Select high-fitness parent indices within tau of current best observed fitness."""
    y_max = float(np.max(train_y))
    y_min = float(np.min(train_y))
    span = max(y_max - y_min, 1e-8)
    cutoff = y_max - threshold_tau * span
    elites = train_idx[train_y >= cutoff]
    order = np.argsort(-train_y)
    if len(elites) < min_parents:
        elites = train_idx[order[: min(min_parents, len(train_idx))]]
    elif len(elites) > max_parents:
        top_sub = np.argsort(-train_y[train_y >= cutoff])[:max_parents]
        elites = elites[top_sub]
    return elites


def select_batch_genetic_algorithm(
    pool_index: PoolSequenceIndex,
    train_idx: np.ndarray,
    train_y: np.ndarray,
    seen_mask: np.ndarray,
    batch_size: int,
    rng: np.random.Generator,
    tournament_k: int = 3,
    crossover_prob: float = 0.7,
) -> np.ndarray:
    """Model-free Tournament Genetic Algorithm (crossover + mutation on polymorphic sites)."""
    unseen_idx = np.flatnonzero(~seen_mask)
    if len(unseen_idx) <= batch_size:
        return unseen_idx.copy()

    # Subsample unseen pool slightly only if massive (>40k) to keep Hamming fallback O(1) ms
    if len(unseen_idx) > 25000:
        sub_pos = rng.choice(len(unseen_idx), size=25000, replace=False)
        unseen_sub_idx = unseen_idx[sub_pos]
    else:
        unseen_sub_idx = unseen_idx
    unseen_poly = pool_index.poly_arr[unseen_sub_idx]

    n_train = len(train_idx)
    P = len(pool_index.poly_positions)
    mut_prob = min(0.5, max(1.0 / max(P, 1), 1.5 / max(P, 1)))

    def tournament_pick() -> np.ndarray:
        cand = rng.choice(n_train, size=min(tournament_k, n_train), replace=False)
        best_local = cand[int(np.argmax(train_y[cand]))]
        return pool_index.poly_arr[train_idx[best_local]].copy()

    chosen: List[int] = []
    taken: Set[int] = set()
    attempts = 0
    max_attempts = batch_size * 12

    while len(chosen) < batch_size and attempts < max_attempts:
        attempts += 1
        p1 = tournament_pick()
        if rng.random() < crossover_prob and n_train >= 2:
            p2 = tournament_pick()
            mask = rng.random(P) < 0.5
            child = np.where(mask, p1, p2)
        else:
            child = p1

        # Point mutations (ensure at least 1 site mutates if child equals parent)
        n_mut = 0
        for j in range(P):
            if rng.random() < mut_prob and len(pool_index.site_alleles[j]) > 1:
                child[j] = rng.choice(pool_index.site_alleles[j])
                n_mut += 1
        if n_mut == 0:
            j = int(rng.integers(0, P))
            if len(pool_index.site_alleles[j]) > 1:
                child[j] = rng.choice(pool_index.site_alleles[j])

        idx = pool_index.resolve_to_unseen(child, seen_mask, taken, unseen_sub_idx, unseen_poly)
        if idx is not None:
            taken.add(idx)
            chosen.append(idx)

    if len(chosen) < batch_size:
        rem = [int(i) for i in unseen_idx if int(i) not in taken]
        extra = rng.choice(rem, size=batch_size - len(chosen), replace=False)
        chosen.extend(int(i) for i in extra)

    return np.array(chosen[:batch_size], dtype=np.int64)


def select_batch_adalead(
    model,
    X_pool: np.ndarray,
    pool_index: PoolSequenceIndex,
    train_idx: np.ndarray,
    train_y: np.ndarray,
    seen_mask: np.ndarray,
    batch_size: int,
    rng: np.random.Generator,
    zs_pool: Optional[np.ndarray] = None,
    threshold_tau: float = 0.05,
    recomb_rate: float = 0.5,
    rollout_depth: int = 3,
    candidates_Factor: int = 12,
) -> np.ndarray:
    """AdaLead (Sinai et al., 2020): surrogate-guided evolutionary recombination & greedy rollouts."""
    unseen_idx = np.flatnonzero(~seen_mask)
    if len(unseen_idx) <= batch_size:
        return unseen_idx.copy()

    elites = _select_elite_parents(train_idx, train_y, threshold_tau=threshold_tau)
    elite_poly = pool_index.poly_arr[elites]  # (E, P)
    n_elites, P = elite_poly.shape

    if len(unseen_idx) > 25000:
        # Include local Hamming neighbors of elites plus random unseen pool coverage
        unseen_poly_all = pool_index.poly_arr[unseen_idx]
        min_d = np.min(
            np.stack([np.sum(unseen_poly_all != ep[None, :], axis=1) for ep in elite_poly[:8]], axis=0),
            axis=0,
        )
        near_pos = np.argsort(min_d)[:15000]
        rand_pos = rng.choice(len(unseen_idx), size=10000, replace=False)
        sub_pos = np.unique(np.concatenate([near_pos, rand_pos]))
        unseen_sub_idx = unseen_idx[sub_pos]
    else:
        unseen_sub_idx = unseen_idx
    unseen_poly = pool_index.poly_arr[unseen_sub_idx]

    n_propose = max(batch_size * candidates_Factor, 256)
    candidate_pool: Set[int] = set()

    # Phase 1: Direct 1-step & 2-step unseen neighbors of elite parents in the pool
    for ep in elite_poly[: min(10, n_elites)]:
        dists = np.sum(unseen_poly != ep[None, :], axis=1)
        close_mask = (dists >= 1) & (dists <= 2)
        close_indices = unseen_sub_idx[close_mask]
        if len(close_indices) > 64:
            close_indices = rng.choice(close_indices, size=64, replace=False)
        for ci in close_indices:
            candidate_pool.add(int(ci))

    # Phase 2: AdaLead recombination + multi-step mutation rollouts
    n_chains = max(batch_size * 4, 96)
    for _ in range(n_chains):
        i1 = int(rng.integers(0, n_elites))
        parent = elite_poly[i1].copy()
        if n_elites >= 2 and rng.random() < recomb_rate:
            i2 = int(rng.integers(0, n_elites))
            mask = rng.random(P) < 0.5
            cur = np.where(mask, parent, elite_poly[i2])
        else:
            cur = parent

        for _step in range(rollout_depth):
            j = int(rng.integers(0, P))
            alleles = pool_index.site_alleles[j]
            if len(alleles) > 1:
                cur[j] = rng.choice(alleles)
            s = pool_index.decode_poly(cur)
            exact = pool_index.seq_to_idx.get(s)
            if exact is not None and not seen_mask[exact]:
                candidate_pool.add(exact)
            elif len(candidate_pool) < n_propose:
                mapped = pool_index.resolve_to_unseen(cur, seen_mask, candidate_pool, unseen_sub_idx, unseen_poly)
                if mapped is not None:
                    candidate_pool.add(mapped)
        if len(candidate_pool) >= n_propose:
            break

    if len(candidate_pool) < batch_size:
        rem = [int(i) for i in unseen_idx if int(i) not in candidate_pool]
        extra = rng.choice(rem, size=min(len(rem), batch_size * 4), replace=False)
        candidate_pool.update(int(i) for i in extra)

    cand_arr = np.array(sorted(candidate_pool), dtype=np.int64)
    zs_c = zs_pool[cand_arr] if zs_pool is not None else None
    mu_c, _ = model.predict_latent(X_pool[cand_arr], zs_cand=zs_c, return_cov=False)
    top_order = np.argsort(-mu_c)[:batch_size]
    return cand_arr[top_order]
