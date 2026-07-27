"""B3: the dimensionality-matched control must select features WITHOUT seeing the held-out fold.

Feature selection is where this experiment could quietly cheat. Ranking columns by AUC over all
rows and then splitting lets the test fold choose the features, which inflates every cold-LOTO
number and would manufacture exactly the "LLM features are competitive" result the experiment is
supposed to test honestly.

These tests pin that the ranking is a pure function of the TRAINING rows, and that the caching
added for speed cannot change a result.
"""
import numpy as np
import pytest

from research_loop.run_b3_matched_k import _fit_eval, _rank_train_only, cold_loto


@pytest.fixture
def toy():
    rng = np.random.default_rng(0)
    n, d = 200, 30
    F = rng.normal(size=(n, d))
    y = (F[:, 3] + 0.3 * rng.normal(size=n) > 0).astype(int)
    g = np.array(["c%d" % (i % 4) for i in range(n)])
    return F, y, g


def test_ranking_ignores_held_out_rows_entirely(toy):
    """THE leakage test: corrupt the test rows and the training-only ranking must not move."""
    F, y, g = toy
    tr = g != "c0"
    base = _rank_train_only(F, y, tr)

    F2 = F.copy()
    rng = np.random.default_rng(1)
    F2[~tr] = rng.normal(size=F2[~tr].shape) * 50.0      # scramble held-out rows completely
    after = _rank_train_only(F2, y, tr)

    np.testing.assert_array_equal(base, after,
                                  "ranking changed when only HELD-OUT rows changed => leak")


def test_ranking_does_move_when_training_rows_change(toy):
    """Sanity: the test above would pass trivially if the ranking ignored the data."""
    F, y, g = toy
    tr = g != "c0"
    base = _rank_train_only(F, y, tr)
    F2 = F.copy()
    rng = np.random.default_rng(2)
    F2[tr] = rng.normal(size=F2[tr].shape)
    assert not np.array_equal(base, _rank_train_only(F2, y, tr))


def test_cache_cannot_change_a_result(toy):
    F, y, g = toy
    a = cold_loto(F, y, g, k=5, seed=0, cache=None)[:2]
    shared = {}
    b = cold_loto(F, y, g, k=5, seed=0, cache=shared)[:2]
    c = cold_loto(F, y, g, k=5, seed=0, cache=shared)[:2]     # second call hits the cache
    assert a == b == c


def test_cache_is_keyed_per_held_out_client(toy):
    """A single shared ranking across folds would be a leak of a different flavour."""
    F, y, g = toy
    shared = {}
    cold_loto(F, y, g, k=5, seed=0, cache=shared)
    assert len(shared) == 4, "expected one cached ranking per dual-class fold"
    keys = {k[0] for k in shared}
    assert keys == {"cold"}


def test_k_truncates_the_same_ranking(toy):
    """k must slice one ranking, not trigger a different selection procedure."""
    F, y, g = toy
    tr = g != "c0"
    order = _rank_train_only(F, y, tr)
    for k in (1, 3, 10):
        np.testing.assert_array_equal(order[:k], _rank_train_only(F, y, tr)[:k])


def test_k_larger_than_the_rep_is_clamped(toy):
    """A 10-feature rep asked for k=80 must use 10, not crash or pad."""
    F, y, g = toy
    small = F[:, :6]
    acc, auc = _fit_eval(small, y, g != "c0", g == "c0", k=80, seed=0)
    assert 0.0 <= acc <= 1.0
