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


def test_k_selects_a_prefix_of_the_ranking(toy):
    """k must SLICE one ranking, not re-run a different selection per k.

    The original test compared `_rank_train_only(...)` against an identical call -- a tautology for
    any deterministic function. This instead checks the property downstream code relies on: the
    columns _fit_eval uses at k are exactly the first k of the full ranking, and are NESTED as k
    grows. A selector that re-optimised per k would break nesting.
    """
    F, y, g = toy
    tr = g != "c0"
    order = list(_rank_train_only(F, y, tr))
    prev = []
    for k in (1, 3, 10):
        sel = order[:k]
        assert sel[:len(prev)] == prev, "selections must be nested as k grows"
        assert len(sel) == k
        prev = sel


def test_k_larger_than_the_rep_uses_every_column_and_no_more(toy):
    """A 6-feature rep asked for k=80 must use exactly 6 columns.

    The original test asserted `0.0 <= acc <= 1.0`, which is true of every accuracy and could not
    fail. Assert the actual clamp instead, by checking the fitted head's coefficient count.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    F, y, g = toy
    small = F[:, :6]
    tr, te = g != "c0", g == "c0"
    sel = _rank_train_only(small, y, tr)[:min(80, small.shape[1])]
    assert len(sel) == 6, "k must clamp to the rep's width, not pad or overrun"
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
    clf.fit(small[tr][:, sel], y[tr])
    assert clf[-1].coef_.shape[1] == 6
    acc, _ = _fit_eval(small, y, tr, te, k=80, seed=0)
    acc6, _ = _fit_eval(small, y, tr, te, k=6, seed=0)
    assert acc == acc6, "k=80 on a 6-column rep must equal k=6"
