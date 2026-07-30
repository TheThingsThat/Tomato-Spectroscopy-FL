"""exp_020 benchmark cells must be a function of (representation, head, seed) ONLY.

THE DEFECT THESE GUARD. `models.make_all_models(seed)` looks fully seeded, but it is not:
`logistic_l1` is `LogisticRegression(penalty='l1', solver='liblinear')` constructed with
`random_state=None`, and liblinear then seeds its coordinate-shuffling RNG from numpy's GLOBAL
state. Meanwhile `models._seed_everything` -- called inside every torch head's `fit` -- calls
`np.random.seed` and so REWRITES that global state mid-run. The benchmark loop therefore used to
produce a score that depended on which heads ran before it in the same process, and on whatever
OS entropy numpy was imported with. Measured on tomato/contrem, the committed artifact, a
full-roster re-run and a single-head re-run gave three different `infed_acc` for that one head
(0.9390 / 0.9404 / ...), while `logistic_l2` in the same runs reproduced every cell exactly.

`exp_020_model_benchmark.bench_head` fixes it by pinning `np.random.seed(s)` before each
(head, seed) measurement, the same convention `make_figbench.py` uses for the LLM banks. These
tests pin that contract down so nobody quietly drops the seed call again:

  * the ambient RNG really is reset before every measurement (spy test -- fails the instant the
    pin is removed, independent of any estimator's internals);
  * a head scores identically alone, after a torch head, and under hostile ambient state;
  * a head scores identically wherever it sits in the roster order.
"""
import warnings

import numpy as np
import pytest

from research_loop import exp_020_model_benchmark as E
from research_loop import models as M

SEEDS = (0, 1)


def _synth(n=120, d=300, ngroups=4, seed=3):
    """Collinear p > n groups data: 4 'trays', balanced binary label, a weak signal in 20 bands.

    p > n and heavy collinearity are deliberate -- that is the regime where an L1 solution set is
    near-degenerate and the coordinate-descent shuffle order actually moves the answer, i.e. where
    the hazard is observable at all. On easy, well-conditioned data liblinear lands on the same
    optimum whatever its RNG does, and the bug hides.
    """
    rng = np.random.default_rng(seed)
    g = np.repeat(np.arange(ngroups), n // ngroups)
    y = np.tile([0, 1], len(g) // 2)
    latent = rng.normal(size=(len(g), 8))
    F = latent @ rng.normal(size=(8, d)) + 0.5 * rng.normal(size=(len(g), d))
    F[:, :20] += 0.35 * y[:, None]
    return F, y, g


@pytest.fixture(scope="module")
def data():
    return _synth()


def _scores(F, y, g, name, seeds=SEEDS):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cold, inf = E.bench_head(F, y, g, name, seeds)
    return np.concatenate([cold.ravel(), inf.ravel()])


# --------------------------------------------------------------------------- the pin itself
def test_bench_head_resets_ambient_rng_before_every_measurement(monkeypatch):
    """The ambient global RNG must be at exactly `seed(s)` when each measurement starts.

    Deliberately estimator-agnostic: it spies on the state `bench_head` hands to `cold_loto` /
    `infed` rather than on any score, so it keeps its teeth even if sklearn changes how liblinear
    consumes randomness.
    """
    seen = []
    monkeypatch.setattr(E, "cold_loto", lambda F, y, g, n, s: (seen.append(("cold", s, np.random.rand())), (0.5, 0.5))[1])
    monkeypatch.setattr(E, "infed", lambda F, y, g, n, s: (seen.append(("infed", s, np.random.rand())), (0.5, 0.5))[1])

    expect = {}
    for s in SEEDS:
        np.random.seed(s)
        expect[s] = np.random.rand()

    np.random.seed(999999)                      # hostile ambient state before the call
    E.bench_head(None, None, None, "whatever", SEEDS)
    assert [k for k, _, _ in seen] == ["cold", "infed"] * len(SEEDS)
    for kind, s, draw in seen:
        assert draw == expect[s], ("%s(seed=%d) did not start from np.random.seed(%d) -- the "
                                   "per-head ambient pin is gone and head order is live again"
                                   % (kind, s, s))


# --------------------------------------------------------------------------- observable effect
def test_logistic_l1_is_invariant_to_ambient_rng(data):
    """The published head: same numbers under three unrelated ambient RNG states.

    Also asserts the hazard is real on this fixture (the unpinned call DOES move), so a future
    reader can see the test is measuring something rather than passing vacuously. If a library
    change ever makes liblinear ambient-independent the hazard sub-check is skipped, but the
    invariance assertion above it still runs.
    """
    F, y, g = data
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw = []
        for amb in (0, 1, 7):
            np.random.seed(amb)
            raw.append(E.cold_loto(F, y, g, "logistic_l1", 0) + E.infed(F, y, g, "logistic_l1", 0))

    pinned = []
    for amb in (0, 1, 7):
        np.random.seed(amb)          # the exact ambient states shown above to move the raw call
        pinned.append(_scores(F, y, g, "logistic_l1"))
    for other in pinned[1:]:
        np.testing.assert_array_equal(
            pinned[0], other,
            err_msg="logistic_l1 moved with the ambient RNG -- bench_head is not pinning")

    if len({tuple(np.round(r, 12)) for r in raw}) == 1:
        pytest.skip("liblinear no longer reads the ambient RNG on this fixture; "
                    "invariance still asserted above")


def test_head_score_survives_a_preceding_torch_head(data):
    """A torch head calls `models._seed_everything` -> `np.random.seed` inside `fit`.

    That is the concrete mechanism by which head ORDER leaked into a later head's score, so the
    contract is checked against the real mutation, not a stand-in.
    """
    F, y, g = data
    alone = _scores(F, y, g, "logistic_l1")

    M._seed_everything(4321)                    # exactly what TorchMLP.fit does to global state
    after_torch_seed = _scores(F, y, g, "logistic_l1")
    np.testing.assert_array_equal(alone, after_torch_seed,
                                  err_msg="logistic_l1 depends on a preceding torch head's seeding")

    small = (F[:, :30], y, g)                   # keep the real torch fit cheap
    solo_small = _scores(*small, "logistic_l1")
    _scores(*small, "mlp_torch", seeds=(0,))    # run the actual torch head first
    np.testing.assert_array_equal(solo_small, _scores(*small, "logistic_l1"),
                                  err_msg="logistic_l1 depends on a real preceding torch head")


# --------------------------------------------------------------------------- roster order
@pytest.mark.parametrize("head", ["logistic_l1", "logistic_l2", "sgd_log", "nearest_centroid"])
def test_head_is_independent_of_its_position_in_the_roster(data, head):
    """Solo == inside a roster == inside the REVERSED roster. This equality is the whole fix:
    it is what makes exp_020's resume path (regenerating one row) legitimate."""
    F, y, g = data
    roster = ["logistic_l1", "logistic_l2", "sgd_log", "nearest_centroid", "gaussian_nb"]
    solo = _scores(F, y, g, head)
    fwd = {n: _scores(F, y, g, n) for n in roster}
    rev = {n: _scores(F, y, g, n) for n in roster[::-1]}
    np.testing.assert_array_equal(solo, fwd[head], err_msg="%s: solo != forward roster" % head)
    np.testing.assert_array_equal(solo, rev[head], err_msg="%s: solo != reversed roster" % head)
