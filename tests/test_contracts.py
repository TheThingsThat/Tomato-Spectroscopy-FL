"""Tests for the contract oracle (tomato_fl/agent/contracts.py). Deterministic, no network.

Two headline cases, both of which the EXISTING gates get wrong:
  * `return y` -> passes ptp/finite/deterministic AND the transfer gate (AUC 1.0 unanimous
    -> `registered`), but must FAIL NoLabelLeak.
  * `[varying | constant]` -> passes `ptp(F,0).max() <= 0`, but must FAIL
    ColumnwiseNonDegenerate.
Plus the retroactive audit: every real featurizer must be RowIndependent — the invariant
`evaluation._core_matrix` silently assumes when it featurizes all of X before splitting.
"""
import numpy as np
import pytest

from tomato_fl import bspline_features, features
from tomato_fl.agent.contracts import (BatchInvariantPrediction, ColumnwiseNonDegenerate,
                                       ContractSuite, Deterministic, DriftRetention,
                                       FeatureDriftStability, Finite, MonotoneAxis,
                                       NoInputMutation, NoLabelLeak, ProbeData, Reference,
                                       RowIndependent, Shape, default_suite)

WL = np.linspace(400.0, 1000.0, 60)


def _X(n=16, seed=0):
    rng = np.random.default_rng(seed)
    return rng.uniform(0.1, 0.9, size=(n, WL.size))


def _y(n=16):
    return np.array([0, 1] * (n // 2))


def _probe(kind="feature", n=16, seed=0):
    return ProbeData.from_arrays(_X(n, seed), WL, _y(n), kind=kind, m=12, seed=seed)


# --------------------------------------------------------------------------- good citizens
def _good(X, wl):
    """A per-sample band ratio: row-independent, finite, varies."""
    X = np.asarray(X, float)
    return (X[:, 10] / (X[:, 20] + 1e-9))[:, None], ["ratio_10_20"]


def test_good_feature_passes_the_whole_suite():
    r = default_suite("feature").evaluate(_good, _probe())
    assert r.passed, r.failed_gate


def test_bare_array_return_is_accepted():
    r = default_suite("feature").evaluate(lambda X, wl: _good(X, wl)[0], _probe())
    assert r.passed, r.failed_gate


# --------------------------------------------------------------------------- HEADLINE 1: label leak
def test_label_echo_passes_clone_gates_but_fails_NoLabelLeak():
    """`return y` is finite, has ptp=1 (not degenerate), is deterministic, and scores
    AUC 1.0 unanimously on every group -> the existing transfer gate CERTIFIES it."""
    def leak(X, y, wl):
        return np.asarray(y, float).reshape(-1, 1), ["leak"]

    p = _probe(kind="supervised_feature")

    # every clone-equivalent gate is happy...
    for g in (Shape(), Finite(), NoInputMutation(), Deterministic(), ColumnwiseNonDegenerate()):
        assert g.check(leak, p).ok, f"{g.name} should pass on the leaking fn (that is the point)"

    # ...and the new gate catches it.
    v = NoLabelLeak().check(leak, p)
    assert not v.ok
    assert v.evidence["median_dev"] > 0.45          # tracks a RANDOM permutation of y perfectly
    assert "echoing its label" in v.detail

    assert not default_suite("supervised_feature").evaluate(leak, p).passed


def test_honest_supervised_feature_passes_NoLabelLeak():
    """Uses y only to SELECT a band; returns values from X. Must pass."""
    def fisher_select(X, y, wl):
        X = np.asarray(X, float); y = np.asarray(y)
        m0, m1 = X[y == 0].mean(0), X[y == 1].mean(0)
        v0, v1 = X[y == 0].var(0), X[y == 1].var(0)
        j = int(np.argmax((m0 - m1) ** 2 / (v0 + v1 + 1e-9)))
        return X[:, [j]], [f"band_{j}"]

    assert NoLabelLeak().check(fisher_select, _probe(kind="supervised_feature")).ok


# --------------------------------------------------------------------------- HEADLINE 2: degeneracy
def test_constant_column_passes_clone_rule_but_fails_ColumnwiseNonDegenerate():
    """The clone tests `ptp(F, axis=0).max() <= 0` -> only rejects if EVERY column is
    constant, so one live column carries a dead one into the bank."""
    def half_dead(X, wl):
        X = np.asarray(X, float)
        return np.column_stack([X[:, 5], np.zeros(len(X))]), ["live", "dead"]

    F, _ = half_dead(_X(), WL)
    assert np.ptp(F, axis=0).max() > 0              # the clone's rule: passes

    v = ColumnwiseNonDegenerate().check(half_dead, _probe())
    assert not v.ok
    assert v.evidence["col"] == 1 and v.evidence["name"] == "dead"
    assert "constant" in v.detail


# --------------------------------------------------------------------------- RowIndependent
def test_row_dependent_feature_is_caught():
    """Band-wise standardisation over the whole matrix -- the classic silent leak."""
    def batch_standardize(X, wl):
        X = np.asarray(X, float)
        return (X - X.mean(0)) / (X.std(0) + 1e-9), [f"z{i}" for i in range(X.shape[1])]

    v = RowIndependent().check(batch_standardize, _probe())
    assert not v.ok
    assert "depends on OTHER samples" in v.detail
    assert v.evidence["max_abs_dev"] > 1e-3         # ~1e-1 scale, not float noise


def test_row_independent_tolerates_batched_lstsq_noise():
    """compute_bspline_matrix solves lstsq for all samples at once; batched vs single-row
    LAPACK differs at ~1e-13. That must NOT read as a violation."""
    def bspl(X, wl):
        return bspline_features.compute_bspline_matrix(X, wl, n_basis=10, spectrum_norm="mean")

    v = RowIndependent().check(bspl, _probe())
    assert v.ok, v.detail
    assert v.evidence["worst_abs_dev"] < 1e-9       # float noise, orders below the gate


def test_width_change_with_batch_size_is_caught():
    def width_varies(X, wl):
        X = np.asarray(X, float)
        k = 2 if len(X) > 1 else 1                  # output width depends on batch size
        return X[:, :k], [f"c{i}" for i in range(k)]

    v = RowIndependent().check(width_varies, _probe())
    assert not v.ok and "output width depends on batch size" in v.detail


# --------------------------------------------------------------------------- structural gates
def test_input_mutation_is_caught_and_input_restored():
    def mutator(X, wl):
        X[:, 0] = 0.0                               # in-place: invisible to the clone's probe
        return X[:, [1]], ["c"]

    p = _probe()
    before = p.X.copy()
    v = NoInputMutation().check(mutator, p)
    assert not v.ok and v.evidence["n_modified"] > 0
    assert np.array_equal(p.X, before)              # gate restores X for later gates


def test_nondeterminism_is_caught():
    def rnd(X, wl):
        return np.random.default_rng().random((len(X), 1)), ["r"]

    assert not Deterministic().check(rnd, _probe()).ok


def test_nonfinite_is_caught_and_names_the_pathological_row():
    def div_by_zero(X, wl):
        X = np.asarray(X, float)
        return (X[:, 10] / X[:, 20])[:, None], ["bad"]   # unguarded: the zeros row -> inf

    v = Finite().check(div_by_zero, _probe())
    assert not v.ok and v.evidence["row_kind"] == "zeros"


def test_shape_violation_is_caught():
    assert not Shape().check(lambda X, wl: np.zeros((len(X) + 1, 2)), _probe()).ok


def test_monotone_axis_rejects_descending_grid():
    """drift.apply_drift resamples with np.interp, which needs ascending xp."""
    p = ProbeData.from_arrays(_X(), WL[::-1], _y(), kind="feature")
    v = MonotoneAxis().check(_good, p)
    assert not v.ok and "descending" in v.detail


def test_gate_crash_is_a_failure_not_an_error():
    def boom(X, wl):
        raise RuntimeError("kaboom")

    r = default_suite("feature").evaluate(boom, _probe())
    assert not r.passed and "kaboom" in r.failed_gate.detail


def test_suite_short_circuits_on_first_gate_failure():
    r = default_suite("feature").evaluate(lambda X, wl: np.zeros((len(X) + 1, 2)), _probe())
    assert not r.passed
    assert r.verdicts[-1] is r.failed_gate          # stopped at the first failure


# --------------------------------------------------------------------------- predictor gates
def test_transductive_predictor_is_caught():
    """fit_predict blocks y_test but NOT X_test -- this one standardizes over train+test."""
    def transductive(Xtr, ytr, Xte):
        allX = np.vstack([Xtr, Xte])
        mu, sd = allX.mean(0), allX.std(0) + 1e-9   # peeks at the test batch
        return ((Xte - mu) / sd)[:, 0]

    v = BatchInvariantPrediction().check(transductive, _probe(kind="predictor"))
    assert not v.ok and "transductive leakage" in v.detail


def test_inductive_predictor_passes():
    def inductive(Xtr, ytr, Xte):
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9     # train-only statistics
        return ((Xte - mu) / sd)[:, 0]

    assert BatchInvariantPrediction().check(inductive, _probe(kind="predictor")).ok


# --------------------------------------------------------------------------- properties never block
def test_property_scores_but_never_blocks():
    """A feature can register while scoring badly on drift -- that is DATA.
    R55: gating on drift robustness would delete B-splines, the best in-distribution rep."""
    suite = ContractSuite(gates=[Shape(), Finite()],
                          properties=[FeatureDriftStability("combined", 1.0)])
    r = suite.evaluate(_good, _probe())
    assert r.passed
    assert any(k.startswith("FeatureDriftStability") for k in r.scores)


def test_drift_gain_control_scores_near_invariant_for_a_ratio():
    """A band ratio cancels a global multiplicative gain exactly -- R55's control."""
    suite = ContractSuite(gates=[], properties=[FeatureDriftStability("gain", 1.0)])
    r = suite.evaluate(_good, _probe())
    assert r.scores["FeatureDriftStability(gain@1)"] > 0.99


def test_drift_retention_refuses_a_starved_probe():
    """Measured the hard way: at m=40 (20 test rows) accuracy quantises to 0.05 and retention
    comes back as >1.0 noise. Say so rather than return a number that looks like a result."""
    r = ContractSuite(gates=[], properties=[DriftRetention("warp", 1.0)]).evaluate(_good, _probe())
    v = [x for x in r.verdicts if x.contract.startswith("DriftRetention")][0]
    assert np.isnan(v.score) and "MIN_N" in v.detail


def test_feature_stability_does_not_predict_retention():
    """The Phase-6 negative finding, pinned. Per-column marginal stability ranks the B-spline
    shape code ABOVE the named indices under warp (0.98 vs 0.97) -- the exact OPPOSITE of R55's
    classifier retention (Fc 0.94 > Cbs 0.74). Retention depends on multivariate decision
    geometry; a marginal statistic cannot see it. So NEVER use stability as an objective."""
    from tomato_fl import bspline_features as BS

    def cbs(X, wl):
        return BS.compute_bspline_matrix(X, wl, n_basis=6, spectrum_norm="mean")

    p = _probe()
    s_idx = FeatureDriftStability("warp", 1.0).check(_good, p).score
    s_bsp = FeatureDriftStability("warp", 1.0).check(cbs, p).score
    assert s_bsp > s_idx, (
        "the whole point of this test: marginal stability RANKS THE SHAPE CODE HIGHER, "
        f"backwards from R55 (got indices {s_idx:.4f} vs bspline {s_bsp:.4f})")


def test_reference_port_lock_gates_when_asked():
    ref = Reference(_good, rtol=1e-12, severity="gate", label="good")
    assert ref.check(_good, _probe()).ok

    def shifted(X, wl):
        F, n = _good(X, wl)
        return F + 1e-6, n

    v = ref.check(shifted, _probe())
    assert not v.ok and "expected agreement" in v.detail


# --------------------------------------------------------------------------- repair prompt
def test_repair_prompt_contains_previous_source_and_numbers():
    """The clone emits `FAILED at stage [degenerate: ]` -- a stage name and an empty
    string, to a model that never sees the code it wrote."""
    def half_dead(X, wl):
        return np.column_stack([np.asarray(X, float)[:, 5], np.zeros(len(X))]), ["live", "dead"]

    p = _probe()
    r = default_suite("feature").evaluate(half_dead, p)
    src = "def compute(X, wavelengths):\n    return np.zeros((len(X), 2)), ['a', 'b']"
    msg = r.repair_prompt(src, p)
    assert src.strip() in msg                       # (1) the model can see itself
    assert "ColumnwiseNonDegenerate" in msg         # (2) named contract
    assert "constant at" in msg                     # (3) expected-vs-observed, with numbers
    assert "HOW TO FIX" in msg                      # (4) directed instruction
    assert "REPRODUCE WITH" in msg


# --------------------------------------------------------------------------- the retroactive audit
@pytest.mark.parametrize("norm", ["mean", "none", "l2", "snv"])
def test_audit_bspline_featurizer_is_row_independent(norm):
    X, y, groups, meta = _real_tomato()
    p = ProbeData.from_arrays(X, meta["wavelengths"], y, kind="feature", m=12)
    v = RowIndependent().check(
        lambda Xa, wl, nm=norm: bspline_features.compute_bspline_matrix(
            Xa, wl, n_basis=10, spectrum_norm=nm), p)
    assert v.ok, f"bspline({norm}) violates the invariant _core_matrix assumes: {v.detail}"


def test_audit_index_featurizer_is_row_independent():
    X, y, groups, meta = _real_tomato()
    p = ProbeData.from_arrays(X, meta["wavelengths"], y, kind="feature", m=12)
    v = RowIndependent().check(
        lambda Xa, wl: features.compute_feature_matrix(Xa, wl), p)
    assert v.ok, v.detail
    assert v.evidence["worst_abs_dev"] == 0.0       # a literal per-row loop: exact


def _real_tomato():
    from tomato_fl.domain import TomatoSpectraDomain
    return TomatoSpectraDomain().load()
