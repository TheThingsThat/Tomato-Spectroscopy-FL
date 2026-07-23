"""Tests for the predictor slot + federated ELM (tomato_fl/agent/predictors.py).

The headline is the EXACTNESS contract: `fed_elm == pooled_elm`. It is machine-checkable
because the Gram sum is exact by construction — sum_c H_c'H_c IS the pooled H'H — so the
only federated-vs-pooled difference is float summation ORDER, amplified by cond(A+lam*I).

Two things the real data taught that synthetic data did not:
  * the METRIC must be relative to the SOLUTION NORM. Elementwise allclose(rtol=1e-9,
    atol=1e-12) demands 1e-12 absolute accuracy on coefficients that are themselves ~1e-4,
    so it calls numerically-perfect solutions failures.
  * `max|d| ~= cond * 1e-17` fits synthetic gaussians but UNDER-PREDICTS the real 28-rep by
    ~134x. cond is a diagnostic guide; `exactness_error` is the contract.
"""
import numpy as np
import pytest

from tomato_fl.agent.contracts import (BatchInvariantPrediction, Deterministic, NoLabelLeak,
                                       ProbeData, default_suite)
from tomato_fl.agent.predictors import (COND_EXACT_MAX, DEFAULT_HIDDEN, DEFAULT_LAM,
                                        elm_fit_predict, exactness_error, federates_exactly,
                                        fit_elm, fit_elm_proba)
from tomato_fl.agent.task import EvalProtocol, SpectralTask


def _data(n=200, d=12, seed=0):
    rng = np.random.default_rng(seed)
    F = rng.normal(0, 1, size=(n, d))
    y = (F[:, 0] + 0.5 * F[:, 1] + rng.normal(0, 0.4, n) > 0).astype(int)
    groups = np.array([f"C{i % 4}" for i in range(n)])
    return F, y, groups


def _clients(F, y, groups):
    cidx = {g: np.where(groups == g)[0] for g in sorted(set(groups.tolist()))}
    cl = [c for c in sorted(cidx) if len(set(y[cidx[c]].tolist())) == 2]
    return {c: cidx[c] for c in cl}, cl


# ====================================================== THE EXACTNESS CONTRACT
def test_federated_elm_equals_pooled_elm():
    """The whole reason the predictor is worth building.

    Metric is RELATIVE TO THE SOLUTION NORM — the standard criterion for a linear solve.
    Elementwise allclose(rtol=1e-9, atol=1e-12) is the wrong one: it demands 1e-12 absolute
    accuracy on coefficients that are themselves ~1e-4, and reports failure on numerically
    perfect solutions (found on the real 28-rep, not on synthetic data)."""
    F, y, groups = _data()
    tr, cl = _clients(F, y, groups)
    fed = fit_elm(F, y, tr, cl, federated=True)
    pool = fit_elm(F, y, tr, cl, federated=False)
    err = exactness_error(fed, pool)
    assert federates_exactly(fed, pool), f"relative err={err:.3g} at cond={fed.cond:.3g}"
    assert np.allclose(fed.mu, pool.mu) and np.allclose(fed.sd, pool.sd)   # round 1 too


def test_federated_elm_is_exact_on_the_REAL_28rep_cold_folds():
    """Synthetic data is not the test. This is: every real cold-LOTO fold of the 28-rep."""
    from tomato_fl.agent.task import DomainBank, SpectralTask, core_matrix
    from tomato_fl.domain import Custom28Domain

    dom = Custom28Domain()
    task = SpectralTask.from_domain(dom)
    F, names, subset, Fc, y, groups, ci = core_matrix(task, DomainBank(dom))
    for fold in EvalProtocol.cold_loto(task):
        fed = fit_elm(F, y, fold.tr, fold.clients, seed=0, federated=True)
        pool = fit_elm(F, y, fold.tr, fold.clients, seed=0, federated=False)
        err = exactness_error(fed, pool)
        assert fed.n_hidden_used < fed.n_train, "the clamp must keep H full-rank"
        assert federates_exactly(fed, pool), \
            f"held={fold.held}: relative err={err:.3g} (cond={fed.cond:.3g})"


def test_federated_and_pooled_predict_identically():
    F, y, groups = _data()
    tr, cl = _clients(F, y, groups)
    fed, pool = fit_elm(F, y, tr, cl, federated=True), fit_elm(F, y, tr, cl, federated=False)
    assert np.allclose(fed.predict_proba(F), pool.predict_proba(F), rtol=1e-9, atol=1e-12)


def test_L_is_clamped_below_n_train():
    """The guard the measurement forced: at L >= n_train, H is rank-deficient and
    `fed == pooled` dies (L=n=200 gave cond 1.0e6 -> max|d| 1.1e-11). An ELM with L >= n
    interpolates and is degenerate anyway, so clamp rather than silently ship a bad solve."""
    F, y, groups = _data(n=100)
    tr, cl = _clients(F, y, groups)
    m = fit_elm(F, y, tr, cl, n_hidden=400)                 # asked for far more than n_train
    assert m.n_hidden_used <= m.n_train // 2
    assert m.beta.shape[0] == m.n_hidden_used
    assert m.exact_ok, f"the clamp is supposed to guarantee this: cond={m.cond:.3g}"


def test_exactness_is_reported_conditionally_not_promised():
    """The plan promised exactness unconditionally. The measurement says it holds iff the
    system is well-conditioned, so the model REPORTS cond and derives exact_ok from it —
    the clamp makes the common case safe, the report catches the uncommon one."""
    F, y, groups = _data(n=120)
    tr, cl = _clients(F, y, groups)
    good = fit_elm(F, y, tr, cl, n_hidden=40, lam=1e-2)
    assert good.exact_ok and good.cond <= COND_EXACT_MAX

    from tomato_fl.agent.predictors import ELMModel
    sick = ELMModel(W=good.W, b=good.b, beta=good.beta, mu=good.mu, sd=good.sd,
                    lam=good.lam, cond=1e9, n_rounds=2, federated=True)
    assert not sick.exact_ok                                # cond drives the claim, nothing else


def test_lambda_controls_conditioning_monotonically():
    """lambda is the knob: cond(A+lam*I) falls as lam rises, and max|d| tracks it."""
    F, y, groups = _data(n=150)
    tr, cl = _clients(F, y, groups)
    conds = [fit_elm(F, y, tr, cl, n_hidden=300, lam=lam).cond
             for lam in (1e-6, 1e-4, 1e-2, 1e0)]
    assert conds == sorted(conds, reverse=True), f"cond should fall as lam rises: {conds}"


def test_measured_law_max_d_tracks_condition_number():
    """The finding that produced the clamp, pinned directly in linear algebra (fit_elm can no
    longer reach this regime, by design). The Gram sum is EXACT in R, so the federated-vs-
    pooled gap is pure float summation ORDER amplified by cond: max|d| ~= cond * 1e-17.
    Ridge does NOT rescue rank deficiency — at L>n with tiny lambda it was five orders WORSE
    than pinv, which is why the fix is the clamp and not the solver."""
    rng = np.random.default_rng(0)
    n, d = 60, 8
    X = rng.normal(0, 1, size=(n, d))
    Y = rng.normal(0, 1, size=(n, 2))
    parts = [np.arange(0, 30), np.arange(30, 60)]
    for L, lam in ((20, 1e-2), (120, 1e-9)):               # well-conditioned, then L>n & lam~0
        W, b = rng.normal(0, 1, (d, L)), rng.normal(0, 1, L)
        H = 1.0 / (1.0 + np.exp(-(X @ W + b)))
        A = sum(H[p].T @ H[p] for p in parts)              # federated Gram sum
        B = sum(H[p].T @ Y[p] for p in parts)
        M = A + lam * np.eye(L)
        d_ = float(np.max(np.abs(np.linalg.solve(M, B)
                                 - np.linalg.solve(H.T @ H + lam * np.eye(L), H.T @ Y))))
        cond = float(np.linalg.cond(M))
        assert d_ <= max(1e-13, cond * 1e-15), \
            f"L={L} lam={lam}: max|d|={d_:.3g} vs cond={cond:.3g} — the law broke"


def test_only_grams_leave_the_client():
    """Privacy claim, stated precisely: no verbatim training row is transmitted. What crosses
    the wire is (L,L) + (L,2) per client — independent of n_c. NOT 'strictly better' than
    R46: with W public and n_c <= L the Gram determines H_c up to an orthogonal factor."""
    F, y, groups = _data()
    tr, cl = _clients(F, y, groups)
    m = fit_elm(F, y, tr, cl, n_hidden=64)
    assert m.beta.shape == (64, 2)                          # payload is L-shaped, not n-shaped
    assert m.n_rounds == 2                                  # (1) moments, (2) Gram — be honest
    assert fit_elm(F, y, tr, cl, n_hidden=64, federated=False).n_rounds == 1


# ====================================================== the predictor contract
def test_elm_passes_the_predictor_suite():
    F, y, groups = _data(n=120, d=10)
    probe = ProbeData.from_arrays(F, np.linspace(400, 1000, 10), y, kind="predictor", m=16)
    r = default_suite("predictor").evaluate(elm_fit_predict, probe)
    assert r.passed, r.failed_gate


def test_elm_is_batch_invariant_by_construction():
    """fit_predict blocks y_test structurally; this blocks peeking at X_test."""
    F, y, groups = _data(n=120, d=10)
    probe = ProbeData.from_arrays(F, np.linspace(400, 1000, 10), y, kind="predictor", m=16)
    assert BatchInvariantPrediction().check(elm_fit_predict, probe).ok


def test_transductive_elm_is_rejected():
    """The variant the gate exists to catch: a score that depends on the TEST BATCH.

    (Standardizing the inputs before elm_fit_predict does NOT work as a probe — the ELM
    re-standardizes internally on X_train and undoes it. The leak has to touch the score.)"""
    def transductive(Xtr, ytr, Xte):
        base = elm_fit_predict(Xtr, ytr, Xte)
        return base - float(np.mean(base))                  # centred on the test batch's own mean

    F, y, groups = _data(n=120, d=10)
    probe = ProbeData.from_arrays(F, np.linspace(400, 1000, 10), y, kind="predictor", m=16)
    v = BatchInvariantPrediction().check(transductive, probe)
    assert not v.ok and "transductive leakage" in v.detail


def test_elm_does_not_leak_labels():
    F, y, groups = _data(n=120, d=10)
    probe = ProbeData.from_arrays(F, np.linspace(400, 1000, 10), y, kind="predictor", m=16)
    assert NoLabelLeak().check(elm_fit_predict, probe).ok


def test_elm_is_deterministic():
    F, y, groups = _data(n=120, d=10)
    probe = ProbeData.from_arrays(F, np.linspace(400, 1000, 10), y, kind="predictor", m=16)
    assert Deterministic().check(elm_fit_predict, probe).ok


# ====================================================== harness integration
def test_fit_elm_proba_matches_the_runner_contract():
    """`run_allengines_fed._proba` wants proba(Fr) -> (n, 2) that sums to 1."""
    F, y, groups = _data()
    tr, cl = _clients(F, y, groups)
    pf = fit_elm_proba(F, y, tr, cl, seed=0)
    P = pf(F[:20])
    assert P.shape == (20, 2)
    assert np.allclose(P.sum(axis=1), 1.0, atol=1e-9)


def test_single_class_training_pool_returns_none():
    F, y, groups = _data()
    tr, cl = _clients(F, y, groups)
    y0 = np.zeros_like(y)
    assert fit_elm(F, y0, tr, cl) is None                   # unfittable -> None, like fit_logistic


def test_elm_runs_through_EvalProtocol_folds():
    F, y, groups = _data()
    task = SpectralTask(X=F, wavelengths=np.linspace(400, 1000, F.shape[1]), y=y, groups=groups)
    for fold in EvalProtocol.cold_loto(task):
        pf = fit_elm_proba(F, y, fold.tr, fold.clients, seed=0)
        assert pf is not None
        assert pf(F[fold.test_idx]).shape == (len(fold.test_idx), 2)
