"""Phase A3 — permutation null / BH-FDR / ACAT / nested-CV (guardrail G3)."""

from __future__ import annotations

import numpy as np

from tomato_fl.discovery import stats as st


def _data(n=200, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.5).astype(int)
    groups = np.array(["c%d" % (i % 4) for i in range(n)])
    return y, groups, rng


def test_permutation_pvalue_small_for_real_signal():
    y, groups, rng = _data()
    signal = y + 0.3 * rng.standard_normal(y.size)          # strongly predictive
    p, obs = st.permutation_pvalue(signal, y, groups, n_perm=1000, seed=1)
    assert obs > 0.3 and p < 0.01


def test_permutation_pvalue_uniform_under_null():
    """A feature independent of y is significant at ~alpha, not systematically."""
    y, groups, rng = _data(n=160, seed=2)
    sig = 0
    M = 60
    for j in range(M):
        noise = rng.standard_normal(y.size)                 # independent of y
        p, _ = st.permutation_pvalue(noise, y, groups, n_perm=500, seed=100 + j)
        sig += int(p < 0.05)
    assert sig / M < 0.20, f"false-positive rate {sig/M:.2f} too high for a valid null"


def test_benjamini_hochberg_matches_hand_computation():
    p = [0.001, 0.01, 0.02, 0.5, 0.9]
    q, rej = st.benjamini_hochberg(p, alpha=0.05)
    assert np.isclose(q[0], 0.005) and np.isclose(q[1], 0.025)
    assert int(rej.sum()) == 3 and list(rej) == [True, True, True, False, False]
    # monotone and bounded
    assert np.all(np.diff(q[np.argsort(p)]) >= -1e-12)
    assert np.all((q >= 0) & (q <= 1))


def test_acat_is_robust_to_one_inverting_client():
    strong = st.acat_combine([0.001, 0.002, 0.003, 0.99])   # 3 clients agree, 1 inverts
    weak = st.acat_combine([0.5, 0.6, 0.7, 0.99])
    assert strong < 0.05 < weak
    assert st.acat_combine([1.0, 1.0, 1.0]) >= 0.5


def test_nested_cv_auc_is_leakage_clean():
    rng = np.random.default_rng(3)
    n = 240
    y = (rng.random(n) < 0.5).astype(int)
    groups = np.array(["g%d" % (i % 4) for i in range(n)])
    predictive = y + 0.4 * rng.standard_normal(n)
    noise = rng.standard_normal(n)
    assert st.nested_cv_auc(predictive, y, groups) > 0.85
    assert 0.4 < st.nested_cv_auc(noise, y, groups) < 0.6   # noise ~ chance, no leak
    # shuffling labels destroys the transfer signal
    yshuf = rng.permutation(y)
    assert 0.4 < st.nested_cv_auc(predictive, yshuf, groups) < 0.6


def test_marginal_transfer_auc_rewards_complementary_signal():
    """#1: a feature carrying INDEPENDENT cross-site signal adds positive marginal AUC over a base;
    a copy of the base adds ~0; a pure-noise feature adds <= ~0. Leakage-clean LOGO."""
    rng = np.random.default_rng(7)
    n = 320
    y = (rng.random(n) < 0.5).astype(int)
    groups = np.array(["g%d" % (i % 4) for i in range(n)])
    base = (y + 0.6 * rng.standard_normal(n))[:, None]          # a decent base feature
    complementary = y + 0.6 * rng.standard_normal(n)            # independent extra signal on y
    noise = rng.standard_normal(n)                              # unrelated to y
    add_comp = st.marginal_transfer_auc(complementary, base, y, groups)
    add_copy = st.marginal_transfer_auc(base[:, 0], base, y, groups)
    add_noise = st.marginal_transfer_auc(noise, base, y, groups)
    assert add_comp > 0.02, add_comp                            # genuinely adds transfer AUC
    assert add_noise < 0.02                                     # noise does not help
    assert add_comp > add_copy                                  # a redundant copy adds ~nothing


def test_marginal_transfer_auc_empty_base_is_single_feature_transfer():
    rng = np.random.default_rng(8)
    n = 200
    y = (rng.random(n) < 0.5).astype(int)
    groups = np.array(["g%d" % (i % 4) for i in range(n)])
    predictive = y + 0.4 * rng.standard_normal(n)
    empty = np.zeros((n, 0))
    # with an empty base, marginal = standardized-logistic single-feature transfer AUC - 0.5 > 0
    assert st.marginal_transfer_auc(predictive, empty, y, groups) > 0.2


def test_per_client_then_acat_pipeline():
    rng = np.random.default_rng(4)
    n = 200
    y = (rng.random(n) < 0.5).astype(int)
    groups = np.array(["c%d" % (i % 4) for i in range(n)])
    signal = y + 0.3 * rng.standard_normal(n)
    pcs = st.per_client_pvalues(signal, y, groups, n_perm=400, seed=0)
    assert set(pcs) == {"c0", "c1", "c2", "c3"}
    assert st.acat_combine(list(pcs.values())) < 0.05


def test_acat_and_perclient_ignore_single_class_client():
    """Review fix M1: a single-class client must NOT inject p=1.0 and pin ACAT to 1.0."""
    rng = np.random.default_rng(5)
    n = 160
    y = (rng.random(n) < 0.5).astype(int)
    groups = np.array(["c%d" % (i % 4) for i in range(n)])
    y[groups == "c3"] = 1                                   # make c3 single-class (all diseased)
    signal = y + 0.3 * rng.standard_normal(n)
    pcs = st.per_client_pvalues(signal, y, groups, n_perm=400, seed=0)
    assert "c3" not in pcs and set(pcs) == {"c0", "c1", "c2"}
    assert st.acat_combine(list(pcs.values())) < 0.05        # not pinned to 1.0
    assert st.acat_combine([0.001, 0.002, 0.003, 1.0]) < 0.05  # a degenerate 1.0 is dropped
