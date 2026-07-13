"""Tests for the split-conformal layer (mock, no network, deterministic)."""
import numpy as np

from tomato_fl.conformal import (calibrate, conformal_report, coverage, coverage_by_class,
                                 federated_calibrate, predict_sets, prob_nonconformity_matrix,
                                 rule_nonconformity_matrix, selective_accuracy,
                                 set_size_distribution, _finite_sample_quantile)
from tomato_fl.rules import Predicate, Rule, RuleSet


# ---- RuleSet.predict_scores is consistent with predict_one (byte-stable exposure) ----
def test_predict_scores_matches_predict_one():
    rs = RuleSet([Rule((Predicate("CTR2", ">", 0.7),), 1), Rule((Predicate("PRI", "<=", 0.0),), 1),
                  Rule((Predicate("CTR2", "<=", 0.7),), 0)], default_cls=0)
    for feats in ({"CTR2": 0.8, "PRI": -0.1}, {"CTR2": 0.5, "PRI": 0.1}, {"CTR2": 0.7, "PRI": 0.0}):
        s = rs.predict_scores(feats)
        expect = rs.default_cls if s[0] == s[1] else (1 if s[1] > s[0] else 0)
        assert expect == rs.predict_one(feats)
    S = rs.predict_scores_batch(np.array([[0.8, -0.1], [0.5, 0.1]]), ["CTR2", "PRI"])
    assert S.shape == (2, 2)


# ---- nonconformity monotonicity ----
def test_nonconformity_monotonic():
    N = rule_nonconformity_matrix(np.array([[0.0, 3.0], [0.0, 1.0]]))  # both vote class 1
    assert N[0, 1] < N[1, 1]                    # more votes for 1 -> lower nonconformity of label 1
    Np = prob_nonconformity_matrix(np.array([[0.1, 0.9], [0.4, 0.6]]))
    assert Np[0, 1] < Np[1, 1] and abs(Np[0, 1] - 0.1) < 1e-9


# ---- finite-sample quantile (order statistic + small-n inf) ----
def test_finite_sample_quantile():
    s = np.arange(1, 11) / 10.0                 # n=10
    assert _finite_sample_quantile(s, 0.1) == 1.0    # k=ceil(11*.9)=10 -> 10th
    assert _finite_sample_quantile(s, 0.2) == 0.9    # k=ceil(11*.8)=9  -> 9th
    assert _finite_sample_quantile(np.array([0.1, 0.2, 0.3]), 0.1) == np.inf  # k=4 > n=3


def _synth_probs(rng, n, lo, hi):
    y = rng.integers(0, 2, n)
    p1 = np.where(y == 1, rng.uniform(lo, hi, n), rng.uniform(1 - hi, 1 - lo, n))
    return np.stack([1 - p1, p1], axis=1), y


# ---- IID coverage guarantee (>= 1-alpha on average) ----
def test_iid_coverage_guarantee():
    rng = np.random.default_rng(0)
    covs = []
    for _ in range(40):
        P, y = _synth_probs(rng, 400, 0.55, 0.99)
        N = prob_nonconformity_matrix(P)
        idx = rng.permutation(400); cal, te = idx[:200], idx[200:]
        c = calibrate(N[cal], y[cal], alpha=0.1, mondrian=False, scorer="prob")
        covs.append(coverage(predict_sets(N[te], c, False), y[te]))
    assert np.mean(covs) >= 0.9 - 0.03


# ---- THE HEADLINE: coverage collapses under a concept shift (flipped labels, same P(x)) ----
def test_coverage_collapses_on_inversion():
    rng = np.random.default_rng(1)
    P, y = _synth_probs(rng, 400, 0.7, 0.99)
    N = prob_nonconformity_matrix(P)
    idx = rng.permutation(400); cal, te = idx[:200], idx[200:]
    c = calibrate(N[cal], y[cal], alpha=0.1, mondrian=False, scorer="prob")
    sets = predict_sets(N[te], c, False)
    cov_normal = coverage(sets, y[te])          # near the 0.9 target (finite-sample noise)
    cov_inverted = coverage(sets, 1 - y[te])    # SAME P(x)/scores, flipped labels = concept shift
    assert cov_normal >= 0.80
    assert cov_inverted < 0.3                    # coverage collapses under the inversion
    assert cov_normal - cov_inverted > 0.5       # the collapse is large and unambiguous


# ---- Mondrian per-class thresholds + coverage ----
def test_mondrian_per_class():
    rng = np.random.default_rng(2)
    P, y = _synth_probs(rng, 600, 0.6, 0.95)
    N = prob_nonconformity_matrix(P)
    idx = rng.permutation(600); cal, te = idx[:300], idx[300:]
    c = calibrate(N[cal], y[cal], alpha=0.1, mondrian=True, scorer="prob")
    assert 0 in c.q_by_class and 1 in c.q_by_class
    cbc = coverage_by_class(predict_sets(N[te], c, True), y[te])
    assert cbc[0] >= 0.8 and cbc[1] >= 0.8


# ---- federated calibrate with one client == pooled ----
def test_federated_calibrate_single_client():
    rng = np.random.default_rng(3)
    P, y = _synth_probs(rng, 200, 0.6, 0.95)
    N = prob_nonconformity_matrix(P)
    pooled = calibrate(N, y, alpha=0.1, mondrian=True, scorer="prob")
    fed = federated_calibrate({"c": (N, y)}, scorer="prob", alpha=0.1, mondrian=True, mode="mean")
    assert abs(pooled.q - fed.q) < 1e-9


# ---- unlabeled report omits coverage (honest cold path) ----
def test_report_unlabeled_omits_coverage():
    rng = np.random.default_rng(4)
    P, y = _synth_probs(rng, 120, 0.6, 0.95)
    N = prob_nonconformity_matrix(P)
    rep = conformal_report(N, y, N, None, alpha=0.1)
    assert "coverage" not in rep and "q" in rep and "abstain_rate" in rep
    assert "coverage" in conformal_report(N, y, N, y, alpha=0.1)


# ---- end-to-end conformal_evaluate on the real domain: 0 API, deterministic ----
def test_conformal_evaluate_rule_zero_api_deterministic():
    from tomato_fl.domain import TomatoSpectraDomain
    from tomato_fl.round_loop import RoundConfig, run_insight_refinement
    from tomato_fl.evaluation import conformal_evaluate, _core_matrix
    dom = TomatoSpectraDomain()
    F, names, subset, Fc, y, groups, ci = _core_matrix(dom)
    res = run_insight_refinement(dom, RoundConfig(strategy="expel", mock=True, max_rounds=2, seed=0))
    default = 1 if (y == 1).mean() >= 0.5 else 0
    grs = RuleSet([i.rule for i in res.best_selected], default)
    dual = [t for t in sorted(set(groups.tolist())) if len(set(y[groups == t].tolist())) == 2]
    cv = {t: (Fc[groups == t], y[groups == t]) for t in dual[:2]}
    te = np.where(groups == dual[2])[0]
    kw = dict(ruleset=grs, subset=subset, client_vals=cv, Fc_te=Fc[te], y_te=y[te], alpha=0.1)
    rep1, rep2 = conformal_evaluate(**kw), conformal_evaluate(**kw)
    assert res.aggregator_calls == 0
    assert rep1 == rep2                                     # deterministic
    assert 0.0 <= rep1["coverage"] <= 1.0 and "hard_accuracy" in rep1
