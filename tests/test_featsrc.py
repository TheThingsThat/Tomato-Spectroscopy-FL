"""Tests for the modular feature-source A/B (indices | bspline | both).

Covers the B-spline coefficient meanings/peaks helpers, the FeatureSourceDomain wiring, the
show-work prompt for a B-spline-only subset (no index leaks), and a mock round-loop smoke that
exercises the restrict_whitelist gate. Loads the real dataset (like test_bspline); no network."""
import numpy as np

from tomato_fl import bspline_features as BS
from tomato_fl import features
from tomato_fl.domain import FeatureSourceDomain
from tomato_fl.insight_prompt import build_insight_prompt
from tomato_fl.round_loop import RoundConfig, run_insight_refinement, _restrict_candidates
from tomato_fl.evaluation import confusion_metrics
from tomato_fl.insight import Insight
from tomato_fl.rules import Predicate, Rule

CORE = list(features.CORE_FEATURES)


# ---- confusion_metrics: TP/FP/TN/FN + derived rates (positive=diseased) ----------------------
def test_confusion_metrics():
    pred = np.array([1, 1, 0, 0, 1])
    true = np.array([1, 0, 0, 1, 1])          # TP=2 (idx0,4), FP=1 (idx1), TN=1 (idx2), FN=1 (idx3)
    m = confusion_metrics(pred, true)
    assert (m["tp"], m["fp"], m["tn"], m["fn"], m["n"]) == (2, 1, 1, 1, 5)
    assert m["accuracy"] == 0.6
    assert m["recall"] == round(2 / 3, 4)      # tp/(tp+fn)
    assert m["specificity"] == round(1 / 2, 4)  # tn/(tn+fp)
    assert m["precision"] == round(2 / 3, 4)   # tp/(tp+fp)
    # all-negative predictions on all-healthy truth: no positives -> recall None, specificity 1
    m2 = confusion_metrics(np.array([0, 0, 0]), np.array([0, 0, 0]))
    assert m2["recall"] is None and m2["precision"] is None and m2["specificity"] == 1.0
    # degenerate all-diseased classifier (the bspline floor): recall 1, specificity 0
    m3 = confusion_metrics(np.array([1, 1, 1, 1]), np.array([1, 1, 0, 0]))
    assert m3["recall"] == 1.0 and m3["specificity"] == 0.0 and (m3["tp"], m3["fp"]) == (2, 2)


# ---- server-side subset gate: aggregator rules citing an UNSHOWN feature are dropped -----------
def test_restrict_candidates_drops_unshown_feature_rules():
    sub = ["bspline_c0", "bspline_c1"]
    keep = Insight(rule=Rule((Predicate("bspline_c0", "<=", 1.0),), 1))          # cites shown coeff
    drop = Insight(rule=Rule((Predicate("PRI", "<=", -0.005),), 1))              # cites unshown index
    mixed = Insight(rule=Rule((Predicate("bspline_c1", ">", 0.0),
                               Predicate("CTR2", ">", 0.7)), 1))                 # one unshown -> drop
    text_only = Insight(rule=None, text="diseased leaves look stressed")         # no rule -> kept
    out = _restrict_candidates([keep, drop, mixed, text_only], sub)
    assert out == [keep, text_only]


# ---- coefficient meanings + peak-wavelength anchors -----------------------------------------
def test_coef_meanings_and_peaks():
    wl = np.linspace(400.0, 1000.0, 120)
    m = BS.bspline_coef_meanings(wl, n_basis=12)
    assert len(m) == 12
    assert all(f"bspline_c{i}" in m for i in range(12))
    assert all("peaks near" in m[f"bspline_c{i}"] for i in range(12))   # physical anchor present

    peaks = BS.bspline_peak_wavelengths(wl, n_basis=12)
    assert peaks.shape == (12,)
    assert peaks.min() >= wl.min() - 1e-6 and peaks.max() <= wl.max() + 1e-6
    assert (np.diff(peaks) >= -1e-6).all()                              # clamped basis -> ordered peaks
    assert abs(peaks[0] - wl.min()) < 1e-6 and abs(peaks[-1] - wl.max()) < 1e-6


# ---- FeatureSourceDomain: matrix carries BOTH blocks; only the subset changes ----------------
def test_featsrc_domain_matrix_and_subsets():
    dom = FeatureSourceDomain(source="both", n_basis=12)
    X, y, groups, meta = dom.load()
    F, names = dom.compute_features(X, meta)

    assert F.shape[0] == len(y)
    n_idx = len(features.FEATURE_NAMES)
    assert F.shape[1] == n_idx + 12                                     # full matrix = indices + coeffs
    assert names[:n_idx] == features.FEATURE_NAMES
    assert names[n_idx:] == [f"bspline_c{i}" for i in range(12)]
    assert np.isfinite(F).all()                                        # no NaN/inf leaks into the matrix

    # feature_subset() is the ONLY thing that varies with source (mutate the plain attr; the
    # coefficient names/meanings are source-independent, so no reload is needed).
    dom.source = "indices"
    assert dom.feature_subset() == CORE
    dom.source = "bspline"
    assert dom.feature_subset() == [f"bspline_c{i}" for i in range(12)]
    dom.source = "both"
    assert dom.feature_subset() == CORE + [f"bspline_c{i}" for i in range(12)]

    # meanings() covers every feature the 'both' subset could show
    mm = dom.meanings()
    assert all(f in mm for f in dom.feature_subset())
    assert "photochemical" in mm["PRI"] and "peaks near" in mm["bspline_c6"]


def test_featsrc_bad_source_rejected():
    try:
        FeatureSourceDomain(source="nope")
        assert False, "should have raised"
    except ValueError:
        pass


# ---- show-work prompt: B-spline-only leaks no index; 'both' keeps the PRI example -------------
def test_bspline_prompt_shows_only_coeffs():
    dom = FeatureSourceDomain(source="bspline", n_basis=12)
    X, y, groups, meta = dom.load()
    F, names = dom.compute_features(X, meta)
    feats = {n: float(F[0, j]) for j, n in enumerate(names)}
    subset = dom.feature_subset()

    p = build_insight_prompt(feats, subset, show_work=True,
                             worked_example=dom.worked_example(),
                             extra_meanings=dom.meanings())
    assert "bspline_c0" in p and "bspline_c11" in p
    assert "peaks near" in p                                            # coefficient meaning rendered
    assert "LEAF FEATURES:" in p
    for idx in CORE:                                                    # no index name leaks in
        assert idx not in p
    assert dom.worked_example() is not None                            # bspline gets a coeff example


def test_both_prompt_keeps_pri_example():
    dom = FeatureSourceDomain(source="both", n_basis=12)
    X, y, groups, meta = dom.load()
    F, names = dom.compute_features(X, meta)
    feats = {n: float(F[0, j]) for j, n in enumerate(names)}
    subset = dom.feature_subset()

    assert dom.worked_example() is None                                # -> loop keeps default PRI example
    p = build_insight_prompt(feats, subset, show_work=True,
                             worked_example=None, extra_meanings=dom.meanings())
    assert "PRI" in p and "bspline_c5" in p                            # both blocks shown
    assert "photochemical reflectance" in p                            # the default PRI worked example


# ---- round-loop smoke: the restrict_whitelist gate rejects unshown-feature rules --------------
def test_bspline_loop_whitelist_gate_mock():
    dom = FeatureSourceDomain(source="bspline", n_basis=12)
    cfg = RoundConfig(strategy="llm", mock=True, max_rounds=1, show_work=True,
                      restrict_whitelist=True, eval_examples_per_client=6, seed=0)
    res = run_insight_refinement(dom, cfg)
    assert 0.0 <= res.best_acc <= 1.0
    # every selected rule must cite ONLY the shown (B-spline) subset — the mock client emits CTR2
    # rules, which are NOT in the bspline subset and must be filtered by the whitelist gate.
    sub = set(dom.feature_subset())
    for ins in res.best_selected:
        for pred in ins.rule.predicates:
            assert pred.feature in sub
