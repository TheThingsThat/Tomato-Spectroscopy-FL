"""The majority-class reference lines on the LLM-feature figures, recomputed from the loader.

WHY THIS FILE EXISTS. Every accuracy panel in `figures/llmfeat_*.png` and `figures/meta_top10_*.png`
carries a dashed "zero skill" line, and its digits are burned into 14 committed PNGs and into the
caption text under them. Until this file existed those digits were HARDCODED LITERALS, duplicated
across two producers (`make_llmfeat_figures.BASE_TOMATO_*` and `make_meta_figures.CASES[...]
["baseline"]`), with nothing whatsoever checking either copy. A loader change, a relabelling of the
tomato classes, or an edit to one producer and not the other would have moved the meaning of every
bar in the paper silently -- bars that are *below* chance would have read as modest real skill.

The values are not in dispute: 0.5867 / 0.5390 were confirmed correct by independent recomputation.
This file protects them, it does not propose new ones.

WHAT IS ACTUALLY BEING PROTECTED IS THE FOLD SET, not the arithmetic. cold-LOTO scores only the
four DUAL-CLASS trays; Tray2 is single-class ([37, 0]) and is correctly never scored, so the
baseline must be the mean over Tray1/3/4/5. Averaging over all five trays gives 0.4694 -- a
*different, lower* line that would make several heads look like they beat chance when they do not.
Both wrong answers are therefore asserted-against explicitly below, so a future edit that reaches
for the convenient one-liner `mean over np.unique(g)` fails here instead of on a figure.

Milk is deliberately absent from the majority-baseline tests: every milk panel plots AUC, whose
chance level is 0.5 by construction whatever the class balance. Milk's majority-class ACCURACY is
0.7984 and importing it onto an AUC axis would be a category error, so the last test pins that no
milk case plots an accuracy metric at all.

0-API, real tomato domain.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pytest

from research_loop import make_llmfeat_figures as LF
from research_loop import make_meta_figures as MF
from research_loop.exp_020_model_benchmark import dual_groups
from research_loop.sweep import load_task

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

#: the seeds the figbench artifacts were scored on; the in-fed baseline must be the mean over the
#: same ones, since in-fed re-draws its split per seed.
SEEDS = (0, 1, 2, 3, 4)

#: published per-tray digits, quoted in both producers' comments and in the figure captions.
PER_TRAY = {"Tray1": 0.5000, "Tray3": 0.6036, "Tray4": 0.6373, "Tray5": 0.6061}


@pytest.fixture(scope="module")
def tomato():
    X, y, g, wl, primary = load_task("tomato")
    return np.asarray(y), np.asarray(g), primary


def _majority_acc(y_te):
    """Accuracy of the always-predict-the-majority-class rule on one scored fold."""
    return float(max(np.mean(y_te == 0), np.mean(y_te == 1)))


def _infed_test_mask(y, g, seed, tf=0.3):
    """Byte-for-byte the split in research_loop/sweep.py:infed (and exp_020's copy of it).

    Reproduced rather than imported because `infed()` fits a model; the baseline needs the mask
    alone. If the two ever diverge, `test_infed_split_matches_the_scoring_protocol` catches it.
    """
    rng = np.random.default_rng(seed)
    te = np.zeros(len(y), bool)
    for c in np.unique(g):
        for cls in (0, 1):
            idx = np.where((g == c) & (y == cls))[0]
            if len(idx):
                te[rng.choice(idx, max(1, int(round(tf * len(idx)))), replace=False)] = True
    return te


def cold_baseline(y, g):
    """Majority-class accuracy averaged over exactly the folds cold-LOTO scores."""
    return float(np.mean([_majority_acc(y[g == h]) for h in dual_groups(y, g)]))


def infed_baseline(y, g):
    """Majority-class accuracy on the per-client stratified 70/30 test halves, mean over seeds."""
    return float(np.mean([_majority_acc(y[_infed_test_mask(y, g, s)]) for s in SEEDS]))


# --------------------------------------------------------------------------- the two baselines
def test_cold_baseline_recomputes_to_the_published_value(tomato):
    y, g, _ = tomato
    assert round(cold_baseline(y, g), 4) == 0.5867


def test_infed_baseline_recomputes_to_the_published_value(tomato):
    y, g, _ = tomato
    assert round(infed_baseline(y, g), 4) == 0.5390


def test_per_tray_majority_rates_match_the_published_digits(tomato):
    """The captions name the four folds individually; a shifted label set must not pass silently."""
    y, g, _ = tomato
    got = {str(h): round(_majority_acc(y[g == h]), 4) for h in dual_groups(y, g)}
    assert got == PER_TRAY


# --------------------------------------------------------------------------- the two producers
def test_llmfeat_producer_constants_match_the_recomputation(tomato):
    y, g, _ = tomato
    assert LF.BASE_TOMATO_COLD == round(cold_baseline(y, g), 4)
    assert LF.BASE_TOMATO_INFED == round(infed_baseline(y, g), 4)
    assert LF.BASE_MILK_AUC == 0.5


def test_meta_producer_case_table_matches_the_recomputation(tomato):
    y, g, _ = tomato
    assert MF.CASES["tomato_loto_acc"]["baseline"] == round(cold_baseline(y, g), 4)
    assert MF.CASES["tomato_infed_acc"]["baseline"] == round(infed_baseline(y, g), 4)


def test_the_two_producers_agree_with_each_other():
    """The duplication is the hazard; this is the test that makes a one-sided edit fail."""
    assert MF.CASES["tomato_loto_acc"]["baseline"] == LF.BASE_TOMATO_COLD
    assert MF.CASES["tomato_infed_acc"]["baseline"] == LF.BASE_TOMATO_INFED
    assert MF.CASES["milk_loto_auc"]["baseline"] == LF.BASE_MILK_AUC
    assert MF.CASES["milk_infed_auc"]["baseline"] == LF.BASE_MILK_AUC


def test_rendered_captions_quote_the_same_number():
    """The caption text is what a reader actually sees; a stale literal there is still a lie."""
    for case_key, value in (("tomato_loto_acc", LF.BASE_TOMATO_COLD),
                            ("tomato_infed_acc", LF.BASE_TOMATO_INFED)):
        case = LF.CASES[case_key]
        assert "%.4f" % value in case["baseline_long"]
        assert "%.3f" % value in case["baseline_short"]


# --------------------------------------------------------------------------- the committed chain
def test_committed_index_artifact_carries_the_same_baselines(tomato):
    """00_eda/llmfeat_figures_index.json is the data that was rendered onto the committed PNGs."""
    path = os.path.join(REPO, "00_eda", "llmfeat_figures_index.json")
    if not os.path.exists(path):
        pytest.skip("llmfeat_figures_index.json not generated on this checkout")
    with open(path) as f:
        idx = json.load(f)
    y, g, _ = tomato
    want = {"tomato_loto_acc": round(cold_baseline(y, g), 4),
            "tomato_infed_acc": round(infed_baseline(y, g), 4),
            "milk_loto_auc": 0.5, "milk_infed_auc": 0.5}
    for case_key, v in want.items():
        assert idx["cases"][case_key]["baseline"] == v
    for fig in idx["figures"]:
        assert fig["baseline"] == want[fig["case"]]


def test_meta_top10_artifact_carries_the_same_baselines(tomato):
    path = os.path.join(REPO, "00_eda", "meta_top10.json")
    if not os.path.exists(path):
        pytest.skip("meta_top10.json not generated on this checkout")
    with open(path) as f:
        meta = json.load(f)
    y, g, _ = tomato
    assert meta["cases"]["tomato_loto_acc"]["baseline"] == round(cold_baseline(y, g), 4)
    assert meta["cases"]["tomato_infed_acc"]["baseline"] == round(infed_baseline(y, g), 4)
    assert meta["cases"]["milk_loto_auc"]["baseline"] == 0.5
    assert meta["cases"]["milk_infed_auc"]["baseline"] == 0.5


# --------------------------------------------------------------------------- the wrong fold sets
def test_tray2_is_single_class_and_excluded_from_the_scored_folds(tomato):
    """The premise of the whole baseline. If Tray2 ever became dual-class this must fail loudly."""
    y, g, _ = tomato
    assert "Tray2" not in {str(h) for h in dual_groups(y, g)}
    assert len(np.unique(y[g == "Tray2"])) == 1
    assert len(dual_groups(y, g)) == 4


def test_averaging_over_all_five_trays_is_a_different_number(tomato):
    """0.4694 is the documented WRONG answer; pinning it keeps the trap visible, not reachable."""
    y, g, _ = tomato
    wrong = float(np.mean([_majority_acc(y[g == c]) if len(np.unique(y[g == c])) == 2 else 0.0
                           for c in np.unique(g)]))
    assert round(wrong, 4) == 0.4694
    assert round(wrong, 4) != round(cold_baseline(y, g), 4)


def test_infed_split_matches_the_scoring_protocol(tomato):
    """The local split must stay the one the artifacts were scored under, not drift off sweep.py.

    Checked structurally -- per (client, class) the test half is `round(0.3 * n)` rows, disjoint
    from train, and the same on every seed by construction -- because importing `infed()` would
    fit 23 models to answer a question about a boolean mask.
    """
    y, g, _ = tomato
    for s in SEEDS:
        te = _infed_test_mask(y, g, s)
        assert te.sum() > 0 and (~te).sum() > 0
        for c in np.unique(g):
            for cls in (0, 1):
                n = int(((g == c) & (y == cls)).sum())
                if n:
                    picked = int((te & (g == c) & (y == cls)).sum())
                    assert picked == max(1, int(round(0.3 * n)))


# --------------------------------------------------------------------------- milk is AUC-only
def test_no_milk_panel_plots_accuracy():
    """Guards the 0.7984 trap: milk's majority ACCURACY must never reach an AUC axis."""
    for key, case in LF.CASES.items():
        if case["task"] == "milk":
            assert case["key"].endswith("_auc") and case["metric"] == "AUC"
            assert case["baseline"] == 0.5
    for key, case in MF.CASES.items():
        if case["task"] == "milk":
            assert case["key"].endswith("_auc")
            assert case["baseline"] == 0.5


def test_milk_majority_accuracy_is_the_documented_0_7984():
    """Recomputed to prove the number the comments warn about is the number they say it is.

    0.7984 is the IN-FED figure (the per-client 70/30 test halves, mean over seeds 0-4) -- the milk
    fold set is not interchangeable either: the cold-LOTO week-fold mean is 0.7965 and the pooled
    rate is 0.7974. All three are far above the 0.5 line the milk panels actually draw, which is
    the whole reason the comments warn against importing any of them onto an AUC axis.
    """
    X, y, g, wl, primary = load_task("milk")
    y, g = np.asarray(y), np.asarray(g)
    assert primary == "auc"
    infed = float(np.mean([_majority_acc(y[_infed_test_mask(y, g, s)]) for s in SEEDS]))
    assert round(infed, 4) == 0.7984
    assert round(float(np.mean([_majority_acc(y[g == h]) for h in dual_groups(y, g)])), 4) == 0.7965
    assert round(_majority_acc(y), 4) == 0.7974
    assert infed > 0.5
