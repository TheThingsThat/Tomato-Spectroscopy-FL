"""Tests for the SHOW-YOUR-WORK client prompt mode (deterministic, no network)."""
from tomato_fl import features
from tomato_fl.insight_prompt import build_insight_prompt, parse_classification, parse_explanation

_FEATS = {f: 0.5 for f in features.CORE_FEATURES}
_FEATS.update({"CTR2": 0.75, "PRI": -0.008})


def test_show_work_prompt_contains_formulas_worked_example_and_contract():
    p = build_insight_prompt(_FEATS, features.CORE_FEATURES, show_work=True)
    assert "WHAT EACH FEATURE IS" in p
    assert "CTR2 = R695/R760" in p                 # the actual feature formula is injected
    assert "PRI = (R531-R570)/(R531+R570)" in p
    assert "WORKED CALCULATION EXAMPLE" in p        # the made-up worked calc, now on PRI (transfer-safe)
    assert "PRI = -0.012" in p and "-0.012 < -0.005" in p
    assert "SHOW YOUR WORK" in p and "CALCULATION:" in p


def test_baseline_prompt_byte_unchanged():
    # show_work defaults False -> baseline must be identical to the format-example prompt (no CALCULATION)
    base = build_insight_prompt(_FEATS, features.CORE_FEATURES)
    assert base == build_insight_prompt(_FEATS, features.CORE_FEATURES, show_work=False)
    assert "CALCULATION:" not in base and "WHAT EACH FEATURE IS" not in base
    assert "EXAMPLE OF THE REQUIRED OUTPUT FORMAT" in base


def test_parsers_handle_calculation_block():
    # a show_work-style answer: the CALCULATION preamble must NOT corrupt label/rule parsing
    resp = ("CALCULATION:\n- CTR2 = 0.75 (R695/R760); threshold 0.70; 0.75 > 0.70 => diseased\n"
            "LABEL: diseased\nRULES:\n- CTR2 > 0.7 -> diseased\nWHY: CTR2 exceeds threshold.")
    assert parse_classification(resp) == 1
    rules, _why = parse_explanation(resp, features.CORE_FEATURES)
    assert [r.text() for r in rules] == ["IF CTR2 > 0.7 THEN diseased"]


# --- multi-block show_work output (one CALCULATION/LABEL/RULES block PER feature): the weak
#     client mimics the multi-anchor worked example. Parsers must aggregate, not take the last. ---
_MULTIBLOCK = (
    "CALCULATION:\n- nir_ratio_930_860 = 0.236 (R930/R860); threshold 0.247; 0.236 < 0.247 => diseased\n"
    "LABEL: diseased\nRULES:\n- nir_ratio_930_860 < 0.247 -> diseased\nWHY: below threshold.\n\n"
    "CALCULATION:\n- nir_ratio_950_800 = 0.139 (R950/R800); threshold 0.143; 0.139 < 0.143 => diseased\n"
    "LABEL: diseased\nRULES:\n- nir_ratio_950_800 < 0.143 -> diseased\nWHY: below threshold.\n\n"
    "CALCULATION:\n- WBI = 3.91 (R900/R970); threshold 3.66; 3.91 > 3.66 => healthy\n"
    "LABEL: healthy\nRULES:\n- WBI > 3.66 -> healthy\nWHY: above threshold.")


def test_majority_label_vote_over_multi_block():
    # 2 diseased + 1 healthy LABEL blocks -> majority diseased (old 'last-label wins' gave healthy)
    assert parse_classification(_MULTIBLOCK) == 1


def test_all_rules_blocks_extracted():
    feats = ["nir_ratio_930_860", "nir_ratio_950_800", "WBI"]
    rules, _why = parse_explanation(_MULTIBLOCK, feats)
    got = " ; ".join(r.text() for r in rules)
    assert len(rules) == 3                              # every anchor's rule, not just the last (WBI)
    assert "nir_ratio_930_860" in got and "nir_ratio_950_800" in got and "WBI" in got


def test_single_label_still_majority_of_one():
    resp = "CALCULATION:\n- PRI = -0.01 (...); threshold -0.005; -0.01 < -0.005 => diseased\n" \
           "LABEL: diseased\nRULES:\n- PRI <= -0.005 -> diseased\nWHY: below threshold."
    assert parse_classification(resp) == 1              # unchanged for the intended single-block form
