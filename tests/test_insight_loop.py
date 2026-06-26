"""Tests for the insight-refinement architecture (mock, no network)."""
import numpy as np

from tomato_fl import expel_core, features
from tomato_fl.aggregator import select_global_insights
from tomato_fl.domain import TomatoSpectraDomain
from tomato_fl.grounding import validate_rule
from tomato_fl.insight import Insight, InsightStore
from tomato_fl.insight_prompt import parse_classification, parse_explanation, mock_client_answer
from tomato_fl.round_loop import RoundConfig, run_insight_refinement
from tomato_fl.rules import Predicate, Rule


# ---- ExpeL verbatim operators ----
def test_expel_parse_and_update_rules():
    ops = expel_core.parse_rules("ADD: rule alpha here.\nAGREE 1: rule beta here.\nADD ignored no period")
    assert ("ADD", "rule alpha here.") in ops
    rules = expel_core.update_rules([("rule beta here.", 2)], ops, list_full=False)
    d = dict(rules)
    assert d["rule beta here."] == 3        # AGREE +1
    assert d["rule alpha here."] == 2        # ADD = 2
    # removal to zero drops the rule, list stays sorted by count desc
    rules2 = expel_core.update_rules([("x.", 1)], [("REMOVE 1", "x.")], list_full=False)
    assert rules2 == []
    assert [c for _, c in expel_core.update_rules(
        [("a.", 1), ("b.", 5)], [], list_full=False)] == [5, 1]


# ---- grounding lift-margin criterion ----
def test_grounding_lift_margin():
    ds = TomatoSpectraDomain().ds
    F, names = features.compute_feature_matrix(ds.X, ds.wavelengths)
    # informative minority-direction rule: precision ~0.61 but lift > 1 -> passes
    good = Rule((Predicate("CTR2", "<=", 0.7),), 0)
    assert validate_rule(good, F, ds.y, names).passes
    # a rule predicting the rarer class on a meaningless split should not clear the margin
    bad = Rule((Predicate("CTR2", ">", -999),), 0)   # fires on everything -> precision = base
    st = validate_rule(bad, F, ds.y, names)
    assert not st.passes


# ---- parsing + whitelist ----
def test_parse_and_whitelist():
    ans = mock_client_answer({"CTR2": 0.84, "PRI": -0.002}, features.CORE_FEATURES)
    assert parse_classification(ans) == 1
    bad = "LABEL: diseased\nRULES:\n- FAKE > 1 -> diseased\n- CTR2 > 0.7 -> diseased\nWHY: x."
    rules, _ = parse_explanation(bad, features.FEATURE_NAMES)
    assert [r.predicates[0].feature for r in rules] == ["CTR2"]   # FAKE dropped


# ---- insight store ----
def test_insight_store_dedup_and_prune():
    r = Rule((Predicate("CTR2", ">", 0.7),), 1)
    s = InsightStore(cap=3)
    s.add(Insight(rule=r, source="a", support=frozenset(["A"])))
    s.add(Insight(rule=r, source="b", support=frozenset(["B"])))   # same key -> agree
    top = s.top_k(1)[0]
    assert top.count == 3 and top.support == frozenset(["A", "B"])
    s.downvote(r.key(), strength=99)
    assert len(s) == 0


# ---- minimality selection ----
def test_select_respects_cap_and_improves():
    ds = TomatoSpectraDomain().ds
    F, names = features.compute_feature_matrix(ds.X, ds.wavelengths)
    ci = [names.index(n) for n in features.CORE_FEATURES]
    Fc, y = F[:, ci], ds.y
    useful = Insight(rule=Rule((Predicate("CTR2", "<=", 0.7),), 0), count=5)
    useless = Insight(rule=Rule((Predicate("CTR2", ">", 0.7),), 1), count=5)  # = default, no gain
    sel = select_global_insights([useful, useless], Fc, y, features.CORE_FEATURES, k_cap=6)
    assert any(s is useful for s in sel)
    assert len(sel) <= 6


# ---- end-to-end loop ----
def test_loop_terminates_and_is_mock():
    dom = TomatoSpectraDomain()
    cfg = RoundConfig(strategy="hybrid", mock=True, max_rounds=3, seed=0)
    res = run_insight_refinement(dom, cfg)
    assert len(res.history) <= 3
    assert res.aggregator_calls == 0
    assert all(h["k"] <= cfg.k_cap for h in res.history)
    assert len(res.best_selected) <= cfg.k_cap


def test_loop_determinism():
    dom = TomatoSpectraDomain()
    a = run_insight_refinement(dom, RoundConfig(strategy="expel", mock=True, max_rounds=3, seed=0))
    b = run_insight_refinement(dom, RoundConfig(strategy="expel", mock=True, max_rounds=3, seed=0))
    assert a.best_acc == b.best_acc
    assert [s.key() for s in a.best_selected] == [s.key() for s in b.best_selected]


def test_all_four_strategies_run():
    dom = TomatoSpectraDomain()
    for strat in ("cluster", "hybrid", "llm", "expel"):
        res = run_insight_refinement(dom, RoundConfig(strategy=strat, mock=True, max_rounds=2, seed=0))
        assert res.aggregator_calls == 0
