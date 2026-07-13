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
    # 'WHY:' with nothing after it must not crash (live 8B sometimes truncates there)
    rules2, why2 = parse_explanation("RULES:\n- CTR2 > 0.7 -> diseased\nWHY:", features.FEATURE_NAMES)
    assert why2 == "" and [r.predicates[0].feature for r in rules2] == ["CTR2"]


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
    # federated selector: one client == pooled; default class 1 (majority diseased)
    sel = select_global_insights([useful, useless], {"c": (Fc, y)}, features.CORE_FEATURES, 1, k_cap=6)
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


def test_fed_aggregate_modes():
    from tomato_fl.federated_eval import aggregate_scalars
    assert abs(aggregate_scalars([0.9, 0.5, 0.7], [1, 1, 1], "mean") - 0.7) < 1e-9
    assert aggregate_scalars([0.9, 0.5, 0.7], [1, 1, 1], "min") == 0.5
    assert abs(aggregate_scalars([0.9, 0.5, 0.7], [1, 1, 1], "worst2") - 0.6) < 1e-9


def test_fed_accuracy_single_client_equals_pooled():
    from tomato_fl.federated_eval import fed_accuracy
    from tomato_fl.rules import RuleSet
    ds = TomatoSpectraDomain().ds
    F, names = features.compute_feature_matrix(ds.X, ds.wavelengths)
    rs = RuleSet([Rule((Predicate("CTR2", "<=", 0.7),), 0)], 1)
    assert abs(rs.accuracy(F, ds.y, names) - fed_accuracy_import(rs, F, ds.y, names)) < 1e-9


def fed_accuracy_import(rs, F, y, names):
    from tomato_fl.federated_eval import fed_accuracy
    return fed_accuracy(rs, {"c": (F, y)}, names, "mean")


def test_all_six_strategies_run():
    dom = TomatoSpectraDomain()
    for strat in ("cluster", "hybrid", "llm", "expel", "reasoningbank", "expelbank"):
        res = run_insight_refinement(dom, RoundConfig(strategy=strat, mock=True, max_rounds=2, seed=0))
        assert res.aggregator_calls == 0


def test_expelbank_hybrid():
    # ExpeLBank = ExpeL machinery + ReasoningBank corrective preambles; ExpeL itself unchanged
    from tomato_fl.aggregator import ExpeLAggregator, ExpeLBankAggregator
    base, hyb = ExpeLAggregator(), ExpeLBankAggregator()
    assert base.compare_preamble == "" and base.success_preamble == ""        # ExpeL untouched
    assert hyb.compare_preamble and "CONSISTENT" in hyb.compare_preamble       # hybrid steers
    assert hyb.source_tag == "expelbank" and hyb.name == "expelbank"
    # end-to-end mock: 0 API, deterministic, insights tagged expelbank
    dom = TomatoSpectraDomain()
    a = run_insight_refinement(dom, RoundConfig(strategy="expelbank", mock=True, max_rounds=3, seed=0))
    b = run_insight_refinement(dom, RoundConfig(strategy="expelbank", mock=True, max_rounds=3, seed=0))
    assert a.aggregator_calls == 0
    assert [s.key() for s in a.best_selected] == [s.key() for s in b.best_selected]
    assert all(s.source == "expelbank" for s in a.best_selected)


def test_reasoningbank_distillation():
    from tomato_fl.aggregator import ReasoningBankAggregator
    from tomato_fl.reasoningbank_core import parse_memory_items, system_for
    # markdown {Title/Description/Content} parser (the ReasoningBank schema)
    md = ("# Memory Item 1\n## Title T\n## Description D\n"
          "## Content insight. Decision rule: CTR2 <= 0.7 -> healthy")
    items = parse_memory_items(md)
    assert items and items[0]["title"] == "T" and "CTR2" in items[0]["content"]
    # separate success vs failure prompts, feature-whitelisted
    assert "succe" in system_for("success", ["CTR2"]).lower()
    assert "fail" in system_for("failure", ["CTR2"]).lower()
    assert "PRI" in system_for("success", ["CTR2", "PRI"])
    # end-to-end: grounded insights from success+failure records, 0 API, deterministic
    dom = TomatoSpectraDomain()
    a = run_insight_refinement(dom, RoundConfig(strategy="reasoningbank", mock=True, max_rounds=3, seed=0))
    b = run_insight_refinement(dom, RoundConfig(strategy="reasoningbank", mock=True, max_rounds=3, seed=0))
    assert a.aggregator_calls == 0 and len(a.best_selected) >= 1
    assert [s.key() for s in a.best_selected] == [s.key() for s in b.best_selected]
    assert all(s.source.startswith("reasoningbank:") for s in a.best_selected)


# ---- client prompting mode: few-shot + Auto-CoT (all mock, 0-API) ----
def test_parser_scopes_rules_to_reasoning_block():
    # a chain-of-thought reasoning preamble contains rule-like syntax that must NOT be
    # parsed as a real rule; only the rule inside the RULES: block survives.
    text = ("REASONING: I first considered CTR2 > 0.9 -> diseased, but the leaf looks fine.\n"
            "LABEL: healthy\nRULES:\n- PRI > 0 -> healthy\nWHY: PRI is positive.")
    rules, _ = parse_explanation(text, features.FEATURE_NAMES)
    assert [(r.predicates[0].feature, r.cls) for r in rules] == [("PRI", 0)]  # CTR2 reasoning excluded
    assert parse_classification(text) == 0                                     # not confused by reasoning


def _feature_matrix():
    ds = TomatoSpectraDomain().ds
    F, names = features.compute_feature_matrix(ds.X, ds.wavelengths)
    return F, names, ds.y


def test_fewshot_block_deterministic_and_bounded():
    from tomato_fl.fewshot_demos import build_fewshot_demo_block
    F, names, y = _feature_matrix()
    rows = np.arange(min(60, len(y)))
    b1 = build_fewshot_demo_block(rows, F, y, names, features.CORE_FEATURES, 4, np.random.default_rng(0))
    b2 = build_fewshot_demo_block(rows, F, y, names, features.CORE_FEATURES, 4, np.random.default_rng(0))
    assert b1 and b1 == b2                       # non-empty + deterministic
    assert b1.count("LABEL:") <= 4               # at most K exemplars
    assert "REASONING:" not in b1                # few-shot is label-only, no reasoning


def test_cot_block_mock_zero_api_and_deterministic():
    from tomato_fl.cot_demos import build_cot_demo_block
    F, names, y = _feature_matrix()
    core_idx = [names.index(n) for n in features.CORE_FEATURES]
    rows = np.arange(min(60, len(y)))
    Fc = F[np.ix_(rows, core_idx)]
    feats_by_row = [{n: float(F[i, j]) for j, n in enumerate(names)} for i in rows]

    class _Boom:                                 # any .complete call proves a live API path
        def complete(self, prompt):
            raise AssertionError("client_llm.complete called in mock mode")

    b1 = build_cot_demo_block(Fc, y[rows], feats_by_row, features.CORE_FEATURES,
                              _Boom(), 4, np.random.default_rng(0), mock=True, seed=0)
    b2 = build_cot_demo_block(Fc, y[rows], feats_by_row, features.CORE_FEATURES,
                              _Boom(), 4, np.random.default_rng(0), mock=True, seed=0)
    assert b1 == b2                              # deterministic (KMeans random_state + mock stub)
    if b1:
        assert "REASONING:" in b1 and "LABEL:" in b1


def test_prompt_baseline_unchanged():
    from tomato_fl.insight_prompt import build_insight_prompt
    feats = {"CTR2": 0.8, "PRI": -0.01}
    base = build_insight_prompt(feats, features.CORE_FEATURES)
    assert base == build_insight_prompt(feats, features.CORE_FEATURES, demo_block=None)
    assert "WORKED EXAMPLES" not in base
    withdemo = build_insight_prompt(feats, features.CORE_FEATURES, demo_block="ZZZ")
    assert "WORKED EXAMPLES" in withdemo and "ZZZ" in withdemo


def test_demo_precedence_cot_over_fewshot():
    from tomato_fl.round_loop import _build_demo_by_tray
    F, names, y = _feature_matrix()
    subset = features.CORE_FEATURES
    rows = np.concatenate([np.where(y == 1)[0][:20], np.where(y == 0)[0][:20]]).astype(int)
    train_idx = {"C": rows}

    class _Boom:
        def complete(self, prompt):
            raise AssertionError("no API in mock")

    def build(**kw):
        cfg = RoundConfig(strategy="hybrid", mock=True, seed=0, **kw)
        return _build_demo_by_tray(cfg, F, y, names, subset, train_idx, _Boom(),
                                   np.random.default_rng(0))

    both = build(fewshot=True, cot=True)["C"]
    cot = build(fewshot=False, cot=True)["C"]
    fs = build(fewshot=True, cot=False)["C"]
    assert both == cot                           # both toggles on -> CoT path taken
    assert fs and fs != cot                      # few-shot is non-empty and distinct


def test_loop_fewshot_and_cot_mock():
    dom = TomatoSpectraDomain()
    for kw in (dict(fewshot=True), dict(cot=True)):
        res = run_insight_refinement(dom, RoundConfig(strategy="hybrid", mock=True,
                                                      max_rounds=2, seed=0, **kw))
        assert res.aggregator_calls == 0         # aggregator: 0 API
        assert res.client_calls == 0             # client + demo building: 0 API in mock
        assert len(res.best_selected) <= 6


def test_cot_contract_is_reasoning_first():
    from tomato_fl.insight_prompt import build_insight_prompt
    feats = {"CTR2": 0.8, "PRI": -0.01}
    p = build_insight_prompt(feats, features.CORE_FEATURES, cot=True)
    assert "REASONING:" in p and p.index("REASONING:") < p.index("LABEL: <healthy|diseased>")
    assert "REASONING:" not in build_insight_prompt(feats, features.CORE_FEATURES)  # baseline unchanged


# ---- aggregator-side prompting (hybrid/llm): CoT synthesis + derived few-shot ----
def test_agg_fewshot_block_derives_consensus():
    from tomato_fl.aggregator import _agg_fewshot_block
    from tomato_fl.rules import Predicate, Rule
    rules = [Rule((Predicate("CTR2", ">", 0.7),), 1),
             Rule((Predicate("CTR2", ">", 0.65),), 1),
             Rule((Predicate("PRI", "<=", 0.0),), 1)]
    block = _agg_fewshot_block(rules, k=2)
    assert "Sites proposed:" in block and "Consensus:" in block and "CTR2" in block
    assert _agg_fewshot_block([], k=2) == ""            # empty-safe


def test_agg_synth_prompts_baseline_byte_identical():
    from tomato_fl.aggregator import _hybrid_synth_prompt, _llm_synth_prompt
    ml = "- CTR2 > 0.7 -> diseased\n- CTR2 > 0.65 -> diseased"
    expect_h = ("Several field sites proposed these diagnostic rules for tomato leaf "
                "disease (healthy vs diseased) from named spectral features:\n" + ml +
                "\n\nMerge them into ONE concise rule that captures their shared meaning. "
                "Cite ONLY features already used above. Respond EXACTLY:\n"
                "RULES:\n- <FEATURE> <OP> <THRESHOLD> -> <healthy|diseased>\nWHY: <one sentence>")
    assert _hybrid_synth_prompt(ml) == expect_h         # cot=False, no demos -> unchanged
    listing = "- CTR2 > 0.7 -> diseased"
    expect_l = ("Rules proposed by 4 tomato field sites (healthy vs "
                f"diseased, named spectral features):\n{listing}\n\nSynthesize at most 6 "
                "GENERAL global insights that capture the cross-site consensus. Cite ONLY "
                "features used above. Respond EXACTLY as repeated lines:\n"
                "- <FEATURE> <OP> <THRESHOLD> -> <healthy|diseased>")
    assert _llm_synth_prompt(4, listing, 6) == expect_l


def test_agg_synth_cot_and_fewshot_inject():
    from tomato_fl.aggregator import _hybrid_synth_prompt, _llm_synth_prompt
    hc = _hybrid_synth_prompt("- CTR2 > 0.7 -> diseased", cot=True, demo_block="D")
    assert "WORKED EXAMPLES" in hc and hc.index("REASONING:") < hc.index("RULES:")
    lc = _llm_synth_prompt(4, "- CTR2 > 0.7 -> diseased", 6, cot=True, demo_block="D")
    assert "WORKED EXAMPLES" in lc and lc.index("REASONING:") < lc.index("RULES:")


def test_agg_prompting_threads_into_aggregate():
    from tomato_fl.aggregator import LLMAggregator
    from tomato_fl.rules import Predicate, Rule, RuleSet
    ds = TomatoSpectraDomain().ds
    F, names = features.compute_feature_matrix(ds.X, ds.wavelengths)
    crs = {"c": RuleSet([Rule((Predicate("PRI", ">", 0.0),), 0),
                         Rule((Predicate("CTR2", "<=", 0.7),), 0)], 0)}

    class _Capture:
        prompt = None
        def complete(self, p):
            _Capture.prompt = p
            return "REASONING: PRI is cross-site consistent.\nRULES:\n- PRI > 0 -> healthy"

    LLMAggregator().aggregate(crs, {}, {"c": (F, ds.y)}, features.CORE_FEATURES, _Capture(),
                              mock=False, agg_cot=True, agg_fewshot=True)
    assert "REASONING:" in _Capture.prompt and "WORKED EXAMPLES" in _Capture.prompt


def test_loop_agg_prompting_mock():
    dom = TomatoSpectraDomain()
    for kw in (dict(agg_cot=True), dict(agg_fewshot=True)):
        res = run_insight_refinement(dom, RoundConfig(strategy="llm", mock=True, max_rounds=2, seed=0, **kw))
        assert res.aggregator_calls == 0                # mock -> agg-prompt flags trigger no API
        assert len(res.best_selected) <= 6
