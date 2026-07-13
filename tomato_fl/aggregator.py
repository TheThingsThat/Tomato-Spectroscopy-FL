"""Server-side aggregators — four pluggable strategies, compared head-to-head.

All consume per-client grounded RuleSets (+ per-client classification records for
ExpeL) and return a list of grounded candidate `Insight`s for the round. The LLM
synthesis runs on the central aggregator model (NaviGator gpt-oss-120b); every
LLM-proposed/synthesized rule must pass the no-LLM grounding gate on the held-out
fold before it becomes a candidate.

  - ClusterAggregator : deterministic stance-cluster reps (no LLM).
  - HybridAggregator  : cluster, then LLM-synthesize one rule per cluster.
  - LLMAggregator     : single Mixture-of-Agents call over all client rules.
  - ExpeLAggregator   : faithful ExpeL (verbatim operators in expel_core), with
                        correct/incorrect client classifications as success/fail.

`select_global_insights` is the uniform minimality layer (greedy set-cover + drop)
applied to every strategy's candidates so the comparison is apples-to-apples.
"""

from __future__ import annotations

import random
from typing import Dict, List, Optional, Sequence

import numpy as np

from tomato_fl import expel_core
from tomato_fl import features as featmod
from tomato_fl import reasoningbank_core
from tomato_fl.federated_eval import fed_accuracy, fed_rule_stat
from tomato_fl.insight import Insight, InsightStore
from tomato_fl.insight_prompt import VERBALIZER, parse_explanation
from tomato_fl.rules import Rule, RuleSet
from tomato_fl.server_semantic import aggregate_rules_semantic


def arrow(rule: Rule) -> str:
    """Render a single-predicate rule as the canonical FEATURE OP THR -> CLASS line."""
    p = rule.predicates[0]
    return f"{p.feature} {p.op} {p.threshold:.3g} -> {VERBALIZER[rule.cls]}"


def _record_block(rec: dict, subset: Sequence[str]) -> str:
    feat_line = featmod.render_features(rec["feats"], only=list(subset))
    return (f"Features: {feat_line}\n"
            f"Predicted: {VERBALIZER.get(rec['pred'], 'unknown')} | "
            f"True: {VERBALIZER[rec['true']]} | Rule: {rec.get('rule_arrow', 'n/a')}")


def _ground(rule: Optional[Rule], client_vals, names, source, text="",
            support=frozenset(), count=2, mode="mean", **th) -> Optional[Insight]:
    """Federated grounding: clients score the rule on their own data; server sees
    only the aggregated scalars (no per-sample features leave)."""
    if rule is None:
        return None
    grounded, prec, _sup = fed_rule_stat(rule, client_vals, names, mode=mode, **th)
    if not grounded:
        return None
    return Insight(rule=rule, text=text or rule.text(), source=source,
                   support=support, count=count, grounded_acc=prec)


# ===========================================================================
class ClusterAggregator:
    name = "cluster"

    def aggregate(self, client_rulesets, client_records, client_vals, names,
                  llm=None, *, mock=False, fed_mode="mean") -> List[Insight]:
        res = aggregate_rules_semantic(list(client_rulesets.values()), names)
        out = []
        for r in res.global_ruleset.rules:
            ins = _ground(r, client_vals, names, source="cluster", mode=fed_mode)
            if ins:
                out.append(ins)
        return out


# --- aggregator-side prompting (hybrid/llm): CoT synthesis + few-shot demos derived from the
#     round's OWN site rules. Defaults reproduce the byte-identical baseline synth prompts. ---
def _agg_fewshot_block(all_rules, k: int = 2) -> str:
    """K worked 'site rules -> consensus' demos DERIVED from the round's site rules: group by
    feature, and for the most-proposed features show a median-threshold consensus exemplar."""
    from collections import Counter, defaultdict
    if not all_rules:
        return ""
    byf = defaultdict(list)
    for r in all_rules:
        byf[r.predicates[0].feature].append(r)
    demos = []
    for feat, _n in Counter(r.predicates[0].feature for r in all_rules).most_common(k):
        rs = byf[feat][:3]
        med = float(np.median([r.predicates[0].threshold for r in rs]))
        op = Counter(r.predicates[0].op for r in rs).most_common(1)[0][0]
        cls = Counter(r.cls for r in rs).most_common(1)[0][0]
        proposed = "; ".join(arrow(r) for r in rs)
        demos.append(f"Sites proposed: {proposed}\nConsensus:\n- {feat} {op} {med:.3g} -> {VERBALIZER[cls]}")
    return "\n\n".join(demos)


def _hybrid_synth_prompt(member_lines: str, cot: bool = False, demo_block: str = "") -> str:
    demo = f"WORKED EXAMPLES (site rules -> consensus):\n{demo_block}\n\n" if demo_block else ""
    head = ("Several field sites proposed these diagnostic rules for tomato leaf "
            "disease (healthy vs diseased) from named spectral features:\n" + member_lines +
            "\n\nMerge them into ONE concise rule that captures their shared meaning. "
            "Cite ONLY features already used above.")
    if cot:
        tail = (" First reason step by step about which feature is most CONSISTENT in class-"
                "direction across these sites, then respond. Respond EXACTLY:\n"
                "REASONING: <1-2 sentences>\nRULES:\n"
                "- <FEATURE> <OP> <THRESHOLD> -> <healthy|diseased>\nWHY: <one sentence>")
    else:
        tail = (" Respond EXACTLY:\nRULES:\n"
                "- <FEATURE> <OP> <THRESHOLD> -> <healthy|diseased>\nWHY: <one sentence>")
    return demo + head + tail


def _llm_synth_prompt(n_sites: int, listing: str, k: int, cot: bool = False, demo_block: str = "") -> str:
    demo = f"WORKED EXAMPLES (site rules -> consensus):\n{demo_block}\n\n" if demo_block else ""
    head = (f"Rules proposed by {n_sites} tomato field sites (healthy vs "
            f"diseased, named spectral features):\n{listing}\n\nSynthesize at most {k} "
            "GENERAL global insights that capture the cross-site consensus. Cite ONLY "
            "features used above.")
    if cot:
        tail = (" First reason step by step about which features the most sites agree on and which "
                "are CONSISTENT in class-direction, then respond. Respond EXACTLY:\n"
                "REASONING: <1-2 sentences>\nRULES:\n"
                "- <FEATURE> <OP> <THRESHOLD> -> <healthy|diseased>")
    else:
        tail = (" Respond EXACTLY as repeated lines:\n"
                "- <FEATURE> <OP> <THRESHOLD> -> <healthy|diseased>")
    return demo + head + tail


class HybridAggregator:
    name = "hybrid"

    def aggregate(self, client_rulesets, client_records, client_vals, names,
                  llm=None, *, mock=False, fed_mode="mean",
                  agg_cot=False, agg_fewshot=False, agg_fewshot_k=2) -> List[Insight]:
        res = aggregate_rules_semantic(list(client_rulesets.values()), names)
        demo_block = ""
        if agg_fewshot and not (mock or llm is None):
            demo_block = _agg_fewshot_block(
                [r for rs in client_rulesets.values() for r in rs.rules], agg_fewshot_k)
        out = []
        for ci, cluster in enumerate(res.clusters):
            member_lines = "\n".join(f"- {arrow(r)}" for r in cluster)
            if mock or llm is None:
                synth = cluster[0]                       # mock: keep a representative
            else:
                prompt = _hybrid_synth_prompt(member_lines, agg_cot, demo_block)
                parsed, why = parse_explanation(llm.complete(prompt), names)
                synth = parsed[0] if parsed else cluster[0]
            ins = _ground(synth, client_vals, names, source=f"synth:hybrid:c{ci}", mode=fed_mode)
            if ins:
                out.append(ins)
        return out


class LLMAggregator:
    name = "llm"

    def aggregate(self, client_rulesets, client_records, client_vals, names,
                  llm=None, *, mock=False, fed_mode="mean", k=6,
                  agg_cot=False, agg_fewshot=False, agg_fewshot_k=2) -> List[Insight]:
        all_rules = [r for rs in client_rulesets.values() for r in rs.rules]
        if not all_rules:
            return []
        if mock or llm is None:
            # mock MoA: pick the most frequent client rules by structural key
            by_key: Dict[str, list] = {}
            for r in all_rules:
                by_key.setdefault(r.key(), []).append(r)
            ranked = sorted(by_key.values(), key=len, reverse=True)
            cand = [grp[0] for grp in ranked[:k]]
        else:
            listing = "\n".join(f"- {arrow(r)}" for r in all_rules)
            demo_block = _agg_fewshot_block(all_rules, agg_fewshot_k) if agg_fewshot else ""
            prompt = _llm_synth_prompt(len(client_rulesets), listing, k, agg_cot, demo_block)
            cand, _ = parse_explanation(llm.complete(prompt), names)
        out = []
        for r in cand:
            ins = _ground(r, client_vals, names, source="synth:llm", mode=fed_mode)
            if ins:
                out.append(ins)
        return out


class ExpeLAggregator:
    """Faithful ExpeL: persistent (text,count) rule list updated by the verbatim
    operators in expel_core, driven by correct(success) vs incorrect(failure)
    client classifications. Stateful across rounds."""
    name = "expel"

    def __init__(self, max_num_rules: int = 20, success_chunk: int = 8,
                 compare_pairs: int = 6, seed: int = 0):
        self.rule_items: List = []            # list[(text, count)] — ExpeL's structure
        self.max_num_rules = max_num_rules
        self.success_chunk = success_chunk
        self.compare_pairs = compare_pairs
        self.rng = random.Random(seed)
        self.compare_preamble = ""            # ExpeLBank prepends ReasoningBank reasoning
        self.success_preamble = ""            # (empty here → ExpeL behaviour unchanged)
        self.source_tag = "expel"

    def _list_full(self) -> bool:
        return self.max_num_rules + 5 <= len(self.rule_items)

    def _mock_ops(self, success: List[dict], existing) -> str:
        # deterministic ADD of the most common correct client rule (arrow format)
        from collections import Counter
        arrows = Counter(r["rule_arrow"] for r in success if r.get("rule_arrow"))
        if not arrows:
            return ""
        top = arrows.most_common(1)[0][0]
        if any(top in t for t, _ in existing):
            return f"AGREE 1: {existing[0][0]}."
        return f"ADD: {top}."

    def aggregate(self, client_rulesets, client_records, client_vals, names,
                  llm=None, *, mock=False, fed_mode="mean", subset=None) -> List[Insight]:
        subset = subset or list(names)
        recs = [r for recs in client_records.values() for r in recs]
        success = [r for r in recs if r["correct"]]
        fail = [r for r in recs if not r["correct"]]

        # ---- Mode A: compare a correct vs an incorrect of the same true label ----
        pairs = []
        for f in fail:
            match = next((s for s in success if s["true"] == f["true"]), None)
            if match:
                pairs.append((match, f))
        self.rng.shuffle(pairs)
        for s, f in pairs[: self.compare_pairs]:
            prompt = self.compare_preamble + expel_core.build_compare_prompt(
                self.rule_items, _record_block(s, subset), _record_block(f, subset), self._list_full())
            out = self._mock_ops([s], self.rule_items) if (mock or llm is None) else llm.complete(prompt)
            self.rule_items = expel_core.update_rules(
                self.rule_items, expel_core.parse_rules(out), list_full=self._list_full())

        # ---- Mode B: batch correct classifications ----
        self.rng.shuffle(success)
        for i in range(0, len(success), self.success_chunk):
            chunk = success[i: i + self.success_chunk]
            block = "\n\n".join(_record_block(r, subset) for r in chunk)
            prompt = self.success_preamble + expel_core.build_all_success_prompt(
                self.rule_items, block, self._list_full())
            out = self._mock_ops(chunk, self.rule_items) if (mock or llm is None) else llm.complete(prompt)
            self.rule_items = expel_core.update_rules(
                self.rule_items, expel_core.parse_rules(out), list_full=self._list_full())

        # ---- convert ExpeL (text,count) -> grounded Insights ----
        out_ins = []
        for text, count in self.rule_items:
            parsed, _ = parse_explanation(text, names)
            if not parsed:
                continue
            ins = _ground(parsed[0], client_vals, names, source=self.source_tag, text=text,
                          count=count, mode=fed_mode)
            if ins:
                out_ins.append(ins)
        return out_ins


class ReasoningBankAggregator:
    """ReasoningBank-style memory distillation (arXiv:2509.25140; vendored prompts in
    reasoningbank_core), adapted to federated rule synthesis. Distills grounded Insights
    SEPARATELY from CORRECT (success) and INCORRECT (failure) client classifications — the
    failure pass yields corrective/guardrail rules, which is the paper's headline advantage
    over success-only memory (AWM/Synapse). Our `correct` flag IS the ground-truth success
    signal (no LLM-judge needed). Stateless across rounds; constructed per run for determinism."""
    name = "reasoningbank"

    def __init__(self, max_examples: int = 10, seed: int = 0):
        self.max_examples = max_examples
        self.rng = random.Random(seed)

    def _mock_items(self, records, kind: str, n: int = 2) -> str:
        from collections import Counter
        arrows = [a for a, _ in Counter(
            r["rule_arrow"] for r in records
            if r.get("rule_arrow") and r["rule_arrow"] != "n/a").most_common(n)]
        if not arrows:
            return ""
        tag = "validated" if kind == "success" else "corrective"
        return "\n\n".join(
            f"# Memory Item {i}\n## Title {tag} spectral rule {i}\n"
            f"## Description {tag} diagnostic from {kind} cases.\n"
            f"## Content A {tag} insight. Decision rule: {arrow}"
            for i, arrow in enumerate(arrows, 1))

    def aggregate(self, client_rulesets, client_records, client_vals, names,
                  llm=None, *, mock=False, fed_mode="mean", subset=None) -> List[Insight]:
        subset = subset or list(names)
        recs = [r for recs in client_records.values() for r in recs]
        success = [r for r in recs if r["correct"]]
        fail = [r for r in recs if not r["correct"]]
        out: List[Insight] = []
        for kind, group in (("success", success), ("failure", fail)):
            if not group:
                continue
            g = list(group)
            self.rng.shuffle(g)
            block = "\n\n".join(_record_block(r, subset) for r in g[: self.max_examples])
            signal = "CORRECT" if kind == "success" else "INCORRECT"
            traj = f"## Classified leaves (Correctness Signal: {signal})\n{block}\n\n## Updated Memory"
            if mock or llm is None:
                # mock: the failure pass leans on validated success rules as the corrective signal
                text = self._mock_items(success if kind == "failure" else g, kind)
            else:
                text = llm.complete(reasoningbank_core.system_for(kind, subset) + "\n\n" + traj)
            for it in reasoningbank_core.parse_memory_items(text):
                parsed, _ = parse_explanation(it["content"], names)
                if not parsed:
                    continue
                label = f"{it['title']} — {it['description']}".strip(" —") or parsed[0].text()
                ins = _ground(parsed[0], client_vals, names, source=f"reasoningbank:{kind}",
                              text=label, mode=fed_mode)
                if ins:
                    out.append(ins)
        return out


# --- ExpeL x ReasoningBank hybrid ---------------------------------------------------------
_EXPELBANK_COMPARE_PREAMBLE = (
    "Think like a diagnostician before editing the rules. You are shown a leaf the agent "
    "classified CORRECTLY and a similar one it got WRONG. First reflect WHY the rule failed on "
    "the incorrect leaf — often a feature points the WRONG way for that leaf/site. Prefer a "
    "corrective rule built on a MORE RELIABLE feature whose class-direction is CONSISTENT across "
    "sites, rather than re-asserting the feature that just failed. Then apply your changes using "
    "the rule operations specified below.\n\n")
_EXPELBANK_SUCCESS_PREAMBLE = (
    "Extract VALIDATED, transferable diagnostic strategies that should generalize to OTHER field "
    "sites; prefer features whose class-direction is consistent across sites. Then apply your "
    "changes using the rule operations specified below.\n\n")


class ExpeLBankAggregator(ExpeLAggregator):
    """Hybrid (ExpeL x ReasoningBank): keeps ExpeL's contrastive success-vs-failure pairing and
    its persistent count-based ADD/AGREE/EDIT/REMOVE store (the curation ReasoningBank lacks),
    but prepends ReasoningBank's success+failure CORRECTIVE-distillation reasoning to the prompts
    — steering the contrast toward a more reliable, cross-site-CONSISTENT feature (the move that
    surfaces PRI). expel_core stays byte-identical; only the preambles + source tag differ."""
    name = "expelbank"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.compare_preamble = _EXPELBANK_COMPARE_PREAMBLE
        self.success_preamble = _EXPELBANK_SUCCESS_PREAMBLE
        self.source_tag = "expelbank"


AGGREGATORS = {a.name: a for a in [ClusterAggregator(), HybridAggregator(), LLMAggregator()]}
# ExpeL / ExpeLBank / ReasoningBank are constructed per run in the loop (stateful), not shared.

_AGG_CLASSES = {ClusterAggregator.name: ClusterAggregator,
                HybridAggregator.name: HybridAggregator,
                LLMAggregator.name: LLMAggregator}


def make_aggregator(strategy: str, seed: int = 0):
    """Fresh aggregator instance for `strategy`. Used by the regime-conditional path,
    which needs an INDEPENDENT instance per regime (ExpeL is stateful — one rule list
    per regime; the stateless others get fresh instances too for symmetry)."""
    if strategy == "expel":
        return ExpeLAggregator(seed=seed)
    if strategy == "expelbank":
        return ExpeLBankAggregator(seed=seed)
    if strategy == "reasoningbank":
        return ReasoningBankAggregator(seed=seed)
    return _AGG_CLASSES[strategy]()


# ===========================================================================
def select_global_insights(insights: Sequence[Insight], client_vals, names, default_cls,
                           k_cap: int = 6, eps: float = 0.005, mode: str = "mean") -> List[Insight]:
    """Greedy set-cover on FEDERATED held-out accuracy + a drop pass. Operationalizes
    'more is not better': add an insight only if it measurably improves the grounded
    RuleSet's federated accuracy (each client scores on its own data; server aggregates
    the scalars); then drop any that aren't pulling weight."""
    cand = [i for i in insights if i.rule is not None]

    def acc(sel):
        return fed_accuracy(RuleSet([s.rule for s in sel], default_cls), client_vals, names, mode)

    selected: List[Insight] = []
    base = acc(selected)
    while len(selected) < k_cap:
        best, best_acc = None, base
        for c in cand:
            if c in selected:
                continue
            a = acc(selected + [c])
            if a > best_acc + 1e-12:
                best, best_acc = c, a
        if best is None or best_acc - base < eps:
            break
        selected.append(best)
        base = best_acc
    # drop pass: remove any insight whose removal doesn't hurt
    changed = True
    while changed:
        changed = False
        for s in list(selected):
            if acc([x for x in selected if x is not s]) >= acc(selected) - 1e-12 and len(selected) > 0:
                selected.remove(s)
                changed = True
                break
    return selected
