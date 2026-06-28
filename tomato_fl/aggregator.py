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


class HybridAggregator:
    name = "hybrid"

    def aggregate(self, client_rulesets, client_records, client_vals, names,
                  llm=None, *, mock=False, fed_mode="mean") -> List[Insight]:
        res = aggregate_rules_semantic(list(client_rulesets.values()), names)
        out = []
        for ci, cluster in enumerate(res.clusters):
            member_lines = "\n".join(f"- {arrow(r)}" for r in cluster)
            if mock or llm is None:
                synth = cluster[0]                       # mock: keep a representative
            else:
                prompt = (
                    "Several field sites proposed these diagnostic rules for tomato leaf "
                    "disease (healthy vs diseased) from named spectral features:\n"
                    f"{member_lines}\n\nMerge them into ONE concise rule that captures their "
                    "shared meaning. Cite ONLY features already used above. Respond EXACTLY:\n"
                    "RULES:\n- <FEATURE> <OP> <THRESHOLD> -> <healthy|diseased>\nWHY: <one sentence>")
                parsed, why = parse_explanation(llm.complete(prompt), names)
                synth = parsed[0] if parsed else cluster[0]
            ins = _ground(synth, client_vals, names, source=f"synth:hybrid:c{ci}", mode=fed_mode)
            if ins:
                out.append(ins)
        return out


class LLMAggregator:
    name = "llm"

    def aggregate(self, client_rulesets, client_records, client_vals, names,
                  llm=None, *, mock=False, fed_mode="mean", k=6) -> List[Insight]:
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
            prompt = (
                f"Rules proposed by {len(client_rulesets)} tomato field sites (healthy vs "
                f"diseased, named spectral features):\n{listing}\n\nSynthesize at most {k} "
                "GENERAL global insights that capture the cross-site consensus. Cite ONLY "
                "features used above. Respond EXACTLY as repeated lines:\n"
                "- <FEATURE> <OP> <THRESHOLD> -> <healthy|diseased>")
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
            prompt = expel_core.build_compare_prompt(
                self.rule_items, _record_block(s, subset), _record_block(f, subset), self._list_full())
            out = self._mock_ops([s], self.rule_items) if (mock or llm is None) else llm.complete(prompt)
            self.rule_items = expel_core.update_rules(
                self.rule_items, expel_core.parse_rules(out), list_full=self._list_full())

        # ---- Mode B: batch correct classifications ----
        self.rng.shuffle(success)
        for i in range(0, len(success), self.success_chunk):
            chunk = success[i: i + self.success_chunk]
            block = "\n\n".join(_record_block(r, subset) for r in chunk)
            prompt = expel_core.build_all_success_prompt(self.rule_items, block, self._list_full())
            out = self._mock_ops(chunk, self.rule_items) if (mock or llm is None) else llm.complete(prompt)
            self.rule_items = expel_core.update_rules(
                self.rule_items, expel_core.parse_rules(out), list_full=self._list_full())

        # ---- convert ExpeL (text,count) -> grounded Insights ----
        out_ins = []
        for text, count in self.rule_items:
            parsed, _ = parse_explanation(text, names)
            if not parsed:
                continue
            ins = _ground(parsed[0], client_vals, names, source="expel", text=text,
                          count=count, mode=fed_mode)
            if ins:
                out_ins.append(ins)
        return out_ins


AGGREGATORS = {a.name: a for a in [ClusterAggregator(), HybridAggregator(), LLMAggregator()]}
# ExpeL is stateful → constructed per run in the loop, not shared here.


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
