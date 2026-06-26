"""Server-side rule aggregation -- synthesize a global RuleSet from clients' rules.

This is the spectroscopy analogue of FedDTPT's Algorithm 2 (server token
clustering). v0 here is a faithful, EMBEDDING-FREE consensus that already runs:
  * group client rules by structural key (feature+op sequence -> class),
  * support = number of distinct clients proposing that key,
  * reconcile thresholds by the MEDIAN across members (the research-recommended
    reconciliation), weight = mean purity,
  * keep groups with support >= min_clients (FedDTPT's "drop low-consensus,
    single-client noise"); fall back to the best-supported group if none qualify.

Phase 2 will REPLACE the structural key with semantic clustering: embed each
rule's text (MPNet/SBERT), cosine cross-client attention + elbow->DBSCAN, and an
optional constrained LLM synthesis per cluster. The interface stays the same.
"""

from __future__ import annotations

from collections import defaultdict
from statistics import median
from typing import List, Sequence

from tomato_fl.rules import Predicate, Rule, RuleSet


def aggregate_rules(client_rulesets: Sequence[RuleSet], min_clients: int = 2) -> RuleSet:
    """Consensus global RuleSet from per-client RuleSets (v0, structural)."""
    # group rule instances by structural key, tracking which client each came from
    groups = defaultdict(list)          # key -> list[(client_idx, Rule)]
    for ci, rs in enumerate(client_rulesets):
        for r in rs.rules:
            groups[r.key()].append((ci, r))

    global_rules: List[Rule] = []
    scored = []  # (support, synthesized Rule)
    for key, members in groups.items():
        clients = {ci for ci, _ in members}
        support = len(clients)
        rules = [r for _, r in members]
        # all members share feature+op sequence -> reconcile thresholds positionally
        n_pred = len(rules[0].predicates)
        preds = []
        for p in range(n_pred):
            feat = rules[0].predicates[p].feature
            op = rules[0].predicates[p].op
            thr = median(r.predicates[p].threshold for r in rules)
            preds.append(Predicate(feat, op, float(thr)))
        weight = sum(r.weight for r in rules) / len(rules)
        synth = Rule(tuple(preds), rules[0].cls, weight=round(weight, 3))
        scored.append((support, synth))

    kept = [r for support, r in scored if support >= min_clients]
    if not kept and scored:
        kept = [max(scored, key=lambda s: s[0])[1]]   # best-supported fallback

    # default class = majority vote of client defaults
    defaults = [rs.default_cls for rs in client_rulesets]
    default_cls = 1 if sum(defaults) * 2 > len(defaults) else 0
    return RuleSet(rules=kept, default_cls=default_cls)
