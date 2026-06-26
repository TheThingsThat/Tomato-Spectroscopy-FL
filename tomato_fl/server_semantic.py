"""Semantic rule aggregation -- FedDTPT Algorithm 2, generalized from tokens to
rules. Replaces server_rules.py's structural-key consensus (which collapsed
because clients key on different features).

Mechanism (faithful to arXiv:2411.00985, server side):
  1. Embed every client's rules (rule_embedding: feature-stance, pluggable).
  2. Cross-client attention: each rule's weight = sum of cosine similarity to all
     OTHER clients' rules, softmax-normalized (Eq. 5-6). High weight = high
     cross-federation agreement.
  3. Elbow-detected eps -> DBSCAN over the rule embeddings.
  4. Per cluster, keep the MAX-ATTENTION representative rule. Drop DBSCAN noise
     (single-client, low-consensus rules) from the GLOBAL set -- but return them
     separately so the personalization layer can keep a client's own rules.

`personalize(global_rs, client_rs)` realizes FedPOB's shared+personal split:
each client uses the global consensus rules PLUS its own local rules.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np

from tomato_fl.rule_embedding import make_embed_fn
from tomato_fl.rules import Rule, RuleSet


# ---- FedDTPT Eq. 5-6 attention + elbow eps (ported from prior server_aggregation) ----
def _l2(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return x / n


def attention_weights(E: np.ndarray, client_ids: Sequence[int]) -> np.ndarray:
    e = _l2(np.asarray(E, dtype=float))
    sim = e @ e.T
    cids = np.asarray(client_ids)
    cross = cids[:, None] != cids[None, :]      # only OTHER clients
    raw = (sim * cross).sum(axis=1)
    raw = raw - raw.max()
    exp = np.exp(raw)
    return exp / exp.sum()


def elbow_eps(E: np.ndarray, k: int = 4) -> float:
    from sklearn.neighbors import NearestNeighbors

    x = np.asarray(E, dtype=float)
    if len(x) <= 1:
        return 1.0
    k = min(k, len(x) - 1)
    nn = NearestNeighbors(n_neighbors=k + 1).fit(x)
    d, _ = nn.kneighbors(x)
    kdist = np.sort(d[:, -1])
    if len(kdist) < 3:
        return float(kdist.mean()) if len(kdist) else 1.0
    second = np.diff(kdist, 2)
    return float(kdist[int(np.argmax(second)) + 1])


@dataclass
class AggregationResult:
    global_ruleset: RuleSet
    clusters: List[List[Rule]] = field(default_factory=list)   # member rules per cluster
    noise_rules: List[Rule] = field(default_factory=list)      # low-consensus (per-client)
    diagnostics: Dict = field(default_factory=dict)


def aggregate_rules_semantic(
    client_rulesets: Sequence[RuleSet],
    feature_names: Sequence[str],
    embed_fn: Callable[[Rule], np.ndarray] | None = None,
    eps: float | None = None,
    min_samples: int = 2,
) -> AggregationResult:
    """Cluster client rules by stance, keep max-attention representative/cluster."""
    from sklearn.cluster import DBSCAN

    if embed_fn is None:
        embed_fn = make_embed_fn(feature_names)

    rules: List[Rule] = []
    client_ids: List[int] = []
    for ci, rs in enumerate(client_rulesets):
        for r in rs.rules:
            rules.append(r)
            client_ids.append(ci)

    if not rules:
        return AggregationResult(RuleSet([], _majority_default(client_rulesets)))

    E = np.vstack([embed_fn(r) for r in rules])
    weights = attention_weights(E, client_ids)
    if eps is None or eps <= 0:
        eps = max(elbow_eps(E), 1e-6)
    labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(_l2(E))

    reps: List[Rule] = []
    clusters: List[List[Rule]] = []
    noise: List[Rule] = []
    for lab in sorted(set(labels)):
        members = np.where(labels == lab)[0]
        if lab == -1:
            noise.extend(rules[i] for i in members)
            continue
        clusters.append([rules[i] for i in members])
        best = members[int(np.argmax(weights[members]))]    # max cross-client attention
        reps.append(rules[best])

    # safety: never return an empty global set
    if not reps:
        reps = [rules[int(np.argmax(weights))]]

    diag = {
        "n_rules_in": len(rules),
        "n_clusters": len(clusters),
        "n_noise": len(noise),
        "eps": float(eps),
        "cluster_supports": [len({client_ids[i] for i in np.where(labels == lab)[0]})
                             for lab in sorted(set(labels)) if lab != -1],
    }
    return AggregationResult(
        global_ruleset=RuleSet(reps, _majority_default(client_rulesets)),
        clusters=clusters, noise_rules=noise, diagnostics=diag)


def personalize(global_rs: RuleSet, client_rs: RuleSet) -> RuleSet:
    """Per-client ruleset = global consensus rules + the client's own local rules
    (deduped by structural key; client rule wins ties). FedPOB shared+personal."""
    seen = {r.key(): r for r in global_rs.rules}
    for r in client_rs.rules:
        seen[r.key()] = r          # client's own threshold overrides
    return RuleSet(list(seen.values()), default_cls=client_rs.default_cls)


def _majority_default(client_rulesets: Sequence[RuleSet]) -> int:
    defaults = [rs.default_cls for rs in client_rulesets] or [0]
    return 1 if sum(defaults) * 2 > len(defaults) else 0
