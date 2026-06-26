"""Embed a Rule into a vector so the server can cluster semantically-equivalent
rules (FedDTPT Algorithm 2, generalized from tokens to rules).

Why a feature-STANCE embedding instead of SBERT here: our rules are templated
and differ by which FEATURE they use and in which DIRECTION, not by phrasing.
Two clients that both conclude "high CTR2 => diseased" should cluster even if
one writes it as `CTR2 > 0.70 -> diseased` and the other as `CTR2 <= 0.63 ->
healthy` (logically the same stance). A sentence encoder would mostly capture
lexical overlap (≈ the structural key that already failed); the stance embedding
captures the agronomic meaning directly, is deterministic, and needs no torch.

Each rule -> a vector over the union feature space. Component[f] encodes the
rule's stance on feature f toward DISEASED:
    +1  "high f indicates diseased"
    -1  "low f indicates diseased"
scaled by rule weight and summed over the rule's predicates, then L2-normalized
so cosine similarity / Euclidean distance on the unit sphere are equivalent.

`embed_ruleset`/`embed_rules` return a matrix; `make_embed_fn` returns the
embed callable the server passes around (pluggable: drop in an SBERT encoder via
`text_embed_fn` if you ever want lexical/semantic text embeddings instead).
"""

from __future__ import annotations

from typing import Callable, List, Optional, Sequence

import numpy as np

from tomato_fl.rules import Rule


def _stance(op: str, cls: int) -> float:
    """Diseased-ward direction of a predicate's feature.

    op '<=' selects the LOW side, '>' the HIGH side; the rule assigns `cls` to
    the selected side. Map to "does HIGH f indicate diseased?": +1 yes, -1 no.
    """
    if op == "<=":
        return -1.0 if cls == 1 else +1.0   # low side is diseased -> low indicates diseased
    return +1.0 if cls == 1 else -1.0       # high side is diseased -> high indicates diseased


def embed_rule(rule: Rule, feature_names: Sequence[str]) -> np.ndarray:
    idx = {n: i for i, n in enumerate(feature_names)}
    vec = np.zeros(len(feature_names), dtype=float)
    for p in rule.predicates:
        if p.feature in idx:
            vec[idx[p.feature]] += _stance(p.op, rule.cls) * float(rule.weight)
    n = np.linalg.norm(vec)
    return vec / n if n > 0 else vec


def embed_rules(rules: Sequence[Rule], feature_names: Sequence[str]) -> np.ndarray:
    if not rules:
        return np.zeros((0, len(feature_names)))
    return np.vstack([embed_rule(r, feature_names) for r in rules])


def make_embed_fn(feature_names: Sequence[str],
                  text_embed_fn: Optional[Callable[[str], np.ndarray]] = None
                  ) -> Callable[[Rule], np.ndarray]:
    """Return embed(rule)->vec. Default = feature-stance embedding; pass
    `text_embed_fn` (e.g. a sentence-transformer on rule.text()) to override."""
    if text_embed_fn is not None:
        return lambda rule: np.asarray(text_embed_fn(rule.text()), dtype=float)
    return lambda rule: embed_rule(rule, feature_names)
