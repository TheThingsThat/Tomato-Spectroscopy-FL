"""No-LLM grounding gate — the anti-hallucination / anti-echo-chamber check.

Every rule an LLM emits (client) or synthesizes (aggregator) must HOLD ON DATA
before it is kept or injected. A rule passes iff it fires on enough samples and,
among the samples it fires on, it predicts its own class with precision above a
floor AND above the base rate (lift > 1). Pure Python over `rules.py`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np

from tomato_fl.rules import Rule, RuleSet


@dataclass
class RuleStat:
    fires_n: int
    precision: float       # P(y == rule.cls | rule fires)
    base_rate: float       # P(y == rule.cls) overall
    lift: float            # precision / base_rate
    passes: bool


def _feat_dicts(F: np.ndarray, feature_names: Sequence[str]) -> List[Dict[str, float]]:
    return [dict(zip(feature_names, row)) for row in F]


def validate_rule(rule: Rule, F: np.ndarray, y: np.ndarray, feature_names: Sequence[str],
                  min_support: int = 5, min_precision: float = 0.5,
                  min_lift: float = 0.05) -> RuleStat:
    """A rule is grounded if it fires on enough samples AND beats the base rate by
    a margin (precision - base_rate >= min_lift) AND isn't worse than chance. The
    lift margin — not an arbitrary absolute floor — is what makes an informative
    minority-direction rule (e.g. precision 0.61 vs base 0.46) pass."""
    dicts = _feat_dicts(F, feature_names)
    fires = np.array([rule.fires(d) for d in dicts], dtype=bool)
    n = int(fires.sum())
    base = float((y == rule.cls).mean()) if len(y) else 0.0
    if n == 0:
        return RuleStat(0, 0.0, base, 0.0, False)
    precision = float((y[fires] == rule.cls).mean())
    lift = precision / base if base > 0 else float("inf")
    passes = (n >= min_support) and (precision >= min_precision) and (precision - base >= min_lift)
    return RuleStat(n, precision, base, lift, passes)


def filter_grounded(rules: Sequence[Rule], F: np.ndarray, y: np.ndarray,
                    feature_names: Sequence[str], min_support: int = 5,
                    min_precision: float = 0.5, min_lift: float = 0.05) -> List[Rule]:
    """Keep only rules that hold on (F, y); dedup by structural key (highest precision wins)."""
    best: Dict[str, tuple] = {}
    for r in rules:
        st = validate_rule(r, F, y, feature_names, min_support, min_precision, min_lift)
        if not st.passes:
            continue
        k = r.key()
        if k not in best or st.precision > best[k][1].precision:
            best[k] = (r, st)
    return [r for r, _ in best.values()]


def held_out_accuracy(ruleset: RuleSet, F: np.ndarray, y: np.ndarray,
                      feature_names: Sequence[str]) -> float:
    return ruleset.accuracy(F, y, feature_names)
