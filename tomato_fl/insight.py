"""Insight = the first-class artifact this architecture refines: a verifiable
structured rule + a human rationale + an importance count.

`InsightStore` is a simple importance-weighted accumulator used by the hybrid /
pure-LLM / cluster aggregators (dedup by rule key, bump support, top-k, render
for injection). The ExpeL aggregator instead uses the verbatim ExpeL machinery
in `expel_core.py`, and converts its (text, count) rules into `Insight`s at the
boundary — so each aggregator stays faithful to its source.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from tomato_fl.rules import Rule


@dataclass
class Insight:
    rule: Optional[Rule]                 # structured, groundable rule (None = text-only)
    text: str = ""                       # NL rationale / the insight sentence
    source: str = ""                     # "client:Tray3" | "synth:cluster2" | "expel" | "prior"
    support: frozenset = field(default_factory=frozenset)   # client ids backing it
    count: int = 2                       # importance (ExpeL-style; new = 2)
    grounded_acc: float = float("nan")   # held-out accuracy of this rule alone

    def key(self) -> str:
        return self.rule.key() if self.rule is not None else self.text.strip().lower()

    def render(self) -> str:
        if self.rule is not None:
            why = f"  (why: {self.text})" if self.text and self.text != self.rule.text() else ""
            sup = f"  [support: {len(self.support)} sites]" if self.support else ""
            return f"- {self.rule.text()}{why}{sup}"
        return f"- {self.text}"


@dataclass
class InsightStore:
    insights: List[Insight] = field(default_factory=list)
    cap: int = 20

    def _find(self, key: str) -> Optional[int]:
        for i, ins in enumerate(self.insights):
            if ins.key() == key:
                return i
        return None

    def add(self, insight: Insight) -> None:
        """Add or, if the same rule already exists, agree (bump count + merge support)."""
        i = self._find(insight.key())
        if i is None:
            self.insights.append(insight)
        else:
            cur = self.insights[i]
            cur.count += 1
            cur.support = cur.support | insight.support
            if insight.rule is not None and cur.rule is None:
                cur.rule = insight.rule
        self._prune()

    def downvote(self, key: str, strength: int = 1) -> None:
        i = self._find(key)
        if i is not None:
            self.insights[i].count -= strength
        self._prune()

    def _prune(self) -> None:
        self.insights = [x for x in self.insights if x.count > 0]
        self.insights.sort(key=lambda x: (x.count, x.grounded_acc if x.grounded_acc == x.grounded_acc else 0),
                           reverse=True)
        if len(self.insights) > self.cap:
            self.insights = self.insights[: self.cap]

    def top_k(self, k: int) -> List[Insight]:
        self._prune()
        return self.insights[:k]

    def all(self) -> List[Insight]:
        return list(self.insights)

    def as_text(self, insights: Optional[Sequence[Insight]] = None) -> str:
        items = insights if insights is not None else self.insights
        return "\n".join(ins.render() for ins in items)

    def signature(self, k: int) -> frozenset:
        return frozenset(ins.key() for ins in self.top_k(k))

    def __len__(self) -> int:
        return len(self.insights)
