"""SpectraTask -- renders engineered features (+ the optimized ruleset) into a
NaviGator prompt and parses the answer into a diseased/healthy label.

This replaces the prior project's GLUE `tasks.py`. It realizes the HYBRID design:
the black-box LLM is the classifier, driven by a discrete RULE-PROMPT (the global
ruleset injected as prompt content -- the triple-use "prompt content" mode), with
optional few-shot exemplars. Feature values are rounded (LUMIR's numeric-
hallucination guard). The cheap no-LLM scorer lives in `rules.RuleSet`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from tomato_fl import features as featmod
from tomato_fl.rules import CLASS_NAMES, RuleSet

VERBALIZER = {0: "healthy", 1: "diseased"}
LABEL_WORDS = ("healthy", "diseased")


@dataclass
class Example:
    features: Dict[str, float]
    label: int
    tray: str = ""


def make_examples(F: np.ndarray, y: np.ndarray, feature_names: Sequence[str],
                  indices: Sequence[int], trays: Optional[np.ndarray] = None) -> List[Example]:
    """Build Example dicts from a feature matrix and a list of row indices."""
    out = []
    for i in indices:
        feats = {n: float(F[i, j]) for j, n in enumerate(feature_names)}
        out.append(Example(features=feats, label=int(y[i]),
                           tray=str(trays[i]) if trays is not None else ""))
    return out


@dataclass
class SpectraTask:
    """Prompt construction + answer parsing for tomato disease classification."""
    feature_subset: List[str] = field(default_factory=lambda: list(featmod.CORE_FEATURES))
    sigfigs: int = 3

    instruction: str = (
        "You are a plant pathologist. Classify a tomato leaf as healthy or "
        "diseased from its spectral features.")

    def render(self, feats: Dict[str, float]) -> str:
        return featmod.render_features(feats, sigfigs=self.sigfigs, only=self.feature_subset)

    def build_prompt(self, feats: Dict[str, float],
                     ruleset: Optional[RuleSet] = None,
                     fewshot: Optional[Sequence[Example]] = None,
                     bare: bool = False) -> str:
        lines: List[str] = [self.instruction]
        if ruleset is not None and ruleset.rules and not bare:
            lines.append("\nDecision rules derived from data (apply them, but use "
                         "judgement if features conflict):")
            lines.append(ruleset.text())
        if fewshot:
            lines.append("\nLabeled examples:")
            for ex in fewshot:
                lines.append(f"Features: {self.render(ex.features)}\nAnswer: {VERBALIZER[ex.label]}")
        lines.append("\nNow classify this leaf.")
        lines.append(f"Features: {self.render(feats)}")
        lines.append("Answer (one word, healthy or diseased):")
        return "\n".join(lines)

    @staticmethod
    def parse(text: str) -> Optional[int]:
        """Map a free-text answer to 1=diseased / 0=healthy (last word wins)."""
        t = text.lower()
        seg = t.split("answer:")[-1] if "answer:" in t else t
        for line in reversed(seg.splitlines()):
            has_d = "diseased" in line
            has_h = "healthy" in line
            if has_d and not has_h:
                return 1
            if has_h and not has_d:
                return 0
            if has_d and has_h:
                return 1 if line.rfind("diseased") > line.rfind("healthy") else 0
        return None
