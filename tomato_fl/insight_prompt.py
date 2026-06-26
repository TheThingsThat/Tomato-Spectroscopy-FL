"""The STATIC client prompt (never optimized) + parsers for the classify+explain
answer, plus a deterministic mock stub so the whole loop runs with zero queries.

Clients run on a weak Ollama-8B, so the prompt includes a one-shot FORMAT EXAMPLE
and a strict output contract; `parse_explanation` enforces a feature-name
whitelist (hallucination gate #1) and falls back gracefully.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Tuple

from tomato_fl import features as featmod
from tomato_fl.rules import Predicate, Rule

VERBALIZER = {0: "healthy", 1: "diseased"}

STATIC_INSTRUCTION = (
    "You are an expert plant pathologist analyzing a tomato leaf described ONLY by the "
    "named spectral features below (physically meaningful, scale-invariant scalars).")

_RULE_LINE = re.compile(
    r"-?\s*(?P<f>\w+)\s*(?P<op><=|>=|<|>)\s*(?P<thr>[-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)"
    r"\s*->\s*(?P<cls>healthy|diseased)", re.IGNORECASE)

_FORMAT_EXAMPLE = (
    "EXAMPLE OF THE REQUIRED OUTPUT FORMAT (illustrative only):\n"
    "LABEL: diseased\n"
    "RULES:\n"
    "- CTR2 > 0.7 -> diseased\n"
    "WHY: high CTR2 indicates chlorophyll stress.")


def build_insight_prompt(feats: Dict[str, float], feature_subset: Sequence[str],
                         global_text: Optional[str] = None, sigfigs: int = 3) -> str:
    lines: List[str] = [STATIC_INSTRUCTION]
    if global_text:
        lines.append(
            "\nValidated insights from other field sites. Use as PRIORS, not absolute truth; "
            "they were derived elsewhere and may not fit this leaf — trust the features if they conflict:")
        lines.append(global_text)
    lines.append("\nTASK: 1) CLASSIFY as healthy OR diseased. 2) EXPLAIN with threshold rules you applied.")
    lines.append("RULES OF EXPLANATION (strict):")
    lines.append("- Cite ONLY these features; never invent features/wavelengths: "
                 + ", ".join(feature_subset))
    lines.append("- Each rule: FEATURE <=|> THRESHOLD -> healthy|diseased . At most 3, prefer simple.")
    lines.append("\n" + _FORMAT_EXAMPLE)
    lines.append("\nLEAF FEATURES: " + featmod.render_features(feats, sigfigs=sigfigs, only=list(feature_subset)))
    lines.append("\nRESPOND EXACTLY:\nLABEL: <healthy|diseased>\nRULES:\n"
                 "- <FEATURE> <OP> <THRESHOLD> -> <healthy|diseased>\n"
                 "WHY: <one sentence citing only named features>")
    return "\n".join(lines)


def parse_classification(text: str) -> Optional[int]:
    """Last healthy/diseased after a LABEL: cue (falls back to whole text)."""
    t = text.lower()
    seg = t.split("label:")[-1] if "label:" in t else t
    seg = seg.split("rules:")[0] if "rules:" in seg else seg
    for line in reversed(seg.splitlines()):
        has_d, has_h = "diseased" in line, "healthy" in line
        if has_d and not has_h:
            return 1
        if has_h and not has_d:
            return 0
        if has_d and has_h:
            return 1 if line.rfind("diseased") > line.rfind("healthy") else 0
    return None


def _norm_op(op: str) -> str:
    return "<=" if op in ("<=", "<") else ">"


def parse_explanation(text: str, feature_names: Sequence[str]) -> Tuple[List[Rule], str]:
    """Extract structured Rules from the RULES block; whitelist feature names."""
    names = set(feature_names)
    rules: List[Rule] = []
    seen = set()
    seg = text
    if "rules:" in text.lower():
        seg = text.lower().split("rules:")[-1]
        # cut at WHY: but keep original-case slice for thresholds via re on lowered text
    for m in _RULE_LINE.finditer(text):
        f = m.group("f")
        if f not in names:
            continue  # hallucination gate
        try:
            thr = float(m.group("thr"))
        except ValueError:
            continue
        cls = 1 if m.group("cls").lower() == "diseased" else 0
        rule = Rule((Predicate(f, _norm_op(m.group("op")), thr),), cls)
        if rule.key() not in seen:
            seen.add(rule.key())
            rules.append(rule)
    rationale = ""
    if "why:" in text.lower():
        rationale = text[text.lower().rindex("why:") + 4:].strip().splitlines()[0].strip()
    return rules, rationale


# ---------------------------------------------------------------------------
# deterministic mock: a feature-correlated stub so the loop produces real signal
# without any LLM call (keeps black_box_llm.py untouched).
# ---------------------------------------------------------------------------
def mock_client_answer(feats: Dict[str, float], feature_subset: Sequence[str]) -> str:
    """A weak-but-real 'client': simple thresholds over CTR2/PRI. Emits valid format."""
    ctr2 = feats.get("CTR2", 0.0)
    pri = feats.get("PRI", 0.0)
    diseased = (ctr2 > 0.7) or (pri < -0.005)
    label = "diseased" if diseased else "healthy"
    if diseased:
        rule = "CTR2 > 0.7 -> diseased"
        why = "high CTR2 indicates chlorophyll stress."
    else:
        rule = "CTR2 <= 0.7 -> healthy"
        why = "low CTR2 indicates a healthy leaf."
    return f"LABEL: {label}\nRULES:\n- {rule}\nWHY: {why}"
