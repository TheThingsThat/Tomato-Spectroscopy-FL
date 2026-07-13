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

# show_work mode: a fully worked quantitative example so the weak 8B shows its arithmetic.
# The example keys on PRI (photochemical reflectance) — the CROSS-TRAY-CONSISTENT feature — deliberately,
# NOT CTR2: CTR2 inverts on the concept-shifted tray, so anchoring the client on it hurts transfer; PRI's
# direction holds everywhere, so a faithful client that copies this example anchors on a transfer-safe rule.
_WORKED_CALC_EXAMPLE = (
    "WORKED CALCULATION EXAMPLE (illustrative — a different, made-up leaf):\n"
    "Suppose this leaf's PRI = -0.012. PRI = (R531-R570)/(R531+R570) (photochemical reflectance index) = the "
    "normalized difference of reflectance at 531 nm and 570 nm; it tracks the xanthophyll photoprotective "
    "response and DROPS toward negative as the plant is stressed. Healthy leaves sit around 0 or slightly "
    "positive; stressed leaves fall below about -0.005. So the calculation is: -0.012 < -0.005 (by 0.007), so "
    "PRI points toward DISEASED. Written out:\n"
    "CALCULATION:\n"
    "- PRI = -0.012 ((R531-R570)/(R531+R570), photochemical reflectance); healthy~>=-0.005; "
    "-0.012 < -0.005 => diseased\n"
    "LABEL: diseased\n"
    "RULES:\n"
    "- PRI <= -0.005 -> diseased\n"
    "WHY: PRI -0.012 is below the ~-0.005 photoprotective-stress threshold.")


_NO_FEATURES_PROMPT = (
    "You are an expert plant pathologist analyzing a tomato leaf. Decide whether it is healthy or diseased.\n\n"
    "TASK: 1) CLASSIFY as healthy OR diseased. 2) EXPLAIN your reasoning with the calculations you used.\n\n"
    "SHOW YOUR WORK: write out your reasoning and any calculations, then decide. RESPOND EXACTLY in this order:\n"
    "CALCULATION:\n"
    "- <your calculation / reasoning line>\n"
    "LABEL: <healthy|diseased>\n"
    "RULES:\n"
    "- <FEATURE> <OP> <THRESHOLD> -> <healthy|diseased>\n"
    "WHY: <one sentence>")


def build_insight_prompt(feats: Dict[str, float], feature_subset: Sequence[str],
                         global_text: Optional[str] = None, sigfigs: int = 3,
                         demo_block: Optional[str] = None, cot: bool = False,
                         show_work: bool = False, worked_example: Optional[str] = None,
                         extra_meanings: Optional[Dict[str, str]] = None,
                         mask_features: bool = False, instruction: Optional[str] = None,
                         hide_values: bool = False,
                         labels: Tuple[str, str] = ("healthy", "diseased")) -> str:
    if mask_features:
        # PLACEBO CONTROL: strip ALL feature information (no leaf values, no feature menu, no worked
        # example) — ask only for reasoning/calculations + a diagnosis. Ignores feats/subset/global_text.
        return _NO_FEATURES_PROMPT
    # `instruction` overrides the tomato-leaf persona for a different dataset (e.g. milk NIR); default tomato.
    lines: List[str] = [instruction or STATIC_INSTRUCTION]
    neg, pos = labels                                     # class-0 / class-1 label WORDS (dataset-configurable)
    if global_text:
        lines.append(
            "\nValidated insights from other field sites. Use as PRIORS, not absolute truth; "
            "they were derived elsewhere and may not fit this leaf — trust the features if they conflict:")
        lines.append(global_text)
    lines.append(f"\nTASK: 1) CLASSIFY as {neg} OR {pos}. 2) EXPLAIN with threshold rules you applied.")
    lines.append("RULES OF EXPLANATION (strict):")
    lines.append("- Cite ONLY these features; never invent features/wavelengths: "
                 + ", ".join(feature_subset))
    lines.append(f"- Each rule: FEATURE <=|> THRESHOLD -> {neg}|{pos} . At most 3, prefer simple.")
    if show_work:
        # give the client the formula + meaning of each feature so it can reason quantitatively.
        # extra_meanings carries formulas for SDAAP-computed indices not in FEATURE_SPECS;
        # worked_example (when supplied by the SDAAP bootstrap) REPLACES the hard-coded PRI
        # example with the literature-derived, transfer-gated one(s).
        meanings = {f.name: f.meaning for f in featmod.FEATURE_SPECS}
        if extra_meanings:
            meanings = {**meanings, **extra_meanings}
        lines.append("\nWHAT EACH FEATURE IS (formula : what it measures):")
        for f in feature_subset:
            lines.append(f"- {f} = {meanings.get(f, '(scalar feature)')}")
        if not hide_values:                                   # the worked example is numeric; drop it too
            lines.append("\n" + (worked_example or _WORKED_CALC_EXAMPLE))
    else:
        lines.append("\n" + _FORMAT_EXAMPLE)
    if demo_block:
        # few-shot / Auto-CoT worked examples (client prompting mode); None -> baseline prompt
        lines.append("\nWORKED EXAMPLES (same output format):")
        lines.append(demo_block)
    if not hide_values:
        lines.append("\nLEAF FEATURES: " + featmod.render_features(feats, sigfigs=sigfigs, only=list(feature_subset)))
    if hide_values:
        # FEATURE-MENU-ONLY: no per-sample numbers; the LLM proposes threshold rules from the feature
        # names/formulas/meanings alone (it picks the thresholds), so it can't over-anchor on one sample's
        # values or copy the worked example's illustrative number.
        lines.append(f"\nYou are NOT shown this sample's feature values. Using ONLY the feature names, formulas, "
                     f"and meanings above, propose the diagnostic threshold RULES that best separate {neg} from "
                     f"{pos}; choose each threshold yourself. RESPOND EXACTLY:\nRULES:\n"
                     f"- <FEATURE> <OP> <THRESHOLD> -> <{neg}|{pos}>\n"
                     "WHY: <one sentence citing only named features>")
    elif show_work:
        # SHOW-YOUR-WORK: the client must state, for every feature it relies on, the number it used,
        # the feature's formula/meaning, and the explicit threshold comparison — before committing.
        lines.append(f"\nSHOW YOUR WORK. For EACH feature you rely on, write one CALCULATION line stating its "
                     f"VALUE, its formula, the threshold you compare against, and the arithmetic comparison "
                     f"(e.g. '0.82 > 0.70 => {pos}'). Then decide. RESPOND EXACTLY in this order:\n"
                     "CALCULATION:\n"
                     f"- <FEATURE> = <value> (<formula>); threshold <T>; <value> <op> <T> => <{neg}|{pos}>\n"
                     f"LABEL: <{neg}|{pos}>\nRULES:\n"
                     f"- <FEATURE> <OP> <THRESHOLD> -> <{neg}|{pos}>\n"
                     "WHY: <one sentence citing only named features>")
    elif cot:
        # chain-of-thought: REASONING must come BEFORE the label so the weak client reasons
        # first (a cue placed AFTER the strict contract is ignored — it just emits LABEL).
        lines.append(f"\nThink step by step: for EACH named feature, say whether it points toward "
                     f"{neg} or {pos} for THIS leaf, then decide. RESPOND EXACTLY in this order:\n"
                     "REASONING: <your step-by-step reasoning, 1-3 sentences>\n"
                     f"LABEL: <{neg}|{pos}>\nRULES:\n"
                     f"- <FEATURE> <OP> <THRESHOLD> -> <{neg}|{pos}>\n"
                     "WHY: <one sentence citing only named features>")
    else:
        lines.append(f"\nRESPOND EXACTLY:\nLABEL: <{neg}|{pos}>\nRULES:\n"
                     f"- <FEATURE> <OP> <THRESHOLD> -> <{neg}|{pos}>\n"
                     "WHY: <one sentence citing only named features>")
    return "\n".join(lines)


def parse_classification(text: str, labels: Tuple[str, str] = ("healthy", "diseased")) -> Optional[int]:
    """MAJORITY vote over every `LABEL:` line. The weak client, mimicking a multi-block
    worked example, may emit one CALCULATION/LABEL block PER feature; taking only the last
    label lets whichever anchor comes last decide. Ties break to the last label (keeps the
    old determinism); if there is no `LABEL:` cue at all, fall back to a reverse line scan.
    A single-`LABEL:` response is unchanged (majority of one). `CALCULATION` lines use `=>`,
    never `label:`, so they are correctly ignored. `labels`=(class0, class1) WORDS — default
    tomato healthy/diseased; a dataset (e.g. milk composition low_fat/high_fat) can override."""
    neg, pos = labels[0].lower(), labels[1].lower()
    low = text.lower()
    votes = re.findall(rf"label:\s*({re.escape(pos)}|{re.escape(neg)})", low)
    if votes:
        d, h = votes.count(pos), votes.count(neg)
        if d != h:
            return 1 if d > h else 0
        return 1 if votes[-1] == pos else 0               # tie -> last label
    for line in reversed(low.splitlines()):                # fallback: no explicit LABEL line
        has_d, has_h = pos in line, neg in line
        if has_d and not has_h:
            return 1
        if has_h and not has_d:
            return 0
        if has_d and has_h:
            return 1 if line.rfind(pos) > line.rfind(neg) else 0
    return None


def _norm_op(op: str) -> str:
    return "<=" if op in ("<=", "<") else ">"


def parse_explanation(text: str, feature_names: Sequence[str],
                      labels: Tuple[str, str] = ("healthy", "diseased")) -> Tuple[List[Rule], str]:
    """Extract structured Rules from the RULES block; whitelist feature names. `labels`=(class0,
    class1) WORDS parse the rule arrow `-> <class>` (default healthy/diseased; dataset-overridable)."""
    neg_w, pos_w = labels                                 # label WORDS (own names: `pos` is reused below as an int)
    rule_re = re.compile(
        r"-?\s*(?P<f>\w+)\s*(?P<op><=|>=|<|>)\s*(?P<thr>[-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)"
        rf"\s*->\s*(?P<cls>{re.escape(pos_w)}|{re.escape(neg_w)})", re.IGNORECASE)
    names = set(feature_names)
    rules: List[Rule] = []
    seen = set()
    # Collect EVERY RULES: block (the weak client may emit one CALCULATION/LABEL/RULES block
    # per feature — taking only the last block would discard all but the last anchor's rule).
    # Each block is sliced from after 'rules:' to the next section marker, so a chain-of-thought
    # REASONING preamble is still not mis-parsed. Original-case slices (whitelist is case-sensitive).
    low = text.lower()
    segs: List[str] = []
    pos = 0
    while True:
        r = low.find("rules:", pos)
        if r == -1:
            break
        start = r + len("rules:")
        ends = [e for e in (low.find(k, start) for k in ("why:", "calculation:", "label:", "rules:"))
                if e != -1]
        end = min(ends) if ends else len(text)
        segs.append(text[start:end])
        pos = end
    if not segs:
        segs = [text]                       # no RULES: cue -> scan whole text (previous fallback)
    for seg in segs:
        for m in rule_re.finditer(seg):
            f = m.group("f")
            if f not in names:
                continue  # hallucination gate
            try:
                thr = float(m.group("thr"))
            except ValueError:
                continue
            cls = 1 if m.group("cls").lower() == pos_w.lower() else 0
            rule = Rule((Predicate(f, _norm_op(m.group("op")), thr),), cls)
            if rule.key() not in seen:
                seen.add(rule.key())
                rules.append(rule)
    rationale = ""
    if "why:" in text.lower():
        after = text[text.lower().rindex("why:") + 4:].strip().splitlines()
        rationale = after[0].strip() if after else ""   # 'WHY:' with no text after → empty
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
