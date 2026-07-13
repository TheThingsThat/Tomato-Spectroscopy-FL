"""ReasoningBank distillation core — vendored + adapted from Google Research's
ReasoningBank (https://github.com/google-research/reasoning-bank, Apache-2.0;
arXiv:2509.25140 "ReasoningBank: Scaling Agent Self-Evolving with Reasoning Memory").

What we port faithfully (the heart of the method):
  - SEPARATE distillation from SUCCESSFUL vs FAILED trajectories (their key ablation:
    failures are what make ReasoningBank beat success-only memory like AWM/Synapse).
  - The {Title, Description, Content} memory-item schema, "think WHY first", <=3 items,
    no-overlap, generalize-don't-memorize guidelines.
  - The trajectory + Correctness-Signal framing from their `induce_memory.format_examples`.

What we deliberately drop (not applicable to our black-box federated rule setting):
  - The Vertex AI / Qwen EMBEDDING retrieval (`memory_management.select_memory`): we emit a
    GLOBAL insight set; `aggregator.select_global_insights` already does the minimality that
    their top-k=1 retrieval does.
  - The LLM-as-judge correctness signal: we have GROUND-TRUTH labels on training trays, so a
    record's `correct` flag is the exact success/failure signal (cleaner than their judge).

What we ADD to bridge their free-text memory to our pipeline: each item's Content must end
with a decision rule in our `FEATURE OP THRESHOLD -> healthy|diseased` format, so the rule
passes the same federated grounding gate every other aggregator uses. The original prompts
(`prompts/memory_instruction.SUCCESSFUL_SI` / `FAILED_SI`) are web-navigation; below they are
adapted to the spectral-diagnosis domain with that rule-output requirement.
"""

from __future__ import annotations

import re
from typing import Dict, List

_FEATURES = "{features}"   # replaced with the comma-joined feature whitelist at call time

# --- adapted from ReasoningBank SUCCESSFUL_SI ---
RB_SUCCESS_SI = """You are an expert plant pathologist. You are given tomato leaves that an agent CLASSIFIED CORRECTLY (healthy vs diseased) from named spectral features, with the threshold rule it applied.

## Guidelines
Extract and summarize useful diagnostic insights as memory items based on these SUCCESSFUL classifications. The goal is insights that are helpful and generalizable to leaves at OTHER field sites.

## Important notes
  - You must first think WHY these classifications succeeded, then summarize the insight.
  - You can extract at most 3 memory items. Do not repeat similar or overlapping items.
  - Prefer general, transferable diagnostic reasoning; cite ONLY these features, never invent any: {features}.
  - Each memory item's Content MUST end with exactly one decision rule in this format:
    <FEATURE> <OP> <THRESHOLD> -> <healthy|diseased>

## Output Format (strict Markdown)
# Memory Item i
## Title <concise name of the diagnostic strategy>
## Description <one sentence: when or when NOT to use this item>
## Content <1-2 sentences of the insight>. Decision rule: <FEATURE> <OP> <THRESHOLD> -> <healthy|diseased>
"""

# --- adapted from ReasoningBank FAILED_SI (the differentiator: learn from failures) ---
RB_FAIL_SI = """You are an expert plant pathologist. You are given tomato leaves that an agent MISCLASSIFIED: its (wrong) prediction, the TRUE label, and the threshold rule that failed.

## Guidelines
Reflect on WHY each diagnosis was wrong, then summarize a corrective insight or guardrail that would prevent the failure on similar leaves in the future.

## Important notes
  - You must first reflect WHY the rule failed (e.g. a feature pointed the wrong way for this leaf), then give a corrective rule using a MORE RELIABLE feature.
  - You can extract at most 3 memory items. Do not repeat similar or overlapping items.
  - Cite ONLY these features, never invent any: {features}.
  - Each memory item's Content MUST end with exactly one corrective decision rule in this format:
    <FEATURE> <OP> <THRESHOLD> -> <healthy|diseased>

## Output Format (strict Markdown)
# Memory Item i
## Title <concise name of the lesson / guardrail>
## Description <one sentence: the pitfall it guards against>
## Content <why it failed and the fix>. Decision rule: <FEATURE> <OP> <THRESHOLD> -> <healthy|diseased>
"""


def system_for(kind: str, subset) -> str:
    """Return the success or failure distillation system prompt, feature-whitelisted."""
    si = RB_SUCCESS_SI if kind == "success" else RB_FAIL_SI
    return si.replace(_FEATURES, ", ".join(subset))


def _field(chunk: str, name: str) -> str:
    m = re.search(rf"#+\s*{name}\s*[:\-]?\s*(.+?)(?=\n\s*#+\s*\w|\Z)", chunk, re.S | re.I)
    return m.group(1).strip() if m else ""


def parse_memory_items(text: str) -> List[Dict[str, str]]:
    """Parse ReasoningBank's `# Memory Item i / ## Title / ## Description / ## Content`
    Markdown into a list of {title, description, content}. Robust to missing headers."""
    if not text:
        return []
    chunks = re.split(r"#+\s*Memory Item\s*\d*", text)
    items = []
    for ch in chunks:
        if not ch.strip():
            continue
        title, desc, content = _field(ch, "Title"), _field(ch, "Description"), _field(ch, "Content")
        if content or title:
            items.append({"title": title, "description": desc, "content": content or ch.strip()})
    return items
