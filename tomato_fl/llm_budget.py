"""One place to decide a model's token budget (A3/A6).

WHY THIS MODULE EXISTS. Seven call sites independently wrote
`reasoning = "oss" in model.lower()` and then chose `max_tokens`. That substring test silently
mis-sized every reasoning model whose id lacks "oss" -- and even for gpt-oss-120b the chosen 6000
was LESS THAN HALF what it needs. Measured against the live API, a 16-question ICL batch costs
~13,551 completion tokens, nearly all of it reasoning:

    max_tokens=6000    finish_reason=length   completion=6000    content_len=0     <-- EMPTY
    max_tokens=16000   finish_reason=stop     completion=13551   content_len=149   <-- all answers

An empty `content` is indistinguishable downstream from "the model answered badly": the parser
returns nothing, every row falls back to p=0.5, and on an imbalanced target that manufactures a
plausible-looking accuracy at chance AUC. That is what produced the published Claim-A numbers.
See R98 and `research_loop/llm_classifier.py`.

DISCOVERY prompts are different: they ask for a handful of short program strings, so 6000 was
adequate there (98-100% LLM-authored, near-zero grammar fallback across every live artifact) and
those results stand. The generous budget is nonetheless applied uniformly -- over-provisioning
costs nothing when the model stops on its own, while under-provisioning fails silently.
"""
from __future__ import annotations

#: substring hints for models that emit reasoning tokens before `content`
REASONING_HINTS = ("oss", "nemotron", "qwq", "deepseek-r1", "-r1", "thinking", "reason")

REASONING_MAX_TOKENS = 20000
REASONING_TIMEOUT = 600
DEFAULT_MAX_TOKENS = 2000
DEFAULT_TIMEOUT = 90


def is_reasoning_model(model) -> bool:
    m = str(model or "").lower()
    return any(h in m for h in REASONING_HINTS)


def budget(model):
    """`(max_tokens, timeout)` for this model id."""
    if is_reasoning_model(model):
        return REASONING_MAX_TOKENS, REASONING_TIMEOUT
    return DEFAULT_MAX_TOKENS, DEFAULT_TIMEOUT
