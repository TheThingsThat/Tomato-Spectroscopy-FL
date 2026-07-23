"""LLM operator prompt->parse wiring, validated OFFLINE with a scripted fake LLM (no API)."""

from __future__ import annotations

import numpy as np

from tomato_fl.discovery.llm_operator import LLMOperator, parse_programs
from tomato_fl.discovery.program import Combine, Curvature, is_row_independent

WL = np.linspace(380.0, 1021.0, 300)


class _Fake:
    def __init__(self, reply):
        self.reply = reply
        self.n_calls = 0

    def complete(self, prompt):
        self.n_calls += 1
        return self.reply


_GOOD = '''prose before
[
  {"type":"curvature","lo":900,"c":940,"hi":980},
  {"type":"combine","op":"ratio","left":{"type":"norm_diff","a":970,"b":930},"right":{"type":"ratio","a":531,"b":700}},
  {"type":"ratio","a":5000,"b":700},
  {"type":"continuum","c":680,"lo":700,"hi":600}
]'''


def test_parse_drops_out_of_range_and_bad_ordering():
    progs = parse_programs(_GOOD, WL)
    # R5000 out of range dropped; continuum with lo>hi dropped -> 2 valid remain
    assert len(progs) == 2
    assert isinstance(progs[0], Curvature) and isinstance(progs[1], Combine)


def test_operator_tops_up_short_batches_and_counts_stats():
    op = LLMOperator(_Fake(_GOOD))
    pop = op.initialize(8, np.random.default_rng(0), WL)
    assert len(pop) == 8                                   # 2 parsed + 6 grammar fallback
    assert op.stats["llm_parsed"] == 2 and op.stats["fallback"] == 6 and op.stats["calls"] == 1
    X = np.random.default_rng(1).uniform(2000, 60000, size=(20, WL.size))
    assert all(is_row_independent(p, X, WL) for p in pop)   # LLM programs are row-independent


def test_operator_all_fallback_on_garbage_reply():
    op = LLMOperator(_Fake("no json here, sorry"))
    parents = op.initialize(4, np.random.default_rng(0), WL)
    out = op.propose(parents, 6, np.random.default_rng(0), WL, context={"parent_scores": {}})
    assert len(out) == 6 and op.stats["llm_parsed"] == 0   # robust to a non-JSON reply
