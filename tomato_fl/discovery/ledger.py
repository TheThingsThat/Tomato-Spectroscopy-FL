"""Discovery run-ledger + an invertible ``describe()`` parser (improvement #2, docs/12 §7.2).

The live LLM discovery path used to persist ONLY the final top-15 survivors
(``run_discovery_llm.py``), so re-running the gate with a tweaked alpha, re-scoring under the
complementarity fitness (#1), or getting multi-seed error bars all RE-SPENT the whole ~$25
NaviGator budget, and a crash lost everything. This module closes that gap (and the CLAUDE.md
rule-4 "persist prompts" gap) with two pieces:

  * ``RunLedger`` -- append-only JSONL under ``00_eda/discovery_cache/`` recording, per LLM call,
    the full prompt + raw reply + the ``describe()`` of every parsed program AND every
    grammar-fallback program; and, per evolve() run, the ``describe()`` + fitness of EVERY
    evaluated program (the cheapest-sufficient variant, §7.2 step 3 -- ``ev.programs`` is the
    full search trace, not just top_k).
  * ``parse_describe`` -- the inverse of ``Program.describe()``. Because every describe() form is
    an unambiguous, fully-invertible string over integer bands, a stored ledger reconstructs the
    exact typed programs 0-API, so ``scripts/regate_from_ledger.py`` can rebuild columns
    row-independently and re-run ``NoveltyGate.evaluate`` offline for free.

NOTE on fidelity: ``describe()`` casts bands with ``int(...)``, so the round-trip is exact only
because the grammar's bands are always integer-valued (the band pool, LLM-emitted integers, and
``_snap_grounded`` all produce integer nm). A non-integer band would round-trip lossily -- the
grammar never produces one, and ``programs_round_trip`` (tests) asserts the identity holds.
"""

from __future__ import annotations

import json
import os
import re
from typing import Dict, List, Optional, Sequence

from tomato_fl.discovery.program import (Combine, Continuum, Curvature, NormDiff, Program, Ratio)

# ---------------------------------------------------------------------------
# describe() -> Program  (the exact inverse of program.Program.describe)
# ---------------------------------------------------------------------------
_RATIO = re.compile(r"^R(\d+)/R(\d+)$")
_ND = re.compile(r"^\(R(\d+)-R(\d+)\)/\(R(\d+)\+R(\d+)\)$")
_DEPTH = re.compile(r"^depth\((\d+);(\d+),(\d+)\)$")
_CURV = re.compile(r"^curv\((\d+),(\d+),(\d+)\)$")
_COMBINE = re.compile(r"^(ratio|diff|nd)\((.*)\)$", re.DOTALL)


def _split_top_level(inner: str) -> Optional[List[str]]:
    """Split a Combine's argument string at the single TOP-LEVEL ', ' (paren-depth 0). The
    commas inside ``depth(c;lo,hi)`` / ``curv(lo,c,hi)`` / nested combines sit at depth >=1 and
    are ignored. A binary Combine has exactly one top-level separator -> returns [left, right]."""
    depth, parts, start = 0, [], 0
    i = 0
    while i < len(inner):
        ch = inner[i]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif ch == "," and depth == 0 and inner[i:i + 2] == ", ":
            parts.append(inner[start:i])
            start = i + 2
            i += 2
            continue
        i += 1
    parts.append(inner[start:])
    return parts if len(parts) == 2 else None


def parse_describe(s: str) -> Optional[Program]:
    """Reconstruct the typed ``Program`` from its ``describe()`` string, or None if the string
    is not a well-formed describe() (defensive: a malformed ledger line is dropped, not raised)."""
    if not isinstance(s, str):
        return None
    s = s.strip()
    m = _RATIO.match(s)
    if m:
        return Ratio(float(m.group(1)), float(m.group(2)))
    m = _ND.match(s)
    if m:
        a, b, a2, b2 = (int(g) for g in m.groups())
        if a == a2 and b == b2:
            return NormDiff(float(a), float(b))
        return None
    m = _DEPTH.match(s)
    if m:
        c, lo, hi = (float(g) for g in m.groups())
        return Continuum(c, lo, hi)
    m = _CURV.match(s)
    if m:
        lo, c, hi = (float(g) for g in m.groups())
        return Curvature(lo, c, hi)
    m = _COMBINE.match(s)
    if m:
        op, inner = m.group(1), m.group(2)
        parts = _split_top_level(inner)
        if parts is None:
            return None
        left, right = parse_describe(parts[0]), parse_describe(parts[1])
        if left is None or right is None:
            return None
        return Combine(op, left, right)
    return None


# ---------------------------------------------------------------------------
# the append-only run ledger
# ---------------------------------------------------------------------------
class RunLedger:
    """Append-only JSONL sink for a discovery run. Each ``log_*`` writes one self-describing
    line so a partial/crashed run is still replayable. Paths are created lazily."""

    def __init__(self, path: str, meta: Optional[dict] = None):
        self.path = os.path.abspath(path)
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        self.n_calls = 0
        self.n_evaluated = 0
        if meta is not None:
            self._append({"kind": "run_meta", **meta})

    def _append(self, record: dict) -> None:
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, default=str) + "\n")

    def log_call(self, *, prompt: str, reply: str, parsed: Sequence[Program],
                 fallback: Sequence[Program], model: Optional[str] = None,
                 meta: Optional[dict] = None) -> None:
        """Persist one LLM call: the exact prompt, the raw reply text, and the describe() of
        every program the reply parsed into (``parsed``) plus every grammar top-up (``fallback``)."""
        self.n_calls += 1
        self._append({"kind": "call", "model": model, "prompt": prompt, "reply": reply,
                      "parsed": [p.describe() for p in parsed],
                      "fallback": [p.describe() for p in fallback], "meta": meta or {}})

    def log_evaluated(self, programs: Dict[str, Program],
                      cache: Optional[Dict[str, object]] = None) -> None:
        """Persist the FULL search trace: every uniquely-evaluated program's describe() and its
        cached fitness (``cache[key] = (fitness, column)``). This is the 0-API re-gate source."""
        rows = []
        for key, p in programs.items():
            fit = None
            if cache is not None and key in cache:
                try:
                    fit = float(cache[key][0])
                except (TypeError, ValueError, IndexError):
                    fit = None
            rows.append({"describe": p.describe(), "fitness": fit})
        self.n_evaluated += len(rows)
        self._append({"kind": "evaluated", "programs": rows})


# ---------------------------------------------------------------------------
# reading back / reconstruction
# ---------------------------------------------------------------------------
def read_records(path: str) -> List[dict]:
    out = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return out


def describes_from_records(records: Sequence[dict]) -> List[str]:
    """All distinct program describe() strings referenced anywhere in a ledger (parsed +
    fallback from calls, plus every evaluated program), first-seen order preserved."""
    seen, out = set(), []
    for r in records:
        kind = r.get("kind")
        if kind == "call":
            names = list(r.get("parsed", [])) + list(r.get("fallback", []))
        elif kind == "evaluated":
            names = [row.get("describe") for row in r.get("programs", [])]
        else:
            names = []
        for nm in names:
            if isinstance(nm, str) and nm not in seen:
                seen.add(nm)
                out.append(nm)
    return out


def fitness_from_records(records: Sequence[dict]) -> Dict[str, float]:
    """describe -> fitness for every evaluated program that carried one (last write wins)."""
    out: Dict[str, float] = {}
    for r in records:
        if r.get("kind") == "evaluated":
            for row in r.get("programs", []):
                d, f = row.get("describe"), row.get("fitness")
                if isinstance(d, str) and f is not None:
                    out[d] = float(f)
    return out


def programs_from_ledger(path: str) -> List[Program]:
    """Reconstruct the unique typed programs referenced ANYWHERE in a ledger (0-API): the union of
    call-record parsed+fallback and evaluated-record programs. Unparseable describe() strings are
    dropped. NOTE: this union INCLUDES programs the run logged but never evaluated/gated (LLM
    over-emission ``parsed>n`` and last-generation offspring). For faithfully REPRODUCING the run's
    gate verdicts use ``evaluated_programs_from_records`` instead — the two differ, and re-gating the
    union shifts the Stage-4 BH-FDR across a larger set (guarantee broken)."""
    progs, seen = [], set()
    for nm in describes_from_records(read_records(path)):
        p = parse_describe(nm)
        if p is not None and p.describe() not in seen:
            seen.add(p.describe())
            progs.append(p)
    return progs


def evaluated_programs_from_records(records: Sequence[dict]) -> List[Program]:
    """The programs the run actually EVALUATED (and thus drew its gated top_k from): typed Programs
    from ``kind=='evaluated'`` records ONLY, in first-seen order. This is the set a re-gate must use
    to reproduce the run's IDENTICAL Stage-4 BH-FDR verdicts — NOT the ``programs_from_ledger``
    union, which also carries LLM-parsed surplus and unscored final-generation offspring the run
    never gated."""
    seen, out = set(), []
    for r in records:
        if r.get("kind") == "evaluated":
            for row in r.get("programs", []):
                d = row.get("describe")
                if isinstance(d, str) and d not in seen:
                    p = parse_describe(d)
                    if p is not None:
                        seen.add(d)
                        out.append(p)
    return out


def run_meta_from_records(records: Sequence[dict]) -> dict:
    """The ``run_meta`` header a RunLedger writes at construction (``{}`` if none), so a re-gate can
    recover the run's own top_k / objective instead of guessing."""
    for r in records:
        if r.get("kind") == "run_meta":
            return {k: v for k, v in r.items() if k != "kind"}
    return {}
