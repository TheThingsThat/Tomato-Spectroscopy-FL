"""Deterministic CODE-emitting mutation/crossover operator (guardrail G1).

This is the 0-API stand-in for the LLM-as-mutation-operator. It NEVER uses
``BlackBoxLLM(mock=True)`` (whose mock returns the label strings "diseased"/"healthy", not a
program). Instead it proposes typed ``program.Program`` structures deterministically from a
seeded RNG, biased toward chromophore bands (so proposals tend to be grounded) and toward
STRUCTURAL RICHNESS (curvature / continuum / composites) rather than simple ratios -- because
simple ratios are, by the gate's definition, trivially enumerable and never novel.

A real-LLM operator implements the same ``propose`` / ``initialize`` interface by prompting the
model with the parent programs + their scores + the known-index catalogue and parsing the
returned structured proposals; ``evolve`` is agnostic to which operator it holds.
"""

from __future__ import annotations

from typing import List, Sequence

import numpy as np

from tomato_fl.discovery import catalogue as cat
from tomato_fl.discovery.program import (Combine, Continuum, Curvature, NormDiff, Program, Ratio)

# grounded band pool (chromophore centers + NIR-plateau samples), all inside 380-1021 nm
_BAND_POOL = sorted({450, 510, 531, 550, 570, 670, 690, 700, 705, 720, 750,
                     800, 860, 900, 930, 940, 950, 970, 1000})
_COMBINE_OPS = ("ratio", "diff", "nd")


def _snap_grounded(nm: float, wl: np.ndarray, rng) -> float:
    """Nearest pool band to nm that is grounded + in-range; falls back to a random pool band."""
    lo, hi = float(np.min(wl)), float(np.max(wl))
    cands = [b for b in _BAND_POOL if lo <= b <= hi and cat.band_grounding(b) is not None]
    if not cands:
        return float(nm)
    return float(min(cands, key=lambda b: abs(b - nm)))


def _pick(rng, wl) -> float:
    return _snap_grounded(rng.choice(_BAND_POOL), wl, rng)


def _leaf(rng, wl) -> Program:
    a, b = _pick(rng, wl), _pick(rng, wl)
    while b == a:
        b = _pick(rng, wl)
    return Ratio(a, b) if rng.random() < 0.5 else NormDiff(a, b)


def _rich(rng, wl) -> Program:
    """A structurally-rich (novel-capable) program: curvature, continuum, or a composite."""
    r = rng.random()
    if r < 0.4:
        c = _pick(rng, wl)
        return Curvature(_snap_grounded(c - 30, wl, rng), c, _snap_grounded(c + 30, wl, rng))
    if r < 0.7:
        c = _pick(rng, wl)
        lo, hi = _snap_grounded(c - 40, wl, rng), _snap_grounded(c + 40, wl, rng)
        if not (lo < c < hi):
            lo, hi = c - 40, c + 40
        return Continuum(c, lo, hi)
    return Combine(rng.choice(_COMBINE_OPS), _leaf(rng, wl), _leaf(rng, wl))


def random_program(rng, wl, rich_bias: float = 0.65) -> Program:
    return _rich(rng, wl) if rng.random() < rich_bias else _leaf(rng, wl)


def mutate(program: Program, rng, wl) -> Program:
    """Perturb a program: jitter a band, change an op, or wrap it in a richer form."""
    r = rng.random()
    if isinstance(program, (Ratio, NormDiff)):
        if r < 0.4:                                   # jitter a band
            a = _snap_grounded(program.a + rng.choice([-30, -18, 18, 30]), wl, rng)
            return type(program)(a, program.b)
        if r < 0.7:                                   # flip ratio<->nd
            other = NormDiff if isinstance(program, Ratio) else Ratio
            return other(program.a, program.b)
        return Combine(rng.choice(_COMBINE_OPS), program, _leaf(rng, wl))   # enrich
    if isinstance(program, Curvature):
        c = _snap_grounded(program.c + rng.choice([-18, 18]), wl, rng)
        return Curvature(_snap_grounded(c - 30, wl, rng), c, _snap_grounded(c + 30, wl, rng))
    if isinstance(program, Continuum):
        c = _snap_grounded(program.c + rng.choice([-18, 18]), wl, rng)
        lo, hi = _snap_grounded(c - 40, wl, rng), _snap_grounded(c + 40, wl, rng)
        return Continuum(c, lo, hi) if lo < c < hi else Continuum(c, c - 40, c + 40)
    if isinstance(program, Combine):
        if r < 0.5:
            return Combine(rng.choice(_COMBINE_OPS), mutate(program.left, rng, wl), program.right)
        return Combine(program.op, program.left, mutate(program.right, rng, wl))
    return random_program(rng, wl)


def crossover(p1: Program, p2: Program, rng, wl) -> Program:
    return Combine(rng.choice(_COMBINE_OPS), p1, p2)


class MockOperator:
    """The 0-API operator. Deterministic given the RNG passed by ``evolve``."""

    name = "mock"

    def initialize(self, n: int, rng, wl) -> List[Program]:
        return [random_program(rng, wl) for _ in range(n)]

    def propose(self, parents: Sequence[Program], n: int, rng, wl,
                context: dict = None) -> List[Program]:
        out: List[Program] = []
        parents = list(parents) or [random_program(rng, wl)]
        for _ in range(n):
            r = rng.random()
            if r < 0.6 or len(parents) < 2:                       # mutate
                out.append(mutate(parents[rng.integers(len(parents))], rng, wl))
            elif r < 0.85:                                        # crossover
                i, j = rng.integers(len(parents)), rng.integers(len(parents))
                out.append(crossover(parents[i], parents[j], rng, wl))
            else:                                                 # inject fresh diversity
                out.append(random_program(rng, wl))
        return out
