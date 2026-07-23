"""A typed feature-transformation program grammar the evolutionary generator mutates.

Design constraints (why a typed grammar, not free-form LLM code):
  * ROW-INDEPENDENT by construction -- every op is per-spectrum band math, so a program passes
    the leakage contract (`_core_matrix` featurize-all-then-split stays safe). Verified anyway.
  * CANONICALIZABLE -- simple leaf ops expose a ``SpectralIndexSpec`` (``to_spec``) so the gate's
    Stage-3 structural tier can flag them; structurally-rich composites (curvature, ratio-of-
    sub-features) return None and are judged by the numeric tiers. This is what lets "novel"
    mean "not a simple enumerable ratio".
  * SANDBOX-EMITTABLE -- ``to_source`` renders a numpy-only ``def compute(X, wavelengths)`` for
    the live arbitrary-code arm (Stage-1 sandbox/contracts), though the trusted grammar path
    evaluates in-process.

Grounding: generation is BIASED toward known chromophore bands so proposals tend to clear the
physical-grounding stage; mutation jitters within those regions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from tomato_fl.agent.spec import SpectralIndexSpec
from tomato_fl.discovery import catalogue as cat

EPS = 1e-9


def _bidx(wl: np.ndarray, nm: float) -> int:
    return int(np.argmin(np.abs(wl - nm)))


def _band(X: np.ndarray, wl: np.ndarray, nm: float) -> np.ndarray:
    return X[:, _bidx(wl, nm)]


# ---------------------------------------------------------------------------
# grammar
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Program:
    """Base: a feature program. Subclasses implement column/spec/bands/source."""
    def to_column(self, X: np.ndarray, wl: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def to_spec(self) -> Optional[SpectralIndexSpec]:
        return None

    def canonical_spec(self) -> Optional[SpectralIndexSpec]:
        """Like ``to_spec`` but first applies provably-exact, positivity-safe ALGEBRAIC collapses
        so a composite that reduces to a simple enumerable ratio is caught by the rediscovery
        screen's STRUCTURAL tier (#11, docs/12 §7.3). Non-composite programs canonicalize to their
        own ``to_spec`` (identity). Only ``Combine`` overrides this."""
        return self.to_spec()

    def bands(self) -> Tuple[float, ...]:
        raise NotImplementedError

    def complexity(self) -> int:
        return 1

    def describe(self) -> str:
        raise NotImplementedError


@dataclass(frozen=True)
class Ratio(Program):
    a: float
    b: float

    def to_column(self, X, wl):
        return _band(X, wl, self.a) / (_band(X, wl, self.b) + EPS)

    def to_spec(self):
        return SpectralIndexSpec("prog", "ratio", (float(self.a), float(self.b)))

    def bands(self):
        return (float(self.a), float(self.b))

    def describe(self):
        return f"R{int(self.a)}/R{int(self.b)}"


@dataclass(frozen=True)
class NormDiff(Program):
    a: float
    b: float

    def to_column(self, X, wl):
        ba, bb = _band(X, wl, self.a), _band(X, wl, self.b)
        return (ba - bb) / (ba + bb + EPS)

    def to_spec(self):
        return SpectralIndexSpec("prog", "norm_diff", (float(self.a), float(self.b)))

    def bands(self):
        return (float(self.a), float(self.b))

    def describe(self):
        return f"(R{int(self.a)}-R{int(self.b)})/(R{int(self.a)}+R{int(self.b)})"


@dataclass(frozen=True)
class Continuum(Program):
    """Continuum-removed depth at center c between shoulders lo<c<hi (structurally rich)."""
    c: float
    lo: float
    hi: float

    def to_column(self, X, wl):
        rc, rl, rh = _band(X, wl, self.c), _band(X, wl, self.lo), _band(X, wl, self.hi)
        frac = (self.c - self.lo) / (self.hi - self.lo + EPS)
        cont = rl + frac * (rh - rl)
        return 1.0 - rc / (cont + EPS)

    def to_spec(self):
        if self.lo < self.c < self.hi:
            return SpectralIndexSpec("prog", "continuum_depth",
                                     (float(self.c), float(self.lo), float(self.hi)))
        return None

    def bands(self):
        return (float(self.c), float(self.lo), float(self.hi))

    def complexity(self):
        return 2

    def describe(self):
        return f"depth({int(self.c)};{int(self.lo)},{int(self.hi)})"


@dataclass(frozen=True)
class Curvature(Program):
    """Discrete 2nd derivative Rlo - 2*Rc + Rhi (structurally rich; not a simple ratio)."""
    lo: float
    c: float
    hi: float

    def to_column(self, X, wl):
        return _band(X, wl, self.lo) - 2.0 * _band(X, wl, self.c) + _band(X, wl, self.hi)

    def bands(self):
        return (float(self.lo), float(self.c), float(self.hi))

    def complexity(self):
        return 2

    def describe(self):
        return f"curv({int(self.lo)},{int(self.c)},{int(self.hi)})"


@dataclass(frozen=True)
class Combine(Program):
    """A binary op over two sub-programs' columns (composite; structurally rich)."""
    op: str                       # "ratio" | "diff" | "nd"
    left: Program
    right: Program

    def to_column(self, X, wl):
        a = self.left.to_column(X, wl)
        b = self.right.to_column(X, wl)
        if self.op == "ratio":
            return a / (np.abs(b) + EPS)
        if self.op == "diff":
            return a - b
        return (a - b) / (np.abs(a) + np.abs(b) + EPS)   # "nd"

    def canonical_spec(self):
        """Collapse a composite that is ALGEBRAICALLY a simple 2-band ratio / normalized-difference
        in disguise, so the gate's structural tier flags it (#11). Only PROVABLY-EXACT,
        POSITIVITY-SAFE cases fire, and ONLY when both leaves are plain ``Ratio`` over raw
        reflectance bands: ``Combine('ratio')`` uses ``a/(|b|+EPS)`` and ``Ratio`` uses
        ``a/(b+EPS)``, which agree only for positive operands, so a ``Curvature``/``Continuum``/
        ``NormDiff`` leaf (can be negative) is NEVER collapsed. Cases:
          ratio(Ra/Rb, Rc/Rb) -> ratio(a,c);  ratio(Ra/Rb, Ra/Rc) -> ratio(c,b)
          nd(Ra/Rb, Rb/Ra)    -> ratio(a,b) (monotone reparameterization)
          nd(Ra/Rb, Ra/Rc)    -> norm_diff(c,b);  nd(Ra/Rb, Rc/Rb) -> norm_diff(a,c)
        Anything else returns None -> judged by the numeric tiers, exactly as before."""
        l, r = self.left, self.right
        if isinstance(l, Ratio) and isinstance(r, Ratio):
            la, lb, ra, rb = l.a, l.b, r.a, r.b
            if self.op == "ratio":
                if lb == rb:                       # (Ra/Rb)/(Rc/Rb) = Ra/Rc  (shared denominator)
                    return SpectralIndexSpec("prog", "ratio", (float(la), float(ra)))
                if la == ra:                       # (Ra/Rb)/(Ra/Rc) = Rc/Rb  (shared numerator)
                    return SpectralIndexSpec("prog", "ratio", (float(rb), float(lb)))
            elif self.op == "nd":
                if la == rb and lb == ra:          # nd(Ra/Rb, Rb/Ra): monotone in Ra/Rb
                    return SpectralIndexSpec("prog", "ratio", (float(la), float(lb)))
                if la == ra and lb != rb:          # nd(Ra/Rb, Ra/Rc) = (Rc-Rb)/(Rc+Rb) EXACTLY
                    return SpectralIndexSpec("prog", "norm_diff", (float(rb), float(lb)))
                if lb == rb and la != ra:          # nd(Ra/Rb, Rc/Rb) = (Ra-Rc)/(Ra+Rc) EXACTLY
                    return SpectralIndexSpec("prog", "norm_diff", (float(la), float(ra)))
        return None

    def bands(self):
        return tuple(self.left.bands()) + tuple(self.right.bands())

    def complexity(self):
        return 1 + self.left.complexity() + self.right.complexity()

    def describe(self):
        return f"{self.op}({self.left.describe()}, {self.right.describe()})"


# ---------------------------------------------------------------------------
# helpers used by the generator
# ---------------------------------------------------------------------------
def column(program: Program, X: np.ndarray, wl: np.ndarray) -> np.ndarray:
    col = program.to_column(np.asarray(X, dtype=float), np.asarray(wl, dtype=float))
    return np.nan_to_num(np.asarray(col, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)


def is_row_independent(program: Program, X: np.ndarray, wl: np.ndarray,
                       k: int = 5, seed: int = 0) -> bool:
    """Verify f(X)[i] == f(X[[i]])[0] on k sampled rows (the grammar guarantees this; we honor
    the leakage guardrail by checking)."""
    X = np.asarray(X, dtype=float)
    wl = np.asarray(wl, dtype=float)
    full = column(program, X, wl)
    rng = np.random.default_rng(seed)
    idx = rng.choice(X.shape[0], size=min(k, X.shape[0]), replace=False)
    for i in idx:
        one = column(program, X[[i]], wl)[0]
        if not np.isclose(one, full[i], rtol=1e-9, atol=1e-9):
            return False
    return True


def grounded_bands(program: Program, wl: np.ndarray) -> bool:
    """Every operative band in-range and near a known chromophore feature."""
    lo, hi = float(np.min(wl)), float(np.max(wl))
    for b in program.bands():
        if cat.is_out_of_range(b, lo, hi) or cat.band_grounding(b) is None:
            return False
    return True
