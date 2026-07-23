"""One spectral index spec + one evaluator, merging the two divergent per-dataset validators.

We shipped TWO parallel implementations of "the same" band math — `sdaap/index_bridge.py`
(tomato) and `milk_features.py` (milk) — and they disagree on FIVE axes. Even `ratio` is a
different function in each:

    axis                tomato (index_bridge + features)     milk (milk_features)
    ----------------    ---------------------------------    ------------------------------
    band extraction     _R  = NEAREST single pixel           _band = mean over +/- window_nm
    continuum order     (lo, center, hi)                     (center, lo, hi)
    continuum form      1 - rf/cont  (ratio, dimensionless,  b0 - cont  (difference,
                        scale-invariant)                     absorbance units)
    modality            raw X as given                       absorbance(T) applied INTERNALLY
    EPS                 1e-9                                 1e-6

WHY THIS IS DANGEROUS, not merely untidy: a merged evaluator that silently picks one
convention does not just return a wrong number. The value flows into
`bootstrap.gate_and_template` -> its AUC-SIGN decides the rule direction ->
`build_worked_example` renders that direction into the LLM prompt. A sign flip publishes a
worked example that tells the model the wrong physics. No test catches it today, because
neither dataset ever exercises the other's path.

So every divergent axis is EXPLICIT here and defaulted by nobody:
  * `bands_nm` is CANONICAL (center, lo, hi) -> `bands_nm[0]` is the subject band for EVERY
    kind (band/ratio/norm_diff/difference all use operand 0 as primary). One rule, no
    per-kind memory. tomato's (lo, center, hi) is reordered at the PARSE boundary, never in
    the evaluator.
  * `lo < center < hi` is ENFORCED (milk had this guard; tomato did not). It is also what
    makes a mis-ordered (lo, center, hi) spec RAISE instead of silently computing.
  * `eps` and `window_nm` live on the validator/spec rather than being baked constants.

`SpectralValidator` is port-locked against BOTH originals at rtol 1e-12 (tests/test_spec.py).
That test is the reason this merge is safe, and it did not exist before.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

KINDS = ("band", "ratio", "norm_diff", "difference", "continuum_depth")
_ALIASES = {"normalized_difference": "norm_diff", "nd": "norm_diff"}
ARITY: Dict[str, int] = {"band": 1, "ratio": 2, "norm_diff": 2, "difference": 2,
                         "continuum_depth": 3}

# Numeric conventions of the two originals — pass the matching one to port-lock that dataset.
EPS_TOMATO = 1e-9          # features.EPS
EPS_MILK = 1e-6            # milk_features.EPS


def canon_kind(kind: str) -> str:
    k = _ALIASES.get(str(kind).strip().lower(), str(kind).strip().lower())
    if k not in KINDS:
        raise ValueError(f"unknown kind {kind!r}; choose from {KINDS}")
    return k


@dataclass(frozen=True)
class SpectralIndexSpec:
    """One computable index.

    bands_nm is CANONICAL: bands_nm[0] is ALWAYS the subject band.
        band            (center,)
        ratio           (numerator, denominator)
        norm_diff       (a, b)              -> (a-b)/(a+b)
        difference      (a, b)              -> a-b
        continuum_depth (center, lo, hi)    -> lo and hi are the shoulders
    """
    name: str
    kind: str
    bands_nm: Tuple[float, ...]
    window_nm: float = 0.0                  # 0.0 == nearest-pixel (index_bridge semantics)
    depth_form: str = "ratio"               # "ratio" (tomato) | "difference" (milk)
    on: str = "raw"                         # "raw" (tomato) | "absorbance" (milk)
    meaning: str = ""
    relevance: str = "general"

    def __post_init__(self):
        object.__setattr__(self, "kind", canon_kind(self.kind))
        object.__setattr__(self, "bands_nm", tuple(float(b) for b in self.bands_nm))
        if self.depth_form not in ("ratio", "difference"):
            raise ValueError(f"depth_form must be 'ratio' or 'difference'; got {self.depth_form!r}")
        if self.on not in ("raw", "absorbance"):
            raise ValueError(f"on must be 'raw' or 'absorbance'; got {self.on!r}")
        need = ARITY[self.kind]
        if len(self.bands_nm) != need:
            raise ValueError(f"{self.name!r}: kind {self.kind!r} needs {need} band(s); "
                             f"got {len(self.bands_nm)} {self.bands_nm}")
        if self.kind == "continuum_depth":
            c, lo, hi = self.bands_nm
            # The guard milk had and tomato lacked. It is ALSO what makes a spec written in
            # tomato's (lo, center, hi) order RAISE here instead of silently mis-computing.
            if not (lo < c < hi):
                raise ValueError(
                    f"{self.name!r}: continuum_depth needs lo < center < hi in CANONICAL order "
                    f"(center, lo, hi); got center={c}, lo={lo}, hi={hi}. If this came from "
                    f"index_bridge it is in (lo, center, hi) order — reorder at the parse boundary.")

    @classmethod
    def from_index_bridge(cls, name: str, template: str, wavelengths: Sequence[float],
                          **kw) -> "SpectralIndexSpec":
        """Parse-boundary adapter for tomato: (lo, center, hi) -> canonical (center, lo, hi)."""
        k = canon_kind(template)
        w = tuple(float(x) for x in wavelengths)
        if k == "continuum_depth":
            lo, c, hi = w                                   # index_bridge._template_fn's order
            w = (c, lo, hi)
        kw.setdefault("window_nm", 0.0)                     # nearest pixel
        kw.setdefault("depth_form", "ratio")                # 1 - rf/cont
        kw.setdefault("on", "raw")
        return cls(name=name, kind=k, bands_nm=w, **kw)

    @classmethod
    def from_milk_feature(cls, mf) -> "SpectralIndexSpec":
        """Parse-boundary adapter for milk: bands are ALREADY canonical (center, lo, hi)."""
        return cls(name=mf.name, kind=canon_kind(mf.kind), bands_nm=tuple(mf.bands),
                   window_nm=float(mf.window), depth_form="difference", on="absorbance",
                   meaning=getattr(mf, "meaning", ""), relevance=getattr(mf, "relevance", "general"))


class SpectralValidator:
    """Validate + evaluate specs against ONE wavelength grid.

    Replaces `index_bridge.finalize_candidates`'s range/arity checks and
    `milk_index_proposer.validate_index_dict` with a single parameterized path. The
    wavelength range is DERIVED from the grid (as index_bridge already did — its
    "380-1021 nm hard constraint" docstring was stale); milk hardcoded it as a default arg
    in two signatures.
    """

    def __init__(self, wavelengths: Sequence[float], *, eps: float = EPS_TOMATO,
                 kinds: Optional[Set[str]] = None, range_tol: float = 1e-6,
                 absorbance_floor: float = EPS_MILK):
        self.wl = np.asarray(wavelengths, dtype=float)
        if self.wl.ndim != 1 or self.wl.size < 2:
            raise ValueError("wavelengths must be a 1-D grid with >= 2 bands")
        self.eps = float(eps)
        self.kinds = set(kinds) if kinds else set(KINDS)      # `allow_bands` collapses to "band" in kinds
        self.range_tol = float(range_tol)
        self.absorbance_floor = float(absorbance_floor)
        self.lo, self.hi = float(self.wl.min()), float(self.wl.max())

    # -- validation -----------------------------------------------------------
    def validate(self, spec: SpectralIndexSpec) -> Optional[str]:
        """None if acceptable, else a human-readable drop reason (never printed — returned,
        so callers can log a `dropped` list instead of milk's stdout prints)."""
        if spec.kind not in self.kinds:
            return f"kind {spec.kind!r} not allowed here (allowed: {sorted(self.kinds)})"
        for b in spec.bands_nm:
            if not (self.lo - self.range_tol <= b <= self.hi + self.range_tol):
                return f"out-of-range band {b:.1f} nm (grid {self.lo:.0f}-{self.hi:.0f} nm)"
        return None

    def filter(self, specs: Sequence[SpectralIndexSpec]
               ) -> Tuple[List[SpectralIndexSpec], List[dict]]:
        keep, dropped, seen = [], [], set()
        for s in specs:
            why = self.validate(s)
            if why:
                dropped.append({"name": s.name, "bands": s.bands_nm, "reason": why}); continue
            if s.name in seen:
                dropped.append({"name": s.name, "bands": s.bands_nm, "reason": "duplicate name"}); continue
            seen.add(s.name); keep.append(s)
        return keep, dropped

    # -- evaluation -----------------------------------------------------------
    def _signal(self, X: np.ndarray, on: str) -> np.ndarray:
        if on == "absorbance":                                # milk: A = -log10(T), clipped
            return -np.log10(np.clip(np.asarray(X, dtype=float), self.absorbance_floor, None))
        return np.asarray(X, dtype=float)

    def _band(self, S: np.ndarray, center: float, window: float) -> np.ndarray:
        """window == 0 -> nearest pixel (index_bridge._R); else mean over +/- window
        (milk_features._band, which also falls back to nearest pixel on an empty window)."""
        if window > 0:
            m = (self.wl >= center - window) & (self.wl <= center + window)
            if m.any():
                return S[:, m].mean(axis=1)
        return S[:, int(np.argmin(np.abs(self.wl - center)))]

    def eval(self, spec: SpectralIndexSpec, X: np.ndarray) -> np.ndarray:
        """(n_samples,) column for one spec."""
        S = self._signal(X, spec.on)
        b = [self._band(S, c, spec.window_nm) for c in spec.bands_nm]
        e = self.eps
        if spec.kind == "band":
            v = b[0]
        elif spec.kind == "ratio":
            v = b[0] / (b[1] + e)
        elif spec.kind == "norm_diff":
            v = (b[0] - b[1]) / (b[0] + b[1] + e)
        elif spec.kind == "difference":
            v = b[0] - b[1]
        else:                                                 # continuum_depth, canonical (c, lo, hi)
            c, lo, hi = spec.bands_nm
            frac = (c - lo) / (hi - lo + e)
            cont = b[1] + frac * (b[2] - b[1])                # linear continuum between shoulders
            v = (1.0 - b[0] / (cont + e)) if spec.depth_form == "ratio" else (b[0] - cont)
        return np.nan_to_num(np.asarray(v, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)

    def matrix(self, specs: Sequence[SpectralIndexSpec], X: np.ndarray
               ) -> Tuple[np.ndarray, List[str]]:
        cols = [self.eval(s, X) for s in specs]
        F = np.array(cols, dtype=float).T if cols else np.zeros((len(X), 0), dtype=float)
        return F, [s.name for s in specs]

    def meanings(self, specs: Sequence[SpectralIndexSpec]) -> Dict[str, str]:
        return {s.name: s.meaning for s in specs}
