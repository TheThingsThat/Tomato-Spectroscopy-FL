"""Canonicalization + the data-driven rediscovery screen (gate Stage 3, guardrail G2).

The screen answers: "is this evolved feature a rediscovery of a known index, or genuinely
new?" Two tiers, a candidate is flagged if EITHER fires (structural catches exact twins;
numeric catches band-offset twins like GRR=R573/R696 and monotone reparameterizations that
structural misses):

  1. STRUCTURAL — canonicalize the expression to a ``SpectralIndexSpec`` (reusing
     ``index_bridge`` + ``spec.py``) and test canonical-tuple equality (same kind, bands
     within a nearest-band tolerance) against the catalogue.
  2. NUMERIC-above-EMPIRICAL-NULL — NOT a fixed corr>=0.95 (guardrail G2). Vegetation indices
     are collinear by construction, so a fixed cut both false-flags novels that merely load on
     the chlorophyll axis and misses noisy twins. Instead we CALIBRATE: draw many random band
     templates (features that are NOT deliberate rediscoveries), measure how much each
     resembles its nearest known index, and flag a candidate only if it resembles a known
     index MORE than that random baseline's upper quantile. Similarity = max(|Pearson|,
     |Spearman|) so sign flips and monotone reparameterizations are caught. We compute this
     BOTH on the raw columns AND on columns residualized against the dominant shared PC (so a
     rediscovery of an OFF-axis index isn't masked by the chlorophyll gradient), each vs its
     own calibrated null.

The score is GRADED (a percentile in the null), not a bare boolean, so the acceptance test
can report a false-rediscovery rate and a graded separation, per G2.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from tomato_fl.agent.spec import SpectralIndexSpec
from tomato_fl.discovery import catalogue as cat
from tomato_fl.features import EPS as featmod_EPS
from tomato_fl.sdaap import index_bridge as ib

Program = Union[SpectralIndexSpec, dict, str]


# ---------------------------------------------------------------------------
# canonicalization
# ---------------------------------------------------------------------------
def to_canonical(program: Program, name: str = "candidate") -> Optional[SpectralIndexSpec]:
    """Best-effort map an evolved expression to a canonical ``SpectralIndexSpec``.

    Accepts a ``SpectralIndexSpec`` (pass-through), a dict
    ``{name, formula, template?, wavelengths_nm?}``, or a bare formula string. Returns None
    for anything outside the band-math grammar (compound/coefficient/shape forms) — those are
    handled by the numeric tier only.
    """
    if isinstance(program, SpectralIndexSpec):
        return program
    if isinstance(program, str):
        formula, explicit, wl_field, nm = program, None, [], name
    elif isinstance(program, dict):
        formula = str(program.get("formula") or "")
        explicit = program.get("template")
        wl_field = program.get("wavelengths_nm") or []
        nm = str(program.get("name") or name)
    else:
        return None
    template, wls = ib._clean_template(formula, wl_field, explicit)
    if not template or len(wls) != ib._n_operands(template):
        return None
    try:
        return SpectralIndexSpec.from_index_bridge(nm, template, wls)
    except (ValueError, TypeError):
        return None


def structural_match(spec: Optional[SpectralIndexSpec], tol_nm: float = 12.0
                     ) -> Optional[str]:
    """Name of the catalogued index whose canonical form the spec matches (same kind, every
    band within ``tol_nm``), or None. Order-sensitive: bands_nm[0] is the subject band, so a
    ratio and its reciprocal do NOT match structurally (the numeric tier catches reciprocals
    via |Pearson|)."""
    if spec is None:
        return None
    for known in cat.KNOWN_INDEX_SPECS:
        if known.kind != spec.kind or len(known.bands_nm) != len(spec.bands_nm):
            continue
        if all(abs(a - b) <= tol_nm for a, b in zip(known.bands_nm, spec.bands_nm)):
            return known.name
    return None


# ---------------------------------------------------------------------------
# numeric similarity helpers
# ---------------------------------------------------------------------------
def _zscore(M: np.ndarray) -> np.ndarray:
    M = np.asarray(M, dtype=float)
    if M.ndim == 1:
        M = M[:, None]
    mu = M.mean(axis=0, keepdims=True)
    sd = M.std(axis=0, keepdims=True)
    sd = np.where(sd < 1e-12, 1.0, sd)               # constant column -> zeros after centering
    Z = (M - mu) / sd
    Z[:, (M.std(axis=0) < 1e-12)] = 0.0
    return Z


def _rank(M: np.ndarray) -> np.ndarray:
    """Average ranks per column (for Spearman = Pearson-on-ranks)."""
    M = np.asarray(M, dtype=float)
    if M.ndim == 1:
        M = M[:, None]
    out = np.empty_like(M)
    n = M.shape[0]
    for j in range(M.shape[1]):
        order = np.argsort(M[:, j], kind="mergesort")
        ranks = np.empty(n, dtype=float)
        ranks[order] = np.arange(n, dtype=float)
        # average ties
        col = M[order, j]
        i = 0
        while i < n:
            k = i
            while k + 1 < n and col[k + 1] == col[i]:
                k += 1
            if k > i:
                ranks[order[i:k + 1]] = (i + k) / 2.0
            i = k + 1
        out[:, j] = ranks
    return out


def _pearson_to_cols(c: np.ndarray, M: np.ndarray) -> np.ndarray:
    """|Pearson| of vector c (n,) against every column of M (n,k) -> (k,)."""
    zc = _zscore(c).ravel()
    zM = _zscore(M)
    n = zc.shape[0]
    r = (zM.T @ zc) / n
    return np.abs(np.nan_to_num(r, nan=0.0))




# ---------------------------------------------------------------------------
# the screen
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RediscoveryResult:
    is_rediscovery: bool         # NOT novel: fired on any of the three signals below
    category: str                # "named_structural" | "named_numeric" | "family" | "novel"
    score: float                 # graded [0,1] rediscovery confidence
    nearest: Optional[str]       # nearest known index / "family:ratio_573_696" / None
    named_similarity: float      # max combined similarity to a NAMED catalogue index
    named_threshold: float       # calibrated null threshold for the named-numeric tier
    family_similarity: float     # max |corr| to the brute-force enumerable ratio/ND family
    family_threshold: float      # fixed high threshold for "essentially an enumerable ratio"


class RediscoveryScreen:
    """Calibrated three-signal rediscovery detector (guardrail G2). Fit once per
    (X, wavelengths); reused per candidate. A candidate is NOVEL only if it clears ALL three:

      1. named_structural  -- canonical-form match to a NAMED catalogue index.
      2. named_numeric     -- similarity to a NAMED index above a DATA-DRIVEN null (catches
                              monotone reparameterizations; NOT a fixed corr threshold).
      3. family            -- numerically indistinguishable (|corr| >= family_thr) from SOME
                              brute-force enumerable band ratio / normalized difference. This
                              is the strong bar that makes "novel" mean "not reachable by dumb
                              enumeration" (echoes pairwise_features, the no-LLM control). It
                              is what flags green/red-ratio variants like GRR=R573/R696, which
                              are numerically distinct from every NAMED index (max ~0.72) yet
                              are trivially a band ratio.

    MEASURED LIMITATION (not hidden — quantified by scripts/run_gate_acceptance.py): "novel" is
    largely STRUCTURAL — a simple 2-band ratio/nd/difference is auto-flagged (signal 3), and any
    curvature/continuum/composite escapes it, so novelty ~= "structurally richer than a simple
    ratio, and not a named index (signals 1-2)". The numeric backstop (signal 2) is calibrated to
    the random-template null (threshold ~0.97 on the real data), so a STRUCTURALLY-RICH but
    NOISY reparameterization of a named index (|corr|~0.85-0.95, e.g. NDVI + moderate noise) sits
    BELOW that threshold and passes as novel. This is not a fixable-by-threshold bug: on the
    collinear vegetation axis there is no clean cut separating a noisy twin from a genuine novel
    loading on the same latent factor. The acceptance test MEASURES the recall vs noise instead of
    claiming completeness (per guardrail G2: measure recall, do not claim it).
    """

    def __init__(self, X: np.ndarray, wavelengths: Sequence[float], *,
                 n_random: int = 400, n_pc: int = 1, quantile: float = 0.99,
                 family_step: float = 18.0, family_threshold: float = 0.98, seed: int = 0):
        X = np.asarray(X, dtype=float)
        wl = np.asarray(wavelengths, dtype=float)
        self.quantile = float(quantile)
        self.family_threshold = float(family_threshold)
        K, self.names = cat.known_index_matrix(X, wl)          # n x 30 (named indices)
        self.K = K
        self.K_rank = _rank(K)
        self._P = self._dominant_directions(K, n_pc)           # shared chlorophyll/greenness axis
        self.Kr = self._residualize(K)
        # enumerable ratio/ND family (the "dumb enumeration" reference)
        self.Fam, self.fam_names = cat.family_matrix(X, wl, step=family_step)
        self.Fam_rank = _rank(self.Fam) if self.Fam.shape[1] else self.Fam
        # calibrate the NAMED-numeric null from random (non-rediscovery) band templates
        R = self._random_templates(X, wl, n_random, seed)      # n x n_random
        Rr = self._residualize(R)
        null = np.array([self._named_similarity(R[:, [i]], Rr[:, [i]])[0]
                         for i in range(R.shape[1])], dtype=float)
        self.null = null
        self.named_threshold = float(np.quantile(null, quantile)) if null.size else 0.95

    # -- fit-time helpers ---------------------------------------------------
    @staticmethod
    def _dominant_directions(K: np.ndarray, n_pc: int) -> np.ndarray:
        Z = _zscore(K)
        if n_pc <= 0 or Z.shape[1] == 0:
            return np.zeros((Z.shape[0], 0))
        U, _s, _Vt = np.linalg.svd(Z, full_matrices=False)
        return U[:, :n_pc]

    def _residualize(self, M: np.ndarray) -> np.ndarray:
        Z = _zscore(M)
        if self._P.shape[1] == 0:
            return Z
        return Z - self._P @ (self._P.T @ Z)

    @staticmethod
    def _random_templates(X: np.ndarray, wl: np.ndarray, n_random: int, seed: int
                          ) -> np.ndarray:
        rng = np.random.default_rng(seed)
        n_bands = wl.size
        cols = []
        for _ in range(n_random):
            i, j = rng.integers(0, n_bands, size=2)
            if i == j:
                j = (j + 1) % n_bands
            a, b = X[:, i], X[:, j]
            col = a / (b + featmod_EPS) if rng.random() < 0.5 else (a - b) / (a + b + featmod_EPS)
            cols.append(np.nan_to_num(col, nan=0.0, posinf=0.0, neginf=0.0))
        return np.array(cols, dtype=float).T if cols else np.zeros((X.shape[0], 0))

    # -- scoring ------------------------------------------------------------
    def _named_similarity(self, col: np.ndarray, col_r: np.ndarray) -> Tuple[float, int]:
        """Max over NAMED indices of max(|Pearson|, |Spearman|, |Pearson-on-residual|)."""
        c = col.ravel()
        pear = _pearson_to_cols(c, self.K)
        spear = _pearson_to_cols(_rank(c[:, None]).ravel(), self.K_rank)
        pear_r = _pearson_to_cols(col_r.ravel(), self.Kr)
        sims = np.maximum.reduce([pear, spear, pear_r])
        k = int(np.argmax(sims)) if sims.size else -1
        return (float(sims[k]) if k >= 0 else 0.0), k

    def _family_similarity(self, col: np.ndarray) -> Tuple[float, int]:
        """Max over the enumerable ratio/ND family of max(|Pearson|, |Spearman|) — raw (no
        residualization: we are asking 'is this literally an enumerable band ratio?')."""
        if self.Fam.shape[1] == 0:
            return 0.0, -1
        c = col.ravel()
        pear = _pearson_to_cols(c, self.Fam)
        spear = _pearson_to_cols(_rank(c[:, None]).ravel(), self.Fam_rank)
        sims = np.maximum(pear, spear)
        k = int(np.argmax(sims))
        return float(sims[k]), k

    def score(self, col: np.ndarray, spec: Optional[SpectralIndexSpec] = None
              ) -> RediscoveryResult:
        col = np.asarray(col, dtype=float).ravel()
        matched = structural_match(spec)
        # PRIMARY family signal is STRUCTURAL and grid-independent: a candidate whose canonical
        # form is a 2-band ratio / normalized-difference / difference IS a simple enumerable
        # band-math index by construction (this is what robustly flags GRR=ratio(573,696), which
        # numerically decorrelates from named indices because R696 sits on the steep red edge).
        structural_family = spec is not None and spec.kind in ("ratio", "norm_diff", "difference")
        col_r = self._residualize(col[:, None])[:, 0]
        named_sim, k = self._named_similarity(col[:, None], col_r[:, None])
        named_nearest = self.names[k] if k >= 0 else None
        fam_sim, fk = self._family_similarity(col[:, None])       # numeric secondary net
        named_flag = named_sim > self.named_threshold
        family_flag = structural_family or fam_sim >= self.family_threshold
        if matched:
            category, nearest = "named_structural", matched
        elif named_flag:
            category, nearest = "named_numeric", named_nearest
        elif family_flag:
            category = "family"
            nearest = (f"{spec.kind}({','.join(str(int(b)) for b in spec.bands_nm)})"
                       if structural_family else
                       (f"family:{self.fam_names[fk]}" if fk >= 0 else "family"))
        else:
            category, nearest = "novel", None
        is_redisc = category != "novel"
        named_pct = float((self.null <= named_sim).mean()) if self.null.size else 0.0
        score = (1.0 if matched else
                 1.0 if structural_family else
                 max(named_pct, fam_sim if family_flag else named_pct))
        return RediscoveryResult(
            is_rediscovery=is_redisc, category=category, score=float(score), nearest=nearest,
            named_similarity=named_sim, named_threshold=self.named_threshold,
            family_similarity=fam_sim, family_threshold=self.family_threshold)
