"""Brute-force pairwise spectral-index construction — the no-LLM control.

This is the machine the project never had: it synthesizes the SAME class of complex
feature the LLM proposes (band ratios R_i/R_j and normalized differences
(R_i-R_j)/(R_i+R_j)) but by exhaustive enumeration over a wavelength grid, not by a
biological prior. Feeding its output to the same downstream learner lets us test whether
the LLM's *choice* of composite adds value over dumb enumeration + classical selection
(experiment E1, plan what-if-we-feed-elegant-quasar).

Both index forms are INHERENTLY scale-invariant: numerator and denominator share each
sample's per-tray gain, so it cancels. No self-normalization is needed on the raw-intensity
spectra (unlike the reciprocal-difference indices ARI/CRI in features.py). Band lookup is the
same nearest-band rule as features._R / features._bi.

Public API:
  enumerate_pairwise(wavelengths, step)        -> (specs, names)          ~1500-1900 candidates
  materialize(specs, X, wavelengths)           -> (M, names)              n_samples x n_specs
  effective_rank(F) / mean_abs_corr(F)         -> diversity/redundancy scalars
  select_by_auc(F, names, y, train_idx, K)     -> top-K by |single-feature AUC-0.5| (data prior)
  select_consistent(F, names, dual_train, ...) -> cross-tray-consistent then top-K (steelman)
  select_random(names, K, rng)                 -> K random specs (null floor)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
from sklearn.metrics import roc_auc_score

from tomato_fl import features as _ft
from tomato_fl.anchors import consistent_features

EPS = _ft.EPS


@dataclass(frozen=True)
class PairSpec:
    kind: str        # "ratio" | "nd"
    a: float         # numerator band (nm)
    b: float         # denominator / second band (nm)

    @property
    def name(self) -> str:
        tag = "r" if self.kind == "ratio" else "nd"
        return f"{tag}_{int(round(self.a))}_{int(round(self.b))}"

    @property
    def meaning(self) -> str:
        a, b = int(round(self.a)), int(round(self.b))
        return (f"R{a}/R{b}: band ratio" if self.kind == "ratio"
                else f"(R{a}-R{b})/(R{a}+R{b}): normalized difference")


# ---------------------------------------------------------------------------
# enumeration
# ---------------------------------------------------------------------------
def band_grid(wavelengths: Sequence[float], step: float = 18.0) -> List[float]:
    """A coarse, evenly spaced grid of target wavelengths inside the data's range.

    ~step nm spacing over [min, max] keeps the candidate pool ~1500-1900 (fine enough to
    hit the literature bands, coarse enough that top-K selection is a real overfitting test)."""
    wl = np.asarray(wavelengths, float)
    lo, hi = float(wl.min()), float(wl.max())
    n = max(2, int(np.floor((hi - lo) / step)) + 1)
    grid = np.linspace(lo, hi, n)
    # snap each grid point to the nearest ACTUAL band so ratios use real measurements
    snapped = sorted({float(wl[_ft._bi(wl, g)]) for g in grid})
    return snapped


def enumerate_pairwise(wavelengths: Sequence[float], step: float = 18.0
                       ) -> Tuple[List[PairSpec], List[str]]:
    """All ordered ratios (a!=b) and unordered normalized differences (a<b) over the grid."""
    grid = band_grid(wavelengths, step)
    specs: List[PairSpec] = []
    for i, a in enumerate(grid):
        for j, b in enumerate(grid):
            if i == j:
                continue
            specs.append(PairSpec("ratio", a, b))        # ratio is ordered (Ra/Rb != Rb/Ra)
            if i < j:
                specs.append(PairSpec("nd", a, b))       # nd is antisymmetric -> a<b only
    names = [s.name for s in specs]
    return specs, names


def materialize(specs: Sequence[PairSpec], X: np.ndarray, wavelengths: Sequence[float]
                ) -> Tuple[np.ndarray, List[str]]:
    """Vectorized (n_samples, n_specs) matrix. Nearest-band lookup == features._R."""
    wl = np.asarray(wavelengths, float)
    X = np.asarray(X, float)
    # cache the column for each distinct band we touch
    bands = sorted({s.a for s in specs} | {s.b for s in specs})
    col = {nm: X[:, _ft._bi(wl, nm)] for nm in bands}
    out = np.empty((X.shape[0], len(specs)), dtype=float)
    for k, s in enumerate(specs):
        Ra, Rb = col[s.a], col[s.b]
        if s.kind == "ratio":
            out[:, k] = Ra / (Rb + EPS)
        else:
            out[:, k] = (Ra - Rb) / (Ra + Rb + EPS)
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    return out, [s.name for s in specs]


# ---------------------------------------------------------------------------
# diversity / redundancy probes  (the missing R38 `composite_failure` probe)
# ---------------------------------------------------------------------------
def _corr(F: np.ndarray) -> np.ndarray:
    F = np.asarray(F, float)
    if F.shape[1] < 2:
        return np.ones((F.shape[1], F.shape[1]))
    C = np.corrcoef(F, rowvar=False)
    return np.nan_to_num(C, nan=0.0)


def effective_rank(F: np.ndarray) -> float:
    """Participation-ratio effective rank of the feature set: (sum lambda)^2 / sum lambda^2 over
    the correlation-matrix eigenvalues. K identical features -> 1; K orthogonal features -> K."""
    if np.asarray(F).shape[1] < 2:
        return float(np.asarray(F).shape[1])
    lam = np.clip(np.linalg.eigvalsh(_corr(F)).real, 0.0, None)
    s = float(lam.sum())
    s2 = float((lam ** 2).sum())
    return float(s * s / s2) if s2 > 0 else 0.0


def mean_abs_corr(F: np.ndarray) -> float:
    """Mean |pairwise correlation| over the off-diagonal (redundancy; higher = more redundant)."""
    K = np.asarray(F).shape[1]
    if K < 2:
        return 0.0
    C = np.abs(_corr(F))
    return float(C[np.triu_indices(K, k=1)].mean())


# ---------------------------------------------------------------------------
# selectors  (all operate on TRAINING rows only -> leakage-clean)
# ---------------------------------------------------------------------------
def _auc_sep(col: np.ndarray, y: np.ndarray) -> float:
    """|AUC - 0.5| of a single feature (direction-agnostic separability). 0 if single-class."""
    y = np.asarray(y)
    if len(set(y.tolist())) < 2:
        return 0.0
    try:
        return abs(float(roc_auc_score(y, col)) - 0.5)
    except Exception:
        return 0.0


def rank_by_auc(F: np.ndarray, names: Sequence[str], y: np.ndarray, train_idx: np.ndarray
                ) -> List[str]:
    """Feature names sorted by descending |AUC-0.5| on the training rows (deterministic)."""
    tr = np.asarray(train_idx, int)
    seps = [(_auc_sep(F[tr, i], y[tr]), n) for i, n in enumerate(names)]
    seps.sort(key=lambda t: (-t[0], t[1]))
    return [n for _s, n in seps]


def select_by_auc(F: np.ndarray, names: Sequence[str], y: np.ndarray,
                  train_idx: np.ndarray, K: int) -> List[str]:
    """Data-driven top-K (the naive brute-force selector; overfits K-of-many on small n)."""
    return rank_by_auc(F, names, y, train_idx)[:K]


def select_consistent(F: np.ndarray, names: Sequence[str], y: np.ndarray, train_idx: np.ndarray,
                      dual_train: Dict[str, Tuple[np.ndarray, np.ndarray]], K: int,
                      min_margin: float = 0.05) -> Tuple[List[str], int]:
    """Steelman brute selector: keep only cross-tray-sign-consistent features (the transfer
    gate, on training trays), then top-K by |AUC-0.5|. If fewer than K are consistent, pad with
    the next-best by AUC to preserve matched-K. Returns (chosen, n_consistent)."""
    consistent = consistent_features(dual_train, list(names), list(names), min_margin=min_margin,
                                     min_agree=None) if dual_train else []
    ranked = rank_by_auc(F, names, y, train_idx)
    chosen = [n for n in ranked if n in set(consistent)][:K]
    if len(chosen) < K:                                   # pad to matched-K, flag the true count
        for n in ranked:
            if n not in chosen:
                chosen.append(n)
            if len(chosen) >= K:
                break
    return chosen[:K], len(consistent)


def select_random(names: Sequence[str], K: int, rng: np.random.Generator) -> List[str]:
    """K distinct random specs — the null 'monkey with a ratio generator' floor."""
    names = list(names)
    K = min(K, len(names))
    idx = rng.choice(len(names), size=K, replace=False)
    return [names[i] for i in idx]
