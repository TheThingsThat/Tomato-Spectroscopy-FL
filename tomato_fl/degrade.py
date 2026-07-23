"""Training-data degradation utilities for the robustness stress test (plan did-we-ever-try-...).

Four axes classical ML is known to struggle with, each applied to the TRAIN rows only (test stays
clean): few-data (subsample), missing bands (MCAR mask + mean-impute), spectral noise (additive
Gaussian), label noise (flip). Plus `DegradedDomain`, a minimal DataDomain over a pre-degraded raw
spectrum so rb_showwork's `run_insight_refinement` proposes from the degraded training spectra.

All functions are deterministic given the rng, operate on COPIES (never mutate the caller's arrays),
and touch only the rows/labels they are told to. See scripts/run_robustness.py.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from tomato_fl import features


# --------------------------------------------------------------------------- degradations
def subsample_balanced(idx: np.ndarray, y: np.ndarray, frac: float,
                       rng: np.random.Generator) -> np.ndarray:
    """A class-proportion-preserving subset keeping ~`frac` of `idx` (>=1 per class). frac>=1 -> unchanged."""
    idx = np.asarray(idx)
    if frac >= 1.0:
        return idx
    y = np.asarray(y)
    pos = idx[y[idx] == 1]; neg = idx[y[idx] == 0]
    kp = max(1, int(round(len(pos) * frac))); kn = max(1, int(round(len(neg) * frac)))
    sel = np.concatenate([rng.permutation(pos)[:kp], rng.permutation(neg)[:kn]])
    return rng.permutation(sel)


def mask_and_impute_bands(X: np.ndarray, rows: np.ndarray, p: float,
                          rng: np.random.Generator) -> np.ndarray:
    """MCAR at the (row, band) CELL level on `rows`: mask fraction `p` of cells, impute each with the
    per-band mean over `rows` (train mean). Returns a degraded COPY (test rows untouched)."""
    Xo = np.array(X, dtype=float, copy=True)
    if p <= 0:
        return Xo
    rows = np.asarray(rows)
    band_mean = Xo[rows].mean(axis=0)                                   # train per-band mean (pre-mask)
    sub = Xo[rows]
    mask = rng.random(sub.shape) < p
    Xo[rows] = np.where(mask, np.broadcast_to(band_mean, sub.shape), sub)
    return Xo


def mask_contiguous_bands(X: np.ndarray, rows: np.ndarray, p: float,
                          rng: np.random.Generator) -> np.ndarray:
    """STRUCTURED missingness: blank ONE contiguous band region covering fraction `p` of the band
    axis (a dead detector / spectrometer segment) on `rows`, at a random start, imputing every masked
    band with its per-band mean over `rows` (so the region collapses to a flat mean curve — all
    band-SHAPE information there is destroyed). Contrast with the cell-level MCAR of
    `mask_and_impute_bands`, which mean-imputation shrugs off. Returns a COPY (test rows untouched)."""
    Xo = np.array(X, dtype=float, copy=True)
    if p <= 0:
        return Xo
    rows = np.asarray(rows)
    nb = Xo.shape[1]
    w = min(nb, int(round(p * nb)))
    if w <= 0:
        return Xo
    start = int(rng.integers(0, nb - w + 1)) if nb - w > 0 else 0
    band_mean = Xo[rows].mean(axis=0)                                  # per-band train mean (pre-mask)
    cols = np.arange(start, start + w)
    Xo[np.ix_(rows, cols)] = np.broadcast_to(band_mean[cols], (len(rows), w))
    return Xo


def add_spectral_noise(X: np.ndarray, rows: np.ndarray, sigma_frac: float,
                       rng: np.random.Generator) -> np.ndarray:
    """Additive Gaussian noise on `rows`, scaled to `sigma_frac` x the per-band train std. COPY."""
    Xo = np.array(X, dtype=float, copy=True)
    if sigma_frac <= 0:
        return Xo
    rows = np.asarray(rows)
    band_std = Xo[rows].std(axis=0) + 1e-9
    Xo[rows] = Xo[rows] + rng.normal(0.0, 1.0, Xo[rows].shape) * (sigma_frac * band_std)
    return Xo


def flip_labels(y: np.ndarray, rows: np.ndarray, q: float,
                rng: np.random.Generator) -> np.ndarray:
    """Flip a fraction `q` of the labels at `rows` (binary 0/1). COPY (test labels untouched)."""
    yo = np.array(y, copy=True)
    rows = np.asarray(rows)
    k = int(round(q * len(rows)))
    if k <= 0:
        return yo
    flip = rng.choice(rows, size=k, replace=False)
    yo[flip] = 1 - yo[flip]
    return yo


# --------------------------------------------------------------------------- domain over a degraded spectrum
class DegradedDomain:
    """Minimal DataDomain (duck-typed) over a pre-degraded raw spectrum + labels, so the LLM
    proposal loop (round_loop.run_insight_refinement) grounds rules on the DEGRADED training data.
    Implements exactly what the loop calls: load / compute_features / feature_subset / class_names."""
    name = "tomato_degraded"

    def __init__(self, X: np.ndarray, y: np.ndarray, groups: np.ndarray, wavelengths: np.ndarray):
        self._X = np.asarray(X, float)
        self._y = np.asarray(y)
        self._groups = np.asarray(groups)
        self._wl = np.asarray(wavelengths, float)

    def load(self):
        return self._X, self._y, self._groups, {"wavelengths": self._wl}

    def compute_features(self, X, meta) -> Tuple[np.ndarray, List[str]]:
        return features.compute_feature_matrix(X, meta["wavelengths"])

    def feature_subset(self) -> List[str]:
        return list(features.CORE_FEATURES)

    def class_names(self) -> Dict[int, str]:
        return {0: "healthy", 1: "diseased"}
