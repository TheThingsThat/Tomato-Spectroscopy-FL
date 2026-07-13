"""B-spline functional-data representation of a spectrum (the lab-standard preprocessing).

This mirrors the representation used by the prior lab work on THIS dataset:
  * Zhou, Amini, Ampatzidis, Reisi Gahrooei, "Integrating Federated Learning and
    Hyperspectral Imaging for Early Detection of Tomato Disease," IEEE URTC 2025 —
    "B-spline feature extraction ... number of B-spline basis functions set to 10,
    using grid search optimization."
  * Arnab Debnath's ESI6617 functional-data course project (same functional rep).

Idea (functional data analysis): treat each spectrum as a smooth function of
wavelength, f(lambda). Fit a FIXED cubic B-spline basis (shared knots across ALL
samples) and take the per-sample basis COEFFICIENTS as features. Because the basis
is shared, the coefficient vectors are directly comparable across samples/trays and
form a compact (n_basis-dim) functional summary of the whole curve — a smooth
alternative to the named VIS/NIR indices in `tomato_fl.features`.

Scale note (see `tomato_fl.features` docstring + memory tomato-fl-project): raw
per-tray intensity does NOT transfer across trays. Fitting on RAW curves bakes the
per-tray magnitude into c0.. and transfers poorly under leave-one-tray-out. So we
optionally normalize each spectrum to SHAPE before projecting (`spectrum_norm`);
default "mean" (divide by the spectrum's own mean) matches how `features.py`
self-normalizes its level features. `spectrum_norm="none"` reproduces the paper
literally (raw curve). The concept inversion on Tray1 is representation-invariant
(already confirmed on indices + full spectrum + Arnab's B-splines), so we expect
this to lift the NORMAL trays toward the paper's held-out numbers but NOT to fix
Tray1 — see [[prior-lab-paper-zhou2025]] / [[todo-bspline-features]].
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
from scipy.interpolate import BSpline

EPS = 1e-9
DEFAULT_N_BASIS = 10          # grid-searched optimum in the lab paper
DEFAULT_DEGREE = 3            # cubic
NORM_MODES = ("none", "mean", "l2", "snv")


def bspline_design(wavelengths: np.ndarray, n_basis: int = DEFAULT_N_BASIS,
                   degree: int = DEFAULT_DEGREE) -> Tuple[np.ndarray, np.ndarray]:
    """Fixed clamped cubic B-spline design matrix over the wavelength grid.

    Returns (B, knots) where B has shape (n_wavelengths, n_basis) and each COLUMN is
    one basis function evaluated on the grid. Knots are clamped (endpoints repeated
    degree+1 times) with uniformly-spaced interior knots — deterministic and shared
    by every spectrum, so coefficients are comparable across samples.
    """
    if n_basis < degree + 1:
        raise ValueError(f"n_basis ({n_basis}) must be >= degree+1 ({degree + 1})")
    wl = np.asarray(wavelengths, dtype=float)
    wl0, wl1 = float(wl.min()), float(wl.max())
    n_interior = n_basis - degree - 1
    interior = np.linspace(wl0, wl1, n_interior + 2)[1:-1]         # drop the two endpoints
    knots = np.r_[[wl0] * (degree + 1), interior, [wl1] * (degree + 1)]
    B = BSpline.design_matrix(np.clip(wl, wl0, wl1), knots, degree).toarray()
    return B, knots


def _normalize(X: np.ndarray, mode: str) -> np.ndarray:
    """Per-spectrum normalization to SHAPE (removes non-transferable magnitude)."""
    if mode == "none":
        return X
    if mode == "mean":
        return X / (X.mean(axis=1, keepdims=True) + EPS)
    if mode == "l2":
        return X / (np.linalg.norm(X, axis=1, keepdims=True) + EPS)
    if mode == "snv":                                              # standard normal variate
        mu = X.mean(axis=1, keepdims=True)
        sd = X.std(axis=1, keepdims=True) + EPS
        return (X - mu) / sd
    raise ValueError(f"unknown spectrum_norm {mode!r}; choose from {NORM_MODES}")


def bspline_feature_names(n_basis: int = DEFAULT_N_BASIS) -> List[str]:
    return [f"bspline_c{i}" for i in range(n_basis)]


def bspline_peak_wavelengths(wavelengths: np.ndarray, n_basis: int = DEFAULT_N_BASIS,
                             degree: int = DEFAULT_DEGREE) -> np.ndarray:
    """Wavelength (nm) at which each shared basis function attains its maximum on the grid.

    Gives every otherwise-abstract coefficient a physical anchor: the band it mainly weights.
    Deterministic (fixed basis). Shape (n_basis,)."""
    B, _ = bspline_design(wavelengths, n_basis=n_basis, degree=degree)
    wl = np.asarray(wavelengths, dtype=float)
    return wl[np.argmax(B, axis=0)]


def bspline_coef_meanings(wavelengths: np.ndarray, n_basis: int = DEFAULT_N_BASIS,
                          degree: int = DEFAULT_DEGREE, spectrum_norm: str = "mean"):
    """name -> plain-language meaning for each B-spline coefficient (for the show-work prompt).

    The coefficients are abstract functional weights, so we anchor each to the wavelength its
    basis peaks at: c_i tracks the smoothed (mean-normalised) reflectance level near that band.
    Honest — it IS the lstsq coefficient — but gives the weak client a physical hook to reason on."""
    peaks = bspline_peak_wavelengths(wavelengths, n_basis=n_basis, degree=degree)
    wl = np.asarray(wavelengths, dtype=float)
    lo, hi = float(wl.min()), float(wl.max())
    norm = {"none": "raw", "mean": "mean-normalised", "l2": "L2-normalised",
            "snv": "SNV-standardised"}.get(spectrum_norm, spectrum_norm)
    out = {}
    for i in range(n_basis):
        out[f"bspline_c{i}"] = (
            f"weight of shared cubic B-spline basis #{i} of {n_basis} over {lo:.0f}-{hi:.0f} nm "
            f"(fit to the {norm} curve); this basis peaks near {peaks[i]:.0f} nm, so the coefficient "
            f"tracks the smoothed reflectance level around {peaks[i]:.0f} nm (higher = brighter there)")
    return out


def compute_bspline_matrix(X: np.ndarray, wavelengths: np.ndarray,
                           n_basis: int = DEFAULT_N_BASIS, degree: int = DEFAULT_DEGREE,
                           spectrum_norm: str = "mean") -> Tuple[np.ndarray, List[str]]:
    """Project every spectrum onto a shared B-spline basis -> (C, names).

    C has shape (n_samples, n_basis): C[i] are the least-squares coefficients that
    best reconstruct the (normalized) i-th spectrum from the shared basis. Fully
    deterministic (fixed basis + lstsq), pure numpy/scipy, no network.
    """
    X = np.asarray(X, dtype=float)
    B, _ = bspline_design(wavelengths, n_basis=n_basis, degree=degree)
    Xn = _normalize(X, spectrum_norm)
    # Solve B @ c = s for every sample at once: (n_wl, n_basis) @ (n_basis, n_samples)
    coef, *_ = np.linalg.lstsq(B, Xn.T, rcond=None)               # (n_basis, n_samples)
    C = np.ascontiguousarray(coef.T, dtype=float)                 # (n_samples, n_basis)
    return C, bspline_feature_names(n_basis)


def reconstruction_error(X: np.ndarray, wavelengths: np.ndarray,
                         n_basis: int = DEFAULT_N_BASIS, degree: int = DEFAULT_DEGREE,
                         spectrum_norm: str = "mean") -> float:
    """Mean relative L1 error of reconstructing the (normalized) curves from C.

    A diagnostic of how much curve detail the n_basis functional summary keeps.
    """
    B, _ = bspline_design(wavelengths, n_basis=n_basis, degree=degree)
    Xn = _normalize(np.asarray(X, dtype=float), spectrum_norm)
    C, _ = compute_bspline_matrix(X, wavelengths, n_basis, degree, spectrum_norm)
    recon = C @ B.T
    return float(np.abs(recon - Xn).mean() / (np.abs(Xn).mean() + EPS))
