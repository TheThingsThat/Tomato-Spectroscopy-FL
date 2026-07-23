"""Induced cross-instrument COVARIATE drift — the foil to the Tray1 CONCEPT shift.

The project's signature failure is Tray1: P(y|x) inverts (concept shift), it is undetectable
label-free, and no representation/classifier/head survives it. This module manufactures the OTHER
half of the shift dichotomy that the corpus never actually induced: a covariate shift where P(x)
changes but P(y|x) is intact — a different instrument/calibration measuring the same biology.

Prediction under this drift (measured, not assumed, in scripts/run_drift.py): the transfer-safety
AUC-sign gate does NOT fire (signs preserved -> "safe"), the mirror image of Tray1 where it does;
and scale-invariant narrow-band NAMED indices (ratios/normalized-differences over bands that sit
close together, so a smooth multiplicative field nearly cancels) degrade LESS than whole-spectrum
B-spline coefficients, which encode the very shape the drift distorts.

All components are physically-motivated instrument differences applied to a chosen set of `rows`
(the deployment/target instrument), P(y|x) untouched:
  gain   : global multiplicative throughput factor (detector sensitivity).
  tilt   : multiplicative spectral tilt, factor = 1 + tilt*(2u-1), u = wavelength normalized to [0,1]
           (a wavelength-dependent throughput / lamp-colour difference; the shape-distorting term).
  offset : additive baseline (dark current / stray light), constant across bands.
  slope  : additive baseline slope, +slope*(2u-1) (a sloping baseline).
  warp_nm: wavelength-axis miscalibration; the target reports at nominal wl_i the reflectance the
           sample actually has at wl_i + warp_nm (linear-interpolated resample).

NOTE on normalization: the B-spline representation is mean-normalized (spectrum_norm="mean"), so a
PURE global `gain` cancels for B-spline too and does not separate the representations — the tilt /
additive / warp terms are what a mean-normalized shape code cannot absorb. `drift_spec` therefore
scales all components together per severity level.
"""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np


def _norm_wl(wl: np.ndarray) -> np.ndarray:
    wl = np.asarray(wl, float)
    lo, hi = float(wl.min()), float(wl.max())
    return (wl - lo) / (hi - lo + 1e-12)                      # 0..1 across the band axis


def apply_drift(X: np.ndarray, wl: np.ndarray, rows: Sequence[int],
                gain: float = 1.0, tilt: float = 0.0, offset: float = 0.0,
                slope: float = 0.0, warp_nm: float = 0.0) -> np.ndarray:
    """Return a COPY of X with a synthetic covariate drift applied to `rows` only.

    reported = interp_{wl<-wl+warp_nm}( X * (gain*(1 + tilt*(2u-1))) + (offset + slope*(2u-1)) )
    where u = wavelength normalized to [0,1]. `rows` may be empty (returns an unchanged copy).
    """
    X = np.array(X, dtype=float, copy=True)
    wl = np.asarray(wl, float)
    rows = np.asarray(rows, dtype=int)
    if rows.size == 0:
        return X
    u = _norm_wl(wl)
    mult = gain * (1.0 + tilt * (2.0 * u - 1.0))             # (n_bands,) multiplicative field
    add = offset + slope * (2.0 * u - 1.0)                   # (n_bands,) additive baseline
    sub = X[rows] * mult[None, :] + add[None, :]
    if warp_nm:
        # miscalibrated axis: at nominal wl_i the instrument reports reflectance at wl_i + warp_nm
        query = wl + float(warp_nm)
        sub = np.vstack([np.interp(query, wl, row) for row in sub])
    X[rows] = sub
    return X


# Severity ladder (index 0 = clean identity). Each level scales every component together; the
# absolute additive terms are set by the runner via ref_scale (a reflectance scale) so `offset`/
# `slope` are meaningful regardless of whether X is reflectance in [0,1] or percent.
_MODES = ("gain", "tilt", "baseline", "warp", "combined")


def drift_spec(mode: str, level: float, ref_scale: float = 1.0) -> Dict[str, float]:
    """Kwargs for apply_drift for a named `mode` at severity `level` (0 = clean).

    level is a unit severity (0..1-ish); the caller sweeps e.g. [0, 0.33, 0.66, 1.0]. ref_scale
    scales the additive components to the data's reflectance magnitude (median |X|).
    """
    if mode not in _MODES:
        raise ValueError(f"unknown drift mode {mode!r}; choose from {_MODES}")
    L = float(level)
    spec = dict(gain=1.0, tilt=0.0, offset=0.0, slope=0.0, warp_nm=0.0)
    if mode == "gain":                          # pure global throughput (mean-norm absorbs it — a control)
        spec["gain"] = 1.0 + 0.5 * L
    elif mode == "tilt":                         # pure shape-distorting spectral tilt
        spec["tilt"] = 0.30 * L
    elif mode == "baseline":                     # pure additive offset + slope
        spec["offset"] = 0.03 * ref_scale * L
        spec["slope"] = 0.03 * ref_scale * L
    elif mode == "warp":                         # pure wavelength miscalibration
        spec["warp_nm"] = 4.0 * L
    elif mode == "combined":                     # realistic all-at-once cross-instrument drift
        spec["gain"] = 1.0 + 0.5 * L
        spec["tilt"] = 0.20 * L
        spec["offset"] = 0.02 * ref_scale * L
        spec["slope"] = 0.02 * ref_scale * L
        spec["warp_nm"] = 4.0 * L
    return spec


def modes() -> Sequence[str]:
    return _MODES
