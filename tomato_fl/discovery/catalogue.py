"""Canonical known-index catalogue + chromophore-band table for the novelty gate.

This is the reference the rediscovery screen (``canonicalize.py`` / gate Stage 3) uses to
decide whether an evolved feature is a rediscovery of a known index, and the physical-
grounding table gate Stage 2 checks operative bands against.

The 30 tomato indices in ``features.FEATURE_SPECS`` split two ways:

  * SPEC-EXPRESSIBLE (18): exact canonical ``SpectralIndexSpec`` band-math (ratio /
    norm_diff / continuum_depth). ``SpectralValidator.eval`` reproduces ``features.py`` for
    these (port-locked in ``tests/test_discovery_catalogue.py``), so they support STRUCTURAL
    matching (canonical tuple equality up to a nearest-band tolerance) on top of numeric.
  * NUMERIC-ONLY (12): compound / shape / offset forms the 5-kind grammar cannot express
    (PSRI, mNDVI705, SIPI, CRI, ARI, Cl_rededge, CIgreen, REP_nm, the slopes, the plateau/
    green means). These are compared to a candidate NUMERICALLY only.

The numeric reference column for EVERY known index is ``features.compute_feature_matrix``
(row-independent — the same values the rest of the pipeline uses), so the screen never
re-implements band math. The ratio/ND *family* is additionally enumerable via
``pairwise_features`` so band-OFFSET twins (e.g. GRR=R573/R696 vs GI=R550/R670, R48's
greenness variants) are caught numerically even when they miss structurally.

WHY a data-driven screen, not a fixed corr>=0.95 (guardrail G2): vegetation indices are
collinear by construction (2-3 latent factors), so a fixed threshold both false-flags
genuine novels that load on the chlorophyll axis and misses noisy/shifted true twins. The
catalogue only supplies the reference; ``canonicalize.py`` owns the null.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from tomato_fl import features as featmod
from tomato_fl import pairwise_features as pw
from tomato_fl.agent.spec import SpectralIndexSpec

# ---------------------------------------------------------------------------
# Canonical band-math forms for the spec-expressible known indices.
# bands_nm[0] is ALWAYS the subject band (numerator / difference-lead / continuum center);
# continuum_depth is CANONICAL (center, lo, hi) with lo < center < hi (see spec.py).
# These band tuples are transcribed from features.compute_features (verified against it in
# tests/test_discovery_catalogue.py at rtol 1e-9).
# ---------------------------------------------------------------------------
_CANONICAL: List[Tuple[str, str, Tuple[float, ...]]] = [
    ("NDVI", "norm_diff", (800.0, 670.0)),
    ("NDRE", "norm_diff", (800.0, 710.0)),
    ("GNDVI", "norm_diff", (800.0, 550.0)),
    ("PRI", "norm_diff", (531.0, 570.0)),
    ("NPQI", "norm_diff", (415.0, 435.0)),
    ("NPCI", "norm_diff", (680.0, 430.0)),
    ("NDWI970", "norm_diff", (900.0, 970.0)),
    ("SR", "ratio", (800.0, 670.0)),
    ("GI", "ratio", (550.0, 670.0)),
    ("CTR2", "ratio", (695.0, 760.0)),
    ("BRI2", "ratio", (450.0, 690.0)),
    ("nir_ratio_930_860", "ratio", (930.0, 860.0)),
    ("nir_ratio_950_800", "ratio", (950.0, 800.0)),
    ("WBI", "ratio", (900.0, 970.0)),
    ("PSSRb", "ratio", (800.0, 635.0)),
    ("red_trough_depth", "continuum_depth", (680.0, 550.0, 750.0)),
    ("water970_depth", "continuum_depth", (970.0, 920.0, 1010.0)),
    ("nir940_depth", "continuum_depth", (940.0, 900.0, 1000.0)),
]


def _meaning(name: str) -> str:
    for f in featmod.FEATURE_SPECS:
        if f.name == name:
            return f.meaning
    return ""


KNOWN_INDEX_SPECS: List[SpectralIndexSpec] = [
    SpectralIndexSpec(name=n, kind=k, bands_nm=b, window_nm=0.0,
                      depth_form="ratio", on="raw", meaning=_meaning(n))
    for (n, k, b) in _CANONICAL
]

SPEC_EXPRESSIBLE_NAMES: List[str] = [s.name for s in KNOWN_INDEX_SPECS]
NUMERIC_ONLY_NAMES: List[str] = [n for n in featmod.FEATURE_NAMES
                                 if n not in set(SPEC_EXPRESSIBLE_NAMES)]

# name -> canonical spec, for O(1) structural lookup by the rediscovery screen.
SPEC_BY_NAME: Dict[str, SpectralIndexSpec] = {s.name: s for s in KNOWN_INDEX_SPECS}


# ---------------------------------------------------------------------------
# Chromophore / physical grounding table (gate Stage 2).
# Each entry: label -> (center_nm, tol_nm). A candidate's operative bands are "grounded" if
# every band sits within tol of SOME entry. Bands the 380-1021 nm tomato grid cannot see
# (SWIR water/protein) are listed as OUT_OF_RANGE so a proposal citing them is flagged, not
# silently nearest-pixel-snapped. Centers follow features.py's documented physics.
# ---------------------------------------------------------------------------
CHROMOPHORE_BANDS: Dict[str, Tuple[float, float]] = {
    "blue_absorption": (450.0, 25.0),        # chlorophyll/carotenoid blue Soret band
    "carotenoid_510": (510.0, 20.0),
    "green_peak": (550.0, 20.0),             # green reflectance peak (chlorophyll)
    "xanthophyll_531": (531.0, 12.0),        # PRI xanthophyll-cycle band
    "chlorophyll_red_well": (670.0, 25.0),   # red chlorophyll absorption well (670-690)
    "anthocyanin_700": (700.0, 20.0),
    "red_edge": (720.0, 35.0),               # red-edge inflection region 685-755
    "nir_plateau": (830.0, 90.0),            # cell-structure NIR scattering plateau 740-920
    "nir_scatter_dip": (940.0, 40.0),        # the ~928-953 nm diseased dip (this dataset)
    "water_970": (970.0, 25.0),              # in-range water band
}

# Known chromophore bands OUTSIDE the tomato grid — cite one and Stage 2 flags "out of range".
OUT_OF_RANGE_BANDS: Dict[str, Tuple[float, float]] = {
    "water_1200": (1200.0, 30.0),
    "water_1450": (1450.0, 40.0),
    "protein_cellulose_1730": (1730.0, 40.0),
    "water_1940": (1940.0, 40.0),
}


def band_grounding(nm: float) -> Optional[str]:
    """Return the chromophore label a band is grounded in, or None if it matches no known
    absorption feature (in or out of range). Nearest match within tolerance wins."""
    best_label, best_dist = None, np.inf
    for label, (center, tol) in {**CHROMOPHORE_BANDS, **OUT_OF_RANGE_BANDS}.items():
        d = abs(float(nm) - center)
        if d <= tol and d < best_dist:
            best_label, best_dist = label, d
    return best_label


def is_out_of_range(nm: float, wl_lo: float, wl_hi: float, tol: float = 1e-6) -> bool:
    return not (wl_lo - tol <= float(nm) <= wl_hi + tol)


# ---------------------------------------------------------------------------
# Numeric reference columns (the same 30 values the rest of the pipeline computes).
# ---------------------------------------------------------------------------
def known_index_matrix(X: np.ndarray, wavelengths: Sequence[float]
                       ) -> Tuple[np.ndarray, List[str]]:
    """(F[n_samples, 30], names) — every known index computed row-independently."""
    return featmod.compute_feature_matrix(np.asarray(X, dtype=float),
                                          np.asarray(wavelengths, dtype=float))


def family_matrix(X: np.ndarray, wavelengths: Sequence[float], step: float = 18.0
                  ) -> Tuple[np.ndarray, List[str]]:
    """Brute-force enumerated ratio/normalized-difference family over a coarse band grid,
    materialized as columns. Secondary numeric net for band-OFFSET rediscoveries the 30
    named indices do not directly contain. Reuses pairwise_features (the no-LLM control)."""
    wl = np.asarray(wavelengths, dtype=float)
    specs, _names = pw.enumerate_pairwise(wl, step=step)
    M, names = pw.materialize(specs, np.asarray(X, dtype=float), wl)
    return M, names
