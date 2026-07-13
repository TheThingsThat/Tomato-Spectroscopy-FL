"""Literature-grounded feature engineering for tomato VIS/NIR disease spectra.

LUMIR principle: NEVER feed raw spectra to the LLM -- compress each spectrum to a
small set of named, rounded, physically meaningful scalars. These become both the
inputs the rules reference and the compact text rendered into LLM prompts.

Design constraints for THIS dataset (see memory: tomato-fl-project):
  * Range is 380-1021 nm only -> NO SWIR. The 1200/1450/1600 nm water/structure
    bands the disease literature uses are OUT of range; only the ~970 nm water
    band is available. Every feature below stays within 380-1021 nm.
  * Values are raw per-tray intensities, not reflectance. Raw magnitude does NOT
    transfer across trays (this is exactly why leave-one-tray-out collapses).
    So we prefer SCALE-INVARIANT features: normalized indices, simple ratios,
    red-edge POSITION, and continuum-removed band DEPTHS. Absolute levels are
    self-normalized (divided by the spectrum's own mean) before use.

Each feature carries a `scale_invariant` flag and a one-line meaning, so rules
built on them are auditable and we can report which features drive cross-tray
transfer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

EPS = 1e-9


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    scale_invariant: bool
    meaning: str


# Order is fixed: it defines the feature-matrix column order and prompt order.
FEATURE_SPECS: List[FeatureSpec] = [
    FeatureSpec("NDVI", True, "(NIR800-Red670)/(NIR800+Red670): canopy greenness/vigor"),
    FeatureSpec("NDRE", True, "(NIR800-RE710)/(NIR800+RE710): red-edge NDVI, chlorophyll"),
    FeatureSpec("GNDVI", True, "(NIR800-Green550)/(NIR800+Green550): green NDVI"),
    FeatureSpec("PSRI", True, "(Red670-Blue450)/RE710: plant senescence/stress"),
    FeatureSpec("SR", True, "NIR800/Red670: simple ratio vigor"),
    FeatureSpec("GI", True, "Green550/Red670: greenness index"),
    FeatureSpec("Cl_rededge", True, "R750/R720-1: red-edge chlorophyll index"),
    FeatureSpec("CIgreen", True, "R750/R550-1: green chlorophyll index"),
    FeatureSpec("PRI", True, "(R531-R570)/(R531+R570): photochemical reflectance"),
    FeatureSpec("BRI2", True, "R450/R690: blue/red stress ratio"),
    FeatureSpec("CTR2", True, "R695/R760: Carter stress index"),
    FeatureSpec("mNDVI705", True, "(R750-R705)/(R750+R705-2*R445): modified red-edge NDVI"),
    FeatureSpec("REP_nm", True, "red-edge position (nm of max 1st-deriv in 680-750): blue-shifts with chlorosis"),
    FeatureSpec("rededge_slope", True, "max red-edge 1st-deriv normalized by window mean"),
    FeatureSpec("red_trough_depth", True, "continuum-removed depth of the ~670-690 chlorophyll well"),
    FeatureSpec("water970_depth", True, "continuum-removed depth of the ~970 nm water band"),
    FeatureSpec("nir_plateau_norm", False, "mean R[780-900] / mean(spectrum): self-normalized NIR level"),
    FeatureSpec("green_peak_norm", False, "mean R[540-560] / mean(spectrum): self-normalized green level"),
    # --- NIR-shape features: where THIS dataset's disease signal actually lives
    #     (~928-953 nm relative dip in diseased; see 00_eda/PHASE0_FINDINGS.md #3) ---
    FeatureSpec("nir940_depth", True, "continuum-removed depth at ~940 nm (shoulders 900/1000): the diseased NIR dip"),
    FeatureSpec("nir_ratio_930_860", True, "R930/R860: NIR dip vs NIR shoulder"),
    FeatureSpec("nir_ratio_950_800", True, "R950/R800: deep-NIR vs NIR plateau"),
    FeatureSpec("WBI", True, "R900/R970: water band index (in-range)"),
    FeatureSpec("nir_slope_900_1000", True, "normalized slope of R over 900-1000 nm"),
    # --- disease-specific literature indices for bacterial spot (Xanthomonas perforans):
    #     water-soaking + pheophytin-browning + carotenoid/anthocyanin stress pigments — biological
    #     axes ORTHOGONAL to the greenness/red-edge cluster above (diversifies the bank). All
    #     scale-invariant; ARI/CRI reciprocal forms are computed on the self-normalized spectrum. ---
    FeatureSpec("NPQI", True, "(R415-R435)/(R415+R435): normalized phaeophytinization (chlorophyll->brown necrosis)"),
    FeatureSpec("SIPI", True, "(R800-R445)/(R800-R680): structure-insensitive pigment (carotenoid:chlorophyll)"),
    FeatureSpec("NPCI", True, "(R680-R430)/(R680+R430): normalized pigment/chlorophyll ratio, senescence"),
    FeatureSpec("NDWI970", True, "(R900-R970)/(R900+R970): normalized water index (water-soaking, in-range)"),
    FeatureSpec("PSSRb", True, "R800/R635: pigment-specific simple ratio (chlorophyll-b)"),
    FeatureSpec("CRI", True, "mean*(1/R510-1/R550): carotenoid reflectance index (self-normalized, scale-free)"),
    FeatureSpec("ARI", True, "mean*(1/R550-1/R700): anthocyanin reflectance index (self-normalized, scale-free)"),
]

FEATURE_NAMES: List[str] = [f.name for f in FEATURE_SPECS]
SCALE_INVARIANT: List[str] = [f.name for f in FEATURE_SPECS if f.scale_invariant]

# Curated interpretable basis (top-8 by single-feature AUC; see
# 00_eda/feature_probe.py). This compact VIS+NIR mix holds IID 0.85 / LOTO 0.80,
# close to the 300-band raw spectrum (0.94 / 0.85) but nameable. Rules are built
# on these by default; the rest stay available as secondary context.
CORE_FEATURES: List[str] = [
    "PRI", "CTR2", "nir_ratio_930_860", "NDRE",
    "nir_plateau_norm", "WBI", "nir_ratio_950_800", "red_trough_depth",
    # bacterial-spot disease-specific additions: strongest single-feature AUC AND transfer-safe
    # (do NOT invert on the concept-shifted Tray1, unlike the red-edge indices) — see verify probe.
    "ARI", "NDWI970",
]


# ---------------------------------------------------------------------------
# band helpers
# ---------------------------------------------------------------------------
def _bi(wavelengths: np.ndarray, target_nm: float) -> int:
    """Index of the band nearest `target_nm`."""
    return int(np.argmin(np.abs(wavelengths - target_nm)))


def _R(spec: np.ndarray, wavelengths: np.ndarray, target_nm: float) -> float:
    return float(spec[_bi(wavelengths, target_nm)])


def _window_mean(spec: np.ndarray, wavelengths: np.ndarray, lo: float, hi: float) -> float:
    m = (wavelengths >= lo) & (wavelengths <= hi)
    return float(spec[m].mean()) if m.any() else float(spec[_bi(wavelengths, (lo + hi) / 2)])


def _continuum_depth(spec: np.ndarray, wavelengths: np.ndarray,
                     shoulder_lo: float, feature_nm: float, shoulder_hi: float) -> float:
    """Band depth via straight-line continuum removal between two shoulders.

    depth = 1 - R(feature) / continuum(feature); scale-invariant (a ratio).
    Positive depth = an absorption well at `feature_nm`.
    """
    r1 = _R(spec, wavelengths, shoulder_lo)
    r2 = _R(spec, wavelengths, shoulder_hi)
    rf = _R(spec, wavelengths, feature_nm)
    cont = r1 + (r2 - r1) * (feature_nm - shoulder_lo) / (shoulder_hi - shoulder_lo + EPS)
    return float(1.0 - rf / (cont + EPS))


def _red_edge(spec: np.ndarray, wavelengths: np.ndarray) -> Tuple[float, float]:
    """(REP nm, normalized slope) from the 1st derivative over 680-750 nm."""
    m = (wavelengths >= 680) & (wavelengths <= 750)
    if m.sum() < 3:
        return float("nan"), float("nan")
    wl = wavelengths[m]
    d = np.gradient(spec[m], wl)
    k = int(np.argmax(d))
    win_mean = float(spec[m].mean()) + EPS
    return float(wl[k]), float(d[k] / win_mean)


def _slope_norm(spec: np.ndarray, wavelengths: np.ndarray, lo: float, hi: float) -> float:
    """Least-squares slope of R over [lo,hi], normalized by window mean (scale-free)."""
    m = (wavelengths >= lo) & (wavelengths <= hi)
    if m.sum() < 2:
        return float("nan")
    wl = wavelengths[m]
    s = np.polyfit(wl, spec[m], 1)[0]
    return float(s / (float(spec[m].mean()) + EPS))


# ---------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------
def compute_features(spec: np.ndarray, wavelengths: np.ndarray) -> Dict[str, float]:
    """Compute the named feature dict for a single spectrum."""
    R = lambda nm: _R(spec, wavelengths, nm)
    blue450, green550, green531, green570 = R(450), R(550), R(531), R(570)
    red670, red690, red695, re705, re710, re720 = R(670), R(690), R(695), R(705), R(710), R(720)
    re445, nir750, nir760, nir800 = R(445), R(750), R(760), R(800)
    nir860, nir900, nir930, nir950, nir970 = R(860), R(900), R(930), R(950), R(970)
    b415, b430, b435, b510, r635, r680, r700 = R(415), R(430), R(435), R(510), R(635), R(680), R(700)
    spec_mean = float(spec.mean()) + EPS

    rep_nm, rededge_slope = _red_edge(spec, wavelengths)

    feats: Dict[str, float] = {
        "NDVI": (nir800 - red670) / (nir800 + red670 + EPS),
        "NDRE": (nir800 - re710) / (nir800 + re710 + EPS),
        "GNDVI": (nir800 - green550) / (nir800 + green550 + EPS),
        "PSRI": (red670 - blue450) / (re710 + EPS),
        "SR": nir800 / (red670 + EPS),
        "GI": green550 / (red670 + EPS),
        "Cl_rededge": nir750 / (re720 + EPS) - 1.0,
        "CIgreen": nir750 / (green550 + EPS) - 1.0,
        "PRI": (green531 - green570) / (green531 + green570 + EPS),
        "BRI2": blue450 / (red690 + EPS),
        "CTR2": red695 / (nir760 + EPS),
        "mNDVI705": (nir750 - re705) / (nir750 + re705 - 2 * re445 + EPS),
        "REP_nm": rep_nm,
        "rededge_slope": rededge_slope,
        "red_trough_depth": _continuum_depth(spec, wavelengths, 550, 680, 750),
        "water970_depth": _continuum_depth(spec, wavelengths, 920, 970, 1010),
        "nir_plateau_norm": _window_mean(spec, wavelengths, 780, 900) / spec_mean,
        "green_peak_norm": _window_mean(spec, wavelengths, 540, 560) / spec_mean,
        "nir940_depth": _continuum_depth(spec, wavelengths, 900, 940, 1000),
        "nir_ratio_930_860": nir930 / (nir860 + EPS),
        "nir_ratio_950_800": nir950 / (nir800 + EPS),
        "WBI": nir900 / (nir970 + EPS),
        "nir_slope_900_1000": _slope_norm(spec, wavelengths, 900, 1000),
        # disease-specific (bacterial spot) — orthogonal pigment/water axes, scale-invariant
        "NPQI": (b415 - b435) / (b415 + b435 + EPS),
        "SIPI": (nir800 - re445) / (nir800 - r680 + EPS),
        "NPCI": (r680 - b430) / (r680 + b430 + EPS),
        "NDWI970": (nir900 - nir970) / (nir900 + nir970 + EPS),
        "PSSRb": nir800 / (r635 + EPS),
        "CRI": spec_mean * (1.0 / (b510 + EPS) - 1.0 / (green550 + EPS)),
        "ARI": spec_mean * (1.0 / (green550 + EPS) - 1.0 / (r700 + EPS)),
    }
    return {k: float(feats[k]) for k in FEATURE_NAMES}


def compute_feature_matrix(X: np.ndarray, wavelengths: np.ndarray
                           ) -> Tuple[np.ndarray, List[str]]:
    """Vectorized over samples -> (F[n_samples, n_features], FEATURE_NAMES)."""
    rows = [compute_features(X[i], wavelengths) for i in range(X.shape[0])]
    F = np.array([[r[name] for name in FEATURE_NAMES] for r in rows], dtype=float)
    return F, list(FEATURE_NAMES)


def render_features(feats: Dict[str, float], sigfigs: int = 3,
                    only: List[str] | None = None) -> str:
    """Compact, hallucination-safe text encoding for an LLM prompt.

    Rounds to few sig figs (LUMIR's long-decimal pitfall) and keeps REP in nm.
    e.g. "NDVI=0.61, NDRE=0.28, ..., REP_nm=718".
    """
    names = only or FEATURE_NAMES
    parts = []
    for n in names:
        v = feats.get(n, float("nan"))
        if n == "REP_nm":
            parts.append(f"{n}={v:.0f}")
        else:
            parts.append(f"{n}={_round_sig(v, sigfigs)}")
    return ", ".join(parts)


def _round_sig(x: float, sig: int) -> float:
    if x == 0 or not np.isfinite(x):
        return 0.0 if x == 0 else float(x)
    from math import floor, log10
    return round(x, -int(floor(log10(abs(x)))) + (sig - 1))
