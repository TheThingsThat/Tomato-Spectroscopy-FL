"""Named, interpretable NIR features for MILK spectra (960-1690 nm) — the milk analogue of the tomato
vegetation indices in `features.py`.

Motivation: the show_work LLM path (rb_showwork / llm_showwork) reasons threshold rules over PHYSICALLY
NAMED features. On tomato those are PRI/CTR2/NDVI etc.; on milk NIR they don't exist. R30 proved the LLM
CANNOT reason on abstract B-spline coefficients, so to port rb_showwork we hand-build literature-grounded
milk band features (fat/protein/lactose/water overtones + ratios) with LLM-readable meanings.

Our data is normalized TRANSMITTANCE (`Trans_Tot`); the natural feature is band ABSORBANCE A = -log10(T).
The specs (MILK_FEATURES) are populated from the `milk-nir-feature-bank` literature workflow. This module
holds the domain-agnostic EVALUATOR (band-average, ratio, normalized-difference, continuum-depth); it is
inert until MILK_FEATURES is filled.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np

EPS = 1e-6


@dataclass(frozen=True)
class MilkFeature:
    name: str
    kind: str                       # "band" | "ratio" | "normalized_difference" | "continuum_depth"
    bands: Tuple[float, ...]        # wavelengths (nm): band=(c,), ratio/nd=(a,b), continuum_depth=(center,lo,hi)
    window: float = 6.0             # +/- nm averaged around each band (~2 pixels at 2.86 nm/pixel)
    meaning: str = ""               # one-line, LLM-readable
    relevance: str = "general"      # fat | protein | lactose | SCC/mastitis | general


def absorbance(T: np.ndarray) -> np.ndarray:
    """Transmittance -> absorbance A = -log10(T), clipped to avoid log(0)."""
    return -np.log10(np.clip(np.asarray(T, dtype=float), EPS, None))


def _band(A: np.ndarray, wl: np.ndarray, center: float, window: float) -> np.ndarray:
    """Mean absorbance over [center-window, center+window]; nearest pixel if the window is empty."""
    m = (wl >= center - window) & (wl <= center + window)
    if not m.any():
        return A[:, int(np.argmin(np.abs(wl - center)))]
    return A[:, m].mean(axis=1)


def _eval(spec: MilkFeature, A: np.ndarray, wl: np.ndarray) -> np.ndarray:
    b = [_band(A, wl, c, spec.window) for c in spec.bands]
    if spec.kind == "ratio":
        v = b[0] / (b[1] + EPS)
    elif spec.kind == "normalized_difference":
        v = (b[0] - b[1]) / (b[0] + b[1] + EPS)
    elif spec.kind == "continuum_depth":
        c, lo, hi = spec.bands                                   # center + two shoulders
        frac = (c - lo) / (hi - lo + EPS)
        cont = b[1] + frac * (b[2] - b[1])                       # linear continuum between shoulders
        v = b[0] - cont                                         # absorbance depth of the band above baseline
    else:                                                       # "band"
        v = b[0]
    return np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)


def compute_milk_feature_matrix(T: np.ndarray, wavelengths: Sequence[float],
                                specs: Sequence[MilkFeature]) -> Tuple[np.ndarray, List[str]]:
    """(n_samples, n_features) matrix of the named milk features from a transmittance matrix T."""
    A = absorbance(T)
    wl = np.asarray(wavelengths, dtype=float)
    cols = [_eval(s, A, wl) for s in specs]
    F = np.array(cols, dtype=float).T if cols else np.zeros((len(T), 0))
    return F, [s.name for s in specs]


def from_bank(features: Sequence[dict]) -> List[MilkFeature]:
    """Build MilkFeature specs from the literature-workflow bank dicts (name/kind/bands_nm/window_nm/...)."""
    out: List[MilkFeature] = []
    for f in features:
        bands = tuple(float(x) for x in (f.get("bands_nm") or [f["center_nm"]]))
        out.append(MilkFeature(name=f["name"], kind=f.get("kind", "band"), bands=bands,
                               window=float(f.get("window_nm", 6.0) or 6.0),
                               meaning=f.get("meaning_for_llm", ""), relevance=f.get("relevance", "general")))
    return out


# -------------------------------------------------------------------------------------------------
# Literature-grounded milk-NIR feature bank (milk-nir-feature-bank workflow: Sasic & Ozaki 2000/2001,
# Weyer & Lo 2006, Tsenkova aquaphotomics 1999/2001/2019, Diaz-Olivares 2020, Nascimento 2024).
# Bands are in nm; formulas act on ABSORBANCE A(nm) = -log10(transmittance). Band-tuple order matches
# the evaluator: band=(c,), ratio/nd=(numerator, denominator), continuum_depth=(center, lo, hi).
# -------------------------------------------------------------------------------------------------
MILK_FEATURES: List[MilkFeature] = [
    # --- composition bands ---
    MilkFeature("fat_ch2_1210", "band", (1210,), 10, relevance="fat",
                meaning="fat_ch2_1210 = absorbance at the 1210 nm fat C-H band; rises with milk fat."),
    MilkFeature("fat_ch_1150", "band", (1150,), 12, relevance="fat",
                meaning="fat_ch_1150 = absorbance at the secondary 1150 nm fat C-H band; co-moves with fat."),
    MilkFeature("protein_nh_1500", "band", (1500,), 10, relevance="protein",
                meaning="protein_nh_1500 = absorbance at the 1500 nm protein N-H band; rises with protein (and serum protein in mastitis)."),
    MilkFeature("protein_nh2ot_1020", "band", (1020,), 8, relevance="protein",
                meaning="protein_nh2ot_1020 = absorbance at the 1020 nm protein N-H 2nd-overtone; a water-clean protein proxy."),
    MilkFeature("lactose_oh_1060", "band", (1060,), 10, relevance="SCC/mastitis",
                meaning="lactose_oh_1060 = absorbance at the 1060 nm lactose band; drops when lactose falls, a mastitis sign."),
    MilkFeature("water_oh_1450", "band", (1450,), 8, relevance="general",
                meaning="water_oh_1450 = absorbance at the dominant 1450 nm water band; mainly a reference/normalizer."),
    MilkFeature("water_oh_970", "band", (970,), 8, relevance="general",
                meaning="water_oh_970 = absorbance at the 970 nm water 2nd-overtone; a pathlength/normalization reference."),
    MilkFeature("scatter_baseline_1300", "band", (1300,), 12, relevance="general",
                meaning="scatter_baseline_1300 = absorbance in the clear 1300 nm window; a scatter/baseline reference."),
    # --- mastitis-relevant band ---
    MilkFeature("mastitis_water_1440", "band", (1440,), 6, relevance="SCC/mastitis",
                meaning="mastitis_water_1440 = absorbance at the 1440 nm water band; the single band that shifts most between healthy and mastitic milk."),
    # --- ratios / normalized-differences / continuum-depth (scatter-robust) ---
    MilkFeature("fat_water_nd_1210_1450", "normalized_difference", (1210, 1450), 10, relevance="fat",
                meaning="fat_water_nd_1210_1450 = fat-vs-water contrast; higher = more fat relative to water, robust to scatter."),
    MilkFeature("protein_water_ratio_1500_1450", "ratio", (1500, 1450), 10, relevance="protein",
                meaning="protein_water_ratio_1500_1450 = protein band / water band; rises with protein."),
    MilkFeature("mastitis_lactose_depletion_nd", "normalized_difference", (1060, 1450), 10, relevance="SCC/mastitis",
                meaning="mastitis_lactose_depletion_nd = lactose-vs-water contrast; FALLS when lactose drops, a subclinical-mastitis sign."),
    MilkFeature("mastitis_free_bound_water_nd", "normalized_difference", (1412, 1472), 8, relevance="SCC/mastitis",
                meaning="mastitis_free_bound_water_nd = free-vs-bound water balance; RISES when mastitis/ionic change loosens milk water structure."),
    MilkFeature("mastitis_protein_lactose_nd", "normalized_difference", (1510, 1060), 10, relevance="SCC/mastitis",
                meaning="mastitis_protein_lactose_nd = protein-up vs lactose-down contrast; RISES with subclinical mastitis."),
    MilkFeature("fat_continuum_depth_1210", "continuum_depth", (1210, 1100, 1300), 10, relevance="fat",
                meaning="fat_continuum_depth_1210 = height of the 1210 nm fat peak above its 1100-1300 nm baseline; a scatter-robust fat amount."),
]

# Subset shown to the show_work LLM: the 4 mastitis-priority features + composition anchors (8 total).
CORE_MILK_FEATURES: List[str] = [
    "mastitis_lactose_depletion_nd", "mastitis_protein_lactose_nd", "mastitis_free_bound_water_nd",
    "mastitis_water_1440", "lactose_oh_1060", "protein_nh_1500", "fat_ch2_1210",
    "protein_water_ratio_1500_1450",
]

FEATURE_NAMES: List[str] = [s.name for s in MILK_FEATURES]

# Nested feature subsets for the size sweep (core4 subset of core8 subset of core12 subset of all15).
MILK_SUBSETS: dict = {
    "core4": ["mastitis_lactose_depletion_nd", "mastitis_protein_lactose_nd",
              "lactose_oh_1060", "protein_nh_1500"],
    "core8": list(CORE_MILK_FEATURES),
    "core12": list(CORE_MILK_FEATURES) + ["fat_ch_1150", "protein_nh2ot_1020",
                                          "water_oh_1450", "fat_water_nd_1210_1450"],
    "all15": list(FEATURE_NAMES),
}

# Literature-documented COMPOUND reference ranges (milk-feature-ranges workflow). These describe the
# milk COMPONENTS the spectral features track (normal range + subclinical-mastitis change); the derived
# spectral features' own numeric scale is dataset-specific and is supplied at runtime from the training
# data (RoundConfig.attach_ranges). Lactose is the most robust mastitis marker (falls; <4.70% cutoff).
MILK_COMPOUND_RANGES: dict = {
    "fat":     {"normal": "3.4-4.5 % w/w (Holstein ~3.7)",
                "mastitis": "variable, often down (SCM 4.0->2.3%); slight rise = dilution artifact in some regressions",
                "sources": "Bochniarz 2023 J Vet Res 67:251; Malek dos Reis 2013 BMC Vet Res 9:67"},
    "protein": {"normal": "3.0-3.5 % w/w total",
                "mastitis": "total ~unchanged; casein down (3.30->2.92%), whey/serum proteins up",
                "sources": "Bochniarz 2023; Politis 1999 J Dairy Sci (PMID 10575607)"},
    "lactose": {"normal": "4.4-4.9 % w/w (~4.7-4.8)",
                "mastitis": "DOWN - strongest marker; SCM 4.8->4.51%; <4.70% cutoff OR=15.6; ~-0.02%/+100k cells",
                "sources": "Costa 2019 Animals 11(6):1736 (PMC8230553); Bochniarz 2023 (PMC10740323)"},
    "urea":    {"normal": "whole-milk urea ~25-35 mg/dL (MUN 10-16); dataset 9-44 => whole-milk urea",
                "mastitis": "weak/ambiguous; often negatively correlated with SCC at herd level; diet-driven",
                "sources": "Penn State Ext MUN; Kingshay 'Interpreting Milk Urea'"},
    "SCC":     {"normal": "<100 x10^3 cells/mL (healthy)",
                "mastitis": "subclinical >200 x10^3/mL (dataset cutoff); ROC-optimal ~310k",
                "sources": "IDF 1997 / NMC 2001; Kandeel ROC study (PMC6048081)"},
}


def meanings() -> dict:
    """name -> meaning, with the leading 'name = ' stripped (the prompt already prefixes the name)."""
    out = {}
    for s in MILK_FEATURES:
        m = s.meaning
        pre = s.name + " = "
        out[s.name] = m[len(pre):] if m.startswith(pre) else m
    return out
