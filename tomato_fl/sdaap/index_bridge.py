"""Bridge SDAAP's index/technique recommendations to computable spectral features.

SDAAP answers at the technique/chemometric-method level and sometimes names concrete
indices. This module turns those recommendations into `IndexSpec`s the client loop can
actually evaluate, in three ways:

  1. KNOWN index name  -> one of our existing 23 features (features.FEATURE_SPECS).
  2. NEW index formula -> compute it fresh from raw spectra via a small set of
     parameterized templates (ratio / norm_diff / difference / continuum_depth),
     evaluated with the EXISTING band helpers (features._R / _continuum_depth).
     (User decision Q2: "compute new indices".)
  3. technique/mechanism keyword -> a family of our existing features.

Hard constraint: this dataset is 380-1021 nm. Any recommended wavelength outside that
range is DROPPED and logged (the disease literature's SWIR bands are unreachable here).
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from tomato_fl import features as featmod


def _normalize(s: str) -> str:
    """NFKC-normalize and fold the many unicode dashes/hyphens (U+2010..2015, U+2212)
    to ASCII '-' so LLM output like 'Red‑Edge' (U+2011) matches our ASCII aliases."""
    s = unicodedata.normalize("NFKC", str(s or ""))
    for dash in "‐‑‒–—―−":
        s = s.replace(dash, "-")
    return re.sub(r"\s+", " ", s).strip()


def _safe_name(name: str, fallback: str) -> str:
    """A valid rule-token feature name (\\w+). Prefers a parenthetical acronym
    (e.g. 'Green/Red Ratio (GRR)' -> 'GRR'), else slugifies, else the fallback."""
    name = _normalize(name)
    m = re.search(r"\(([A-Za-z][A-Za-z0-9_]{1,15})\)", name)
    cand = m.group(1) if m else re.sub(r"[^0-9A-Za-z]+", "_", name).strip("_")
    if not cand:
        cand = fallback
    if cand[0].isdigit():
        cand = "idx_" + cand
    return cand

# ---- lexicon: alias (lowercased) -> our existing feature name ----
KNOWN_INDEX_LEXICON: Dict[str, str] = {
    "ndvi": "NDVI", "normalized difference vegetation index": "NDVI",
    "ndre": "NDRE", "normalized difference red edge": "NDRE", "red-edge ndvi": "NDRE",
    "gndvi": "GNDVI", "green ndvi": "GNDVI",
    "psri": "PSRI", "plant senescence reflectance index": "PSRI",
    "sr": "SR", "simple ratio": "SR",
    "gi": "GI", "greenness index": "GI",
    "cl_rededge": "Cl_rededge", "clre": "Cl_rededge", "red-edge chlorophyll index": "Cl_rededge",
    "cire": "Cl_rededge",
    "cigreen": "CIgreen", "green chlorophyll index": "CIgreen",
    "pri": "PRI", "photochemical reflectance index": "PRI",
    "bri2": "BRI2", "blue reflectance index": "BRI2",
    "ctr2": "CTR2", "carter": "CTR2", "carter stress index": "CTR2", "ctr": "CTR2",
    "mndvi705": "mNDVI705", "modified red-edge ndvi": "mNDVI705",
    "rep": "REP_nm", "red-edge position": "REP_nm", "red edge position": "REP_nm",
    "wbi": "WBI", "water band index": "WBI", "water index": "WBI",
}

# NOTE (Phase B): the old MECHANISM_FAMILIES keyword->family fan-out was REMOVED. It mapped a
# mechanism keyword in a recommendation's NAME to a whole family of existing features, which on
# the real run fanned "...Chlorophyll...(TCARI)" into [CTR2, red_trough_depth, CIgreen,
# Cl_rededge, NDRE] — silently injecting CTR2 and NDRE, the Tray1 INVERTERS. Canonical-form
# resolution now lives in `tomato_fl.sdaap.index_library.match_named` (grid-independent).

_TEMPLATES = ("ratio", "norm_diff", "difference", "continuum_depth")


@dataclass
class IndexSpec:
    """A computable index: either an EXISTING feature or a NEW templated formula."""
    name: str
    kind: str                                   # "existing" | "new"
    feature: Optional[str] = None               # existing: the FEATURE_SPECS name
    template: Optional[str] = None              # new: one of _TEMPLATES
    wavelengths: Tuple[float, ...] = ()         # new: nm operands (order per template)
    meaning: str = ""
    rationale: str = ""
    source: str = ""


def _existing_meaning(fname: str) -> str:
    for f in featmod.FEATURE_SPECS:
        if f.name == fname:
            return f.meaning
    return "(scalar feature)"


def _formula_meaning(template: str, wls: Sequence[float]) -> str:
    w = [f"R{int(round(x))}" for x in wls]
    if template == "ratio":
        return f"{w[0]}/{w[1]}: literature-recommended band ratio"
    if template == "norm_diff":
        return f"({w[0]}-{w[1]})/({w[0]}+{w[1]}): literature-recommended normalized difference"
    if template == "difference":
        return f"{w[0]}-{w[1]}: literature-recommended band difference"
    if template == "continuum_depth":
        return f"continuum-removed depth at {w[1]} (shoulders {w[0]}/{w[2]})"
    return "(literature index)"


def _parse_wavelengths(formula: str) -> List[float]:
    """Ordered, de-duplicated R<nm> operands from a formula like '(R800-R680)/(R800+R680)'."""
    seen, out = set(), []
    for m in re.finditer(r"R\s*_?\s*(\d{3,4})", _normalize(formula), flags=re.IGNORECASE):
        nm = float(m.group(1))
        if nm not in seen:
            seen.add(nm)
            out.append(nm)
    return out


def _clean_template(formula: str, wls_field: Sequence[float], explicit: Optional[str] = None
                    ) -> Tuple[Optional[str], List[float]]:
    """Infer a template ONLY when the formula is a CLEAN band expression.

    Returns (template, wavelengths). A formula is REJECTED (-> (None, wls)) if it carries a
    numeric coefficient (e.g. TCARI's 0.2), extra terms, or does not reduce to exactly a
    2-band ratio/norm_diff/difference. This stops a compound index being silently
    mis-computed as a bare 2-band ratio. continuum_depth is honored only via an explicit
    `template` field (it cannot be reliably parsed from a formula string)."""
    if explicit in _TEMPLATES:
        need = _n_operands(explicit)
        wls = [float(w) for w in (list(wls_field) or _parse_wavelengths(formula))][:need]
        return (explicit, wls) if len(wls) == need else (None, wls)
    f = _normalize(formula)
    rwls = _parse_wavelengths(f)
    wls = rwls or [float(w) for w in (wls_field or [])]
    if not f or len(rwls) != 2:
        return None, wls
    # any digit remaining after removing the R<nm> tokens is a coefficient / extra term -> reject
    stripped = re.sub(r"R\s*_?\s*\d{3,4}", "", f, flags=re.IGNORECASE)
    if re.search(r"\d", stripped):
        return None, wls
    core = stripped.replace(" ", "")
    has_div, has_sub, has_add = "/" in core, "-" in core, "+" in core
    if has_div and has_sub and has_add:
        return "norm_diff", rwls[:2]
    if has_div and not has_sub and not has_add:
        return "ratio", rwls[:2]
    if has_sub and not has_div and not has_add:
        return "difference", rwls[:2]
    return None, wls


def _canonical_named(template: str, wls: Sequence[float]) -> Optional[str]:
    """Map a (template, wavelengths) recommendation to a NAMED catalogue index by canonical
    band-math form, else None (Phase B — replaces the substring/mechanism resolution). Lazy
    import keeps index_bridge free of the discovery/catalogue import at module load.

    Uses a TIGHT 5 nm tolerance for ROUTING: replacing a formula's bands with a named index's
    bands is only safe for a near-exact alias. A larger offset (esp. in the steep red edge,
    700-730 nm, where 12 nm is spectrally meaningful) is kept as its own 'new' index rather than
    silently recomputed on the named index's bands."""
    from tomato_fl.sdaap.index_library import match_named
    return match_named(template, wls, tol_nm=5.0)


def _template_fn(template: str, wls: Sequence[float]):
    a = wls[0]
    b = wls[1] if len(wls) > 1 else None
    c = wls[2] if len(wls) > 2 else None
    R = featmod._R
    if template == "ratio":
        return lambda spec, wl: R(spec, wl, a) / (R(spec, wl, b) + featmod.EPS)
    if template == "norm_diff":
        return lambda spec, wl: ((R(spec, wl, a) - R(spec, wl, b))
                                 / (R(spec, wl, a) + R(spec, wl, b) + featmod.EPS))
    if template == "difference":
        return lambda spec, wl: R(spec, wl, a) - R(spec, wl, b)
    if template == "continuum_depth":
        return lambda spec, wl: featmod._continuum_depth(spec, wl, a, b, c)
    raise ValueError(f"unknown template {template!r}")


def _n_operands(template: str) -> int:
    return 3 if template == "continuum_depth" else 2


def finalize_candidates(raw_indices: Sequence[dict], wavelengths: Sequence[float],
                        techniques: Optional[Sequence[str]] = None
                        ) -> Tuple[List[IndexSpec], List[dict]]:
    """Turn LLM2's recommendation dicts into computable IndexSpecs.

    raw_indices: [{"name","formula","wavelengths_nm","template","rationale","source"}].
    Returns (specs, dropped). `dropped` logs every rejected candidate with a reason.
    """
    wl_min, wl_max = float(min(wavelengths)), float(max(wavelengths))
    specs: List[IndexSpec] = []
    dropped: List[dict] = []
    seen: set = set()

    def add_existing(fname: str, rationale: str = "", source: str = ""):
        if fname not in featmod.FEATURE_NAMES or fname in seen:
            return
        seen.add(fname)
        specs.append(IndexSpec(fname, "existing", feature=fname,
                               meaning=_existing_meaning(fname), rationale=rationale, source=source))

    def fuzzy_alias(low: str) -> Optional[str]:
        # word-boundary match only -> 'pri' does NOT match inside 'spring', 'ctr' not in 'electric'
        for alias, feat in KNOWN_INDEX_LEXICON.items():
            if re.search(r"\b" + re.escape(alias) + r"\b", low):
                return feat
        return None

    for ri in raw_indices:
        name = _normalize(ri.get("name") or "")
        low = name.lower()
        rationale = str(ri.get("rationale") or "")
        source = str(ri.get("source") or "")
        formula = str(ri.get("formula") or "")

        # 1) EXACT known index name -> existing feature
        mapped = KNOWN_INDEX_LEXICON.get(low)
        if mapped:
            add_existing(mapped, rationale, source)
            continue

        # 2) CLEAN literature formula -> compute as a NEW index (keeps its own wavelengths).
        #    If the sanitized name collides with a base-23 feature, route to that feature so a
        #    new column can never shadow (and orphan) a base column downstream.
        template, wls = _clean_template(formula, ri.get("wavelengths_nm") or [], ri.get("template"))
        if template and len(wls) == _n_operands(template):
            if all(wl_min - 1e-6 <= w <= wl_max + 1e-6 for w in wls):
                canon = _canonical_named(template, wls)   # Phase B: a formula whose canonical form
                if canon:                                 # is a NAMED index routes to that feature
                    add_existing(canon, rationale, source)  # (no near-duplicate 'new' column)
                    continue
                cname = _safe_name(name, fallback=f"{template}_" + "_".join(str(int(round(w))) for w in wls))
                if cname in featmod.FEATURE_NAMES:
                    add_existing(cname, rationale, source)
                elif cname not in seen:
                    seen.add(cname)
                    specs.append(IndexSpec(
                        cname, "new", template=template, wavelengths=tuple(wls),
                        meaning=str(ri.get("meaning") or _formula_meaning(template, wls)),
                        rationale=rationale, source=source))
            else:
                dropped.append({"name": name or formula, "wavelengths": wls,
                                "reason": f"out-of-range (dataset {wl_min:.0f}-{wl_max:.0f} nm)"})
            continue

        # 3) FUZZY (word-boundary) known-name match -> existing feature
        mapped = fuzzy_alias(low)
        if mapped:
            add_existing(mapped, rationale, source)
            continue

        # 4) Phase B: no computable index -> DROP (logged). The old MECHANISM_FAMILIES fan-out is
        #    gone; a mechanism keyword must never be turned into a family of features.
        dropped.append({"name": name, "reason": "mechanism/technique-only; no computable index"})

    # Phase B: technique-level (Label A) recommendations are CONTEXT, not computable indices, so
    # they are NOT fanned into features. They remain on RagResult.techniques for the prompt.
    for tech in (techniques or []):
        dropped.append({"name": _normalize(tech), "reason": "technique-level context; no fan-out (Phase B)"})

    return specs, dropped


def compute_new_columns(new_specs: Sequence[IndexSpec], X: np.ndarray,
                        wavelengths: Sequence[float]
                        ) -> Tuple[np.ndarray, List[str], Dict[str, str]]:
    """Compute (n_samples, m) columns for the NEW index specs from raw spectra."""
    wl = np.asarray(wavelengths, dtype=float)
    cols, names, meanings = [], [], {}
    for s in new_specs:
        if s.kind != "new":
            continue
        fn = _template_fn(s.template, s.wavelengths)
        col = np.array([float(fn(X[i], wl)) for i in range(X.shape[0])], dtype=float)
        col = np.nan_to_num(col, nan=0.0, posinf=0.0, neginf=0.0)   # non-finite -> 0 (defensive)
        cols.append(col)
        names.append(s.name)
        meanings[s.name] = s.meaning
    M = np.vstack(cols).T if cols else np.zeros((X.shape[0], 0), dtype=float)
    return M, names, meanings
