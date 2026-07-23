"""Canonical index resolution — the LUMIR-style curated-library replacement for the brittle
``index_bridge`` substring lexicon (Phase B).

The old resolver had a ``MECHANISM_FAMILIES`` step that mapped any mechanism keyword in a
recommendation's NAME to a whole FAMILY of existing features. On the real run this fanned
"Transformed Chlorophyll Absorption Reflectance Index (TCARI)" -> [CTR2, red_trough_depth,
CIgreen, Cl_rededge, NDRE] — silently injecting CTR2 and NDRE, the two Tray1-INVERTING
features, into the candidate pool (adversarial finding, mid-2026 audit).

This module replaces that with CANONICAL-FORM resolution: a recommendation is resolved to at
most ONE computable index by matching its FORMULA's canonical band-math form against the
known-index catalogue (grid-independent, reusing the Phase-A ``discovery.catalogue``). A
recommendation that only names a mechanism, with no computable formula, is DROPPED (logged) —
never fanned into a family. This cannot inject an unrelated feature.
"""

from __future__ import annotations

from typing import List, Optional, Sequence

from tomato_fl.agent.spec import SpectralIndexSpec
from tomato_fl.discovery import catalogue as cat


def match_named(template: str, wls: Sequence[float], tol_nm: float = 12.0) -> Optional[str]:
    """Name of the catalogued index whose canonical form a (template, wavelengths) recommendation
    matches (same kind; every band within ``tol_nm``), or None. Order-sensitive: bands_nm[0] is
    the subject band, so a ratio and its reciprocal do not match (correct — they are different
    indices)."""
    try:
        spec = SpectralIndexSpec.from_index_bridge("cand", template, list(wls))
    except (ValueError, TypeError):
        return None
    return _structural_named(spec, tol_nm)


def _structural_named(spec: SpectralIndexSpec, tol_nm: float) -> Optional[str]:
    for known in cat.KNOWN_INDEX_SPECS:
        if known.kind != spec.kind or len(known.bands_nm) != len(spec.bands_nm):
            continue
        if all(abs(a - b) <= tol_nm for a, b in zip(known.bands_nm, spec.bands_nm)):
            return known.name
    return None


def catalogue_names() -> List[str]:
    """The named indices this library can resolve a formula to (the 18 spec-expressible ones)."""
    return [s.name for s in cat.KNOWN_INDEX_SPECS]
