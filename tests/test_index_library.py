"""Phase B — canonical index_library replaces the substring/mechanism fan-out.

The load-bearing assertion: the TCARI recommendation no longer injects CTR2/NDRE (the Tray1
inverters). Plus the new canonical-form resolution and preservation of the genuine-new path.
"""

from __future__ import annotations

import numpy as np

from tomato_fl.sdaap import index_bridge as ib
from tomato_fl.sdaap import index_library as il

WL = np.linspace(380.0, 1021.0, 300)


def test_match_named_canonical():
    assert il.match_named("norm_diff", [802, 672]) == "NDVI"      # within tol of NDVI(800,670)
    assert il.match_named("ratio", [930, 861]) == "nir_ratio_930_860"
    assert il.match_named("ratio", [573, 696]) is None            # GRR: not near any named ratio
    assert il.match_named("ratio", [670, 800]) is None            # reciprocal of SR != SR (order)


def test_tcari_no_longer_fans_out_to_inverters():
    """THE regression this phase fixes: TCARI's compound name/formula must NOT inject CTR2/NDRE
    (or any other feature). It is dropped."""
    raw = [{"name": "Transformed Chlorophyll Absorption Reflectance Index (TCARI)",
            "formula": "3*((R700-R670)-0.2*(R700-R550)*(R700/R670))",
            "wavelengths_nm": [700, 670, 550]}]
    specs, dropped = ib.finalize_candidates(raw, WL)
    injected = {s.feature for s in specs if s.kind == "existing"}
    assert injected == set(), f"TCARI still injected features: {injected}"
    assert "CTR2" not in injected and "NDRE" not in injected
    assert any("TCARI" in str(d.get("name", "")) for d in dropped)


def test_mechanism_only_name_is_dropped_not_fanned():
    specs, dropped = ib.finalize_candidates([{"name": "red-edge chlorophyll methods"}], WL)
    assert [s for s in specs if s.kind == "existing"] == []


def test_near_named_formula_resolves_to_existing():
    raw = [{"name": "my_greenness_nd", "formula": "(R802-R672)/(R802+R672)",
            "wavelengths_nm": [802, 672]}]
    specs, _d = ib.finalize_candidates(raw, WL)
    assert any(s.kind == "existing" and s.feature == "NDVI" for s in specs)
    assert not any(s.kind == "new" for s in specs)


def test_genuine_new_formula_still_created():
    raw = [{"name": "RE_ratio_750_705", "formula": "R750/R705", "wavelengths_nm": [750, 705]}]
    specs, _d = ib.finalize_candidates(raw, WL)
    new = [s for s in specs if s.kind == "new"]
    assert new and new[0].template == "ratio" and new[0].wavelengths == (750.0, 705.0)


def test_canonical_routing_uses_tight_tolerance():
    """Review fix M2: routing tol is 5 nm, so a red-edge-offset new formula (8 nm off NDVI) is
    KEPT as a new index, not silently recomputed on NDVI's bands; a <=5 nm alias still routes."""
    specs, _d = ib.finalize_candidates(
        [{"name": "offset_nd", "formula": "(R808-R662)/(R808+R662)", "wavelengths_nm": [808, 662]}], WL)
    assert any(s.kind == "new" for s in specs)
    assert not any(s.kind == "existing" and s.feature == "NDVI" for s in specs)
    specs2, _ = ib.finalize_candidates(
        [{"name": "near_ndvi", "formula": "(R803-R672)/(R803+R672)", "wavelengths_nm": [803, 672]}], WL)
    assert any(s.kind == "existing" and s.feature == "NDVI" for s in specs2)


def test_exact_name_and_oor_paths_preserved():
    raw = [{"name": "NDVI"},
           {"name": "NDWI", "formula": "(R860-R1240)/(R860+R1240)", "wavelengths_nm": [860, 1240]}]
    specs, dropped = ib.finalize_candidates(raw, WL)
    names = {s.name for s in specs}
    assert "NDVI" in names and "NDWI" not in names
    assert any("NDWI" in str(d.get("name", "")) for d in dropped)
