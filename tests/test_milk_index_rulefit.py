"""Tests for the LLM-proposed composite-index -> RuleFit path (milk)."""
import json
import os
import sys

import numpy as np
import pytest

from tomato_fl import milk_features as MF, milk_index_proposer as MIP

MILK_CSV = r"C:\Users\ziyou.tian\Desktop\Milk Near Infared Data\data_table.csv"
_KINDS = {"ratio", "normalized_difference", "continuum_depth"}


def test_proposer_mock_valid():
    d = MIP.propose_milk_indices([], "Fat", mock=True)
    assert len(d) >= 3
    assert all(x["kind"] in _KINDS for x in d)              # composites only, no bare bands
    assert len({x["name"] for x in d}) == len(d)            # names unique


def test_validate_drops_malformed():
    u = set()
    assert MIP.validate_index_dict({"name": "a", "kind": "band", "bands_nm": [1210]}, u) is None      # bad kind
    assert MIP.validate_index_dict({"name": "b", "kind": "ratio", "bands_nm": [1210]}, u) is None      # 1 band
    assert MIP.validate_index_dict({"name": "c", "kind": "ratio", "bands_nm": [500, 1210]}, u) is None  # OOR 500nm
    # continuum requires lo < center < hi (order = center, lo, hi)
    assert MIP.validate_index_dict({"name": "d", "kind": "continuum_depth", "bands_nm": [1060, 1150, 1000]}, u) is None
    ok = MIP.validate_index_dict({"name": "e", "kind": "continuum_depth", "bands_nm": [1060, 1000, 1150]}, u)
    assert ok and ok["kind"] == "continuum_depth" and ok["bands_nm"] == [1060.0, 1000.0, 1150.0]


def test_slug_unique_and_valid():
    u = set()
    a = MIP._slug("Fat/Water Ratio!", u); u.add(a)
    b = MIP._slug("Fat/Water Ratio!", u)
    assert a != b and a.isidentifier()


def test_observed_bands_from_rules(tmp_path):
    j = {"cells": {"rb_showwork|Fat|0": {"infed": {"rules": ["IF fat_ch2_1210 > 0.3 THEN diseased"]}},
                   "rb_showwork|Prot|0": {"infed": {"rules": ["IF protein_nh_1500 > 1.5 THEN diseased"]}}}}
    p = tmp_path / "sw.json"; p.write_text(json.dumps(j))
    assert MIP.observed_bands_from_showwork(str(p), target="Fat") == ["fat_ch2_1210"]
    assert "protein_nh_1500" in MIP.observed_bands_from_showwork(str(p), target="Prot")


@pytest.mark.skipif(not os.path.exists(MILK_CSV), reason="milk CSV not present")
def test_extra_specs_columns_and_meanings():
    from tomato_fl.domain import MilkNIRDomain
    from tomato_fl.evaluation import _core_matrix
    extra = MF.from_bank(MIP.propose_milk_indices([], "Fat", mock=True))
    dom = MilkNIRDomain(MILK_CSV, feature_mode="named", target="Fat", extra_specs=extra)
    dom.named_subset = [s.name for s in extra]
    F, names, subset, Fc, y, groups, ci = _core_matrix(dom)
    assert all(s.name in names for s in extra)             # composites are computed columns
    assert subset == [s.name for s in extra]               # exposed as the RuleFit basis
    assert Fc.shape[1] == len(extra)
    assert all(s.name in dom.meanings() for s in extra)
    # back-compat: default domain unchanged (15 named features, no extras)
    d0 = MilkNIRDomain(MILK_CSV, feature_mode="named", target="Fat")
    F0, n0, *_ = _core_matrix(d0)
    assert F0.shape[1] == len(MF.MILK_FEATURES)


@pytest.mark.skipif(not os.path.exists(MILK_CSV), reason="milk CSV not present")
def test_composites_enter_rulefit_vocab():
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
    from argparse import Namespace
    from run_rulefit import make_predictor
    from tomato_fl.domain import MilkNIRDomain
    from tomato_fl.evaluation import _core_matrix
    from tomato_fl import bspline_features
    extra = MF.from_bank(MIP.propose_milk_indices([], "Fat", mock=True))
    dom = MilkNIRDomain(MILK_CSV, feature_mode="named", target="Fat", extra_specs=extra)
    dom.named_subset = [s.name for s in extra]
    F, names, subset, Fc, y, groups, ci = _core_matrix(dom)
    Xraw, _y, _g, meta = dom.load()
    Cbs, bn = bspline_features.compute_bspline_matrix(Xraw, meta["wavelengths"], n_basis=10, spectrum_norm="mean")
    cidx = {g: np.where(groups == g)[0] for g in sorted(set(groups.tolist()))}
    clients = [c for c in sorted(cidx) if len(set(y[cidx[c]].tolist())) == 2]
    tr = {c: cidx[c] for c in clients}
    pred = make_predictor("rulefit_linear", {"Fc": Fc, "subset": subset, "Cbs": Cbs},
                          dom, Namespace(C=1.0, threshold_grid=4, mock=False), 0, y, tr, clients)
    ro = pred.readout(top=20)
    assert any(any(c in r for c in subset) for r in ro), "no LLM composite reached the RuleFit vocabulary"
