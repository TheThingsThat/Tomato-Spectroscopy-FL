"""Phase A4 — the 5-stage novelty gate: known indices are rejected as rediscoveries, a
structurally-rich grounded feature is treated as novel, and the batch BH runs."""

from __future__ import annotations

import numpy as np
import pytest

from tomato_fl.discovery import catalogue as cat
from tomato_fl.discovery import canonicalize as cz
from tomato_fl.discovery.gate import Candidate, NoveltyGate


@pytest.fixture(scope="module")
def gate_env():
    from tomato_fl.domain import TomatoSpectraDomain
    dom = TomatoSpectraDomain(clip_saturation=False)
    X, y, groups, meta = dom.load()
    X = np.asarray(X, dtype=float)
    wl = np.asarray(meta["wavelengths"], dtype=float)
    gate = NoveltyGate(X, wl, y, groups, n_perm=300, seed=0)
    return X, wl, np.asarray(y), np.asarray(groups), gate


def _band(X, wl, nm):
    return X[:, int(np.argmin(np.abs(wl - nm)))]


def _candidates(X, wl):
    K, names = cat.known_index_matrix(X, wl)
    cands = []
    # KNOWN (expect NOT novel)
    cands.append(Candidate("NDVI", K[:, names.index("NDVI")],
                           spec=cz.to_canonical("(R800-R670)/(R800+R670)")))
    cands.append(Candidate("SIPI", K[:, names.index("SIPI")], bands_nm=(800.0, 445.0, 680.0)))
    cands.append(Candidate("GRR", _band(X, wl, 573) / (_band(X, wl, 696) + 1e-9),
                           spec=cz.to_canonical("R573/R696")))
    # NOVEL structurally-rich, grounded at the disease-relevant NIR dip and red well
    cands.append(Candidate("curv940", _band(X, wl, 900) - 2 * _band(X, wl, 940) + _band(X, wl, 980),
                           bands_nm=(900.0, 940.0, 980.0)))
    cands.append(Candidate("curv680", _band(X, wl, 660) - 2 * _band(X, wl, 680) + _band(X, wl, 700),
                           bands_nm=(660.0, 680.0, 700.0)))
    return cands


def test_gate_runs_and_classifies_known_vs_novel(gate_env):
    X, wl, y, groups, gate = gate_env
    reports = {r.name: r for r in gate.evaluate(_candidates(X, wl))}
    # known indices are rediscoveries -> not novel -> never promoted
    assert reports["NDVI"].category == "named_structural" and not reports["NDVI"].is_novel
    assert not reports["NDVI"].promoted
    assert not reports["SIPI"].is_novel          # matches catalogued SIPI numerically
    assert reports["GRR"].category == "family" and not reports["GRR"].is_novel
    # structurally-rich curvature features are treated as novel candidates
    assert reports["curv940"].is_novel and reports["curv680"].is_novel


def test_grounding_flags_out_of_range_band(gate_env):
    X, wl, y, groups, gate = gate_env
    bad = Candidate("swir_novel", _band(X, wl, 900) - _band(X, wl, 970), bands_nm=(900.0, 1450.0))
    rep = gate.evaluate([bad])[0]
    assert not rep.grounding.passed and 1450.0 in rep.grounding.detail["out_of_range"]


def test_promoted_requires_all_stages(gate_env):
    X, wl, y, groups, gate = gate_env
    reports = {r.name: r for r in gate.evaluate(_candidates(X, wl))}
    for r in reports.values():
        if r.promoted:
            assert r.validity.passed and r.grounding.passed and r.is_novel
            assert r.robustness.passed and r.replication.passed
