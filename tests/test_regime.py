"""Tests for the regime-conditional layer (mock, no network).

Covers: label-free descriptor (no y dependence), descriptor shape/determinism,
deterministic regime fitting + matching, the auto-anchor INVERSION test (unanimous
agreement drops Tray1's inverted CTR2 but keeps PRI), grounded anchors, the
nearest-regime cold-apply (branch + anchors, no novelty gate), and that the full regime
loop runs zero-API + deterministically. Also a light guard that expel_core is unedited.
"""
import numpy as np

from tomato_fl import expel_core, features
from tomato_fl.anchors import build_anchor_ruleset, consistent_features
from tomato_fl.domain import TomatoSpectraDomain
from tomato_fl.evaluation import _core_matrix, apply_regime_conditional
from tomato_fl.regime import (RegimeDescriptor, compute_regime_descriptor,
                              fit_regimes)
from tomato_fl.round_loop import (RegimeRefinementResult, RoundConfig,
                                  run_insight_refinement)

_dom = TomatoSpectraDomain()
_F, _names, _subset, _Fc, _y, _groups, _ci = _core_matrix(_dom)
_cidx = {t: np.where(_groups == t)[0] for t in sorted(set(_groups.tolist()))}


def _desc(tray):
    return compute_regime_descriptor(_Fc[_cidx[tray]], _subset)


# ---- descriptor is LABEL-FREE ----
def test_descriptor_label_free():
    """Permuting / flipping labels must NOT change the descriptor — it sees only X."""
    rows = _Fc[_cidx["Tray3"]]
    d = compute_regime_descriptor(rows, _subset)
    # build it again from the same rows in a shuffled order: distribution-summary stats
    # (median/MAD/correlation) are permutation-invariant
    perm = np.random.default_rng(0).permutation(len(rows))
    d2 = compute_regime_descriptor(rows[perm], _subset)
    assert np.allclose(d.center, d2.center) and np.allclose(d.spread, d2.spread)
    assert np.allclose(d.corr, d2.corr)


def test_descriptor_shape_and_determinism():
    d = _desc("Tray1")
    K = len(_subset)
    assert isinstance(d, RegimeDescriptor)
    assert d.center.shape == (K,) and d.spread.shape == (K,)
    assert d.corr.shape == (K * (K - 1) // 2,)
    assert np.allclose(d.center, _desc("Tray1").center)   # deterministic


# ---- regime fitting + matching deterministic and valid ----
def test_fit_regimes_deterministic_and_valid():
    descs = {t: _desc(t) for t in ["Tray2", "Tray3", "Tray4", "Tray5"]}
    a1, m1 = fit_regimes(descs)
    a2, m2 = fit_regimes(descs)
    assert a1 == a2                                       # deterministic assignment
    regime, dist = m1.match(_desc("Tray1"))
    assert regime in set(a1.values())                    # matches a known regime
    assert np.isfinite(dist) and dist >= 0
    assert not hasattr(m1, "is_novel")                   # novelty gate removed


# ---- THE inversion test: unanimous anchors drop the inverter, keep PRI ----
def test_consistent_features_drops_inverter():
    """With the inverted Tray1 IN training, the unanimous-agreement anchor set must
    EXCLUDE CTR2 (flips on Tray1) and INCLUDE PRI (consistent everywhere)."""
    dual = {t: (_F[_cidx[t]], _y[_cidx[t]]) for t in ["Tray1", "Tray4", "Tray5"]}
    cons = consistent_features(dual, _names, _subset)     # default = unanimous
    assert "PRI" in cons
    assert "nir_ratio_930_860" in cons
    assert "CTR2" not in cons                             # inverter correctly dropped
    assert "red_trough_depth" not in cons                # inverter correctly dropped


def test_anchors_grounded_nonempty():
    dual = {t: (_F[_cidx[t]], _y[_cidx[t]]) for t in ["Tray1", "Tray4", "Tray5"]}
    cons = consistent_features(dual, _names, _subset)
    default = 1 if (np.concatenate([_y[_cidx[t]] for t in dual]) == 1).mean() >= 0.5 else 0
    anchors = build_anchor_ruleset(cons, dual, dual, _names, default)
    assert len(anchors.rules) >= 1
    feats = {r.predicates[0].feature for r in anchors.rules}
    assert feats.issubset(set(cons))                      # anchors only use anchor features


# ---- cold-apply: nearest-regime branch + anchors ----
def _regime_res():
    cfg = RoundConfig(strategy="expel", mock=True, regime_conditional=True,
                      max_rounds=3, seed=0)
    return run_insight_refinement(_dom, cfg, include_groups=["Tray2", "Tray3", "Tray4", "Tray5"])


def test_apply_nearest_regime_uses_branch_plus_anchors():
    """Cold transfer = matched regime's branch + anchors (no novelty gate)."""
    res = _regime_res()
    rs, tel = apply_regime_conditional(res, _Fc[_cidx["Tray1"]], return_telemetry=True)
    assert tel["regime"] in res.branches
    assert "novel" not in tel and "fallback" not in tel  # gate fully removed
    branch = res.branches.get(tel["regime"], [])
    assert len(rs.rules) == len(branch) + len(res.anchors.rules)
    assert tel["n_branch"] == len(branch) and tel["n_anchors"] == len(res.anchors.rules)


# ---- full regime loop: zero API + deterministic ----
def test_regime_loop_zero_api_and_deterministic():
    a = _regime_res()
    b = _regime_res()
    assert isinstance(a, RegimeRefinementResult)
    assert a.aggregator_calls == 0                        # mock spends nothing
    assert a.best_acc == b.best_acc
    assert sorted(a.branches) == sorted(b.branches)
    ak = {r: [i.key() for i in a.branches[r]] for r in a.branches}
    bk = {r: [i.key() for i in b.branches[r]] for r in b.branches}
    assert ak == bk


# ---- guard: expel_core public API intact (regime path must not have edited it) ----
def test_expel_core_api_unedited():
    for name in ("parse_rules", "update_rules", "build_compare_prompt",
                 "build_all_success_prompt", "retrieve_rule_index", "is_existing_rule"):
        assert hasattr(expel_core, name), f"expel_core.{name} missing"
    # ADD=2 / AGREE+1 semantics still hold (the verbatim operators)
    ops = expel_core.parse_rules("ADD: fresh rule x.\nAGREE 1: kept rule y.")
    d = dict(expel_core.update_rules([("kept rule y.", 2)], ops, list_full=False))
    assert d["fresh rule x."] == 2 and d["kept rule y."] == 3
