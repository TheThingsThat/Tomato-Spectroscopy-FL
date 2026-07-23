"""Tests for the Parameter-Space Hybrid (PSH): coefficient analysis + routed ensemble.
Deterministic, no network. Uses the real tomato domain (0-API) for the inversion-detection claims.
"""
import numpy as np

from tomato_fl.anchors import build_anchor_ruleset, consistent_features
from tomato_fl.domain import TomatoSpectraDomain
from tomato_fl.evaluation import _core_matrix
from tomato_fl.hybrid_coefficients import (consensus_coefficients, detect_inverted_clients,
                                          extract_per_client_coefficients, parse_coef_analysis)
from tomato_fl.hybrid_ensemble import PSHEnsemble


def _real():
    dom = TomatoSpectraDomain()
    F, names, subset, Fc, y, groups, ci = _core_matrix(dom)
    cidx = {g: np.where(groups == g)[0] for g in sorted(set(groups.tolist()))}
    clients = [c for c in sorted(cidx) if len(set(y[cidx[c]].tolist())) == 2]
    return Fc, y, subset, cidx, clients


# ---- coefficient extraction: named alignment + intercepts + determinism ----
def test_coef_extraction_named_alignment():
    Fc, y, subset, cidx, clients = _real()
    tr = {c: cidx[c] for c in clients}
    c1, b1, (gm, gs) = extract_per_client_coefficients(Fc, y, tr, clients, subset)
    c2, b2, _ = extract_per_client_coefficients(Fc, y, tr, clients, subset, gm, gs)
    assert set(c1["Tray1"].keys()) == set(subset)          # keyed by named core features
    assert all(c in b1 for c in c1)                        # every client has an intercept
    assert c1 == c2 and b1 == b2                           # deterministic given the same standardizer


# ---- THE headline: coefficient-sign detector flags the concept-inverted Tray1 ----
def test_sign_detector_flags_tray1():
    Fc, y, subset, cidx, clients = _real()
    coefs, _b, _s = extract_per_client_coefficients(Fc, y, {c: cidx[c] for c in clients}, clients, subset)
    det = detect_inverted_clients(coefs, subset)
    assert det["flagged"] == ["Tray1"]                     # Tray1 is the sole flagged inverter
    assert det["scores"]["Tray1"] == max(det["scores"].values())
    assert det["scores"]["Tray1"] > 3 * max(det["scores"][c] for c in clients if c != "Tray1")
    assert "CTR2" in det["flips"]["Tray1"]                 # the documented inverting feature is caught


# ---- excluding the inverted client from consensus lifts normal-tray accuracy ----
def test_consensus_excludes_inverted_lifts_normal():
    Fc, y, subset, cidx, clients = _real()
    coefs, intr, (gm, gs) = extract_per_client_coefficients(Fc, y, {c: cidx[c] for c in clients}, clients, subset)
    sizes = {c: len(cidx[c]) for c in clients}
    normal = [c for c in clients if c != "Tray1"]
    norm_idx = np.concatenate([cidx[c] for c in normal])

    def acc(exclude):
        coef, used = consensus_coefficients(coefs, subset, sizes, exclude=exclude)
        b = float(np.average([intr[c] for c in used], weights=[sizes[c] for c in used]))
        z = ((Fc[norm_idx] - gm) / gs) @ coef + b
        return float(((z > 0).astype(int) == y[norm_idx]).mean())

    assert acc(exclude=["Tray1"]) >= acc(exclude=[])       # excluding the inverter helps the normal trays


# ---- in-fed routing: the inverted client's OWN model recovers its own Tray1 points ----
def test_infed_routing_recovers_tray1():
    Fc, y, subset, cidx, clients = _real()
    coefs, intr, (gm, gs) = extract_per_client_coefficients(Fc, y, {c: cidx[c] for c in clients}, clients, subset)
    sizes = {c: len(cidx[c]) for c in clients}
    ccoef, used = consensus_coefficients(coefs, subset, sizes, exclude=["Tray1"])
    cb = float(np.average([intr[c] for c in used], weights=[sizes[c] for c in used]))
    per = {"Tray1": (np.array([coefs["Tray1"][f] for f in subset]), intr["Tray1"])}
    ens = PSHEnsemble(subset=subset, gmean=gm, gstd=gs, consensus_coef=ccoef, consensus_intercept=cb,
                      transfer_safe_rules=build_anchor_ruleset([], {}, {}, subset, 0),
                      per_client_models=per, flagged=["Tray1"], default_cls=0)
    t1 = cidx["Tray1"]
    personal = (ens.predict_proba_infed(Fc[t1], ["Tray1"] * len(t1)).argmax(1) == y[t1]).mean()
    consensus = (ens.predict_proba_consensus(Fc[t1]).argmax(1) == y[t1]).mean()
    assert personal > consensus + 0.15                     # routing Tray1 to its own model recovers it
    assert ens.route_labels_infed(["Tray1", "Tray3"]) == ["personal:Tray1", "consensus"]


# ---- regression: rule_proba's argmax must AGREE with the rule set it represents ----
def test_rule_proba_argmax_agrees_with_ruleset_default_cls():
    """An audit found rule_proba returned [0.5, 0.5] for no-fire rows, and np.argmax sent them
    to class 0 -- while the rule set's own predict/predict_one send them to default_cls. On the
    inverted trays class 0 is right more often, so the bug INFLATED the published cold PSH
    'safe_rules_acc' (e.g. Tray5 0.85 reported vs the rule set's true 0.61). Pin the agreement:
    proba.argmax must equal the rule set's own prediction, for BOTH default classes."""
    Fc, y, subset, cidx, clients = _real()
    normal = [c for c in clients if c != "Tray1"]
    dual = {c: (Fc[cidx[c]], y[cidx[c]]) for c in normal}
    cv = {c: (Fc[cidx[c]], y[cidx[c]]) for c in normal}
    safe = consistent_features(dual, subset, subset)
    te = cidx["Tray5"]                                         # a fold with many no-fire rows
    for dc in (0, 1):
        # build the ruleset with the SAME default as the ensemble -- production
        # (run_hybrid.build_hybrid) always sets both to the train-majority class.
        rs = build_anchor_ruleset(safe, dual, cv, subset, dc)
        ens = PSHEnsemble(subset=subset, gmean=np.zeros(len(subset)), gstd=np.ones(len(subset)),
                          consensus_coef=np.zeros(len(subset)), consensus_intercept=0.0,
                          transfer_safe_rules=rs, per_client_models={}, flagged=[], default_cls=dc)
        proba_pred = ens.predict_proba_cold_safe(Fc[te]).argmax(1)
        rules_pred = np.asarray(rs.predict(Fc[te], subset))
        assert np.array_equal(proba_pred, rules_pred), (
            f"default_cls={dc}: proba.argmax disagrees with the rule set on "
            f"{int((proba_pred != rules_pred).sum())} rows")


# ---- transfer-safe rules -> valid probabilities; cold-safe path works ----
def test_rule_proba_and_conformal_wrap():
    from tomato_fl.conformal import calibrate, coverage, predict_sets, prob_nonconformity_matrix
    Fc, y, subset, cidx, clients = _real()
    normal = [c for c in clients if c != "Tray1"]
    dual = {c: (Fc[cidx[c]], y[cidx[c]]) for c in normal}
    cv = {c: (Fc[cidx[c]], y[cidx[c]]) for c in normal}
    safe = consistent_features(dual, subset, subset)       # PRI etc.
    rs = build_anchor_ruleset(safe, dual, cv, subset, 0)
    coefs, intr, (gm, gs) = extract_per_client_coefficients(Fc, y, {c: cidx[c] for c in clients}, clients, subset)
    sizes = {c: len(cidx[c]) for c in clients}
    ccoef, used = consensus_coefficients(coefs, subset, sizes, exclude=["Tray1"])
    ens = PSHEnsemble(subset=subset, gmean=gm, gstd=gs, consensus_coef=ccoef,
                      consensus_intercept=float(np.mean([intr[c] for c in used])),
                      transfer_safe_rules=rs, per_client_models={}, flagged=["Tray1"])
    P = ens.predict_proba_cold_safe(Fc[cidx["Tray3"]])
    assert P.shape == (len(cidx["Tray3"]), 2) and np.allclose(P.sum(1), 1.0)
    # conformal-wrap the ensemble proba: calibrate on Tray4, cover Tray3
    cal = prob_nonconformity_matrix(ens.predict_proba_consensus(Fc[cidx["Tray4"]]))
    c = calibrate(cal, y[cidx["Tray4"]], alpha=0.1, mondrian=False, scorer="prob")
    cov = coverage(predict_sets(prob_nonconformity_matrix(ens.predict_proba_consensus(Fc[cidx["Tray3"]])), c, False),
                   y[cidx["Tray3"]])
    assert 0.0 <= cov <= 1.0


# ---- LLM coef-analysis parsing: whitelist INVERTED / SAFE / RULES ----
def test_parse_coef_analysis():
    resp = ("INVERTED: Tray1\nSAFE: PRI, nir_ratio_930_860, bogus_feature\n"
            "RULES:\n- PRI > -0.01 -> diseased\nWHY: PRI is consistent across sites.")
    subset = ["PRI", "CTR2", "nir_ratio_930_860", "NDRE"]
    out = parse_coef_analysis(resp, clients=["Tray1", "Tray3"], subset=subset, names=subset)
    assert out["inverted"] == ["Tray1"]
    assert out["safe"] == ["PRI", "nir_ratio_930_860"]     # bogus_feature dropped (whitelist)
    assert len(out["rules"]) == 1 and out["rules"][0].predicates[0].feature == "PRI"
