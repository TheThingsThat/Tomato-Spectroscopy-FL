"""Tests for coefficient-based rule verification (deterministic, no network; real domain for the sign checks)."""
import numpy as np

from tomato_fl.domain import TomatoSpectraDomain
from tomato_fl.evaluation import _core_matrix
from tomato_fl.hybrid_coefficients import extract_per_client_coefficients
from tomato_fl.rule_verification import (feature_directions, rule_diseased_direction,
                                        verify_rule, verify_rules)
from tomato_fl.rules import Predicate, Rule


def _coefs():
    dom = TomatoSpectraDomain()
    F, names, subset, Fc, y, groups, ci = _core_matrix(dom)
    cidx = {g: np.where(groups == g)[0] for g in sorted(set(groups.tolist()))}
    clients = [c for c in sorted(cidx) if len(set(y[cidx[c]].tolist())) == 2]
    coefs, _b, _s = extract_per_client_coefficients(Fc, y, {c: cidx[c] for c in clients}, clients, subset)
    return coefs, subset


# ---- rule_diseased_direction: operator x class logic ----
def test_rule_direction_logic():
    assert rule_diseased_direction(Rule((Predicate("CTR2", ">", 0.7),), 1)) == 1     # high -> diseased
    assert rule_diseased_direction(Rule((Predicate("PRI", "<=", -0.01),), 1)) == -1  # low  -> diseased
    assert rule_diseased_direction(Rule((Predicate("NDRE", ">", 0.01),), 0)) == -1   # high -> healthy == low -> diseased
    assert rule_diseased_direction(Rule((Predicate("PRI", "<=", 0.0),), 0)) == 1     # low -> healthy == high -> diseased


# ---- THE headline: inverting features -> infed_only, consistent -> transfer_safe ----
def test_ctr2_infed_pri_safe():
    coefs, subset = _coefs()
    fd = feature_directions(coefs, subset)
    assert fd["CTR2"]["consistent"] is False        # CTR2 flips sign on Tray1
    assert fd["PRI"]["consistent"] is True           # PRI holds across sites
    ctr2 = verify_rule(Rule((Predicate("CTR2", ">", 0.7),), 1), fd)
    pri = verify_rule(Rule((Predicate("PRI", "<=", -0.01),), 1), fd)
    assert ctr2["verdict"] == "infed_only"
    assert pri["verdict"] == "transfer_safe"


# ---- direction gate: a rule contradicting the consensus sign is rejected ----
def test_direction_mismatch_rejected():
    coefs, subset = _coefs()
    fd = feature_directions(coefs, subset)
    # consensus: low PRI -> diseased. A rule saying HIGH PRI -> diseased contradicts it.
    bad = verify_rule(Rule((Predicate("PRI", ">", 0.0),), 1), fd)
    assert bad["verdict"] == "rejected"


# ---- verify_rules: transfer_safe subset of infed; rejected excluded from both ----
def test_verify_rules_partition_and_determinism():
    coefs, subset = _coefs()
    rules = [Rule((Predicate("CTR2", ">", 0.7),), 1),          # infed_only
             Rule((Predicate("PRI", "<=", -0.01),), 1),        # transfer_safe
             Rule((Predicate("PRI", ">", 0.0),), 1)]           # rejected
    out = verify_rules(rules, coefs, subset)
    out2 = verify_rules(rules, coefs, subset)
    safe = {r.text() for r in out["transfer_safe"]}
    infed = {r.text() for r in out["infed"]}
    assert safe == {"IF PRI <= -0.01 THEN diseased"}
    assert infed == {"IF PRI <= -0.01 THEN diseased", "IF CTR2 > 0.7 THEN diseased"}   # rejected dropped
    assert safe <= infed
    assert [r["verdict"] for r in out["reports"]] == [r["verdict"] for r in out2["reports"]]  # deterministic


# ---- unknown feature (not in the coefficient probe) -> 'unknown', not crash ----
def test_unknown_feature():
    coefs, subset = _coefs()
    fd = feature_directions(coefs, subset)
    rep = verify_rule(Rule((Predicate("bogus_feat", ">", 1.0),), 1), fd)
    assert rep["verdict"] == "unknown"
