"""Coefficient-based rule VERIFICATION — validate LLM-proposed rules for cross-client TRANSFER-SAFETY.

The rule-synthesis loop already validates rules for ACCURACY (fed_rule_stat: precision/support/lift on
held-out folds). But accuracy is measured on the CONSENSUS distribution, so a rule like "CTR2 > 0.7 ->
diseased" PASSES (it's accurate on the 3 normal trays) yet INVERTS on Tray1 — the accuracy gate is blind to
cross-client direction. This module adds the missing axis: per-client logistic-coefficient SIGN CONSISTENCY.

Division of labour (generator -> verifier):
  * reasoningbank / CoT = the GENERATOR (LLM proposes rules, can reason to good features).
  * per-client logistic coefficients = the transfer-safety VERIFIER (a feature is safe iff its coefficient
    sign holds across ALL clients). The LLM is a poor verifier — the ablation showed it calls the inverting
    CTR2 "safe" — so we trust the coefficients for this, not the LLM.

Each proposed rule is classified:
  * transfer_safe : feature sign-consistent across clients AND the rule's direction matches the consensus.
  * infed_only    : accurate but the feature INVERTS on some client (fine when that client is seen; unsafe cold).
  * rejected      : the rule's direction contradicts the consensus coefficient (directionally wrong).
See [[tomato-fl-r23-hybrid]] / [[tomato-fl-r24-unified]].
"""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np

from tomato_fl.rules import Rule


def feature_directions(per_client_coefs: Dict[str, Dict[str, float]], subset: Sequence[str],
                       min_abs: float = 0.1) -> Dict[str, dict]:
    """Per feature: consensus diseased-direction sign, and whether that sign is CONSISTENT across the
    clients that weight it significantly (|coef| >= min_abs). Inverting features (CTR2/NDRE on Tray1) come
    back consistent=False."""
    clients = list(per_client_coefs)
    out: Dict[str, dict] = {}
    for f in subset:
        vals = [per_client_coefs[c][f] for c in clients]
        consensus = float(np.sign(sum(vals)))
        sig_signs = [np.sign(v) for v in vals if abs(v) >= min_abs]
        consistent = bool(sig_signs) and len(set(sig_signs)) == 1
        out[f] = {"consensus_sign": consensus, "consistent": consistent,
                  "per_client": {c: round(float(per_client_coefs[c][f]), 3) for c in clients}}
    return out


def rule_diseased_direction(rule: Rule) -> int:
    """+1 if the rule implies 'higher feature -> more diseased', -1 if 'lower feature -> more diseased'
    (single-predicate). Combines the operator side with the predicted class."""
    p = rule.predicates[0]
    high_triggers = p.op in (">", ">=")          # a high feature value satisfies the predicate
    predicts_diseased = (rule.cls == 1)
    return (1 if high_triggers else -1) * (1 if predicts_diseased else -1)


def verify_rule(rule: Rule, feat_dirs: Dict[str, dict]) -> dict:
    """Classify one rule as transfer_safe / infed_only / rejected / unknown."""
    feats = [p.feature for p in rule.predicates]
    if not feats or any(f not in feat_dirs for f in feats):
        return {"rule": rule.text(), "features": feats, "verdict": "unknown",
                "consistent": None, "direction_match": None}
    consistent = all(feat_dirs[f]["consistent"] for f in feats)
    direction_match = True
    if len(rule.predicates) == 1:                # direction check only well-defined for single-predicate rules
        f = feats[0]
        cs = feat_dirs[f]["consensus_sign"]
        direction_match = (cs == 0.0) or (rule_diseased_direction(rule) == cs)
    if not consistent:
        verdict = "infed_only"
    elif not direction_match:
        verdict = "rejected"
    else:
        verdict = "transfer_safe"
    return {"rule": rule.text(), "features": feats, "verdict": verdict,
            "consistent": consistent, "direction_match": direction_match,
            "consensus_signs": {f: feat_dirs[f]["consensus_sign"] for f in feats}}


def verify_rules(rules: Sequence[Rule], per_client_coefs: Dict[str, Dict[str, float]],
                 subset: Sequence[str], min_abs: float = 0.1) -> dict:
    """Dual-gate the accuracy-grounded rules on coefficient sign-consistency.

    Returns {transfer_safe:[Rule], infed:[Rule], reports:[per-rule dict], feature_dirs:{...}}.
    `transfer_safe` = safe on an unseen (possibly inverted) tray; `infed` = transfer_safe + infed_only
    (everything usable when the client is seen; drops only directionally-wrong 'rejected' rules)."""
    fd = feature_directions(per_client_coefs, subset, min_abs)
    reports = [verify_rule(r, fd) for r in rules]
    transfer_safe = [r for r, rep in zip(rules, reports) if rep["verdict"] == "transfer_safe"]
    infed = [r for r, rep in zip(rules, reports) if rep["verdict"] in ("transfer_safe", "infed_only")]
    return {"transfer_safe": transfer_safe, "infed": infed, "reports": reports, "feature_dirs": fd}


def render_verdicts(reports: Sequence[dict]) -> str:
    """Human-readable per-rule verdict report (the interpretable output of verification)."""
    tag = {"transfer_safe": "SAFE ", "infed_only": "INFED", "rejected": "REJECT", "unknown": "?    "}
    return "\n".join(f"  [{tag.get(r['verdict'], '?')}] {r['rule']}"
                     + ("" if r["verdict"] == "transfer_safe"
                        else f"   ({'inverts across clients' if r['verdict'] == 'infed_only' else 'direction vs consensus' if r['verdict'] == 'rejected' else 'feature not in probe'})")
                     for r in reports)
