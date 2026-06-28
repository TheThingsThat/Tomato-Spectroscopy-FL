"""Federated scoring — the privacy-respecting replacement for the server-side
pooled validation fold (change 2).

Instead of the server holding a pooled `F_val` of engineered features, each client
keeps its own validation split. To ground or score a candidate rule/ruleset, the
server broadcasts the rule and each client returns only SCALARS computed on its own
private data (accuracy, precision, fire-count). The server aggregates those scalars.
No per-sample data — not even engineered features — ever leaves a client.

`client_vals` is `{client_id: (F_val_c, y_val_c)}`, conceptually held client-side;
the server only ever sees the aggregated scalars these functions return.

Aggregation modes (how the server combines per-client scalars):
  - 'mean'   : size-weighted mean (standard FedAvg-style; most stable at small n)
  - 'min'    : worst client (strict 'must work everywhere'; noisy at small n)
  - 'worst2' : mean of the two lowest clients (robustness-leaning middle ground)
"""

from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np

from tomato_fl.grounding import validate_rule
from tomato_fl.rules import Rule, RuleSet


def aggregate_scalars(vals, weights, mode: str = "mean") -> float:
    vals = np.asarray(vals, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if vals.size == 0:
        return 0.0
    if mode == "mean":
        w = weights if weights.sum() > 0 else None
        return float(np.average(vals, weights=w))
    if mode == "min":
        return float(vals.min())
    if mode == "worst2":
        k = min(2, vals.size)
        return float(np.sort(vals)[:k].mean())
    raise ValueError(f"unknown fed aggregation mode: {mode!r}")


def fed_accuracy(ruleset: RuleSet, client_vals: Dict[str, Tuple[np.ndarray, np.ndarray]],
                 names: Sequence[str], mode: str = "mean") -> float:
    """Each client scores `ruleset` on its OWN val data; server aggregates the scalars."""
    accs, wts = [], []
    for _c, (Fc, yc) in client_vals.items():
        if len(yc) == 0:
            continue
        accs.append(ruleset.accuracy(Fc, yc, names))   # scalar leaves the client
        wts.append(len(yc))
    return aggregate_scalars(accs, wts, mode)


def fed_rule_stat(rule: Rule, client_vals: Dict[str, Tuple[np.ndarray, np.ndarray]],
                  names: Sequence[str], min_support: int = 5, min_precision: float = 0.5,
                  min_lift: float = 0.05, mode: str = "mean"):
    """Federated grounding gate. Each client returns (precision, fires_n, lift-pass)
    on its OWN data; the rule is grounded iff it fires on >= min_support samples TOTAL
    and beats its base rate (lift margin) on a MAJORITY of the clients where it fires.
    Returns (grounded: bool, aggregated_precision: float, total_support: int)."""
    precisions, wts, lift_passes, n_firing, support = [], [], 0, 0, 0
    for _c, (Fc, yc) in client_vals.items():
        st = validate_rule(rule, Fc, yc, names, min_support=1,
                           min_precision=min_precision, min_lift=min_lift)
        support += st.fires_n
        if st.fires_n > 0:
            precisions.append(st.precision)
            wts.append(st.fires_n)
            n_firing += 1
            if (st.precision - st.base_rate) >= min_lift:
                lift_passes += 1
    agg_prec = aggregate_scalars(precisions, wts, mode) if precisions else 0.0
    grounded = (support >= min_support and n_firing > 0
                and lift_passes >= max(1, (n_firing + 1) // 2)
                and agg_prec >= min_precision)
    return grounded, agg_prec, support
