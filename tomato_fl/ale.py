"""Accumulated Local Effects (ALE) — the one feature-effect method that stays UNBIASED under
correlated features (Apley & Zhu 2020; Molnar's Interpretable ML book, ale.html).

PDP/ICE/LIME build a feature's effect by marginalizing over the OTHER features, which fabricates
physically impossible spectra when the bands are correlated (our case: NDVI/NDRE/SR share R800).
ALE instead accumulates LOCAL prediction DIFFERENCES within small feature intervals — replacing a
point's feature with the interval's edges while keeping its own (realistic) other features — so the
effect of the correlated partners is differenced away. See plan did-we-ever-try-snuggly-papert.

Model-agnostic: `predict` is any callable X(m,p) -> score(m,). Network-free, numpy only.
The per-GROUP variant is the concept-shift view: an effect curve whose slope FLIPS on the inverted
tray is a correlation-robust, coefficient-free picture of the Tray1 inversion.
"""

from __future__ import annotations

from typing import Callable, Dict, Sequence, Tuple

import numpy as np


def ale_1d(predict: Callable[[np.ndarray], np.ndarray], X: np.ndarray, j: int,
           bins: int = 10, center: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """1-D ALE of feature column `j` for `predict` on data `X`.

    Returns (edges[K+1], ale[K+1]): the accumulated (optionally mean-centered) effect at each
    quantile bin edge. Slope = local prediction differences accumulated left->right, so the sign of
    ale[-1]-ale[0] is the net effect DIRECTION (invariant to centering). Empty/degenerate bins are
    skipped; a constant feature returns a flat curve."""
    X = np.asarray(X, dtype=float)
    x = X[:, j]
    edges = np.unique(np.quantile(x, np.linspace(0.0, 1.0, bins + 1)))
    if len(edges) < 2:
        return edges, np.zeros(len(edges))
    K = len(edges) - 1
    # bin index in [1..K]; points at/below the first edge fall in bin 1, at/above the last in bin K
    idx = np.clip(np.searchsorted(edges, x, side="left"), 1, K)
    local = np.zeros(K)
    counts = np.zeros(K)
    for b in range(1, K + 1):
        m = idx == b
        c = int(m.sum())
        counts[b - 1] = c
        if c == 0:
            continue
        Xlo = X[m].copy(); Xlo[:, j] = edges[b - 1]
        Xhi = X[m].copy(); Xhi[:, j] = edges[b]
        diff = np.asarray(predict(Xhi), float) - np.asarray(predict(Xlo), float)
        local[b - 1] = float(diff.mean())
    ale = np.concatenate([[0.0], np.cumsum(local)])            # accumulate; length K+1, aligned to edges
    if center and counts.sum() > 0:
        mid = (ale[:-1] + ale[1:]) / 2.0                       # step midpoints
        w = counts / counts.sum()
        ale = ale - float((mid * w).sum())                     # subtract the data-weighted mean (Apley centering)
    return edges, ale


def ale_slope_sign(edges: np.ndarray, ale: np.ndarray, eps: float = 1e-9) -> int:
    """Net effect direction across the feature range: sign(ale[last] - ale[first]). +1 rising,
    -1 falling, 0 flat/degenerate. Centering-invariant, so it is directly comparable to a
    coefficient sign or sign(single-feature AUC - 0.5)."""
    if len(ale) < 2:
        return 0
    d = float(ale[-1] - ale[0])
    return 0 if abs(d) < eps else int(np.sign(d))


def ale_per_group(predict_by_group, X: np.ndarray, groups: Sequence, j: int, bins: int = 10
                  ) -> Dict[object, Tuple[np.ndarray, np.ndarray]]:
    """ALE of feature `j` computed within each group's own rows — the concept-shift view.

    `predict_by_group` is either a dict {group: predict_fn} (per-group models — the arm that can
    REVEAL an inversion, since each group's model learned its own direction) or a single callable
    (one global model — shows that model's single learned direction in each group's feature region)."""
    X = np.asarray(X, float)
    groups = np.asarray(groups)
    present = sorted(set(groups.tolist()))
    gs = [g for g in present if g in predict_by_group] if isinstance(predict_by_group, dict) else present
    out: Dict[object, Tuple[np.ndarray, np.ndarray]] = {}
    for g in gs:                                                # groups without a model are skipped
        m = groups == g
        pred = predict_by_group[g] if isinstance(predict_by_group, dict) else predict_by_group
        out[g] = ale_1d(pred, X[m], j, bins=bins)
    return out
