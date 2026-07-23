"""Statistical robustness primitives for the novelty gate Stage 4 (guardrail G3).

Small-n + a big evolutionary search space is a p-hacking engine, so a candidate feature's
apparent signal must clear a permutation null and multiple-testing correction:

  * ``permutation_pvalue`` -- WITHIN-CLIENT label permutation (preserves the non-IID client
    structure; a global shuffle would be anti-conservative). Vectorised via the rank-sum
    (Mann-Whitney) identity: only labels move, so the feature's ranks are fixed and each of
    the >=1000 permutations is an O(n) rank-sum -- cheap enough for the required n_perm.
  * ``benjamini_hochberg`` -- BH-FDR across the FULL candidate set. Reported (per the gate) as
    a REPLICATION q on a held-out cohort, not a discovery q, because evolutionary selection
    already happened (winner's curse).
  * ``acat_combine`` -- Cauchy (ACAT) combination of per-client p-values. Robust to a single
    near-1 p (the concept-inverted Tray1) that Fisher's method would let dominate.
  * ``nested_cv_auc`` -- leave-one-group-out transfer AUC with the 1-D model fit INSIDE the
    training groups only (selection never sees the held-out client).

The existing NoLabelLeak permutation uses n_perm=3 (min p ~0.25) -- unusable for FDR; this
module is the powered replacement.
"""

from __future__ import annotations

from typing import Callable, Optional, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# AUC via rank-sum (direction-agnostic discriminative power)
# ---------------------------------------------------------------------------
def _avg_ranks(x: np.ndarray) -> np.ndarray:
    """1-based average ranks (ties averaged) — scipy.stats.rankdata without the import."""
    x = np.asarray(x, dtype=float)
    n = x.size
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(n, dtype=float)
    ranks[order] = np.arange(1, n + 1, dtype=float)
    xs = x[order]
    i = 0
    while i < n:
        k = i
        while k + 1 < n and xs[k + 1] == xs[i]:
            k += 1
        if k > i:
            ranks[order[i:k + 1]] = (ranks[order[i]] + ranks[order[k]]) / 2.0
        i = k + 1
    return ranks


def auc_from_ranks(ranks: np.ndarray, y: np.ndarray) -> float:
    """AUC of a feature (given its precomputed ranks) for binary labels y, via Mann-Whitney U.
    Returns 0.5 if a class is absent."""
    y = np.asarray(y).astype(int)
    n_pos = int(y.sum())
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def feature_auc(col: np.ndarray, y: np.ndarray) -> float:
    return auc_from_ranks(_avg_ranks(np.asarray(col, dtype=float)), y)


# ---------------------------------------------------------------------------
# within-client permutation null
# ---------------------------------------------------------------------------
def _permute_within(y: np.ndarray, groups: Optional[np.ndarray], rng) -> np.ndarray:
    if groups is None:
        return rng.permutation(y)
    yp = y.copy()
    for g in np.unique(groups):
        idx = np.where(groups == g)[0]
        yp[idx] = rng.permutation(y[idx])
    return yp


def permutation_pvalue(col: np.ndarray, y: np.ndarray,
                       groups: Optional[Sequence] = None, *,
                       n_perm: int = 1000, within_client: bool = True, seed: int = 0
                       ) -> Tuple[float, float]:
    """One-sided p that the feature is MORE discriminative (|AUC-0.5|) than chance under
    within-client label permutation. Returns (p_value, observed_stat). Add-one smoothing keeps
    the p valid (never exactly 0)."""
    col = np.asarray(col, dtype=float)
    y = np.asarray(y).astype(int)
    groups = np.asarray(groups) if (within_client and groups is not None) else None
    ranks = _avg_ranks(col)
    obs = abs(auc_from_ranks(ranks, y) - 0.5)
    rng = np.random.default_rng(seed)
    ge = 0
    for _ in range(int(n_perm)):
        yp = _permute_within(y, groups, rng)
        if abs(auc_from_ranks(ranks, yp) - 0.5) >= obs - 1e-12:
            ge += 1
    return (1.0 + ge) / (n_perm + 1.0), float(obs)


# ---------------------------------------------------------------------------
# multiple-testing correction
# ---------------------------------------------------------------------------
def benjamini_hochberg(pvalues: Sequence[float], alpha: float = 0.05
                       ) -> Tuple[np.ndarray, np.ndarray]:
    """(qvalues, rejected) via Benjamini-Hochberg. qvalues are the step-up adjusted p-values
    (monotone); rejected = qvalue <= alpha."""
    p = np.asarray(pvalues, dtype=float)
    m = p.size
    if m == 0:
        return np.array([]), np.array([], dtype=bool)
    order = np.argsort(p, kind="mergesort")
    ranked = p[order]
    q_sorted = ranked * m / (np.arange(1, m + 1))
    q_sorted = np.minimum.accumulate(q_sorted[::-1])[::-1]   # enforce monotonicity
    q_sorted = np.clip(q_sorted, 0.0, 1.0)
    q = np.empty(m, dtype=float)
    q[order] = q_sorted
    return q, q <= alpha


# ---------------------------------------------------------------------------
# Tray1-robust cross-client p-combination (Cauchy / ACAT)
# ---------------------------------------------------------------------------
def acat_combine(pvalues: Sequence[float]) -> float:
    """Aggregated Cauchy Association Test combination of per-client p-values. ACAT is dominated
    by the SMALLEST p (sensitive to any client with signal), so it is robust to a genuinely
    null client (moderate/large p). It is NOT, however, robust to a DEGENERATE p==1 (which maps
    to tan(-pi/2) -> -inf and cancels a real p~0): such p come only from single-class clients,
    which we drop here (and upstream in per_client_pvalues) rather than let them pin the result."""
    p = np.asarray(pvalues, dtype=float)
    p = p[np.isfinite(p)]
    p = p[p < 1.0 - 1e-10]                       # drop degenerate p==1 (single-class artifacts)
    if p.size == 0:
        return 1.0
    p = np.clip(p, 1e-15, 1 - 1e-15)
    t = np.mean(np.tan((0.5 - p) * np.pi))
    return float(0.5 - np.arctan(t) / np.pi)


# ---------------------------------------------------------------------------
# leakage-clean cross-client transfer estimate
# ---------------------------------------------------------------------------
def nested_cv_auc(col: np.ndarray, y: np.ndarray, groups: Sequence, *,
                  min_group_size: int = 4) -> float:
    """Leave-one-group-out transfer AUC. A 1-D logistic is fit on the TRAINING groups only
    (direction/threshold never seen the held-out client), scored on the held-out group. Mean
    over dual-class held groups. This is the leakage-clean 'does the feature transfer' number
    the gate feeds to the survival metric."""
    from sklearn.linear_model import LogisticRegression

    col = np.asarray(col, dtype=float).reshape(-1, 1)
    y = np.asarray(y).astype(int)
    groups = np.asarray(groups)
    aucs = []
    for g in np.unique(groups):
        te = groups == g
        tr = ~te
        if te.sum() < min_group_size:
            continue
        if len(np.unique(y[te])) < 2 or len(np.unique(y[tr])) < 2:
            continue
        clf = LogisticRegression(max_iter=200)
        clf.fit(col[tr], y[tr])
        proba = clf.predict_proba(col[te])[:, 1]
        aucs.append(feature_auc(proba, y[te]))
    return float(np.mean(aucs)) if aucs else 0.5


def marginal_transfer_auc(col: np.ndarray, base_cols: np.ndarray, y: np.ndarray,
                          groups: Sequence, *, min_group_size: int = 4, C: float = 1.0) -> float:
    """Leave-one-group-out transfer AUC a candidate ADDS over a fixed anchor base (improvement #1,
    docs/12 §7.1). The exact LOGO loop of ``nested_cv_auc``, but fitting a small fixed-C L2 logistic
    (standardized) on the TRAINING groups only, once on ``base_cols`` alone and once on
    ``hstack([base_cols, col])``, scoring the held group each time; returns
    ``mean(AUC_with) - mean(AUC_base_alone)``.

    Positive => the candidate carries cross-site signal COMPLEMENTARY to the base (weak-alone but
    strong-alongside) that the strictly-univariate ``nested_cv_auc`` fitness cannot see. Leakage-
    clean: the multivariate fit is inside the training groups, exactly as ``nested_cv_auc`` already
    does; both base and candidate columns are row-independent. If ``base_cols`` is empty the base
    AUC is chance (0.5), so this reduces to a standardized-logistic single-feature transfer AUC
    minus 0.5."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    base = np.asarray(base_cols, dtype=float)
    if base.ndim == 1:
        base = base[:, None]
    col = np.asarray(col, dtype=float).reshape(-1, 1)
    y = np.asarray(y).astype(int)
    groups = np.asarray(groups)
    has_base = base.shape[1] > 0

    def _auc(M, tr, te):
        sc = StandardScaler().fit(M[tr])
        clf = LogisticRegression(max_iter=200, C=C).fit(sc.transform(M[tr]), y[tr])
        return feature_auc(clf.predict_proba(sc.transform(M[te]))[:, 1], y[te])

    withs, bases = [], []
    for g in np.unique(groups):
        te = groups == g
        tr = ~te
        if te.sum() < min_group_size:
            continue
        if len(np.unique(y[te])) < 2 or len(np.unique(y[tr])) < 2:
            continue
        M_with = np.hstack([base, col]) if has_base else col
        withs.append(_auc(M_with, tr, te))
        bases.append(_auc(base, tr, te) if has_base else 0.5)
    if not withs:
        return 0.0
    return float(np.mean(withs) - np.mean(bases))


def per_client_pvalues(col: np.ndarray, y: np.ndarray, groups: Sequence, *,
                       n_perm: int = 1000, seed: int = 0) -> dict:
    """Within-each-client permutation p-value (labels shuffled inside that client only).
    Feeds acat_combine for a Tray1-robust replication statistic."""
    col = np.asarray(col, dtype=float)
    y = np.asarray(y).astype(int)
    groups = np.asarray(groups)
    out = {}
    for i, g in enumerate(np.unique(groups)):
        idx = groups == g
        if len(np.unique(y[idx])) < 2:
            continue                              # skip single-class clients (was: inject p=1.0,
                                                  # which pinned acat_combine to 1.0 — the M1 bug)
        p, _ = permutation_pvalue(col[idx], y[idx], groups=None,
                                  n_perm=n_perm, within_client=False, seed=seed + i)
        out[str(g)] = p
    return out
