"""Federated feature-discovery protocol + the honest survival-rate test (Phase D).

WIRE CONTRACT (guardrail G5) — only these leave a client, NEVER raw spectra / per-sample
feature values / per-permutation vectors:
  * per-candidate single-feature AUC (one scalar per candidate),
  * per-candidate within-client permutation p-value (one scalar per candidate),
  * per-feature moments (n, sum, sumsq) for federated standardisation,
  * a FEATURE-SPACE (k x k) Gram Fc^T Fc — safe (k features, not n samples), exactly
    aggregable (sum over clients == pooled), reusing the predictors.fit_elm discipline.

``assert_wire_safe`` enforces that no field is sample-sized. The server aggregates AUC-signs
(cross-client consistency, the anchors idea), combines per-client p via ACAT (Tray1-robust),
and BH-corrects across candidates.

SURVIVAL (the headline): discovery runs on the TRAINING clients only (leakage-clean — the loop
never sees the held-out cohort), then a candidate SURVIVES iff, on the held-out cohort, its
direction agrees with the training majority AND its permutation p clears BH. Reported decomposed
by which client is held out (esp. the concept-inverted Tray1), separating the two failure modes
(inverts-on-known-shift vs fails-permutation-null).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from tomato_fl.discovery import stats as st


@dataclass
class ClientReport:
    client: str
    n: int
    per_candidate_auc: Dict[str, float]
    per_candidate_p: Dict[str, float]
    moments: Tuple[int, np.ndarray, np.ndarray]      # (n, sum_k, sumsq_k) over the k candidates
    gram: np.ndarray = field(repr=False)             # (k, k) feature-space Gram
    names: Tuple[str, ...] = ()


def make_client_report(client: str, cols: np.ndarray, y_local: np.ndarray,
                       names: Sequence[str], *, n_perm: int = 1000, seed: int = 0) -> ClientReport:
    """Computed LOCALLY on a client's rows; returns ONLY wire-safe statistics.
    ``cols`` is (n_local, k) — the k candidate features on this client's spectra."""
    cols = np.asarray(cols, dtype=float)
    y = np.asarray(y_local).astype(int)
    k = cols.shape[1]
    aucs, ps = {}, {}
    dual = len(np.unique(y)) == 2
    for j, nm in enumerate(names):
        aucs[nm] = float(st.feature_auc(cols[:, j], y)) if dual else 0.5
        ps[nm] = (st.permutation_pvalue(cols[:, j], y, None, n_perm=n_perm,
                                        within_client=False, seed=seed + j)[0]
                  if dual else 1.0)
    moments = (cols.shape[0], cols.sum(axis=0), (cols ** 2).sum(axis=0))
    gram = cols.T @ cols                              # (k, k) — feature space
    return ClientReport(client=client, n=cols.shape[0], per_candidate_auc=aucs,
                        per_candidate_p=ps, moments=moments, gram=gram, names=tuple(names))


def assert_wire_safe(report: ClientReport, n_samples: int) -> None:
    """Enforce the wire contract: nothing leaving the client may be sized by n_samples. Every
    transmitted object is FEATURE-space (k), where k = number of candidates."""
    k = len(report.names)
    assert report.gram.shape == (k, k), f"gram must be feature-space (k x k), got {report.gram.shape}"
    assert k < n_samples, f"k={k} candidates must be << n_samples={n_samples} (else the k x k Gram " \
                          "+ per-candidate stats could over-determine and reconstruct client data)"
    for arr in (report.moments[1], report.moments[2]):
        assert arr.shape == (k,), "moments must be per-feature (k), not per-sample"
    assert set(report.per_candidate_auc) <= set(report.names)
    assert set(report.per_candidate_p) <= set(report.names)


def aggregate_gram(reports: Sequence[ClientReport]) -> np.ndarray:
    """Exact federated Gram = sum of per-client Grams (== pooled Fc^T Fc)."""
    return np.sum([r.gram for r in reports], axis=0)


def cross_client_consistency(train_reports: Sequence[ClientReport], name: str,
                             min_margin: float = 0.05) -> Tuple[int, int]:
    """(n_agree, n_dual) AUC-sign agreement across training clients (the anchors idea)."""
    signs = []
    for r in train_reports:
        a = r.per_candidate_auc.get(name, 0.5)
        if abs(a - 0.5) >= min_margin:
            signs.append(np.sign(a - 0.5))
    n_agree = max(sum(s > 0 for s in signs), sum(s < 0 for s in signs)) if signs else 0
    return n_agree, len(train_reports)


def train_direction(train_reports: Sequence[ClientReport], name: str) -> float:
    """Majority diseased-direction sign across training clients (+1 high=diseased, -1 low)."""
    s = sum(np.sign(r.per_candidate_auc.get(name, 0.5) - 0.5) for r in train_reports)
    return float(np.sign(s)) or 1.0


@dataclass
class SurvivalResult:
    name: str
    survives: bool
    holdout_auc: float
    holdout_q: float
    direction_agrees: bool
    failure_mode: str            # "" | "inverts_on_holdout" | "not_significant"


def holdout_survival(train_reports: Sequence[ClientReport], holdout: ClientReport,
                     names: Sequence[str], *, alpha: float = 0.05) -> List[SurvivalResult]:
    """A candidate SURVIVES on the held-out cohort iff its held-out direction agrees with the
    training majority AND its held-out permutation p clears BH across all candidates."""
    ps = [holdout.per_candidate_p.get(n, 1.0) for n in names]
    q, _rej = st.benjamini_hochberg(ps, alpha=alpha)
    out = []
    for i, n in enumerate(names):
        h_auc = holdout.per_candidate_auc.get(n, 0.5)
        agree = np.sign(h_auc - 0.5) == train_direction(train_reports, n) and abs(h_auc - 0.5) >= 0.05
        significant = q[i] <= alpha
        survives = bool(agree and significant)
        mode = "" if survives else ("inverts_on_holdout" if not agree else "not_significant")
        out.append(SurvivalResult(name=n, survives=survives, holdout_auc=float(h_auc),
                                  holdout_q=float(q[i]), direction_agrees=bool(agree),
                                  failure_mode=mode))
    return out
