"""Split-conformal prediction layer over the classifiers in this project.

Delivers (1) principled ABSTENTION / prediction-sets with a finite-sample coverage guarantee
and (2) conformal COVERAGE-COLLAPSE as a concept-shift diagnostic for the inverted Tray1.

Two nonconformity families, uniform (n,2) matrix interface (column c = nonconformity of label c;
higher = more nonconforming):
  * rule_nonconformity_matrix  -- from RuleSet.predict_scores_batch vote sums (interpretable base)
  * prob_nonconformity_matrix  -- 1 - p(y|x) from a probabilistic model (FedAvg-logistic)

Split conformal: calibrate a threshold q on labeled calibration nonconformity of the TRUE label,
then the prediction set for a test point is {c : nonconformity[c] <= q}. Binary sets:
  {}    -> out-of-distribution (no label plausible)
  {0}/{1} -> confident singleton
  {0,1} -> abstain (uncertain)

HONEST LIMIT: a concept shift with normal P(x) (Tray1) keeps a confidently-wrong classifier at LOW
nonconformity on its wrong label, so it is UNDETECTABLE label-free cold. Detection works only with
labels: in-federation coverage collapse, or a few labels from the held-out tray. No LLM, no network.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

_EPS = 1e-9


# --------------------------------------------------------------------------- scores
def rule_nonconformity_matrix(vote_scores: np.ndarray) -> np.ndarray:
    """vote_scores: (n, 2) per-class weighted vote sums [s0, s1]. Returns (n, 2) nonconformity
    where column c = (s[1-c] - s[c]) / (s0 + s1 + eps)  (margin AGAINST label c, scale-normalized).
    No rule fires -> [0, 0] (both labels equally (un)plausible)."""
    S = np.asarray(vote_scores, dtype=float)
    tot = S[:, 0] + S[:, 1] + _EPS
    n0 = (S[:, 1] - S[:, 0]) / tot          # nonconformity of label 0
    n1 = (S[:, 0] - S[:, 1]) / tot          # nonconformity of label 1
    return np.stack([n0, n1], axis=1)


def prob_nonconformity_matrix(proba: np.ndarray) -> np.ndarray:
    """proba: (n, 2) class probabilities [p0, p1]. Textbook nonconformity 1 - p(c | x)."""
    return 1.0 - np.asarray(proba, dtype=float)


# --------------------------------------------------------------------------- calibrate
def _finite_sample_quantile(scores: np.ndarray, alpha: float) -> float:
    """Split-conformal threshold: the ceil((n+1)(1-alpha))-th smallest score. Returns +inf when
    n is too small to guarantee 1-alpha coverage (then the set includes the label unconditionally)."""
    s = np.sort(np.asarray(scores, dtype=float))
    n = s.size
    if n == 0:
        return np.inf
    k = int(np.ceil((n + 1) * (1.0 - alpha)))
    if k > n:
        return np.inf
    return float(s[k - 1])


@dataclass
class ConformalCalibrator:
    q: float                                       # marginal threshold
    q_by_class: Dict[int, float] = field(default_factory=dict)  # Mondrian (per decided class)
    alpha: float = 0.1
    n_cal: int = 0
    scorer: str = "rule"                           # provenance: "rule" | "prob"


def calibrate(cal_nonconf: np.ndarray, cal_y: Sequence[int], alpha: float = 0.1,
              mondrian: bool = True, scorer: str = "rule") -> ConformalCalibrator:
    """Split-conformal on the (n,2) calibration nonconformity matrix + true labels. Uses each
    point's nonconformity AT ITS TRUE LABEL; Mondrian computes a separate q per class subset."""
    N = np.asarray(cal_nonconf, dtype=float)
    y = np.asarray(cal_y, dtype=int)
    true = N[np.arange(len(y)), y]
    q = _finite_sample_quantile(true, alpha)
    q_by_class = ({c: _finite_sample_quantile(true[y == c], alpha) for c in (0, 1)}
                  if mondrian else {})
    return ConformalCalibrator(q=q, q_by_class=q_by_class, alpha=alpha, n_cal=len(y), scorer=scorer)


def federated_calibrate(client_cal: Dict[str, Tuple[np.ndarray, Sequence[int]]],
                        scorer: str = "rule", alpha: float = 0.1, mondrian: bool = True,
                        mode: str = "mean") -> ConformalCalibrator:
    """Each client calibrates on its OWN (nonconf_matrix, y); the server aggregates the per-client
    thresholds via federated_eval.aggregate_scalars (only scalars leave the client).

    APPROXIMATION: the quantile of the pooled mixture is NOT the (weighted) aggregate of per-client
    quantiles. Exact pooled conformal would require exchanging per-sample scores, which the privacy
    model forbids. Reported alongside the exact pooled result for comparison."""
    from tomato_fl.federated_eval import aggregate_scalars
    qs, wts = [], []
    qc: Dict[int, Tuple[list, list]] = {0: ([], []), 1: ([], [])}
    n_cal = 0
    for _c, (N, y) in client_cal.items():
        y = np.asarray(y, dtype=int)
        n_cal += len(y)
        cal = calibrate(N, y, alpha, mondrian, scorer)
        if np.isfinite(cal.q):
            qs.append(cal.q); wts.append(len(y))
        if mondrian:
            for c in (0, 1):
                qcc = cal.q_by_class.get(c, np.inf)
                if np.isfinite(qcc):
                    qc[c][0].append(qcc); qc[c][1].append(int((y == c).sum()))
    q = float(aggregate_scalars(qs, wts, mode)) if qs else np.inf
    q_by_class = ({c: (float(aggregate_scalars(v[0], v[1], mode)) if v[0] else np.inf)
                   for c, v in qc.items()} if mondrian else {})
    return ConformalCalibrator(q=q, q_by_class=q_by_class, alpha=alpha, n_cal=n_cal, scorer=scorer)


# --------------------------------------------------------------------------- sets + metrics
def predict_sets(test_nonconf: np.ndarray, cal: ConformalCalibrator,
                 mondrian: bool = True) -> List[frozenset]:
    """Prediction set per test row: include class c iff nonconformity[c] <= threshold(c)."""
    N = np.asarray(test_nonconf, dtype=float)
    thr = {c: (cal.q_by_class.get(c, cal.q) if mondrian else cal.q) for c in (0, 1)}
    return [frozenset(c for c in (0, 1) if row[c] <= thr[c]) for row in N]


def coverage(sets: List[frozenset], y_true: Sequence[int]) -> float:
    y = np.asarray(y_true, dtype=int)
    return float(np.mean([int(y[i]) in sets[i] for i in range(len(y))])) if len(y) else float("nan")


def coverage_by_class(sets: List[frozenset], y_true: Sequence[int]) -> Dict[int, float]:
    y = np.asarray(y_true, dtype=int)
    out = {}
    for c in (0, 1):
        idx = np.where(y == c)[0]
        out[c] = float(np.mean([c in sets[i] for i in idx])) if idx.size else float("nan")
    return out


def set_size_distribution(sets: List[frozenset]) -> Dict[str, float]:
    n = max(len(sets), 1)
    empty = sum(1 for s in sets if len(s) == 0)
    single = sum(1 for s in sets if len(s) == 1)
    full = sum(1 for s in sets if len(s) == 2)
    return {"empty_rate": empty / n, "singleton_rate": single / n, "abstain_rate": full / n,
            "mean_set_size": float(np.mean([len(s) for s in sets])) if sets else float("nan")}


def selective_accuracy(sets: List[frozenset], y_true: Sequence[int]) -> Dict[str, float]:
    """Accuracy on ACCEPTED (singleton) samples — the label in the set vs the truth — and the
    accept rate. This is the point of abstention: be right more often on what you don't decline."""
    y = np.asarray(y_true, dtype=int)
    single = [(i, next(iter(sets[i]))) for i in range(len(sets)) if len(sets[i]) == 1]
    acc = float(np.mean([lab == int(y[i]) for i, lab in single])) if single else float("nan")
    return {"selective_acc": acc, "accept_rate": len(single) / max(len(sets), 1)}


def _san(v):
    """inf/nan -> None so the report round-trips through strict JSON parsers."""
    try:
        return float(v) if np.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def conformal_report(cal_nonconf: np.ndarray, cal_y: Sequence[int], test_nonconf: np.ndarray,
                     test_y: Optional[Sequence[int]] = None, *, alpha: float = 0.1,
                     mondrian: bool = True, scorer_name: str = "rule",
                     hard_pred: Optional[Sequence[int]] = None) -> dict:
    """Calibrate on (cal_nonconf, cal_y); build sets on test_nonconf. Always returns q + set-size
    distribution; coverage / coverage_by_class / selective_acc / hard_accuracy ONLY when test_y is
    given (so the same call serves the labeled in-fed protocol AND the unlabeled cold tray)."""
    cal = calibrate(cal_nonconf, cal_y, alpha, mondrian, scorer_name)
    sets = predict_sets(test_nonconf, cal, mondrian)
    rep = {"alpha": alpha, "scorer": scorer_name, "n_cal": cal.n_cal, "mondrian": mondrian,
           "q": _san(cal.q),
           "q_by_class": {str(c): _san(v) for c, v in cal.q_by_class.items()},
           **set_size_distribution(sets)}
    if test_y is not None:
        rep["coverage"] = _san(coverage(sets, test_y))
        rep["coverage_by_class"] = {str(c): _san(v) for c, v in coverage_by_class(sets, test_y).items()}
        rep.update({k: _san(v) for k, v in selective_accuracy(sets, test_y).items()})
        if hard_pred is not None:
            rep["hard_accuracy"] = _san(float((np.asarray(hard_pred) == np.asarray(test_y)).mean()))
    return rep
