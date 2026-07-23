"""PSHEnsemble — the routed hybrid predictor (Stage 3 of the Parameter-Space Hybrid).

Three sub-models over the CORE feature matrix Fc (so dense coefficients and transfer-safe rules share
indexing), plus a router:
  * CONSENSUS dense logistic = size-weighted FedAvg of the NON-inverted clients' coefficients (the inverted
    client no longer drags the average). High accuracy on normal clients / trays.
  * PER-CLIENT dense logistic = a flagged (inverted) client's OWN coefficients — used to route that client's
    own in-fed points (personalization), which recovers the concept-inverted regime.
  * TRANSFER-SAFE RuleSet = discrete if-then rules on the consistent features (PRI/nir_ratio), built by
    anchors.build_anchor_ruleset; the interpretable, cross-tray-robust choice for cold / unseen trays.

Routing:
  * in-fed (client seen): flagged-inverted client -> its own model; else -> consensus.
  * cold (unseen tray): default = transfer-safe rules (safe regardless of whether the unseen tray is
    inverted, since the covariate descriptor cannot tell). Optional few-label escalation: fit a quick local
    logistic on k labels, compare its coefficient signs to the consensus -> if inverted, predict with it.

All predict_* return (n, 2) probabilities so the output can be conformal-wrapped (evaluation.conformal or
conformal.prob_nonconformity_matrix). Everything here is deterministic and network-free.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression

from tomato_fl.rules import RuleSet

EPS = 1e-9


def _sigmoid_proba(z: np.ndarray) -> np.ndarray:
    p = 1.0 / (1.0 + np.exp(-z))
    return np.stack([1 - p, p], axis=1)


@dataclass
class PSHEnsemble:
    subset: Sequence[str]                 # core feature names (column order of Fc and coef vectors)
    gmean: np.ndarray
    gstd: np.ndarray
    consensus_coef: np.ndarray            # FedAvg of non-flagged clients (aligned to subset)
    consensus_intercept: float
    transfer_safe_rules: RuleSet          # discrete rules on consistent features (cold-safe)
    per_client_models: Dict[str, Tuple[np.ndarray, float]] = field(default_factory=dict)  # flagged clients
    flagged: List[str] = field(default_factory=list)
    default_cls: int = 0

    # -- dense proba --------------------------------------------------------
    def _dense_proba(self, Fc_rows: np.ndarray, coef: np.ndarray, intercept: float) -> np.ndarray:
        z = ((np.asarray(Fc_rows, float) - self.gmean) / self.gstd) @ coef + intercept
        return _sigmoid_proba(z)

    def predict_proba_consensus(self, Fc_rows: np.ndarray) -> np.ndarray:
        return self._dense_proba(Fc_rows, self.consensus_coef, self.consensus_intercept)

    # -- rule proba (vote-margin -> probability) ----------------------------
    def rule_proba(self, Fc_rows: np.ndarray) -> np.ndarray:
        # No-fire rows must fall back to default_cls, NOT to [0.5, 0.5]. An audit caught the
        # bug: emitting 0.5 and letting np.argmax break the tie sent every no-fire row to
        # class 0, while RuleSet.predict_one (and the rendered "ELSE diseased" text) send them
        # to default_cls (train-majority = 1 on these folds). On the inverted trays that
        # accidentally *helped* -- Tray5 scored 0.85 by argmax vs the rule set's true 0.61 --
        # so this reported a number the rule set does not produce. p1 = default_cls makes the
        # proba's argmax agree with predict_one exactly; all no-fire rows tie at one extreme,
        # which is the honest meaning of a hard fallback.
        S = self.transfer_safe_rules.predict_scores_batch(np.asarray(Fc_rows, float), self.subset)  # (n,2)
        tot = S[:, 0] + S[:, 1]
        p1 = np.where(tot > 0, S[:, 1] / np.maximum(tot, EPS), float(self.default_cls))
        return np.stack([1 - p1, p1], axis=1)

    # -- IN-FED routing: per-row, flagged client uses its own model ----------
    def predict_proba_infed(self, Fc_rows: np.ndarray, clients_of_rows: Sequence[str]) -> np.ndarray:
        Fc_rows = np.asarray(Fc_rows, float)
        out = np.empty((len(Fc_rows), 2), float)
        for i, c in enumerate(clients_of_rows):
            if c in self.flagged and c in self.per_client_models:
                coef, b = self.per_client_models[c]
            else:
                coef, b = self.consensus_coef, self.consensus_intercept
            out[i] = self._dense_proba(Fc_rows[i:i + 1], coef, b)[0]
        return out

    def route_labels_infed(self, clients_of_rows: Sequence[str]) -> List[str]:
        """Which sub-model each in-fed row is routed to (for traceability/auditing)."""
        return [f"personal:{c}" if (c in self.flagged and c in self.per_client_models)
                else "consensus" for c in clients_of_rows]

    # -- COLD routing --------------------------------------------------------
    def predict_proba_cold_safe(self, Fc_rows: np.ndarray) -> np.ndarray:
        """Default cold policy: transfer-safe discrete rules (robust on inverted OR normal unseen trays)."""
        return self.rule_proba(Fc_rows)

    def predict_proba_cold_dense(self, Fc_rows: np.ndarray) -> np.ndarray:
        """Comparison cold policy: the consensus dense model (accurate on normal, craters on inverted)."""
        return self.predict_proba_consensus(Fc_rows)

    def _is_inverted_vs_consensus(self, local_coef: np.ndarray, thresh: float = 0.35) -> Tuple[bool, float]:
        """Magnitude-weighted coefficient-sign disagreement between a local coef vector and the consensus."""
        num = den = 0.0
        for i in range(len(self.subset)):
            w = abs(self.consensus_coef[i]) * abs(local_coef[i])
            den += w
            if w > 0 and np.sign(local_coef[i]) != np.sign(self.consensus_coef[i]):
                num += w
        score = (num / den) if den > 0 else 0.0
        return score > thresh, round(score, 4)

    def route_cold_fewlabel(self, Fc_lab: np.ndarray, y_lab: np.ndarray,
                            Fc_rows: np.ndarray) -> Tuple[np.ndarray, dict]:
        """Optional escalation: fit a quick local logistic on k cold-tray labels; if its coefficient signs
        are inverted vs the consensus, predict with the LOCAL model (recovers the inverted tray); else use
        the consensus. Returns (proba, telemetry). Falls back to safe rules if labels are single-class."""
        y_lab = np.asarray(y_lab)
        if len(set(y_lab.tolist())) < 2:
            return self.predict_proba_cold_safe(Fc_rows), {"route": "safe_rules", "reason": "single_class_labels"}
        lr = LogisticRegression(max_iter=5000).fit((np.asarray(Fc_lab, float) - self.gmean) / self.gstd, y_lab)
        inverted, score = self._is_inverted_vs_consensus(lr.coef_[0])
        if inverted:
            return self._dense_proba(Fc_rows, lr.coef_[0], float(lr.intercept_[0])), \
                {"route": "local_inverted", "inversion_score": score}
        return self.predict_proba_consensus(Fc_rows), {"route": "consensus", "inversion_score": score}
