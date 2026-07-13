"""Interpretable rule representation + a no-LLM rule oracle/evaluator.

The "discrete artifact" this project optimizes is a RuleSet over named features
(the spectroscopy analogue of FedDTPT's discrete token prompt). A rule is a
conjunction of feature predicates that votes for a class. Rules are:
  * human-readable        -> "IF PRI <= -0.01 AND nir_ratio_930_860 <= 0.95 THEN diseased"
  * evaluable WITHOUT an LLM -> the cheap inner-loop scorer for the bandit search
  * embeddable as text    -> the server can cluster/synthesize them (FedDTPT Alg 2)
  * round-trippable        -> usable as hard constraint, engineered feature, or
                              prompt content (the project's triple-use novelty).

`rules_from_tree` extracts a RuleSet from a fitted shallow decision tree, giving a
faithful, data-driven starting ruleset per client. The optimizer/proposer (later
phases) edit thresholds / add / drop rules; the server clusters them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

import numpy as np

CLASS_NAMES = {0: "healthy", 1: "diseased"}


@dataclass(frozen=True)
class Predicate:
    feature: str
    op: str            # "<=" or ">"
    threshold: float

    def evaluate(self, feats: Dict[str, float]) -> bool:
        v = feats.get(self.feature, float("nan"))
        if not np.isfinite(v):
            return False
        return v <= self.threshold if self.op == "<=" else v > self.threshold

    def text(self) -> str:
        return f"{self.feature} {self.op} {self.threshold:.3g}"


@dataclass(frozen=True)
class Rule:
    predicates: Tuple[Predicate, ...]
    cls: int                 # class this rule votes for (0/1)
    weight: float = 1.0

    def fires(self, feats: Dict[str, float]) -> bool:
        return all(p.evaluate(feats) for p in self.predicates)

    def text(self) -> str:
        cond = " AND ".join(p.text() for p in self.predicates) or "always"
        return f"IF {cond} THEN {CLASS_NAMES[self.cls]}"

    def key(self) -> str:
        """Stable identity for dedup (features+ops, threshold-insensitive)."""
        return " AND ".join(f"{p.feature}{p.op}" for p in self.predicates) + f"=>{self.cls}"


@dataclass
class RuleSet:
    """A weighted-vote classifier over rules, with a fallback class.

    predict(): sum firing rules' weights per class; argmax; ties / no-fire -> default.
    Weighted voting (vs first-match) composes cleanly when the server pools rules
    from many clients.
    """
    rules: List[Rule] = field(default_factory=list)
    default_cls: int = 0

    def predict_one(self, feats: Dict[str, float]) -> int:
        score = {0: 0.0, 1: 0.0}
        for r in self.rules:
            if r.fires(feats):
                score[r.cls] += r.weight
        if score[0] == score[1]:
            return self.default_cls
        return 1 if score[1] > score[0] else 0

    def predict_scores(self, feats: Dict[str, float]) -> Dict[int, float]:
        """Per-class weighted vote sums — the raw margin predict_one() collapses to a label.
        Exposed for conformal nonconformity ONLY; predict_one/predict/accuracy are unchanged,
        so argmax(predict_scores) with the default_cls tie-break == predict_one."""
        score = {0: 0.0, 1: 0.0}
        for r in self.rules:
            if r.fires(feats):
                score[r.cls] += r.weight
        return score

    def predict_scores_batch(self, F: np.ndarray, feature_names: Sequence[str]) -> np.ndarray:
        """(n, 2) array of [score0, score1] per row — conformal convenience."""
        dicts = [dict(zip(feature_names, row)) for row in F]
        s = [self.predict_scores(d) for d in dicts]
        return np.array([[d[0], d[1]] for d in s], dtype=float)

    def predict(self, F: np.ndarray, feature_names: Sequence[str]) -> np.ndarray:
        dicts = [dict(zip(feature_names, row)) for row in F]
        return np.array([self.predict_one(d) for d in dicts], dtype=int)

    def accuracy(self, F: np.ndarray, y: np.ndarray, feature_names: Sequence[str]) -> float:
        return float((self.predict(F, feature_names) == y).mean())

    def metrics(self, F: np.ndarray, y: np.ndarray, feature_names: Sequence[str]) -> Dict[str, float]:
        pred = self.predict(F, feature_names)
        pos, neg = y == 1, y == 0
        return {
            "accuracy": float((pred == y).mean()),
            "recall_diseased": float((pred[pos] == 1).mean()) if pos.any() else float("nan"),
            "specificity_healthy": float((pred[neg] == 0).mean()) if neg.any() else float("nan"),
            "n_rules": len(self.rules),
        }

    def text(self) -> str:
        lines = [f"- {r.text()}  (w={r.weight:.2f})" for r in self.rules]
        lines.append(f"- ELSE {CLASS_NAMES[self.default_cls]}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# no-LLM rule oracle: extract a faithful RuleSet from a shallow decision tree
# ---------------------------------------------------------------------------
def rules_from_tree(tree, feature_names: Sequence[str], min_samples: int = 3) -> RuleSet:
    """Convert a fitted sklearn DecisionTreeClassifier into a RuleSet.

    Each root->leaf path becomes one conjunctive Rule voting for the leaf's
    majority class, weighted by leaf purity. Leaves with < min_samples are
    dropped as low-support. The dataset majority class is the fallback.
    """
    t = tree.tree_
    feature_names = list(feature_names)
    rules: List[Rule] = []

    def recurse(node: int, preds: List[Predicate]):
        if t.children_left[node] == t.children_right[node]:  # leaf
            # NOTE: tree_.value is normalized to class PROPORTIONS (sums to 1.0)
            # in modern sklearn; sample count comes from n_node_samples.
            proportions = t.value[node][0]
            n = int(t.n_node_samples[node])
            cls = int(np.argmax(proportions))
            purity = float(proportions[cls])
            if n >= min_samples and preds:
                rules.append(Rule(tuple(preds), cls, weight=round(purity, 3)))
            return
        fname = feature_names[t.feature[node]]
        thr = float(t.threshold[node])
        recurse(t.children_left[node], preds + [Predicate(fname, "<=", thr)])
        recurse(t.children_right[node], preds + [Predicate(fname, ">", thr)])

    recurse(0, [])
    default_cls = int(np.argmax(t.value[0][0]))
    return RuleSet(rules=rules, default_cls=default_cls)


def fit_rule_oracle(F: np.ndarray, y: np.ndarray, feature_names: Sequence[str],
                    max_depth: int = 3, min_samples: int = 3) -> RuleSet:
    """Fit a depth-limited tree on features and extract its RuleSet (no LLM)."""
    from sklearn.tree import DecisionTreeClassifier

    tree = DecisionTreeClassifier(max_depth=max_depth, random_state=0).fit(F, y)
    return rules_from_tree(tree, feature_names, min_samples=min_samples)
