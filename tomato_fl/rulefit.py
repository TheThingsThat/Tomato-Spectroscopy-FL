"""Federated RuleFit head — turn the LLM's weak "unweighted vote of stumps" into a WEIGHTED
linear model over a large pool of named if-then rules, while staying interpretable + federated.

Diagnosis (R21/R30 + code): the LLM method's hypothesis class is an unweighted majority vote of
1-4 single-predicate, weight-1.0 threshold stumps over the CORE features. The `Rule`/`RuleSet`
model already supports conjunctions + per-rule weights, but the client grammar/parser pin rules to
depth-1/weight-1.0 and `select_global_insights` MINIMIZES the set. RuleFit fixes this: keep a large
candidate pool (LLM grounded stumps + depth-3 tree conjunctions + a threshold grid), turn each rule
into a binary feature via `Rule.fires`, and fit a SPARSE (L1) logistic over the rule ACTIVATIONS.
The nonzero L1 weights ARE a weighted, directional named-rule list — the interpretable payoff.

Federation reuses the PSH coefficient-sharing verbatim: the "features" are just rule activations
instead of spectral indices, so `extract_per_client_rule_coefficients` mirrors
`hybrid_coefficients.extract_per_client_coefficients` and `consensus_coefficients` is reused unchanged.
Everything is train-only and network-free (the LLM is used earlier, to propose the rule pool).
See plan tidy-singing-sun / [[tomato-fl-r21-decomposition]] / [[tomato-fl-featsrc-ab]].
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression

from tomato_fl.hybrid_coefficients import consensus_coefficients
from tomato_fl.hybrid_ensemble import _sigmoid_proba
from tomato_fl.rules import CLASS_NAMES, Predicate, Rule, fit_rule_oracle

EPS = 1e-9


# ---------------------------------------------------------------------------
# rule vocabulary: a shared, deduped, class-FREE column set across clients
# ---------------------------------------------------------------------------
def predicate_key(rule: Rule) -> str:
    """Threshold-AWARE, class-FREE column identity for a rule's ACTIVATION.

    `Rule.fires` ignores `cls`, so two rules with identical predicates but opposite votes produce
    IDENTICAL activation columns — the L1 head learns the direction from the coefficient SIGN. So we
    dedup on the predicate conjunction (via `Predicate.text()`, which is threshold-aware at :.3g),
    NOT on `Rule.key()` (which collapses distinct thresholds — the current minimizer's info loss)."""
    return " AND ".join(sorted(p.text() for p in rule.predicates))


def _threshold_grid_rules(features: Sequence[str], F_train: np.ndarray, names: Sequence[str],
                          k: int) -> List[Rule]:
    """For each feature, add single-predicate `<=` rules at k interior train quantiles. 0 API; directly
    attacks the LLM's 'pinned threshold' limitation by giving the head a menu of cut points to weight.
    cls is arbitrary (activation ignores it); we use 1 as a placeholder."""
    if k <= 0 or F_train is None or len(F_train) == 0:
        return []
    name_to_col = {n: i for i, n in enumerate(names)}
    qs = np.linspace(0.0, 1.0, k + 2)[1:-1]                 # drop the 0/1 endpoints
    out: List[Rule] = []
    for f in features:
        if f not in name_to_col:
            continue
        col = F_train[:, name_to_col[f]]
        for thr in np.quantile(col, qs):
            out.append(Rule((Predicate(f, "<=", float(thr)),), 1))
    return out


def assemble_vocabulary(rule_lists: Sequence[Sequence[Rule]], tree_rules: Sequence[Rule] = (),
                        threshold_grid: int = 0, F_train: Optional[np.ndarray] = None,
                        names: Optional[Sequence[str]] = None, cap: Optional[int] = None) -> List[Rule]:
    """Union per-client grounded LLM rules + tree-oracle conjunctions + optional threshold grid,
    dedup by `predicate_key`, sort deterministically -> the shared federated column order.

    The tree rules are the ONLY source of interaction terms (every LLM rule is depth-1); the grid is
    the cheapest expressiveness gain. `cap` truncates (after the sort) to bound pool explosion."""
    pool: List[Rule] = []
    for rl in rule_lists:
        pool.extend(rl)
    pool.extend(tree_rules)
    if threshold_grid and F_train is not None and names is not None:
        feats = sorted({p.feature for r in pool for p in r.predicates})
        pool.extend(_threshold_grid_rules(feats, np.asarray(F_train, float), names, threshold_grid))
    by_key: Dict[str, Rule] = {}
    for r in pool:
        if not r.predicates:
            continue                                        # skip 'always' rules (no activation)
        by_key.setdefault(predicate_key(r), r)              # first wins; keys are canonical
    vocab = [by_key[k] for k in sorted(by_key)]
    if cap is not None and len(vocab) > cap:
        vocab = vocab[:cap]
    return vocab


# ---------------------------------------------------------------------------
# activation matrix: (n, n_rules) 0/1 via Rule.fires  (the one new numeric kernel)
# ---------------------------------------------------------------------------
def build_activation_matrix(F: np.ndarray, names: Sequence[str], vocab: Sequence[Rule]) -> np.ndarray:
    """A[i, j] = 1.0 if vocab[j] fires on row i else 0.0. Mirrors RuleSet.predict_scores_batch's
    dict construction (rules.py) and reuses Rule.fires verbatim."""
    F = np.asarray(F, dtype=float)
    dicts = [dict(zip(names, row)) for row in F]
    A = np.zeros((F.shape[0], len(vocab)), dtype=float)
    for j, r in enumerate(vocab):
        A[:, j] = [1.0 if r.fires(d) else 0.0 for d in dicts]
    return A


# ---------------------------------------------------------------------------
# per-client L1 fit over activations (mirrors extract_per_client_coefficients)
# ---------------------------------------------------------------------------
def extract_per_client_rule_coefficients(
    A: np.ndarray, y: np.ndarray, train_idx: Dict[str, np.ndarray],
    clients: Sequence[str], vocab_keys: Sequence[str], C: float = 1.0,
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, float]]:
    """Fit a per-client SPARSE (L1) logistic over the rule-activation columns. Returns
    ({client: {vocab_key: coef}}, {client: intercept}), coefficients for class 1 (diseased).

    Unlike the dense path (hybrid_coefficients.extract_per_client_coefficients) there is NO per-client
    standardization: the columns are already common-scale 0/1, and standardizing by each client's own
    column std would rescale rare-rule columns per client and break the cross-client comparability that
    makes size-weighted FedAvg of these coefficients valid. Single-class clients are skipped (as there)."""
    y = np.asarray(y)
    coefs: Dict[str, Dict[str, float]] = {}
    intercepts: Dict[str, float] = {}
    for c in clients:
        idx = train_idx[c]
        if len(idx) == 0 or len(set(y[idx].tolist())) < 2:
            continue
        lr = LogisticRegression(penalty="l1", solver="liblinear", C=C, max_iter=5000,
                                random_state=0).fit(A[idx], y[idx])   # liblinear shuffles -> pin for determinism
        coefs[c] = {k: float(lr.coef_[0][i]) for i, k in enumerate(vocab_keys)}
        intercepts[c] = float(lr.intercept_[0])
    return coefs, intercepts


@dataclass
class FederatedRuleFit:
    """A weighted linear classifier over rule ACTIVATIONS. predict_proba returns (n,2) so it drops
    straight into conformal.prob_nonconformity_matrix, exactly like the dense models."""
    vocab: List[Rule]
    vocab_keys: List[str]
    names: List[str]                       # feature-name column order used to build activations
    coef: np.ndarray                       # aligned to vocab_keys
    intercept: float
    default_cls: int = 0

    def activations(self, F: np.ndarray) -> np.ndarray:
        return build_activation_matrix(np.asarray(F, float), self.names, self.vocab)

    def predict_proba(self, F: np.ndarray) -> np.ndarray:
        A = self.activations(F)
        if not len(self.coef) or not np.any(np.abs(self.coef) > EPS):
            p = float(self.default_cls)                    # degenerate head -> constant default class
            return np.tile([1.0 - p, p], (A.shape[0], 1))
        return _sigmoid_proba(A @ self.coef + self.intercept)

    def predict(self, F: np.ndarray) -> np.ndarray:
        return self.predict_proba(F).argmax(axis=1).astype(int)

    def n_active(self) -> int:
        return int(np.sum(np.abs(self.coef) > EPS))

    def readout(self, top: int = 8) -> List[str]:
        """The interpretable payoff: nonzero-weight rules, |w|-sorted, with learned direction."""
        order = np.argsort(-np.abs(self.coef))
        out: List[str] = []
        for j in order:
            w = float(self.coef[j])
            if abs(w) <= EPS:
                break
            cond = " AND ".join(p.text() for p in self.vocab[j].predicates)
            out.append(f"IF {cond} THEN {CLASS_NAMES[1 if w > 0 else 0]}  (w={w:+.3f})")
            if len(out) >= top:
                break
        return out


def fit_federated_rulefit(F: np.ndarray, names: Sequence[str], y: np.ndarray,
                          train_idx: Dict[str, np.ndarray], clients: Sequence[str],
                          vocab: Sequence[Rule], C: float = 1.0,
                          exclude: Sequence[str] = ()) -> FederatedRuleFit:
    """Build activations, fit a per-client L1 logistic over them, FedAvg (size-weighted, excluding
    flagged) the rule weights + intercept -> a FederatedRuleFit. Train indices only."""
    vocab = list(vocab)
    vocab_keys = [predicate_key(r) for r in vocab]
    tr_all = np.concatenate([train_idx[c] for c in clients]) if clients else np.array([], dtype=int)
    default = 1 if (len(tr_all) and (np.asarray(y)[tr_all] == 1).mean() >= 0.5) else 0
    if not vocab:
        return FederatedRuleFit([], [], list(names), np.zeros(0), 0.0, default)
    A = build_activation_matrix(np.asarray(F, float), names, vocab)
    coefs, intercepts = extract_per_client_rule_coefficients(A, y, train_idx, clients, vocab_keys, C)
    if not coefs:
        return FederatedRuleFit(vocab, vocab_keys, list(names), np.zeros(len(vocab_keys)), 0.0, default)
    sizes = {c: int(len(train_idx[c])) for c in clients}
    coef, used = consensus_coefficients(coefs, vocab_keys, sizes, exclude=exclude)
    wsum = sum(sizes.get(c, 0) for c in used) or 1
    intercept = sum(intercepts[c] * sizes.get(c, 0) for c in used) / wsum
    return FederatedRuleFit(vocab, vocab_keys, list(names), np.asarray(coef, float),
                            float(intercept), default)


# ---------------------------------------------------------------------------
# candidate-rule harvest: tap the PRE-minimization per-client grounded pool
# ---------------------------------------------------------------------------
def harvest_candidate_rules(domain, cfg, include_groups=None, include_indices=None
                            ) -> Dict[str, List[Rule]]:
    """Run one client_phase and return {client: [grounded Rule]} — the full-threshold-diversity pool
    that exists BEFORE select_global_insights minimizes it (do NOT use InsightStore, which caps at 20
    and dedups threshold-insensitively). Reproduces run_insight_refinement's train-only setup, threaded
    through include_groups/include_indices so only training rows are ever seen (leakage-safe)."""
    from tomato_fl.black_box_llm import BlackBoxLLM
    from tomato_fl.round_loop import _build_demo_by_tray, _build_per_client_val, client_phase

    X, y, groups, meta = domain.load()
    F, names = domain.compute_features(X, meta)
    subset = domain.feature_subset()
    use = list(include_groups) if include_groups is not None else sorted(set(groups.tolist()))
    client_indices = {g: np.where(groups == g)[0] for g in use}
    if include_indices is not None:
        keep = set(int(i) for i in include_indices)
        client_indices = {g: np.array([i for i in idx if int(i) in keep], dtype=int)
                          for g, idx in client_indices.items()}
    train_idx, _ = _build_per_client_val(client_indices, y, cfg.val_frac, cfg.seed)
    client_llm = BlackBoxLLM(provider=cfg.client_provider, model=cfg.client_model,
                             mock=cfg.mock, max_tokens=cfg.client_max_tokens)
    rng = np.random.default_rng(cfg.seed)
    demo_by_tray = _build_demo_by_tray(cfg, F, y, names, subset, train_idx, client_llm, rng)
    crs, _recs, _accs = client_phase(domain, F, y, names, subset, train_idx, None,
                                     client_llm, cfg, rng, demo_by_tray=demo_by_tray,
                                     rule_whitelist=subset)   # keep rules within the shown subset
    return {c: list(rs.rules) for c, rs in crs.items()}


def tree_rules_per_client(Fc: np.ndarray, y: np.ndarray, subset: Sequence[str],
                          train_idx: Dict[str, np.ndarray], clients: Sequence[str],
                          max_depth: int = 3, min_samples: int = 3) -> List[Rule]:
    """Depth-<=max_depth decision-tree rules per client (the conjunctive/interaction terms the LLM
    can't express), unioned. Train rows only. Reuses rules.fit_rule_oracle."""
    out: List[Rule] = []
    y = np.asarray(y)
    for c in clients:
        idx = train_idx[c]
        if len(idx) == 0 or len(set(y[idx].tolist())) < 2:
            continue
        rs = fit_rule_oracle(np.asarray(Fc, float)[idx], y[idx], subset,
                             max_depth=max_depth, min_samples=min_samples)
        out.extend(rs.rules)
    return out
