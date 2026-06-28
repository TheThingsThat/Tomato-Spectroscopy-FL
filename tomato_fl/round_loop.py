"""The federated insight-refinement round loop.

Each round: clients (local Ollama-8B) classify+explain a balanced sample → their
rules are grounded → the central aggregator (gpt-oss-120b) fuses them into
candidate insights → a uniform set-cover selection picks the minimal injected set
→ rollback-on-degradation → stop on plateau/stability/budget/round-cap.

Two BlackBoxLLMs: client (free, local) and aggregator (the only API spend). In
mock mode neither hits the network — clients use a feature-correlated stub and
aggregators synthesize deterministically.
"""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from tomato_fl.aggregator import (AGGREGATORS, ExpeLAggregator, arrow,
                                  select_global_insights)
from tomato_fl.black_box_llm import BlackBoxLLM
from tomato_fl.domain import DataDomain
from tomato_fl.federated_eval import fed_accuracy
from tomato_fl.grounding import filter_grounded
from tomato_fl.insight import InsightStore
from tomato_fl.insight_prompt import (build_insight_prompt, mock_client_answer,
                                      parse_classification, parse_explanation)
from tomato_fl.rules import RuleSet
from tomato_fl.data_spectra import balanced_sample


@dataclass
class RoundConfig:
    strategy: str = "hybrid"                  # hybrid | llm | cluster | expel
    client_provider: str = "ollama"
    client_model: str = "llama3.1:8b"
    aggregator_provider: str = "navigator"
    aggregator_model: str = "gpt-oss-120b"
    k_cap: int = 6
    max_rounds: int = 5
    patience: int = 3
    eps_acc: float = 0.005
    query_budget: Optional[int] = None        # aggregator calls; None = unbounded
    eval_examples_per_client: int = 12
    val_frac: float = 0.3
    min_support: int = 5
    min_precision: float = 0.5
    min_lift: float = 0.05
    fed_mode: str = "mean"        # federated scalar aggregation: mean | min | worst2
    concurrency: int = 1          # thread-pool size for client API calls (live: 8)
    client_max_tokens: int = 128
    aggregator_max_tokens: int = 1024   # gpt-oss is a reasoning model: needs room for
                                        # reasoning_content + the final rule/operator output
    seed: int = 0
    mock: bool = True


@dataclass
class RoundState:
    round_idx: int = 0
    store: InsightStore = field(default_factory=InsightStore)
    history: List[dict] = field(default_factory=list)
    best_selected: list = field(default_factory=list)
    best_acc: float = -1.0
    best_text: Optional[str] = None
    prev_signature: Optional[frozenset] = None
    rounds_since_improve: int = 0
    stable_rounds: int = 0


@dataclass
class RefinementResult:
    best_selected: list
    best_acc: float
    history: List[dict]
    store: InsightStore
    aggregator_calls: int
    client_calls: int = 0


def _build_validation_fold(client_indices, y, val_frac, seed):
    """Pooled, per-client stratified holdout → (val_idx, {client: train_idx}).
    Kept for evaluation/display helpers; the loop itself uses the per-client version."""
    rng = np.random.default_rng(seed)
    val, train = [], {}
    for c, idx in client_indices.items():
        idx = np.array(idx)
        labels = np.unique(y[idx])
        v = []
        for lab in labels:
            pool = idx[y[idx] == lab]
            rng.shuffle(pool)
            k = int(round(len(pool) * val_frac))
            v.extend(pool[:k].tolist())
        v = set(v)
        val.extend(v)
        train[c] = np.array([i for i in idx if i not in v])
    return np.array(sorted(set(val))), train


def _build_per_client_val(client_indices, y, val_frac, seed):
    """Per-client stratified holdout → ({client: train_idx}, {client: val_idx}).
    The val folds stay client-side; only scalar scores computed on them ever leave."""
    rng = np.random.default_rng(seed)
    train, client_val = {}, {}
    for c, idx in client_indices.items():
        idx = np.array(idx)
        v = []
        for lab in np.unique(y[idx]):
            pool = idx[y[idx] == lab]
            rng.shuffle(pool)
            k = int(round(len(pool) * val_frac))
            v.extend(pool[:k].tolist())
        vset = set(v)
        client_val[c] = np.array(sorted(vset))
        train[c] = np.array([i for i in idx if i not in vset])
    return train, client_val


def _get_aggregator(cfg: RoundConfig):
    if cfg.strategy == "expel":
        return ExpeLAggregator(seed=cfg.seed)
    return AGGREGATORS[cfg.strategy]


def client_phase(domain: DataDomain, F, y, names, subset, train_idx, global_text,
                 client_llm, cfg, rng):
    """Run all clients for the round. All per-leaf calls are fanned out through a
    single thread pool at `cfg.concurrency` (the rate-limit-safe knob) so the
    whole round's client traffic runs concurrently, not per-client serially."""
    # gather every (tray, leaf) task for this round, sampled up front (sequential RNG)
    tasks = []
    for tray, tidx in train_idx.items():
        if len(set(y[tidx].tolist())) < 2:
            continue  # single-class client (e.g. Tray2 healthy-only) → no rules
        for i in balanced_sample(tidx, y, cfg.eval_examples_per_client, rng):
            tasks.append((tray, int(i)))

    def run_one(task):
        tray, i = task
        feats = {n: float(F[i, j]) for j, n in enumerate(names)}
        if cfg.mock:
            ans = mock_client_answer(feats, subset)
        else:
            ans = client_llm.complete(build_insight_prompt(feats, subset, global_text))
        return tray, i, feats, ans

    if cfg.mock or cfg.concurrency <= 1:
        results = [run_one(t) for t in tasks]
    else:
        with ThreadPoolExecutor(max_workers=cfg.concurrency) as pool:
            results = list(pool.map(run_one, tasks))

    per_tray = defaultdict(list)
    for tray, i, feats, ans in results:
        per_tray[tray].append((i, feats, ans))

    client_rulesets, client_records, accs = {}, {}, {}
    for tray, items in per_tray.items():
        tidx = train_idx[tray]
        cand_rules, records, correct = [], [], 0
        for i, feats, ans in items:
            pred = parse_classification(ans)
            rules, _ = parse_explanation(ans, names)
            cand_rules.extend(rules)
            correct += int(pred is not None and pred == int(y[i]))
            records.append({"feats": feats, "true": int(y[i]), "pred": pred,
                            "rule_arrow": arrow(rules[0]) if rules else "n/a",
                            "correct": pred is not None and pred == int(y[i])})
        grounded = filter_grounded(cand_rules, F[tidx], y[tidx], names,
                                   cfg.min_support, cfg.min_precision, cfg.min_lift)
        default = 1 if (y[tidx] == 1).mean() >= 0.5 else 0
        client_rulesets[tray] = RuleSet(grounded, default)
        client_records[tray] = records
        accs[tray] = correct / max(len(items), 1)
    return client_rulesets, client_records, accs


def run_insight_refinement(domain: DataDomain, cfg: RoundConfig,
                           include_groups=None) -> RefinementResult:
    """Derive a global insight set. `include_groups` restricts the federation to
    the TRAINING trays — the held-out tray must be excluded so the insight set
    never sees it (true leave-one-tray-out / cold transfer)."""
    X, y, groups, meta = domain.load()
    F, names = domain.compute_features(X, meta)
    subset = domain.feature_subset()
    use = list(include_groups) if include_groups is not None else sorted(set(groups.tolist()))
    client_indices = {g: np.where(groups == g)[0] for g in use}
    # per-client val folds stay client-side; the server only ever sees aggregated scalars
    train_idx, client_val = _build_per_client_val(client_indices, y, cfg.val_frac, cfg.seed)
    client_vals = {c: (F[idx], y[idx]) for c, idx in client_val.items() if len(idx) > 0}
    tr_all = np.concatenate(list(train_idx.values()))
    default_cls = 1 if (y[tr_all] == 1).mean() >= 0.5 else 0   # a label COUNT (aggregate), not raw rows

    client_llm = BlackBoxLLM(provider=cfg.client_provider, model=cfg.client_model,
                             mock=cfg.mock, max_tokens=cfg.client_max_tokens)
    aggregator_llm = BlackBoxLLM(provider=cfg.aggregator_provider, model=cfg.aggregator_model,
                                 mock=cfg.mock, max_tokens=cfg.aggregator_max_tokens)
    aggregator = _get_aggregator(cfg)
    rng = np.random.default_rng(cfg.seed)

    state = RoundState()
    global_text = None
    while True:
        state.round_idx += 1
        q0 = aggregator_llm.n_calls
        crs, recs, accs = client_phase(domain, F, y, names, subset, train_idx,
                                       global_text, client_llm, cfg, rng)
        cand = aggregator.aggregate(crs, recs, client_vals, names, aggregator_llm,
                                    mock=cfg.mock, fed_mode=cfg.fed_mode,
                                    **({"subset": subset} if cfg.strategy == "expel" else {}))
        for ins in cand:
            state.store.add(ins)
        selected = select_global_insights(state.store.all(), client_vals, names, default_cls,
                                          cfg.k_cap, cfg.eps_acc, cfg.fed_mode)
        val_acc = fed_accuracy(RuleSet([s.rule for s in selected], default_cls),
                               client_vals, names, cfg.fed_mode)

        sel_keys = frozenset(s.key() for s in selected)
        for ins in state.store.all():
            if ins.key() not in sel_keys:
                state.store.downvote(ins.key())

        # rollback + best-tracking
        if val_acc > state.best_acc + 1e-12:
            state.best_acc, state.best_selected = val_acc, selected
            state.best_text = state.store.as_text(selected)
            state.rounds_since_improve = 0
            global_text = state.best_text
        else:
            state.rounds_since_improve += 1
            global_text = state.best_text  # reject degrading round's priors

        sig = state.store.signature(cfg.k_cap)
        state.stable_rounds = state.stable_rounds + 1 if sig == state.prev_signature else 0
        state.prev_signature = sig

        state.history.append({
            "round": state.round_idx, "k": len(selected), "val_acc": round(val_acc, 4),
            "client_llm_acc": {t: round(a, 3) for t, a in accs.items()},
            "aggregator_calls": aggregator_llm.n_calls - q0,
            "total_aggregator_calls": aggregator_llm.n_calls,
        })

        budget_hit = cfg.query_budget is not None and aggregator_llm.n_calls >= cfg.query_budget
        plateau = state.rounds_since_improve >= cfg.patience and state.stable_rounds >= 2
        if plateau or state.round_idx >= cfg.max_rounds or budget_hit:
            break

    return RefinementResult(state.best_selected, state.best_acc, state.history,
                            state.store, aggregator_llm.n_calls, client_llm.n_calls)
