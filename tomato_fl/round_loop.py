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

from tomato_fl.aggregator import (AGGREGATORS, ExpeLAggregator, ExpeLBankAggregator,
                                  ReasoningBankAggregator, arrow, make_aggregator,
                                  select_global_insights)
from tomato_fl.anchors import build_anchor_ruleset, consistent_features
from tomato_fl.black_box_llm import BlackBoxLLM
from tomato_fl.domain import DataDomain
from tomato_fl.federated_eval import aggregate_scalars, fed_accuracy
from tomato_fl.grounding import filter_grounded
from tomato_fl.insight import InsightStore
from tomato_fl.insight_prompt import (build_insight_prompt, mock_client_answer,
                                      parse_classification, parse_explanation)
from tomato_fl.regime import compute_regime_descriptor, fit_regimes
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
    # --- regime-conditional layer (all defaulted → existing callers unaffected) ---
    regime_conditional: bool = False    # route insights by data regime (nearest match) + anchors
    robust_descriptor: bool = True      # median/MAD (vs mean/std) regime descriptor
    w_corr: float = 1.0                 # weight on the feature-correlation descriptor block
    regime_link_factor: float = 0.5     # merge two training trays iff dist < factor*mean
    anchor_min_margin: float = 0.05     # |AUC-0.5| a feature must clear to vote on direction
    anchor_min_agree: Optional[int] = None   # None → UNANIMOUS (only setting that drops an inverter)
    # --- client prompting mode (all defaulted → existing callers unaffected) ---
    # Two INDEPENDENT toggles; if both True, CoT takes precedence (richer signal).
    fewshot: bool = False       # K balanced label-only exemplars prepended to the client prompt
    fewshot_k: int = 4
    cot: bool = False           # Auto-CoT: cluster → zero-shot-CoT rationale demos prepended
    cot_k: int = 4
    show_work: bool = False     # SHOW-YOUR-WORK: feature formulas + a worked CTR2 calc; client must
                                # emit a CALCULATION block (value, formula, threshold comparison) per feature
    # --- SDAAP central-server bootstrap (one-time literature-grounded, transfer-gated CoT anchors) ---
    sdaap_bootstrap: bool = False   # gate the (SDAAP-recommended) candidate subset via cross-tray
                                    # consistency, restrict clients to the survivors, and REPLACE the
                                    # hard-coded worked example with per-survivor literature CoT examples.
                                    # Pair with a domain.SDAAPDomain and show_work=True. Defaults off.
    capture_prompts: int = 0        # if >0, record up to N {tray,true,pred,prompt,response} samples
                                    # onto RefinementResult.prompts (for the run output; 0 = no-op)
    mask_features: bool = False     # PLACEBO control: strip ALL feature info from the client prompt
                                    # (no leaf values, no feature menu) — ask only for reasoning + a label
    restrict_whitelist: bool = False  # gate cited rules to the SHOWN subset only (not the full
                                      # feature-name list). Set for the feature-source A/B so a client
                                      # shown only the B-spline block can't cite an index it never saw.
    hide_values: bool = False         # FEATURE-MENU-ONLY: show feature names/formulas/meanings but NOT the
                                      # per-sample values; the LLM proposes threshold rules from meanings alone.
    attach_ranges: bool = False       # append each shown feature's TRAINING range + healthy/diseased class
                                      # medians to its meaning, so the LLM picks in-scale thresholds (train-only).
    # --- AGGREGATOR-side prompting (hybrid/llm synthesis prompt only) ---
    agg_cot: bool = False       # reason about cross-site feature-consistency before merging
    agg_fewshot: bool = False   # prepend 'site rules -> consensus' demos derived from the round
    agg_fewshot_k: int = 2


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
    demos: Optional[dict] = None      # per-client few-shot/CoT demo blocks actually used (for the record)
    prompts: list = field(default_factory=list)   # sampled {tray,true,pred,prompt,response} if capture_prompts


@dataclass
class RegimeRefinementResult:
    """Output of the regime-conditional loop. `branches` holds one selected insight set
    per regime; `anchors` is the regime-agnostic, cross-tray-consistent layer added to
    every regime. Cold transfer routes the held-out tray to its NEAREST regime via
    `matcher` and applies that branch + anchors — see evaluation.apply_regime_conditional."""
    branches: Dict[str, list]            # regime_id -> list[Insight]
    anchors: RuleSet                     # cross-tray-consistent rules added to every branch
    matcher: object                      # RegimeMatcher
    assignment: Dict[str, str]           # training tray -> regime_id
    train_descriptors: Dict[str, object]  # tray -> RegimeDescriptor (label-free)
    consistent: List[str]                # auto-detected anchor features
    default_cls: int
    best_acc: float
    history: List[dict]
    aggregator_calls: int
    client_calls: int = 0
    robust_descriptor: bool = True
    subset: List[str] = field(default_factory=list)

    # flat-result shims so callers expecting a RefinementResult don't crash on attribute
    # access (the cold metric must go through apply_regime_conditional, not best_selected)
    @property
    def best_selected(self) -> list:
        return [i for b in self.branches.values() for i in b]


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
    if cfg.strategy == "expelbank":
        return ExpeLBankAggregator(seed=cfg.seed)
    if cfg.strategy == "reasoningbank":
        return ReasoningBankAggregator(seed=cfg.seed)
    return AGGREGATORS[cfg.strategy]


def client_phase(domain: DataDomain, F, y, names, subset, train_idx, global_text,
                 client_llm, cfg, rng, global_text_by_tray=None, demo_by_tray=None,
                 sdaap_worked_example=None, sdaap_meanings=None, rule_whitelist=None,
                 capture_sink=None, instruction=None, labels=("healthy", "diseased")):
    """Run all clients for the round. All per-leaf calls are fanned out through a
    single thread pool at `cfg.concurrency` (the rate-limit-safe knob) so the
    whole round's client traffic runs concurrently, not per-client serially.

    `global_text_by_tray` (regime-conditional path) injects DIFFERENT priors per tray
    (its regime's branch + anchors); when None, the single `global_text` is used for all."""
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
        prompt = None
        if cfg.mock:
            ans = mock_client_answer(feats, subset)
        else:
            gt = global_text_by_tray.get(tray) if global_text_by_tray else global_text
            demo = demo_by_tray.get(tray) if demo_by_tray else None
            prompt = build_insight_prompt(feats, subset, gt, demo_block=demo,
                                          cot=cfg.cot, show_work=cfg.show_work,
                                          worked_example=sdaap_worked_example,
                                          extra_meanings=sdaap_meanings,
                                          mask_features=cfg.mask_features,
                                          instruction=instruction,
                                          hide_values=cfg.hide_values, labels=labels)
            ans = client_llm.complete(prompt)
        return tray, i, feats, ans, prompt

    if cfg.mock or cfg.concurrency <= 1:
        results = [run_one(t) for t in tasks]
    else:
        with ThreadPoolExecutor(max_workers=cfg.concurrency) as pool:
            results = list(pool.map(run_one, tasks))

    per_tray = defaultdict(list)
    for tray, i, feats, ans, prompt in results:
        per_tray[tray].append((i, feats, ans, prompt))

    client_rulesets, client_records, accs = {}, {}, {}
    for tray, items in per_tray.items():
        tidx = train_idx[tray]
        cand_rules, records, correct = [], [], 0
        # hallucination gate: when the SDAAP bootstrap restricts what each client is SHOWN
        # (only the gated survivors), rules citing any other feature — even a real one the
        # client was never shown — must be rejected. Default (None) keeps the full-name gate.
        wl = rule_whitelist if rule_whitelist is not None else names
        for i, feats, ans, prompt in items:
            pred = parse_classification(ans, labels=labels)
            rules, _ = parse_explanation(ans, wl, labels=labels)
            if capture_sink is not None and prompt is not None and len(capture_sink) < cfg.capture_prompts:
                capture_sink.append({"tray": tray, "true": int(y[i]), "pred": pred,
                                     "prompt": prompt, "response": ans})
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


def _build_demo_by_tray(cfg, F, y, names, subset, train_idx, client_llm, rng):
    """Build the per-client demonstration block ONCE per run (few-shot or Auto-CoT).
    Returns None unless a client-prompting toggle is on; CoT takes precedence over few-shot.
    Demos are drawn only from each client's OWN training split (privacy-preserving)."""
    if not (cfg.cot or cfg.fewshot):
        return None
    from tomato_fl.cot_demos import build_cot_demo_block
    from tomato_fl.fewshot_demos import build_fewshot_demo_block
    core_idx = [names.index(n) for n in subset]
    out = {}
    for tray, tidx in train_idx.items():
        if len(set(y[tidx].tolist())) < 2:
            continue  # single-class client → no demos (baseline prompt for it)
        if cfg.cot:
            feats_by_row = [{n: float(F[i, j]) for j, n in enumerate(names)} for i in tidx]
            out[tray] = build_cot_demo_block(
                F[np.ix_(tidx, core_idx)], y[tidx], feats_by_row, subset,
                client_llm, cfg.cot_k, rng, cfg.mock, seed=cfg.seed)
        else:
            out[tray] = build_fewshot_demo_block(tidx, F, y, names, subset, cfg.fewshot_k, rng)
    return out


def _restrict_candidates(cand, subset):
    """Server-side analogue of the client hallucination gate: drop any synthesized insight whose
    rule cites a feature OUTSIDE the shown `subset`. Without this, a rule the aggregator invents
    over an unshown feature (e.g. PRI in a B-spline-only arm) would still pass the aggregator's
    full-name whitelist, GROUND on the full feature matrix, be selected, and leak the unshown
    feature name into the next round's client prior — breaking the feature-source (and SDAAP)
    isolation the client gate already enforces. Text-only insights (rule is None) are kept."""
    sub = set(subset)
    return [ins for ins in cand
            if ins.rule is None or all(p.feature in sub for p in ins.rule.predicates)]


def _agg_kwargs(cfg, subset):
    """Strategy-specific aggregate() kwargs: `subset` for the memory aggregators; the
    aggregator-side prompting flags for hybrid/llm; nothing for cluster."""
    if cfg.strategy in ("expel", "expelbank", "reasoningbank"):
        return {"subset": subset}
    if cfg.strategy in ("hybrid", "llm"):
        return {"agg_cot": cfg.agg_cot, "agg_fewshot": cfg.agg_fewshot,
                "agg_fewshot_k": cfg.agg_fewshot_k}
    return {}


def run_insight_refinement(domain: DataDomain, cfg: RoundConfig,
                           include_groups=None, include_indices=None) -> RefinementResult:
    """Derive a global insight set. `include_groups` restricts the federation to
    the TRAINING trays — the held-out tray must be excluded so the insight set
    never sees it (true leave-one-tray-out / cold transfer). `include_indices`
    optionally restricts every client to a subset of sample rows (e.g. a train
    split), so an external held-out TEST split never enters the federation —
    used for the in-federation (no-cold-tray) protocol."""
    if cfg.regime_conditional:
        return run_insight_refinement_regime(domain, cfg, include_groups)
    X, y, groups, meta = domain.load()
    F, names = domain.compute_features(X, meta)
    subset = domain.feature_subset()
    use = list(include_groups) if include_groups is not None else sorted(set(groups.tolist()))
    client_indices = {g: np.where(groups == g)[0] for g in use}
    if include_indices is not None:
        keep = set(int(i) for i in include_indices)
        client_indices = {g: np.array([i for i in idx if int(i) in keep], dtype=int)
                          for g, idx in client_indices.items()}
    # per-client val folds stay client-side; the server only ever sees aggregated scalars
    train_idx, client_val = _build_per_client_val(client_indices, y, cfg.val_frac, cfg.seed)
    client_vals = {c: (F[idx], y[idx]) for c, idx in client_val.items() if len(idx) > 0}
    tr_all = np.concatenate(list(train_idx.values()))
    default_cls = 1 if (y[tr_all] == 1).mean() >= 0.5 else 0   # a label COUNT (aggregate), not raw rows

    # --- SDAAP one-time bootstrap: gate the candidate feature basis by cross-tray
    #     consistency (leakage-clean — only the training trays are seen) and build
    #     per-survivor CoT worked-examples that REPLACE the hard-coded example. The
    #     candidate basis itself comes from the SDAAPDomain (RAG recommendations). ---
    dom_labels = domain.client_labels() if hasattr(domain, "client_labels") else ("healthy", "diseased")
    sdaap_we, sdaap_meanings = None, None
    if cfg.sdaap_bootstrap:
        from tomato_fl import features as _featmod
        from tomato_fl.sdaap import bootstrap as _bs
        _mean = domain.meanings() if hasattr(domain, "meanings") else {
            f.name: f.meaning for f in _featmod.FEATURE_SPECS}
        survivors, sdaap_we, _thr, _rep = _bs.gate_and_template(
            subset, F, y, names, train_idx, _mean, min_margin=cfg.anchor_min_margin, labels=dom_labels)
        if survivors:
            subset = survivors
        sdaap_meanings = {f: _mean.get(f, "(scalar feature)") for f in subset}

    # General extra-meanings / worked-example hooks: ANY domain may expose .meanings() and/or
    # .worked_example() to enrich the show_work prompt (e.g. FeatureSourceDomain's B-spline
    # coefficients). SDAAP's gate-built values (set above) take precedence when present.
    if sdaap_meanings is None and hasattr(domain, "meanings"):
        sdaap_meanings = domain.meanings()
    if sdaap_we is None and hasattr(domain, "worked_example"):
        sdaap_we = domain.worked_example()
    dom_instruction = domain.instruction() if hasattr(domain, "instruction") else None  # persona override

    if cfg.attach_ranges and subset:
        # Give the LLM each shown feature's actual SCALE so it can pick in-range thresholds: training
        # 5-95% range + per-class medians. Train-only (train_idx excludes val + any held-out fold), so
        # leakage-clean; class medians are aggregate stats (like federated_standardizer's mean/var).
        tr_all_idx = np.concatenate(list(train_idx.values()))
        yt = np.asarray(y)[tr_all_idx]
        base = dict(sdaap_meanings) if sdaap_meanings else {}
        for fname in subset:
            col = F[tr_all_idx, names.index(fname)]
            lo, hi = np.percentile(col, [5, 95])
            hmed = float(np.median(col[yt == 0])) if (yt == 0).any() else float("nan")
            dmed = float(np.median(col[yt == 1])) if (yt == 1).any() else float("nan")
            m = base.get(fname, "(scalar feature)")
            base[fname] = (f"{m} [training range {lo:.3g} to {hi:.3g}; {dom_labels[0]} median {hmed:.3g}, "
                           f"{dom_labels[1]} median {dmed:.3g}]")
        sdaap_meanings = base

    client_llm = BlackBoxLLM(provider=cfg.client_provider, model=cfg.client_model,
                             mock=cfg.mock, max_tokens=cfg.client_max_tokens)
    aggregator_llm = BlackBoxLLM(provider=cfg.aggregator_provider, model=cfg.aggregator_model,
                                 mock=cfg.mock, max_tokens=cfg.aggregator_max_tokens)
    aggregator = _get_aggregator(cfg)
    rng = np.random.default_rng(cfg.seed)
    demo_by_tray = _build_demo_by_tray(cfg, F, y, names, subset, train_idx, client_llm, rng)
    prompt_sink: List[dict] = []          # filled up to cfg.capture_prompts across rounds (mostly round 1)

    state = RoundState()
    global_text = None
    while True:
        state.round_idx += 1
        q0 = aggregator_llm.n_calls
        crs, recs, accs = client_phase(domain, F, y, names, subset, train_idx,
                                       global_text, client_llm, cfg, rng,
                                       demo_by_tray=demo_by_tray,
                                       sdaap_worked_example=sdaap_we,
                                       sdaap_meanings=sdaap_meanings,
                                       rule_whitelist=(subset if (cfg.sdaap_bootstrap or cfg.restrict_whitelist) else None),
                                       capture_sink=(prompt_sink if cfg.capture_prompts else None),
                                       instruction=dom_instruction, labels=dom_labels)
        cand = aggregator.aggregate(crs, recs, client_vals, names, aggregator_llm,
                                    mock=cfg.mock, fed_mode=cfg.fed_mode, **_agg_kwargs(cfg, subset))
        if cfg.restrict_whitelist or cfg.sdaap_bootstrap:
            # when the client is restricted to a shown subset, hold the SERVER to it too, so a
            # synthesized rule over an unshown feature can't ground on the full matrix and leak.
            cand = _restrict_candidates(cand, subset)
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

        hrec = {
            "round": state.round_idx, "k": len(selected), "val_acc": round(val_acc, 4),
            "client_llm_acc": {t: round(a, 3) for t, a in accs.items()},
            "aggregator_calls": aggregator_llm.n_calls - q0,
            "total_aggregator_calls": aggregator_llm.n_calls,
        }
        state.history.append(hrec)

        budget_hit = cfg.query_budget is not None and aggregator_llm.n_calls >= cfg.query_budget
        plateau = state.rounds_since_improve >= cfg.patience and state.stable_rounds >= 2
        if plateau or state.round_idx >= cfg.max_rounds or budget_hit:
            break

    return RefinementResult(state.best_selected, state.best_acc, state.history,
                            state.store, aggregator_llm.n_calls, client_llm.n_calls,
                            demos=demo_by_tray, prompts=prompt_sink)


# ===========================================================================
# Regime-conditional refinement
# ===========================================================================
def _rules_text(rules) -> Optional[str]:
    """Render a list of Rules as an injectable prior block (None if empty)."""
    return "\n".join(f"- {arrow(r)}" for r in rules) if rules else None


def _regime_fed_accuracy(branches, anchors, assignment, client_vals, names,
                         default_cls, mode) -> float:
    """Fold-level scalar: each client is scored on ITS regime's branch + anchors,
    then the per-client accuracies are federated-aggregated (mirrors fed_accuracy but
    with a per-client, regime-routed ruleset)."""
    vals, weights = [], []
    for c, (Fc, yc) in client_vals.items():
        r = assignment.get(c)
        rules = [i.rule for i in branches.get(r, [])] + list(anchors.rules)
        vals.append(RuleSet(rules, default_cls).accuracy(Fc, yc, names))
        weights.append(len(yc))
    return float(aggregate_scalars(vals, weights, mode)) if vals else 0.0


def run_insight_refinement_regime(domain: DataDomain, cfg: RoundConfig,
                                  include_groups=None) -> RegimeRefinementResult:
    """Regime-conditional variant of the loop: build label-free per-tray regimes +
    auto-detected anchors ONCE, then run an independent aggregator/InsightStore per
    regime each round. Per-tray priors are injected (each tray sees its regime's branch
    + anchors). Rollback/stopping use a fold-level scalar where every client is scored
    on its own regime's rules. Cold transfer is applied later via
    evaluation.apply_regime_conditional (held-out tray → nearest regime or anchors)."""
    X, y, groups, meta = domain.load()
    F, names = domain.compute_features(X, meta)
    subset = domain.feature_subset()
    core_idx = [names.index(n) for n in subset]
    Fc = F[:, core_idx]
    use = list(include_groups) if include_groups is not None else sorted(set(groups.tolist()))
    client_indices = {g: np.where(groups == g)[0] for g in use}
    train_idx, client_val = _build_per_client_val(client_indices, y, cfg.val_frac, cfg.seed)
    client_vals = {c: (F[idx], y[idx]) for c, idx in client_val.items() if len(idx) > 0}
    tr_all = np.concatenate(list(train_idx.values()))
    default_cls = 1 if (y[tr_all] == 1).mean() >= 0.5 else 0

    # ---- regime layer (built ONCE; label-free, incl. healthy-only trays) ----
    tray_desc = {t: compute_regime_descriptor(Fc[idx], subset, robust=cfg.robust_descriptor)
                 for t, idx in train_idx.items() if len(idx) > 0}
    assignment, matcher = fit_regimes(tray_desc, w_corr=cfg.w_corr,
                                      link_factor=cfg.regime_link_factor)

    # ---- anchors (built ONCE; dual-class training trays only) ----
    dual_train = {t: (F[train_idx[t]], y[train_idx[t]]) for t in train_idx
                  if len(set(y[train_idx[t]].tolist())) == 2}
    dual_vals = {t: client_vals[t] for t in dual_train if t in client_vals}
    consistent = consistent_features(dual_train, names, subset,
                                     min_margin=cfg.anchor_min_margin,
                                     min_agree=cfg.anchor_min_agree)
    anchors = build_anchor_ruleset(consistent, dual_train, dual_vals, names, default_cls,
                                   cfg.min_support, cfg.min_precision, cfg.min_lift, cfg.fed_mode)

    # ---- per-regime aggregators + stores (only regimes with dual trays make rules) ----
    regimes = sorted(set(assignment.values()))
    regime_dual = {r: [t for t in assignment if assignment[t] == r and t in dual_train]
                   for r in regimes}
    aggs = {r: make_aggregator(cfg.strategy, cfg.seed) for r in regimes}
    stores = {r: InsightStore() for r in regimes}

    client_llm = BlackBoxLLM(provider=cfg.client_provider, model=cfg.client_model,
                             mock=cfg.mock, max_tokens=cfg.client_max_tokens)
    aggregator_llm = BlackBoxLLM(provider=cfg.aggregator_provider, model=cfg.aggregator_model,
                                 mock=cfg.mock, max_tokens=cfg.aggregator_max_tokens)
    rng = np.random.default_rng(cfg.seed)
    demo_by_tray = _build_demo_by_tray(cfg, F, y, names, subset, train_idx, client_llm, rng)

    branches: Dict[str, list] = {r: [] for r in regimes}
    best_branches = {r: [] for r in regimes}
    best_acc, rounds_since_improve, stable_rounds = -1.0, 0, 0
    prev_sig, history = None, []
    global_text_by_tray = None
    round_idx = 0

    while True:
        round_idx += 1
        q0 = aggregator_llm.n_calls
        crs, recs, accs = client_phase(domain, F, y, names, subset, train_idx, None,
                                       client_llm, cfg, rng,
                                       global_text_by_tray=global_text_by_tray,
                                       demo_by_tray=demo_by_tray)
        for r in regimes:
            dtr = regime_dual[r]
            sub_crs = {t: crs[t] for t in dtr if t in crs}
            sub_recs = {t: recs[t] for t in dtr if t in recs}
            sub_vals = {t: client_vals[t] for t in dtr if t in client_vals}
            if not sub_vals or not sub_crs:
                continue
            cand = aggs[r].aggregate(sub_crs, sub_recs, sub_vals, names, aggregator_llm,
                                     mock=cfg.mock, fed_mode=cfg.fed_mode, **_agg_kwargs(cfg, subset))
            for ins in cand:
                stores[r].add(ins)
            sel = select_global_insights(stores[r].all(), sub_vals, names, default_cls,
                                         cfg.k_cap, cfg.eps_acc, cfg.fed_mode)
            branches[r] = sel
            keys = frozenset(s.key() for s in sel)
            for ins in stores[r].all():
                if ins.key() not in keys:
                    stores[r].downvote(ins.key())

        val_acc = _regime_fed_accuracy(branches, anchors, assignment, client_vals,
                                       names, default_cls, cfg.fed_mode)

        if val_acc > best_acc + 1e-12:
            best_acc = val_acc
            best_branches = {r: list(branches[r]) for r in regimes}
            rounds_since_improve = 0
            global_text_by_tray = {
                t: _rules_text([i.rule for i in best_branches[assignment[t]]] + list(anchors.rules))
                for t in train_idx}
        else:
            rounds_since_improve += 1  # keep prior best per-tray priors

        sig = frozenset((r, s.key()) for r in regimes for s in branches[r])
        stable_rounds = stable_rounds + 1 if sig == prev_sig else 0
        prev_sig = sig

        history.append({
            "round": round_idx, "val_acc": round(val_acc, 4),
            "branch_k": {r: len(branches[r]) for r in regimes},
            "n_regimes": len(regimes), "n_anchors": len(anchors.rules),
            "client_llm_acc": {t: round(a, 3) for t, a in accs.items()},
            "aggregator_calls": aggregator_llm.n_calls - q0,
        })

        budget_hit = cfg.query_budget is not None and aggregator_llm.n_calls >= cfg.query_budget
        plateau = rounds_since_improve >= cfg.patience and stable_rounds >= 2
        if plateau or round_idx >= cfg.max_rounds or budget_hit:
            break

    return RegimeRefinementResult(
        branches=best_branches, anchors=anchors, matcher=matcher, assignment=assignment,
        train_descriptors=tray_desc, consistent=consistent, default_cls=default_cls,
        best_acc=best_acc, history=history, aggregator_calls=aggregator_llm.n_calls,
        client_calls=client_llm.n_calls, robust_descriptor=cfg.robust_descriptor,
        subset=list(subset))
