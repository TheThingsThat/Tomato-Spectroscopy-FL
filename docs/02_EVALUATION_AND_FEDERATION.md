# 02 — Evaluation & Federation

**One-line:** The measurement and privacy-respecting-aggregation layer of the project — it defines the two evaluation protocols (in-fed 70/30 and cold leave-one-tray-out), the leakage-clean featurize-then-split entrypoint `_core_matrix`, the federated scalar/weight aggregators (rule grounding, FedAvg/FedProx NN, and — living next door — the Gram-sum ELM), and the locked classical baselines every method must beat.

**Source files:**
- `tomato_fl/evaluation.py` — the eval-protocol entrypoints (`_core_matrix`, cold-transfer + in-fed baselines, LLM-insight cold transfer, personalization oracle, conformal bridge).
- `tomato_fl/federated_eval.py` — privacy-respecting *scalar* aggregation: `aggregate_scalars`, `fed_accuracy`, `fed_rule_stat` (the federated grounding gate).
- `tomato_fl/federated_nn.py` — the iterative *weight-based* dense trainer (FedAvg/FedProx/FedOpt/FedAdam) for torch logistic + MLP.
- `tomato_fl/aggregator.py` — server-side rule aggregators (cluster/hybrid/llm/expel/reasoningbank/expelbank) + `select_global_insights` minimality layer.
- `tomato_fl/baselines.py` — locked non-LLM baselines (IID StratifiedKFold vs LOTO), the bar to beat.
- `scripts/phase2_aggregation.py` — Phase-2 zero-API driver (semantic clustering + personalization) exercising both protocols.

**Read this when:** you need to add or reproduce an evaluation number; you are comparing a new method to the baselines; you touch anything that splits data (leakage risk); you wire a new predictor into the federated harness; you need to know exactly what "in-fed" and "cold-LOTO" mean here (and the R62 gotcha that they are two different protocols across datasets).

**Related guides:**
- `docs/00_ORIENTATION.md` — the mental model, the two protocols in one paragraph, the Tray1 phenomenon.
- `docs/01_DATA_AND_FEATURES.md` — `DataDomain` subclasses, `data_spectra.load_dataset`, `features.compute_feature_matrix`, B-spline/milk features (all the row-independent featurizers `_core_matrix` relies on).
- `docs/03_RULES_ANCHORS_HYBRID.md` — `RuleSet`/`Rule`, `fit_rule_oracle`, anchors transfer gate, RuleFit, conformal, PSH inversion detector (the things this doc *scores*).
- `docs/05_AGENT_PACKAGE.md` — `agent/task.py` (`SpectralTask`, `EvalProtocol.cold_loto(train_frac=…)`, `core_matrix`) and `agent/predictors.py` (the federated **ELM**). The ELM and the `train_frac` protocol knob physically live there, not in this subsystem's files.
- `docs/06_LLM_PROMPTING_INSIGHT.md` — `round_loop.run_insight_refinement`, `RoundConfig`, `Insight`/`InsightStore`, the prompt builders the aggregators call.

---

## Purpose & role in the project

This subsystem answers "how well does method X transfer across clients, measured honestly?" and "how do we aggregate across clients without pooling raw spectra?". It is where the project's central claim (Thesis A — *federation is free; the shift is the wall*) is actually measured. Two things live here that are easy to get wrong and therefore centralized: (1) the **split discipline** — `_core_matrix` featurizes the *whole* matrix and only then splits by row index, which is leakage-clean **only** because every featurizer is row-independent; and (2) the **federation primitives** — scalar aggregation for rule grounding (`federated_eval`), weight aggregation for dense nets (`federated_nn`), and (documented here, implemented in the agent package) exact Gram-sum aggregation for the ELM. `baselines.py` and `phase2_aggregation.py` are the locked reference numbers that predate the `DataDomain` abstraction and still drive from `data_spectra`/`features` directly.

---

## Module-by-module

### `tomato_fl/evaluation.py`

- **What it does:** The evaluation-protocol entrypoints for the LLM-insight-refinement loop and its baselines. Provides the shared featurization+split helper `_core_matrix`, confusion metrics, aggregator/baseline comparisons under both protocols, the **headline cold-transfer** functions, the regime-conditional cold arm, a conformal bridge, and an oracle personalization upper bound.

- **Key public API:**
  - `_core_matrix(domain) -> (F, names, subset, Fc, y, groups, ci)` — load the domain, featurize **all** rows, and return the full feature matrix `F` (n × all-features), its `names`, the `subset` (core feature names), `Fc = F[:, ci]` (n × len(subset) core-only matrix), labels `y`, client keys `groups`, and column indices `ci`. The one place every eval helper starts. (`evaluation.py:28`.)
  - `confusion_metrics(pred, y_true, positive=1) -> dict` — binary tp/fp/tn/fn + recall/specificity/precision/accuracy (rounded, `None` when denom 0). `positive=1` = diseased; `FN` = missed disease. Derived from the *given* predictions, so it is consistent with any accuracy scored on the same preds. (`evaluation.py:36`.)
  - `compare_aggregators(domain, base, strategies=("cluster","hybrid","llm","expel"), seeds=(0,1)) -> list[dict]` — runs `run_insight_refinement` per strategy×seed; returns per-strategy `val_acc_mean/std`, `K_mean`, `agg_calls`. This is the *in-fed* (per-client-val) view — accuracy is the loop's own held-out `best_acc`. (`evaluation.py:57`.)
  - `pareto_size_vs_accuracy(insights, F_val, y_val, names, ks=range(1,9)) -> list[dict]` — top-k insights (ranked by `(count, grounded_acc)`, NaN-guarded) vs held-out accuracy; the "more is not better" curve. (`evaluation.py:73`.)
  - `compare_baselines(domain, seed=0, val_frac=0.3) -> dict` — **in-fed** baselines: pooled per-client 70/30 holdout via `_build_validation_fold`; fits the depth-3 tree oracle on core features and a raw-spectra `StandardScaler+LogisticRegression`; returns `tree_oracle_core`, `raw_logistic`, `val_n`. (`evaluation.py:88`.)
  - `fedavg_logistic_cold_transfer(domain) -> dict` — the **fair, privacy-respecting** full-spectrum federated logistic (never pools raw rows): federated standardization by law-of-total-variance, per-dual-client local logistic on globally-standardized raw spectra, FedAvg weight average, applied cold to each held tray. Returns `{tray: acc, "MEAN": …}`. (`evaluation.py:106`.)
  - `loto_cold_transfer(domain, base, strategies=(…)) -> dict` — **HEADLINE metric.** True leave-one-tray-out: for each dual held tray, derive the global insight set from the *other* trays via `run_insight_refinement(..., include_groups=train_groups)` and apply it COLD; also cold tree-oracle + raw-logistic baselines. Returns `{"aggregators": {s: {tray:acc,…,"MEAN":…}}, "baselines": {tray:{tree_core,raw_logistic}}, "trays": dual}`. (`evaluation.py:150`.)
  - `apply_regime_conditional(res, Fc_te, *, return_telemetry=False) -> RuleSet | (RuleSet, dict)` — cold routing for the regime-conditional path: compute the held tray's *label-free* descriptor, match nearest training regime, return that regime's branch + cross-tray anchors as a `RuleSet`. **No novelty gate** (removed; a label-free covariate descriptor cannot detect the concept-shifted Tray1). (`evaluation.py:191`.)
  - `conformal_evaluate(*, ruleset=…, subset=…, client_vals=…, Fc_te=…, logistic=…, X_cal=…, y_cal=…, X_te=…, y_te=…, alpha=0.1, mondrian=True) -> dict` — thin bridge to `tomato_fl.conformal`. Pass **either** the rule base (`ruleset`+`subset`+`client_vals`+`Fc_te`) **or** the probabilistic base (`logistic`+`X_cal`+`y_cal`+`X_te`). `y_te` optional (coverage/selective-acc only when the test tray is labeled). (`evaluation.py:208`.)
  - `loto_cold_transfer_regime(domain, base, strategies=(…), also_flat=True) -> dict` — regime-conditional arm of the cold headline; per held tray runs the regime loop (`regime_conditional=True`) and, if `also_flat`, the plain loop on the same fold for a head-to-head ablation; records per-fold telemetry (matched regime, descriptor distance, branch/anchor counts). (`evaluation.py:235`.)
  - `loto_personalized_eval(domain, global_ruleset) -> dict` — **ORACLE upper bound, NOT a real metric.** Assumes labels from the new tray. Per dual tray: global-only vs local-only (depth-2 oracle) vs personalized (`server_semantic.personalize`). Bounds what adaptation *could* add if the new tray were labeled. (`evaluation.py:272`.)

- **Invariants / gotchas:**
  - **`_core_matrix` featurizes ALL of X, then splits by index.** This is leakage-clean **only** because `domain.compute_features` is *row-independent* — the featurized value of row *i* depends solely on `X[i]` (VIS/NIR indices are per-row ratios; B-spline coefficients are per-row least-squares fits; standardization is *not* done here). If any featurizer used cross-row statistics (global column z-score, PCA fit on all rows, etc.), featurize-then-split would leak the test tray into training features. The RowIndependent property was audited in R61 (see the `DomainBank` note in `agent/task.py:196`). All model-side standardization happens *later* and *train-only* (sklearn `StandardScaler` inside pipelines; `federated_standardizer` over `train_idx`).
  - **Cold-transfer training uses ALL other groups, incl. single-class trays.** In `loto_cold_transfer`/`fedavg_logistic_cold_transfer`/`loto_cold_transfer_regime`, `held` iterates over `dual` only, but `train_groups = [g for g in all_groups if g != held]` — so single-class Tray2 is in training. In `fedavg_logistic_cold_transfer` a single-class client feeds the standardizer moments (`means`/`vars`) but is skipped for the coefficient average (`if len(set(y[idx]))<2: continue`, `evaluation.py:136`). Test is always the whole held dual tray.
  - **Asymmetric fairness inside cold transfer.** In `loto_cold_transfer` the tree/logistic baselines fit on 100% of the training pool (`tr`), while the aggregator arm goes through `run_insight_refinement`, which internally carves a per-client `val_frac=0.3` grounding fold (`round_loop._build_per_client_val`) — so the rule methods effectively fit rules on ~70% of each training tray. Keep this in mind before declaring a rule method "loses" to a baseline by a hair.
  - **`compare_baselines` default `val_frac=0.3`** → the in-fed 70/30 protocol. `_build_validation_fold` pools the per-client val folds into one `val_idx`; the train dict is per-client. (`round_loop.py:151`.)
  - Default class for the RuleSet fallback in cold transfer is the **training-pool majority**: `1 if (y[tr]==1).mean() >= 0.5 else 0` (`evaluation.py:172`).
  - `run_insight_refinement` is called fresh per strategy/tray with `RoundConfig(**{**base.__dict__, "strategy": s, …})` — mutating `base` is never done; a new config is spread each time.
  - Returns are heavily `round(...)`ed (3–4 dp) for logging; do not treat as full-precision.

- **Depends on / used by:** imports `features`, `domain.DataDomain`, `regime.compute_regime_descriptor`, `rules.RuleSet`/`fit_rule_oracle`, `round_loop.RoundConfig`/`run_insight_refinement`/`_build_validation_fold`, `server_semantic.personalize`, and lazily `tomato_fl.conformal`. **Called by** `scripts/run_insight_loop_mock.py` (all of `compare_baselines`/`loto_cold_transfer`/`loto_cold_transfer_regime`/`loto_personalized_eval`), `scripts/run_multiseed.py` (`_core_matrix`, `fedavg_logistic_cold_transfer`), and referenced as the reference number by `scripts/run_bspline.py`.

### `tomato_fl/federated_eval.py`

- **What it does:** The privacy-respecting replacement for a server-held pooled validation fold. Each client keeps its own `(F_val_c, y_val_c)` and returns only **scalars**; the server aggregates those scalars. This is the *scalar* federation primitive (the rule-grounding half); `federated_nn.py` is the *weight* half.

- **Key public API:**
  - `aggregate_scalars(vals, weights, mode="mean") -> float` — combine per-client scalars. `mean` = size-weighted (FedAvg-style, most stable at small n); `min` = worst client (strict); `worst2` = mean of two lowest (robustness middle ground). Empty → 0.0. Unknown mode raises. (`federated_eval.py:29`.)
  - `fed_accuracy(ruleset, client_vals, names, mode="mean") -> float` — each client scores the `RuleSet` on its own val data; server aggregates. Skips empty clients. (`federated_eval.py:45`.)
  - `fed_rule_stat(rule, client_vals, names, min_support=5, min_precision=0.5, min_lift=0.05, mode="mean") -> (grounded: bool, agg_precision: float, total_support: int)` — the **federated grounding gate**. Each client returns `(precision, fires_n, lift-pass)` via `grounding.validate_rule`; the rule is grounded iff it fires on ≥`min_support` samples **total**, on ≥1 client, and beats base rate by `min_lift` on a **majority** of the clients where it fires (`lift_passes >= max(1, (n_firing+1)//2)`), and aggregated precision ≥ `min_precision`. (`federated_eval.py:57`.)

- **Invariants / gotchas:**
  - `client_vals` is `{client_id: (F_val_c, y_val_c)}`, conceptually held client-side; only the aggregated scalars leave. No per-sample data — not even engineered features — crosses the boundary.
  - `fed_rule_stat` calls `validate_rule` with **`min_support=1`** per client (support is aggregated across clients afterward); do not confuse that inner `1` with the function's own `min_support=5` total gate.
  - The `mode` string flows all the way through from `RoundConfig.fed_mode` → aggregators → here; the three legal values are `mean|min|worst2`.

- **Depends on / used by:** imports `grounding.validate_rule`, `rules.Rule`/`RuleSet`. **Used by** `aggregator.py` (`_ground` calls `fed_rule_stat`; `select_global_insights` calls `fed_accuracy`) and the round loop's selection path.

### `tomato_fl/federated_nn.py`

- **What it does:** The **dense ceiling** arm — a small, fully deterministic PyTorch (CPU) trainer that runs *genuine* communication rounds: broadcast → local SGD/Adam on globally-standardized features → size-weighted server aggregation → repeat. Exists because every other FedAvg helper in the repo is *one-shot*; FedProx needs a proximal term inside the local objective and FedOpt/FedAdam keep server optimizer state across rounds — neither is expressible one-shot. Backs both a torch logistic (validates the logged one-shot FedAvg-logistic ≈0.836) and the paper MLP (Zhou 2025 ≈0.93 with NN+FedProx).

- **Key public API:**
  - `@dataclass FedConfig` — `strategy` (`fedavg|fedprox|fedopt|fedadam`), `model` (`logistic|mlp`), `rounds=30`, `local_epochs=5`, `lr=None` (resolved per-model), `batch_size=32`, `mu=0.01` (FedProx only), `server_lr=1.0`, `server_momentum=0.9` (FedOpt), `server_beta1/2`, `server_eps=1e-3`, `weight_decay=1e-3`, `hidden=(64,32)`, `dropout=0.3`, `norm="layer"`, `seed=0`. `.resolved_lr()` → 0.05 logistic / 0.01 mlp when `lr is None`. (`federated_nn.py:93`.)
  - `federated_standardizer(X, train_idx, clients) -> (gmean, gstd)` — global mean/std from per-client `(count, mean, var)` via the **law of total variance** (`within + between`, `+1e-9`). Byte-identical to the one-shot helpers so runs are comparable. **train_idx only** → no leakage. (`federated_nn.py:122`.)
  - `federated_train(X, y, train_idx, clients, cfg, gmean=None, gstd=None) -> FittedGlobalModel` — the iterative trainer. Returns a model with `.predict`/`.predict_proba` on **RAW** input. (`federated_nn.py:215`.)
  - `class FittedGlobalModel` — holds `(gmean, gstd, module)`; `.predict(X_raw)->int[]` (argmax logits), `.predict_proba(X_raw)->(n,2)` (softmax). Standardizes internally, so callers pass raw un-standardized rows (mirrors `_FedLogit` in `scripts/run_conformal.py`). (`federated_nn.py:156`.)
  - `LogisticModule(in_dim, n_classes=2)`, `MLPModule(in_dim, hidden=(64,32), n_classes=2, dropout=0.3, norm="layer")` — 2-class-logit modules; loss is CrossEntropy (= softmax+NLL). (`federated_nn.py:63`, `:72`.)
  - Helpers: `flatten_state(sd)` / `unflatten_into(template, flat)` — flat weight vector over **sorted** state_dict keys (aggregation space). `federated_standardizer`, `_build_model`, `_local_train`, `_set_determinism`, `_norm_layer` are the internals.

- **Invariants / gotchas:**
  - **BatchNorm running stats do NOT federate** (buffers, and Tray1's stats are the wrong sign). Default `norm="layer"` (LayerNorm, no cross-batch buffers); global input standardization does the scaling BN would. `norm="batch"` is an ablation only and skips any batch with <2 rows (`federated_nn.py:203`).
  - Aggregation is in a **flat float vector over sorted keys**; with LayerNorm there are no integer buffers to special-case. Order is fixed by `sorted(sd.keys())`; `unflatten_into` restores original insertion order for `load_state_dict`.
  - **Server update rules** (`federated_nn.py:245`): `delta` = size-weighted sum of `(client_flat − global_flat)`. `fedavg`/`fedprox` → `global += delta` (with `server_lr=1` this is exactly the weighted average). `fedopt` → momentum `m = server_momentum*m + delta; global += server_lr*m`. `fedadam` → bias-corrected Adam on `delta`.
  - **FedProx**: `mu_eff = cfg.mu` **only** when `strategy=="fedprox"`, else 0; the proximal term `0.5·mu·Σ‖p−g‖²` is added to the local loss against a detached snapshot of the broadcast weights.
  - **Determinism**: `_set_determinism(seed)` at start; each client re-seeds inside `_local_train` with `cseed = seed*100003 + t*97 + ci` (round `t`, client index `ci`) → byte-identical reruns. Optimizer is SGD for logistic, Adam for MLP.
  - `FittedGlobalModel.predict*` expect **raw** input and apply `(X−gmean)/gstd` themselves — do not pre-standardize.

- **Depends on / used by:** stdlib + numpy + torch only. **Called by** `scripts/run_paper_baselines.py`, `scripts/run_unified_benchmark.py`, `scripts/run_milk.py` (all `FedConfig`+`federated_train`); `federated_standardizer` reused by `scripts/run_rulefit.py`, `scripts/run_unified_benchmark.py`. Tests: `tests/test_federated_nn.py`.

### `tomato_fl/aggregator.py`

- **What it does:** The server-side rule aggregators — four+ pluggable strategies that all consume per-client grounded `RuleSet`s (+ per-client classification records for ExpeL/ReasoningBank) and emit a list of federally-grounded candidate `Insight`s. Every LLM-synthesized rule must pass the no-LLM federated grounding gate (`_ground` → `fed_rule_stat`) before it becomes a candidate. `select_global_insights` is the uniform minimality layer applied to every strategy so comparisons are apples-to-apples.

- **Key public API:**
  - `arrow(rule) -> str` — render a single-predicate rule as `FEATURE OP THR -> CLASS`. (`aggregator.py:36`.)
  - `class ClusterAggregator` (`name="cluster"`) — deterministic stance-cluster reps via `server_semantic.aggregate_rules_semantic`; **no LLM**. (`aggregator.py:63`.)
  - `class HybridAggregator` (`name="hybrid"`) — cluster, then LLM-synthesize one rule per cluster; `agg_cot`/`agg_fewshot`/`agg_fewshot_k` toggles; mock keeps the cluster representative. (`aggregator.py:133`.)
  - `class LLMAggregator` (`name="llm"`) — single Mixture-of-Agents call over all client rules, at most `k=6`; mock picks the most frequent client rules by structural `key()`. (`aggregator.py:159`.)
  - `class ExpeLAggregator` (`name="expel"`) — faithful ExpeL: persistent `(text,count)` list updated by the verbatim operators in `expel_core`, driven by correct(success)/incorrect(failure) client classifications. **Stateful across rounds.** (`aggregator.py:188`.)
  - `class ReasoningBankAggregator` (`name="reasoningbank"`) — memory distillation (arXiv:2509.25140); distills grounded insights *separately* from success and failure records (the failure pass yields corrective rules). Stateless across rounds. (`aggregator.py:264`.)
  - `class ExpeLBankAggregator(ExpeLAggregator)` (`name="expelbank"`) — ExpeL machinery + ReasoningBank corrective-distillation *preambles* prepended to the prompts; `expel_core` stays byte-identical, only preambles + source tag differ. (`aggregator.py:337`.)
  - `AGGREGATORS = {name: instance}` — the **stateless** three (`cluster`, `hybrid`, `llm`), shared singletons. (`aggregator.py:352`.)
  - `make_aggregator(strategy, seed=0)` — fresh instance for `strategy`; returns a new stateful instance for expel/expelbank/reasoningbank (each regime needs an independent one), else a fresh stateless class. (`aggregator.py:360`.)
  - `select_global_insights(insights, client_vals, names, default_cls, k_cap=6, eps=0.005, mode="mean") -> list[Insight]` — greedy set-cover on **federated held-out accuracy** (each add must improve `fed_accuracy` by > `eps`, capped at `k_cap`) followed by a drop pass that removes any insight whose removal doesn't hurt. Operationalizes "more is not better". (`aggregator.py:374`.)

- **All aggregators share the signature** `aggregate(client_rulesets, client_records, client_vals, names, llm=None, *, mock=False, fed_mode="mean", …) -> list[Insight]`. `client_rulesets = {client: RuleSet}`, `client_records = {client: [rec dict]}`, `client_vals = {client: (Fc, y)}`.

- **Invariants / gotchas:**
  - **Grounding is mandatory and federated.** `_ground(rule, client_vals, names, source, …)` returns `None` unless `fed_rule_stat` passes; `None`s are filtered. So a strategy can return fewer insights than it "proposed".
  - **Mock vs live.** `mock=True` (the `RoundConfig` default) or `llm is None` triggers deterministic fallbacks (cluster rep / most-frequent structural key / deterministic ExpeL `ADD`). Live paths call `llm.complete(prompt)` on the central aggregator model. The prompt builders (`_hybrid_synth_prompt`, `_llm_synth_prompt`, `_agg_fewshot_block`) reproduce byte-identical baseline synth prompts by default.
  - **Statefulness split.** Only cluster/hybrid/llm are in the shared `AGGREGATORS` dict; ExpeL-family and ReasoningBank are constructed per run (they carry `rule_items`/RNG state), which is why `make_aggregator` and `round_loop._get_aggregator` exist as parallel factories.
  - ExpeL contrast (Mode A) pairs a correct vs an incorrect record of the **same true label**; Mode B batches correct records in `success_chunk`s. `_list_full()` triggers at `max_num_rules + 5 <= len(rule_items)`.
  - `select_global_insights` drop pass mutates `selected` in place and `break`s after the first removal each while-pass; the `len(selected) > 0` guard prevents emptying below zero. Ties on accuracy (`>= acc - 1e-12`) count as "doesn't hurt" → the insight is dropped.
  - `parse_explanation(text, names)` (from `insight_prompt`) restricts cited features to `names`; a synthesized rule citing an unknown feature is dropped there before grounding.

- **Depends on / used by:** imports `expel_core`, `features`, `reasoningbank_core`, `federated_eval.fed_accuracy`/`fed_rule_stat`, `insight.Insight`/`InsightStore`, `insight_prompt.VERBALIZER`/`parse_explanation`, `rules.Rule`/`RuleSet`, `server_semantic.aggregate_rules_semantic`. **Directly imported by** only two modules (grep for `import aggregator`): `round_loop.py` (imports `AGGREGATORS`, the aggregator classes, and calls `select_global_insights`) and `tests/test_insight_loop.py`. (NB: `reasoningbank_core` is a *dependency of* this module, not a consumer — the earlier draft had that arrow backwards; `rulefit.py` only mentions `select_global_insights` in a comment and imports its helpers from `round_loop`, not from here.)

### `tomato_fl/baselines.py`

- **What it does:** The locked non-LLM baselines — the bar the federated rule-prompt system must beat. Runs two protocols side by side to answer different questions and prints a depth-3 tree as the interpretable-rule bar. **Predates the `DataDomain` abstraction** — drives directly from `data_spectra` + `features`.

- **Key public API:**
  - `main() -> dict` — loads `data_spectra.load_dataset(clip_saturation=True)`, builds the 30-feature matrix (`features.FEATURE_NAMES` has 30 specs, `features.py:40`–`77`) + scale-invariant subset, runs six model configs under both protocols, fits/prints the depth-3 tree rules, writes `00_eda/baselines.json`, returns the report. Entry point: `python -m tomato_fl.baselines`. (`baselines.py:66`.)
  - `_iid_cv(est, X, y, k=5) -> dict` — StratifiedKFold(k, shuffle, random_state=0) CV; returns `cv_mean`, `cv_std`, `in_sample`, `gap`. (`baselines.py:36`.)
  - `_loto(make_est, ds, X) -> dict` — leave-one-tray-out with a **fresh estimator per fold** (via `make_est()`); returns per-tray `{acc, n_test}` + `MEAN`/`STD`/`MIN`. Iterates `ds.leave_one_tray_out()`. (`baselines.py:45`.)
  - `_fmt_loto(d) -> str` — pretty per-tray line.

- **Invariants / gotchas:**
  - Six configs (`baselines.py:94`): `logistic_raw`, `randomforest_raw`, `pca95_logistic_raw`, `logistic_features`, `logistic_features_scale_invariant`, `tree_d3_features`. `logreg`/`pca_log` wrap `StandardScaler`; RF is 300 trees.
  - The IID protocol is the **saturated upper bound** (~0.95 logistic); LOTO is the **headline** cross-client transfer number. The two answer different questions; never mix them in a comparison.
  - Writes `00_eda/baselines.json` (`OUT_DIR` = repo-root/`00_eda`). This is a *write* target — fine (it is under the code repo, not the read-only data folder).
  - `clip_saturation=True` is hard-coded here (65535 sensor-saturation clip); the audit (R... 2026-07-17) flagged `clip_saturation` as a small load-path leak — see landmines below.
  - Uses `features.SCALE_INVARIANT` for the scale-invariant subset (different constant from `CORE_FEATURES`).

- **Depends on / used by:** imports `data_spectra`, `features`, sklearn. Standalone script (has `__main__`); not imported by other modules. The reference numbers it prints are cited throughout `00_eda/RESULTS_LOG.md`.

### `scripts/phase2_aggregation.py`

- **What it does:** The Phase-2 zero-API driver: does semantic rule clustering + personalization beat v0 structural consensus and recover the Tray1 transfer gap? Runs two protocols at module top-level (no `main()`), printing tables. Also **predates `DataDomain`** — drives from `data_spectra` + `features` + `CORE_FEATURES`.

- **Key public API / structure:**
  - `union_rules(client_rulesets) -> RuleSet` — baseline aggregator: pool ALL client rules; majority default. (`phase2_aggregation.py:27`.)
  - `oracle(idx) -> RuleSet` — per-client depth-2 rule oracle on core features. (`phase2_aggregation.py:47`.)
  - **Protocol A** (`phase2_aggregation.py:51`) — cross-client transfer (LOTO over dual trays `Tray1,3,4,5`): for each held tray, aggregate the *other* dual trays under v0 structural (`server_rules.aggregate_rules`), semantic (`server_semantic.aggregate_rules_semantic`), union, and a raw-logistic baseline; print per-tray + MEAN. Then prints what the semantic server synthesized over all dual clients (diagnostics + global consensus + noise rules).
  - **Protocol B** (`phase2_aggregation.py:90`) — federated personalization: split each dual tray **test_size=0.4** (`random_state=0`, stratified), fit per-client oracle on train, aggregate to a global consensus, evaluate each client's test under global-only / local-only / personalized (`server_semantic.personalize`); print per-client + MEAN.

- **Invariants / gotchas:**
  - **Protocol B uses `test_size=0.4`, not the 0.3 in-fed default** (`phase2_aggregation.py:97`). Do not cite Protocol-B numbers as "the in-fed 70/30 result".
  - Runs on import (top-level statements). `DUAL` is computed as the dual-class trays; single-class Tray2 never participates.
  - Semantic aggregation uses `min_samples=2` (DBSCAN-style min cluster support).
  - It is a *script snapshot* of the Phase-2 finding (semantic clustering works but consensus is thin; personalization is what recovers Tray1), not a reusable library.

- **Depends on / used by:** imports `data_spectra`, `features`, `rules.RuleSet`/`fit_rule_oracle`, `server_rules.aggregate_rules`, `server_semantic.aggregate_rules_semantic`/`personalize`, sklearn. Standalone.

---

## Data structures & contracts

- **The `_core_matrix` 7-tuple** `(F, names, subset, Fc, y, groups, ci)`:
  - `F: (n, n_all_features) float` — every engineered feature for every row.
  - `names: list[str]` — column names of `F`.
  - `subset: list[str]` — the core feature names (`domain.feature_subset()`).
  - `Fc = F[:, ci]: (n, len(subset)) float` — core-only matrix (what rule methods consume).
  - `y: (n,) int` — 0/1 labels.
  - `groups: (n,) str` — federated client key per sample (tray id / milk site).
  - `ci: list[int]` — column indices of `subset` in `F`.
  - **Twin:** `agent/task.core_matrix(task, bank)` returns the *same* 7-tuple; the two must stay in sync (`agent/task.py:218`).

- **`client_vals` = `{client_id: (Fc_val, y_val)}`** — per-client held-out folds; only scalars computed on them ever leave the client. Built by `round_loop._build_per_client_val` (`round_loop.py:171`).

- **`FedConfig`** (dense trainer) — see the field list above (`federated_nn.py:93`).

- **`FittedGlobalModel`** — `.gmean`, `.gstd`, `.module`; `.predict(X_raw)`, `.predict_proba(X_raw)`; RAW-input contract, mirrors `_FedLogit` and the `proba(Fr)->(n,2)` runner contract.

- **`Insight`** (from `tomato_fl.insight`) — the aggregator output element: `rule` (a `Rule`), `text`, `source`, `support`, `count`, `grounded_acc`. `select_global_insights` and the eval helpers read `i.rule`, `i.count`, `i.grounded_acc`, `i.best_selected` members.

- **`RuleSet` contract** (from `tomato_fl.rules`) — `.accuracy(F, y, feature_names) -> float`, `.predict(F, names) -> int[]`, `.predict_scores_batch(F, names) -> (n,2)`, `.rules`, `.default_cls`; weighted-vote classifier, ties/no-fire → `default_cls` (`rules.py:62`). `fit_rule_oracle(F, y, names, max_depth, min_samples) -> RuleSet` (`rules.py:155`).

- **`RefinementResult` / `RegimeRefinementResult`** (from `round_loop`) — what `run_insight_refinement` returns. Eval reads `.best_acc`, `.best_selected`, `.aggregator_calls` (flat) and `.subset`, `.matcher`, `.branches`, `.anchors`, `.default_cls`, `.robust_descriptor` (regime) (`round_loop.py:112`, `:124`).

- **Cold-transfer return dicts** — `loto_cold_transfer -> {"aggregators", "baselines", "trays"}`; `fedavg_logistic_cold_transfer -> {tray: acc, "MEAN": acc}`; `loto_cold_transfer_regime -> {"results": {s: {"regime","flat","telemetry"}}, "trays"}`; `loto_personalized_eval -> {tray: {"global","local","personalized"}, "MEAN": {…}}`.

---

## How it connects to the rest of the system

**Inbound (what calls this subsystem):**
- Experiment scripts call the eval entrypoints: `run_insight_loop_mock.py` (cold transfer + baselines + personalization), `run_multiseed.py` (`fedavg_logistic_cold_transfer`, `_core_matrix`), `run_paper_baselines.py`/`run_unified_benchmark.py`/`run_milk.py` (`FedConfig`+`federated_train`).
- The insight loop (`round_loop.run_insight_refinement`) calls into `aggregator` (`AGGREGATORS`/`_get_aggregator`, `select_global_insights`) and, through the aggregators, into `federated_eval` (`fed_rule_stat`, `fed_accuracy`).

**Outbound (what this subsystem calls):**
- `evaluation._core_matrix` → `domain.load()` + `domain.compute_features()` (doc 01) — the row-independent featurizers that make the split leakage-clean.
- Eval helpers → `rules.fit_rule_oracle`/`RuleSet.accuracy` (doc 03), `regime.compute_regime_descriptor`/`RegimeMatcher.match` (doc 03), `server_semantic.personalize`/`aggregate_rules_semantic` (doc 03), `round_loop.run_insight_refinement` (doc 06), `conformal.*` (doc 03).
- Aggregators → prompt builders + `llm.complete` (doc 06), `expel_core`/`reasoningbank_core` (doc 06).

**Boundary functions to know:** `_core_matrix` (featurize+split), `federated_standardizer` (train-only global scaling, shared math across ELM/NN/logistic helpers), `fed_rule_stat`/`fed_accuracy` (scalar federation), `federated_train` (weight federation), `select_global_insights` (minimality).

**The federated ELM (focus item; implemented in `agent/predictors.py`, doc 05).** Not in this subsystem's files, but it is the third federation primitive alongside `federated_eval` (scalars) and `federated_nn` (weights), and the focus notes ask it be described here:
- Frozen random input weights `W (d×L)` + bias `b`, drawn from a broadcast `seed` so **every client draws the same W** (`_draw`, `predictors.py:117`). Hidden layer `H = sigmoid(Xs·W + b)` on the federally-standardized input `Xs`.
- Ridge readout solved in closed form: `beta = (Σ_c H_c'H_c + λI)^-1 (Σ_c H_c'Y_c)`. Each client sends a `(L×L)` Gram and a `(L×2)` cross-product; the **server sums and solves once** (`fit_elm`, `predictors.py:135`). Because the sum *is* the pooled `H'H`, `federated == pooled` up to float summation order — a machine-checkable property, not an empirical hope (`exactness_error`, contract `EXACT_RTOL=1e-9`, relative to the solution norm, `predictors.py:66`).
- **Clamp L:** `n_hidden = min(n_hidden, max(8, n_train // 2))` (`predictors.py:157`). This — not the choice of solver — is what preserves exactness: at `L ≥ n_train`, `H` is rank-deficient, `cond(A+λI)` explodes, and `fed == pooled` dies. `DEFAULT_HIDDEN=200`, `DEFAULT_LAM=1e-2`. Two federated exchanges (standardizer moments, then the Gram); `federated=False` runs the same arithmetic pooled as the reference.
- Standardizer uses **train-only sufficient statistics** `(n, Σx, Σx²)` (`_moments`), exactly poolable — same law-of-total-variance idea as `federated_standardizer`.
- Wired into experiments via `fit_elm_proba(F, y, tr, clients, seed) -> proba_fn` (`predictors.py:193`), consumed by `scripts/run_agent.py` as the `"fed_elm"` predictor.

---

## Gotchas & landmines specific to this subsystem

- **R62 — "cold-LOTO" is two different protocols across datasets.** This subsystem's cold transfer (`loto_cold_transfer`, `fedavg_logistic_cold_transfer`) trains on **100%** of every other tray — i.e. `train_frac=1.0` in the language of `agent/task.py:136` `EvalProtocol.cold_loto(train_frac=1.0)`. The milk cold runner (`run_milk_cold_loto`) historically carved a **20% validation slice** out of each training client (`train_frac=0.8`) and did so **even when `tune=False`**, so the milk model genuinely sees less data. The gap is ~+0.002…+0.011 AUC on milk. When you report or compare a cold number, **state the `train_frac`**; do not treat a tomato `evaluation.py` cold number and a milk cold number as the same protocol. (`agent/task.py:116`–`149`, orientation §3.)
- **`_core_matrix` leakage is safe ONLY under RowIndependent.** Featurizing all rows then splitting is correct here because the featurizers touch only `X[i]` per row. Introduce a featurizer that fits on the whole matrix (column z-score, PCA, quantile bins over all rows) and you silently leak the test tray. The identity-passthrough domains (`TomatoBSplineDomain`, `Custom28Domain`) precompute the full matrix in `__init__` and *ignore* their `X` argument — safe (row-independent) but callers must not assume `compute_features(X[[i]])` subsets (`agent/task.py:196`).
- **in-fed `test_size` is not universal.** `evaluation.compare_baselines`/`EvalProtocol.in_fed` default `0.3` (70/30), but `run_showwork_eval`'s canonical in-fed uses `0.2`, and `phase2_aggregation` Protocol B uses `0.4`. "in-fed" alone does not pin the split — record the fraction (`agent/task.py:116` comment, `phase2_aggregation.py:97`).
- **Single-class Tray2 participates in training but is never held out / scored.** Every cold helper iterates `held` over `dual` only, but the training pool is `all_groups − {held}` (includes Tray2). In `fedavg_logistic_cold_transfer` Tray2 feeds the standardizer but is skipped for coefficient averaging.
- **BatchNorm does not federate.** If you switch `FedConfig(norm="batch")` you reintroduce cross-batch buffers that (a) don't get aggregated and (b) carry Tray1's wrong-sign statistics. Keep `norm="layer"` unless deliberately ablating.
- **Aggregators return *fewer* insights than proposed** — everything passes through the federated grounding gate first; a strategy that "proposed" 6 rules may ground 2. Don't infer K from the prompt.
- **Stateful aggregators must be constructed per run/per regime.** Reusing an ExpeL/ExpeLBank/ReasoningBank instance across runs leaks `rule_items` state and breaks determinism; use `make_aggregator` / `round_loop._get_aggregator`.
- **Cold-transfer baseline vs rule-method fairness asymmetry** — baselines fit on 100% of the training pool; the rule/aggregator arm carves a 30% per-client grounding fold inside `run_insight_refinement`. Small but real.
- **Return values are rounded for logging** (3–4 dp); recompute from raw arrays if you need full precision (e.g. for a paired significance test).
- **`clip_saturation` load-path** — `baselines.py` hard-codes `clip_saturation=True`; the 2026-07-17 audit flagged this as a small load-path leak worth revisiting (memory: `audit-2026-07-17`).

---

## Open questions / TODO / dead-code observed

- **`_core_matrix` is duplicated.** `evaluation._core_matrix` and `agent/task.core_matrix` return the identical 7-tuple by design (`agent/task.py:218` docstring says so). They are kept in sync by hand — a change to one that isn't mirrored is a silent divergence. No test asserts equality between the two paths beyond the DomainBank regression note.
- **`baselines.py` and `phase2_aggregation.py` predate `DataDomain`.** They still drive from `data_spectra`/`features`/`CORE_FEATURES` directly rather than through a `DataDomain`, so they will not pick up new domains (B-spline, milk, SDAAP, featsrc) without a rewrite. Not broken — just not on the generalized path the rest of the subsystem uses.
- **`apply_regime_conditional` has no novelty gate by design.** The comment records that a label-free covariate descriptor could not identify the concept-shifted Tray1 and the gate mis-fired on normal trays, so it was removed (`evaluation.py:191`). If someone re-adds a shift detector, this is the integration point — but the finding is that covariate descriptors are the wrong tool for Tray1's *concept* shift.
- **`phase2_aggregation.py` runs at import time** (no `main()` guard) — importing it executes the whole experiment. Intentional for a one-shot script, but a footgun if anything ever tries to import symbols from it.
- **FedOpt/FedAdam server-state paths exist** in `federated_nn.py:247`–`255` (FedOpt momentum, FedAdam bias-corrected Adam on `delta`). They *are* exercised: `scripts/run_paper_baselines.py` sweeps `STRATEGIES = ["fedavg", "fedprox", "fedopt", "fedadam"]` (`run_paper_baselines.py:34`) and passes each straight through `_cfg` → `federated_train` in `infed_cell`/`cold_cell` (`run_paper_baselines.py:86`,`:101`). Whether a given run includes them depends on the `--strategies` CLI arg (default plan covers all four). `run_unified_benchmark.py`/`run_milk.py` use `fedavg`/`fedprox`. So they are lightly used by comparison, not unused — still worth a spot-check before a headline number.

---

## Uncertainties

- I documented the federated ELM and the `train_frac` cold-LOTO knob from `tomato_fl/agent/predictors.py` and `tomato_fl/agent/task.py`, which are **outside my six assigned files** (they belong to the Agent package, doc 05). I read them in full to satisfy the focus notes, but the authoritative deep-dive is doc 05; treat this doc's ELM/`train_frac` sections as a cross-reference, not the primary source.
- The exact ~+0.002…+0.011 AUC effect of `train_frac=1.0` vs `0.8` is quoted from the `agent/task.py:130` docstring and orientation §3; I did not re-run it.
- I confirmed callers via grep (`run_insight_loop_mock`, `run_multiseed`, `run_paper_baselines`, `run_unified_benchmark`, `run_milk`) but did not read every one of the 60+ files that merely *mention* these symbols, so the "used by" lists cover the direct importers I verified, not necessarily every transitive user.
