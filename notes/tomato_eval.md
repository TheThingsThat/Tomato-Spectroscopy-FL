# TOMATO evaluation core, gates, constraints, results — analyst notes

> ⚠️ **DATED SNAPSHOT — two known-false claims below.** These are analyst notes read statically on
> 2026-07-19 and, per project convention, are *not* corrected in place. Two things in them are now
> known wrong: (1) the **"hard ~$25/key NaviGator budget cap" does not exist** (user-corrected
> 2026-07-27) — ignore every budget-driven recommendation here, including "LLM seeds ≤2-3";
> (2) the Windows `C:\Users\ziyou.tian\...` paths are stale — data now lives at
> `/Users/timtian/Desktop/Projects/Data`, resolved via `tomato_fl/paths.py`.
> Authoritative: [`CLAUDE.md`](../CLAUDE.md) and [`docs/10`](../docs/10_LANDMINES_AND_CONSTRAINTS.md).

> Target: the TOMATO pipeline (federated black-box-LLM feature discovery for VIS/NIR
> spectroscopy). Repo root: `C:\Users\ziyou.tian\Desktop\Tomato Data FL` (the task's "undefined"
> placeholder). Data dir (READ-ONLY): `C:\Users\ziyou.tian\Desktop\Tomato Data 2024`.
> All content below read statically on 2026-07-19. Line numbers anchor to files as read that day;
> re-anchor by symbol name if files move. Nothing here was executed.

---

## 0. One-paragraph framing (what is actually being measured)

TOMATO classifies tomato leaves diseased-vs-healthy across 5 trays (= federated clients) of
VIS/NIR spectra, and milk NIR quality/mastitis as a second modality. **Accuracy is already
saturated in-distribution** (~0.94 raw-logistic IID), so the research is NOT about accuracy — it is
about (a) **cross-client distribution shift** under leave-one-tray-out ("the wall", personified by
Tray1's inversion), (b) **interpretability** (a few named spectral-index rules vs 300 opaque
weights), and (c) **transfer-safe, literature-grounded feature selection**. The LLM proposes
interpretable rules / spectral indices; **classical models do the classifying**. Two theses:
Thesis A "federation is free; the shift is the wall"; Thesis B "the LLM is representation-bound —
its value is interpretability + transfer-safe selection, never raw accuracy."

The single durable results doc is `00_eda/RESULTS_LOG.md`. The R-number narrative index is in
`docs/09_FINDINGS_AND_DECISIONS.md`. Paper drafts under `paper/` are explicitly throwaway.

---

## 1. `_core_matrix` mechanics and the LEAKAGE INVARIANT (the load-bearing contract)

### 1.1 The function (`tomato_fl/evaluation.py:28`)

```python
def _core_matrix(domain: DataDomain):
    X, y, groups, meta = domain.load()
    F, names = domain.compute_features(X, meta)   # featurize ALL rows
    subset = domain.feature_subset()
    ci = [names.index(n) for n in subset]
    return F, names, subset, F[:, ci], y, groups, ci
```

Returns the **7-tuple** `(F, names, subset, Fc, y, groups, ci)`:
- `F` : `(n, n_all_features)` float — every engineered feature for every row.
- `names` : column names of `F`.
- `subset` : the core feature names, = `domain.feature_subset()`.
- `Fc = F[:, ci]` : `(n, len(subset))` core-only matrix (what rule methods consume).
- `y` : `(n,)` int 0/1 labels (1 = diseased).
- `groups` : `(n,)` str federated client key per sample (tray id / milk site).
- `ci` : column indices of `subset` in `names`.

A deliberate TWIN `agent/task.core_matrix(task, bank)` returns the identical 7-tuple
(`docs/02` §"Twin"; `agent/task.py:218/219`). They are kept in sync BY HAND; no test asserts
equality of the two paths. There is also a `confusion_metrics` twin obligation (see §5).

### 1.2 Why featurize-then-split is leakage-clean — the RowIndependent invariant

`_core_matrix` featurizes the **whole** `X` and only then splits by row index downstream. This is
correct **only because every featurizer is row-independent**: the featurized value of row *i*
depends solely on `X[i]`. VIS/NIR indices are per-row band ratios; B-spline coefficients are
per-row least-squares fits; standardization is NOT done here (it happens later, train-only, inside
sklearn pipelines / `federated_standardizer`).

- Nothing INSIDE `_core_matrix` verifies row-independence — it is silently assumed
  (`docs/10` §evaluation gotchas; `evaluation.py:28-33`).
- If any featurizer used cross-row statistics (global column z-score, PCA/PLS fit on all rows,
  quantile bins over all rows, SNV/MSC/EMSC over the batch) featurize-then-split would leak the
  held-out tray into the training feature values.
- The machine-checkable guard is the `RowIndependent` contract in `agent/contracts.py:345`
  (called "THE LOAD-BEARING INVARIANT", `contracts.py:12-20`), MANDATORY for `kind="feature"`
  (wired in `default_suite`, `contracts.py:722-723`). It verifies `f(X)[i] == f(X[[i]])[0]`.
- Batch-fitting transforms (MSC/EMSC/OSC, PCA/PLS scores, band-wise standardisation, Fisher band
  selection) are, under this definition, **predictors not features**, and are routed to the
  `kind="predictor"` gate set (`contracts.py:736-738`) which DROPS `RowIndependent`; the train/test
  split then becomes structural via `fit_predict(X_train, y_train, X_test)`. The
  `kind="preprocess"` branch (`contracts.py:726-735`) deliberately KEEPS `RowIndependent`.
- Discovery-grammar programs re-verify row-independence at Stage 1 anyway
  (`program.is_row_independent`, `tomato_fl/discovery/program.py:181`).

### 1.3 The KNOWN documented violation: `clip_saturation` (R68b)

`data_spectra.load_dataset(clip_saturation=...)` (`data_spectra.py:152-160, 224-226`). When True it
winsorizes each band's top 0.5% down to that band's 99.5th percentile computed over **ALL rows**
(`np.percentile(X, 99.5, axis=0)`) BEFORE the train/test split — so a train row's clipped value can
depend on the held-out tray. Two audited facts:
1. It is NOT "clip a few saturated cells": on the real data it moves **899 cells** (of 140700), of
   which only **4** are truly at the 65535 ceiling — it reshapes real signal.
2. It sits UPSTREAM of `_core_matrix` where the contract suite never looks.

Impact measured small (max ~0.19 relative on 0.64% of cells, largely cancelled by band ratios), so
numbers were NOT re-run; flagged, not fixed. **Default mismatch:** `load_dataset` defaults
`clip_saturation=False` (`data_spectra.py:144`), but every tomato `DataDomain` in `domain.py`
defaults it `True` (and `baselines.py:67` passes True) — so the LIVE path clips. Note: several of
the newest discovery/repr scripts explicitly instantiate `TomatoSpectraDomain(clip_saturation=False)`
(e.g. `run_repr_comparison.py:91`, `run_gate_acceptance.py:106`, `run_survival_rate.py:99`).

### 1.4 Two identity-passthrough domains (latent landmine)

`TomatoBSplineDomain.compute_features` returns `self._C` and `Custom28Domain.compute_features`
returns `self._F` — both IGNORE their `X` argument (`domain.py:116-118`, `:324-325`). Safe inside
`_core_matrix` (where `X == self._C/_F`), but any degrade/drift experiment that perturbs `X` and
re-calls `compute_features(X_perturbed, meta)` silently gets the ORIGINAL clean features. Use a
domain whose `compute_features` recomputes from `X` (`TomatoSpectraDomain`, `FeatureSourceDomain`,
`SDAAPDomain`, `MilkNIRDomain`) for perturbation work.

---

## 2. The two evaluation PROTOCOLS (memorize; confusing them invalidates a comparison)

### 2.1 in-fed (per-client train/test split, all clients seen)

- `compare_baselines(domain, seed=0, val_frac=0.3)` → **70/30** per-client holdout via
  `round_loop._build_validation_fold`; pooled per-client val folds into one `val_idx`
  (`evaluation.py:88`).
- `compare_aggregators(domain, base, strategies, seeds=(0,1))` — per-strategy the loop's own
  held-out `best_acc` (in-fed view) (`evaluation.py:57`).
- **`test_size` is NOT universal:** in-fed default is 0.3 (70/30); `run_showwork_eval`'s canonical
  in-fed uses 0.2; `phase2_aggregation` Protocol B uses **0.4**. State the fraction
  (`docs/02` gotchas; `phase2_aggregation.py:97`). Four docstrings historically mislabelled the
  70/30 split as "80/20" — corrected in R68b.

### 2.2 cold leave-one-tray-out (cold-LOTO) — THE HEADLINE METRIC

- `loto_cold_transfer(domain, base, strategies=("cluster","hybrid","llm","expel"))`
  (`evaluation.py:150`): for each dual-class held tray `t`, derive the global insight set from the
  OTHER trays via `run_insight_refinement(domain, cfg, include_groups=train_groups)` and apply it
  COLD to all of `t`. No peeking, no personalization. Returns
  `{"aggregators": {s: {tray:acc,…,"MEAN":…}}, "baselines": {tray:{tree_core,raw_logistic}}, "trays": dual}`.
- Raw-spectra split source: `SpectraDataset.leave_one_tray_out()` yields
  `(held_tray, train_idx, test_idx)` — a tray never spans train/test (`data_spectra.py:94`).
- **Dual-class folds only:** `dual = [t for t,idx in client_indices if len(set(y[idx]))==2]` =
  `{Tray1, Tray3, Tray4, Tray5}`. **Tray2 is healthy-only** (its diseased CSV is a byte-identical
  duplicate of Tray1's, dropped by MD5) → descriptor reference only, never a fold. MEAN = mean of
  the 4 folds.
- **Training pool includes single-class Tray2:** `held` iterates `dual` only, but
  `train_groups = [g for g in all_groups if g != held]` includes Tray2. In
  `fedavg_logistic_cold_transfer` Tray2 feeds the standardizer moments but is SKIPPED for the
  coefficient average (`if len(set(y[idx]))<2: continue`, `evaluation.py:136`).
- **Default RuleSet fallback class = training-pool majority:**
  `default = 1 if (y[tr]==1).mean() >= 0.5 else 0` (`evaluation.py:172`). Must match
  `RuleSet.predict` (train-majority), NOT `np.argmax([0.5,0.5])→0` — the latter is the R68a bug.

### 2.3 The `train_frac` cross-dataset gotcha (R62)

"cold-LOTO" historically meant **two different protocols across datasets**:
- **Tomato** cold trains on **100%** of each other tray → `train_frac=1.0` in the language of
  `agent/task.py:136` `EvalProtocol.cold_loto(train_frac=1.0)`.
- **Milk** (`run_milk_cold_loto`) carved a **20% validation slice** out of each training client
  (`train_frac=0.8`) EVEN when `tune=False`, so the milk model genuinely sees less data.
- Gap ~ +0.002…+0.011 AUC on milk. **Always state the `train_frac`** when reporting a cold number.

### 2.4 Fairness asymmetry inside cold transfer

In `loto_cold_transfer` the tree/logistic baselines fit on **100%** of the training pool, while the
aggregator arm goes through `run_insight_refinement`, which internally carves a per-client
`val_frac=0.3` grounding fold (`round_loop._build_per_client_val`) — so rule methods effectively fit
on ~70% of each training tray. Small but real (`docs/02` gotchas).

### 2.5 Other split/oracle helpers in `evaluation.py`

- `pareto_size_vs_accuracy(insights, F_val, y_val, names, ks=range(1,9))` — top-k insights ranked by
  `(count, grounded_acc)` vs held-out acc ("more is not better") (`:73`).
- `loto_personalized_eval(domain, global_ruleset)` — **ORACLE upper bound, NOT a real metric**:
  assumes labels from the new tray; per dual tray global-only vs local-only (depth-2 oracle) vs
  personalized (`server_semantic.personalize`) (`:272`).
- `apply_regime_conditional(res, Fc_te, return_telemetry=False)` — cold routing for the
  regime-conditional path: compute the held tray's label-free descriptor, match nearest training
  regime, return that regime's branch + cross-tray anchors as a RuleSet. **No novelty gate**
  (removed; a label-free covariate descriptor cannot detect the concept-shifted Tray1) (`:191`).
- `loto_cold_transfer_regime(domain, base, strategies, also_flat=True)` — regime arm + flat ablation
  on the same folds + per-fold telemetry (matched regime, descriptor distance, branch/anchor counts)
  (`:235`).
- `conformal_evaluate(...)` — thin bridge to `tomato_fl.conformal`; pass EITHER the rule base
  (`ruleset+subset+client_vals+Fc_te`) OR the probabilistic base (`logistic+X_cal+y_cal+X_te`);
  `alpha=0.1, mondrian=True` (`:208`).

---

## 3. FEDERATED aggregation primitives

There are three federation primitives + a family of server-side rule aggregators.

### 3.1 Scalar aggregation (rule-grounding half) — `tomato_fl/federated_eval.py`

Each client keeps its own `(F_val_c, y_val_c)` and returns only SCALARS; the server aggregates.
`client_vals = {client_id: (F_val_c, y_val_c)}` — only aggregated scalars cross the wire.

- `aggregate_scalars(vals, weights, mode="mean")` (`:29`):
  - `mean` = size-weighted mean (FedAvg-style; most stable at small n),
  - `min` = worst client (strict "must work everywhere"; noisy),
  - `worst2` = mean of the two lowest clients (robustness middle ground),
  - empty → 0.0; unknown mode raises.
- `fed_accuracy(ruleset, client_vals, names, mode="mean")` — each client scores the RuleSet on its
  own val data; server aggregates (`:45`).
- `fed_rule_stat(rule, client_vals, names, min_support=5, min_precision=0.5, min_lift=0.05, mode="mean")`
  — the **federated grounding gate** (`:57`). A rule is grounded IFF:
  1. it fires on `>= min_support` (5) samples TOTAL across clients,
  2. on `>= 1` client,
  3. beats base rate by `min_lift` (0.05) on a MAJORITY of the clients where it fires
     (`lift_passes >= max(1, (n_firing+1)//2)`),
  4. aggregated precision `>= min_precision` (0.5).
  Returns `(grounded: bool, agg_precision: float, total_support: int)`. Per-client validate uses
  `min_support=1` internally (support is summed after); don't confuse with the total gate of 5.
  `mode` flows from `RoundConfig.fed_mode`; legal = `mean|min|worst2`.

### 3.2 Weight aggregation (dense nets) — `tomato_fl/federated_nn.py`

Deterministic CPU PyTorch trainer with GENUINE communication rounds (broadcast → local SGD/Adam on
globally-standardized features → size-weighted server aggregation → repeat).

- `FedConfig` (`:93`): `strategy ∈ {fedavg, fedprox, fedopt, fedadam}`, `model ∈ {logistic, mlp}`,
  `rounds=30`, `local_epochs=5`, `lr=None` (→0.05 logistic / 0.01 mlp), `batch_size=32`,
  `mu=0.01` (FedProx proximal), `server_lr=1.0`, `server_momentum=0.9` (FedOpt),
  `server_beta1/2`, `server_eps=1e-3`, `weight_decay=1e-3`, `hidden=(64,32)`, `dropout=0.3`,
  `norm="layer"`, `seed=0`.
- `federated_standardizer(X, train_idx, clients) -> (gmean, gstd)` — global mean/std from per-client
  `(count, mean, var)` via **law of total variance** (`within + between`, `+1e-9`); TRAIN_IDX only
  → no leakage (`:122`).
- `federated_train(...) -> FittedGlobalModel` (`:215`); `FittedGlobalModel.predict/predict_proba`
  take RAW input and standardize internally.
- Server update rules (`:245`): `delta` = size-weighted sum of `(client_flat − global_flat)`;
  `fedavg/fedprox → global += delta` (with `server_lr=1` this is the weighted average);
  `fedopt → momentum`; `fedadam → bias-corrected Adam on delta`.
- **BatchNorm does NOT federate** (buffers; Tray1's stats are wrong-sign) — default `norm="layer"`.

### 3.3 The `fedavg_logistic_cold_transfer` FAIR bar (the number to beat)

`evaluation.py:106`. Privacy-respecting full-spectrum FEDERATED logistic (never pools raw rows):
1. federated standardization by law-of-total-variance (each client shares only `(count,mean,var)`),
2. each dual-class client trains a local logistic on globally-standardized RAW spectra, shares only
   WEIGHTS,
3. server FedAvg-averages weights by client size, applies cold to each held tray.
Same 300-band input as the pooled ceiling, so the gap isolates the cost of the privacy constraint.
Returns `{tray: acc, "MEAN": acc}`. **MEAN = 0.738** (see §8). Single-class clients feed the
standardizer but are skipped in the coefficient average (`:136`).

### 3.4 Federated ELM (documented in doc 02, implemented in `agent/predictors.py`)

Frozen random input weights `W (d×L)` + bias `b` drawn from a broadcast seed → every client draws
the same W. Hidden `H = sigmoid(Xs·W + b)` on federally-standardized `Xs`. Ridge readout in closed
form `beta = (Σ_c H_c'H_c + λI)^-1 (Σ_c H_c'Y_c)`: each client sends a `(L×L)` Gram + `(L×2)`
cross-product; **server sums and solves once** → `federated == pooled` up to float summation order
(machine-checkable, `EXACT_RTOL=1e-9`). Clamp `L = min(n_hidden, max(8, n_train//2))`
(`predictors.py:157`) — this preserves exactness. `DEFAULT_HIDDEN=200`, `DEFAULT_LAM=1e-2`.
R64: exact on every real cold-LOTO fold; enters the R45 table at 0.7549 (6th of 7) — a NEGATIVE for
the literature's #1 recommendation (TLBO-ELM).

### 3.5 Server-side RULE aggregators — `tomato_fl/aggregator.py`

Four+ pluggable strategies consuming per-client grounded RuleSets → emit federally-grounded
candidate `Insight`s. **Every LLM-synthesized rule must pass the federated grounding gate
(`_ground` → `fed_rule_stat`) before becoming a candidate** → strategies can return FEWER insights
than proposed.

- `ClusterAggregator` (`name="cluster"`) — deterministic stance-cluster reps; NO LLM (`:63`).
- `HybridAggregator` (`name="hybrid"`) — cluster then LLM-synthesize one rule per cluster (`:133`).
- `LLMAggregator` (`name="llm"`) — single Mixture-of-Agents call over all client rules, `k<=6`
  (`:159`).
- `ExpeLAggregator` (`name="expel"`) — faithful ExpeL persistent `(text,count)` list updated by
  verbatim operators in `expel_core`; STATEFUL across rounds (`:188`).
- `ReasoningBankAggregator` (`name="reasoningbank"`, arXiv:2509.25140) — distills insights
  separately from success and failure records; stateless (`:264`).
- `ExpeLBankAggregator` (`name="expelbank"`) — ExpeL machinery + ReasoningBank corrective preambles
  (`:337`).
- `AGGREGATORS = {name: instance}` holds only the STATELESS three (cluster/hybrid/llm);
  ExpeL-family/ReasoningBank must be built per run via `make_aggregator(strategy, seed=0)` (`:360`).
- `select_global_insights(insights, client_vals, names, default_cls, k_cap=6, eps=0.005, mode="mean")`
  (`:374`) — the uniform minimality layer: greedy set-cover on **federated held-out accuracy**
  (each add must improve `fed_accuracy` by `> eps=0.005`, capped at `k_cap=6`), then a drop pass
  removing any insight whose removal doesn't hurt (ties count as "doesn't hurt" → dropped).
- Shared signature: `aggregate(client_rulesets, client_records, client_vals, names, llm=None, *, mock=False, fed_mode="mean", …) -> list[Insight]`.
- Mock (`mock=True`, the RoundConfig default) or `llm is None` → deterministic fallbacks.

---

## 4. Rules, anchors, and the TRANSFER/ANCHOR gate

### 4.1 `RuleSet` contract (`tomato_fl/rules.py`)

`.accuracy(F, y, feature_names)`, `.predict(F, names) -> int[]`, `.predict_scores_batch(F, names) -> (n,2)`,
`.rules`, `.default_cls`; weighted-vote classifier, ties/no-fire → `default_cls`.
`fit_rule_oracle(F, y, names, max_depth, min_samples)` fits a depth-limited decision-tree rule set.

### 4.2 The AUC-sign transfer gate (`tomato_fl/anchors.py`) — the project's selection signal

A feature is an ANCHOR iff its class-direction (sign of single-feature AUC−0.5) AGREES across the
training trays. This is the project's selection signal — NOT in-fed AUC, NOT literature relevance.

- `per_tray_feature_auc(F_tray, y_tray, names, subset)` — single-feature AUC (diseased=positive) per
  core feature on one tray; single-class tray → all 0.5 (`:22`).
- `consistent_features(dual_train, names, subset, min_margin=0.05, min_agree=None)` (`:30`):
  - `dual_train = {tray: (F_full_rows, y)}` for the DUAL-class training trays.
  - For each feature `f`: collect signs of `(auc − 0.5)` over trays where `|auc−0.5| >= min_margin`
    (0.05); keep `f` iff `max(#positive, #negative) >= min_agree`.
  - **Default `min_agree = UNANIMOUS` (all training trays).** At n=3–4 trays/fold this is the only
    setting that excludes an inverter: "all-but-one" would tolerate exactly the one inverting tray
    and admit it.
- `build_anchor_ruleset(...)` (`:54`) — one grounded single-threshold rule per consistent feature,
  in the agreed direction, threshold = **MEDIAN of per-tray (class-median midpoint) thresholds**
  (a scalar → privacy-safe), then grounded via `fed_rule_stat`.

Behavior (RESULTS_LOG §4): with the inverter IN training (e.g. Tray3 held out, train {1,4,5})
anchors = `{PRI, nir_ratio_930_860, WBI, nir_ratio_950_800}` (CTR2/NDRE/nir_plateau/red_trough
correctly dropped); with the inverter HELD OUT (Tray1 held out, train {3,4,5} all-normal) anchors
include CTR2 etc. — the inversion isn't visible, so anchors can't protect Tray1. This is exactly why
cold Tray1 near chance is EXPECTED.

---

## 5. Metrics PERSISTED — the TP/FP/TN/FN requirement

`confusion_metrics(pred, y_true, positive=1)` (`evaluation.py:36`). positive=1 = diseased.

```
tp = #(pred==pos & y==pos);  fp = #(pred==pos & y==neg)
tn = #(pred==neg & y==neg);  fn = #(pred==neg & y==pos)
recall = tp/(tp+fn);  specificity = tn/(tn+fp);  precision = tp/(tp+fp)
accuracy = (tp+tn)/n   (rates rounded to 4dp; None when denominator 0)
```
Semantics: **FN = missed disease** (predicted healthy, is diseased); **FP = false alarm**.
Derived FROM the given predictions, so it is consistent by construction with any accuracy scored on
the SAME predictions.

**Hard rule (docs/10 #11, CLAUDE.md #4):** every run must persist (a) the actual client/aggregator
prompts + demos (via `RoundConfig.capture_prompts`, added R27, e.g. `*.prompts.json` sidecars) and
(b) the full `confusion_metrics(...)` dict (TP/FP/TN/FN + recall/specificity/precision) per cell in
the run's JSON. `confusion_metrics` is imported by many scripts to satisfy this
(`run_allengines_fed.py`, `run_drift.py`, `run_featcount.py`, `run_flip_tray1.py`, `run_milk*.py`, …).

---

## 6. The GATES and their exact quantitative criteria

There are FOUR distinct gates. (1) the federated **grounding gate** (§3.1), (2) the AUC-sign
**transfer/anchor gate** (§4.2), (3) the 5-stage **novelty/acceptance gate** (discovery), and (4)
the **robustness gate** (E2 stress test of the transfer gate).

### 6.1 The 5-stage novelty/acceptance gate — `tomato_fl/discovery/gate.py`

`NoveltyGate(X, wavelengths, y, groups, screen=None, alpha=0.05, n_perm=1000, min_replication=None,
min_margin=0.05, seed=0)`. A candidate is a PROMOTED NOVEL DISCOVERY only if it clears ALL FIVE, in
order of cost/importance. `promoted = v1.passed and v2.passed and is_novel and v4.passed and v5.passed`
(`gate.py:199`).

- **Stage 1 — executable validity** (`_stage1_validity`, `:118`): finite + non-degenerate
  (`std > 1e-12`). If `source` (arbitrary LLM code) present → MUST go through sandbox/contracts;
  "not wired → FAIL CLOSED". If `program` (typed grammar) present → re-check row-independence
  (`is_row_independent`) AND require non-finite fraction `< 0.02` (a class-correlated NaN pattern
  masked to 0 could manufacture separation).
- **Stage 2 — physical grounding** (`_stage2_grounding`, `:140`): every operative band must be
  in-range AND within tolerance of a known chromophore in `catalogue.CHROMOPHORE_BANDS`. Grounded
  iff no out-of-range band and no ungrounded band. Chromophore table (label→(center, tol_nm),
  `catalogue.py:96`): blue_absorption (450,25), carotenoid_510 (510,20), green_peak (550,20),
  xanthophyll_531 (531,12), chlorophyll_red_well (670,25), anthocyanin_700 (700,20), red_edge
  (720,35), nir_plateau (830,90), nir_scatter_dip (940,40), water_970 (970,25). OUT_OF_RANGE bands
  (water_1200, water_1450, protein_cellulose_1730, water_1940) are listed so a SWIR proposal is
  FLAGGED, not silently nearest-pixel-snapped.
- **Stage 3 — non-rediscovery** (`_stage3_novelty` → `RediscoveryScreen.score`,
  `canonicalize.py:257`): THE stage the acceptance test scores. Candidate is NOVEL only if it clears
  ALL THREE signals:
  1. `named_structural` — canonical-form match to a NAMED catalogue index (same kind, all bands
     within `tol_nm=12`). Order-sensitive (ratio ≠ reciprocal structurally).
  2. `named_numeric` — similarity to a NAMED index ABOVE a **data-driven null** (NOT a fixed corr
     cut, per guardrail G2). Null calibrated from `n_random=400` random band templates; threshold =
     `quantile(null, 0.99)` (~0.9721 on the real data). Similarity = `max(|Pearson|, |Spearman|,
     |Pearson-on-PC1-residual|)`.
  3. `family` — structurally a 2-band ratio/norm_diff/difference (auto-flag), OR numeric
     `|corr| >= family_threshold=0.98` to the brute-force enumerable ratio/ND family
     (`pairwise_features`). This is the strong "not reachable by dumb enumeration" bar; it flags
     GRR=R573/R696 (numerically distinct from every named index at max ~0.72 but trivially a ratio).
  - `is_novel = not is_rediscovery`; category ∈ {named_structural, named_numeric, family, novel}.
  - **MEASURED LIMITATION (self-documented, guardrail G2):** "novel" ≈ "structurally richer than a
    simple ratio, and not a named index". A structurally-rich but NOISY reparameterization of a
    named index (|corr|~0.85–0.95, e.g. NDVI + moderate noise) sits below the ~0.97 threshold and
    passes as novel. `run_gate_acceptance.adversarial_numeric_recall` MEASURES this: noisy NDVI
    twins are flagged at noise_sd 0.0/0.1/0.2 (corr 1.0/0.996/0.979) but pass as "novel" at
    sd 0.3 (corr 0.957) and above.
- **Stage 4 — statistical robustness** (`:189-197`): within-client permutation p (`stats.py`), then
  **Benjamini–Hochberg across the FULL candidate set** (BH q <= alpha=0.05 → pass). Plus a
  leakage-clean nested-CV transfer AUC reported. `permutation_pvalue` uses within-client label
  permutation (preserves non-IID structure; a global shuffle would be anti-conservative), vectorised
  via the Mann-Whitney rank-sum identity, add-one smoothed.
- **Stage 5 — cross-site replication** (`_stage5_replication`, `:155`): reuse the transfer gate
  (`anchors.consistent_features` on a single-column matrix) + require per-client AUC-sign agreement
  `n_agree >= min_replication` (default `max(2, (n_dual+1)//2)` soft majority) + a Tray1-robust
  ACAT (Cauchy) combination of per-client permutation p-values. `passed = bool(consistent) and
  n_agree >= min_replication`.

Stats primitives (`tomato_fl/discovery/stats.py`): `feature_auc` (Mann-Whitney), `permutation_pvalue`
(within-client, n_perm≥1000, add-one), `benjamini_hochberg`, `acat_combine` (Cauchy; drops
degenerate p==1 single-class artifacts), `nested_cv_auc` (leave-one-group-out, 1-D logistic fit on
training groups only, mean over dual-class held groups).

### 6.2 Acceptance-gate result (`scripts/run_gate_acceptance.py` → `gate_acceptance.json`)

Planted KNOWN (expect rediscovery: 30 named indices + GRR + band-offset greenness variants + random
ratios) vs NOVEL (2nd-derivative curvatures at chromophore bands + a ratio-of-continuum-depths).
Stage-3 confusion (positive = "is a rediscovery"): **tp=35, fp=0, tn=6, fn=0 → recall 1.0,
precision 1.0, specificity 1.0, accuracy 1.0, false-rediscovery-rate 0.0**. named_threshold 0.9721.
Promoted novels: curv940_dip, curv680_well, curv550_green, depth_ratio. The adversarial NDVI-twin
sweep is the honest measured power boundary (flips to "novel" at noise_sd 0.3, corr 0.957).

### 6.3 The robustness gate (E2) — `scripts/run_gate_robustness.py` → `gate_robustness.json`

Asks: how much TRAIN corruption before the AUC-sign transfer gate stops isolating Tray1's inversion
— before it DROPS a true anchor (false negative) or ADMITS a Tray1-inverting feature into the "safe"
set (false positive, the dangerous failure)? Degrades every dual tray, recomputes core indices,
recomputes the gate, compares to the CLEAN reference anchor set. Reference anchors =
`{ARI, PRI, nir_ratio_930_860}`. Axes/levels (`AXES`, `:28`):
`noise [0,0.05,0.1,0.2]`, `label [0,0.1,0.2,0.3]`, `band_drop [0,0.2,0.4,0.6]`,
`few_data [1.0,0.5,0.25,0.125]`. Deterministic RNG offsets (audit fixed process-salted `hash()`).
R59 finding: robust to spectral noise (PRI never dropped); BROKEN by band-loss that removes the
anchor's own bands (PRI kept only 0.2 at 60% dropout); few-data leaks ~2 spurious "safe" features.

### 6.4 The degradation machinery (`tomato_fl/degrade.py`, `tomato_fl/drift.py`)

- `degrade.py` — TRAIN-only corruption on COPIES: `subsample_balanced(idx, y, frac, rng)`,
  `mask_and_impute_bands` (MCAR cell-level + per-band train-mean impute), `mask_contiguous_bands`
  (structured dead-detector region), `add_spectral_noise` (Gaussian × sigma_frac × per-band train
  std), `flip_labels`. Plus `DegradedDomain`, a minimal duck-typed DataDomain over a pre-degraded
  spectrum so the LLM loop grounds on degraded training data.
- `drift.py` — induced cross-instrument COVARIATE drift (P(x) changes, P(y|x) intact) — the FOIL to
  Tray1's concept shift. `apply_drift(X, wl, rows, gain, tilt, offset, slope, warp_nm)`:
  `reported = interp_{wl←wl+warp_nm}( X·(gain·(1+tilt·(2u−1))) + (offset + slope·(2u−1)) )`.
  Modes: gain (control — mean-norm absorbs it), tilt (shape-distorting), baseline (offset+slope),
  warp (wavelength miscalibration), combined. Prediction (R55): the AUC-sign gate does NOT fire
  (0/100 cells) = the mirror of Tray1; scale-invariant narrow-band indices degrade LESS than
  whole-spectrum B-spline shape code under warp/tilt → "which shift, not how much".

---

## 7. The evolutionary discovery loop and the LLM operator (how features get proposed)

### 7.1 `evolve` (`tomato_fl/discovery/evolve.py`) — LLM-FE / FunSearch style

`DiscoveryConfig(n_islands=4, pop=12, generations=8, elite=4, migrate_every=3,
require_grounded=True, seed=0)`. Island population of typed `program.Program` structures; an operator
(MockOperator by default, or `LLMOperator`) mutates/crosses. **Fitness = `stats.nested_cv_auc`** — a
leakage-clean leave-one-group-out cross-client transfer estimate (1-D model fit inside training
groups only), so the loop rewards features that GENERALISE across sites, not overfit the pool.
Islands + ring migration + de-dup of elite parents by description keep the population off the trivial
greenness ratios. The loop is only the GENERATOR — every survivor is adjudicated afterwards by the
5-stage `NoveltyGate`; fitness never sees the held-out replication cohort.

### 7.2 The typed grammar (`tomato_fl/discovery/program.py`) — row-independent by construction

Node types: `Ratio(a,b)` → R_a/R_b; `NormDiff(a,b)` → (R_a−R_b)/(R_a+R_b); `Continuum(c,lo,hi)` →
continuum-removed depth; `Curvature(lo,c,hi)` → R_lo−2R_c+R_hi (2nd derivative);
`Combine(op∈{ratio,diff,nd}, left, right)`. Simple leaf ops expose a `SpectralIndexSpec` (`to_spec`)
so Stage-3 structural can flag them; curvature/composites return None → judged by numeric tiers
(this is what lets "novel" mean "not a simple enumerable ratio"). `is_row_independent` verifies
`f(X)[i]==f(X[[i]])[0]` on 5 sampled rows.

### 7.3 The real LLM operator (`tomato_fl/discovery/llm_operator.py`)

`LLMOperator(llm, task=..., modality=..., physics=..., avoid_names=...)`. Prompt structure
(`_prompt`, `:171`): task + physics/chromophore block + optional data block (train-only) + "Propose
N feature programs that are GENUINELY NOVEL: must NOT be equivalent to these already-known indices
(<avoid list>), prefer STRUCTURALLY RICH forms (curvature, continuum depth, ratios-of-ratios,
combined sub-programs) over plain 2-band ratios" + the JSON DSL + (if parents) "Current best programs
and their cross-site transfer scores … Improve on them" + "Return ONLY a JSON array of exactly N
program objects, no prose." Parsing is defensive: `_extract_json_array` + `_node` drop
malformed/out-of-range/degenerate nodes; a short batch is topped up by grammar `mutate`/
`random_program` (counted as `fallback`). Every call counted in `operator.stats =
{llm_parsed, fallback, calls}` and `llm.n_calls`. Default task = "distinguish tomato SEEDLINGS with
Bacterial Spot of Tomato (Xanthomonas perforans) from HEALTHY seedlings"; default modality =
"VIS/NIR tomato-seedling leaf reflectance (380-1021 nm)".

Optional data blocks (train-only, leakage-clean per fold):
- `spectral_summary(X, wl, y, groups, n_points=28)` — per-wavelength `d | AUC | cons` discriminability
  profile.
- `class_mean_curves(X, wl, y, n_points=56)` — class-mean self-normalized reflectance SHAPE.

### 7.4 The federated wire contract for discovery (`tomato_fl/discovery/federated.py`, guardrail G5)

Only these leave a client, NEVER raw spectra / per-sample feature values / per-permutation vectors:
per-candidate single-feature AUC (1 scalar), per-candidate within-client permutation p (1 scalar),
per-feature moments `(n, sum, sumsq)`, and a FEATURE-SPACE `(k×k)` Gram `Fc^T Fc` (k features ≪ n).
`assert_wire_safe` enforces nothing is sample-sized and `k < n_samples`.
`holdout_survival(train_reports, holdout, names, alpha=0.05)`: a candidate SURVIVES on the held-out
cohort iff its held-out direction AGREES with the training-majority direction AND its held-out
permutation p clears BH. Failure mode ∈ {"", "inverts_on_holdout", "not_significant"}.

---

## 8. CURRENT HEADLINE NUMBERS

### 8.1 Fixed bars (RESULTS_LOG §0, deterministic) — **the number to beat is 0.738**

| baseline | Tray1 | Tray3 | Tray4 | Tray5 | MEAN | realizable? |
|---|---|---|---|---|---|---|
| **FedAvg full-spectrum logistic** | 0.292 | 0.919 | 0.912 | 0.828 | **0.738** | ✅ fair federated bar |
| pooled tree (depth-3, core feats) | 0.350 | 0.730 | 0.853 | 0.838 | 0.693 | ❌ pooling ceiling `*` |
| pooled logistic (full spectrum) | 0.600 | 0.874 | 0.912 | 0.879 | 0.816 | ❌ pooling ceiling `*` |

No interpretable-loop method has beaten 0.738 on the mean. Dataset: 469 dedup spectra (252 diseased /
217 healthy), 300 bands, 380.3–1020.9 nm; dual folds {Tray1,3,4,5} + healthy-only Tray2.

### 8.2 Flat rule aggregators, cold-LOTO multiseed (RESULTS_LOG §2b, 5 seeds LIVE)

| aggregator | MEAN ± SD | Tray1 | Tray3 | Tray4 | Tray5 |
|---|---|---|---|---|---|
| cluster | 0.544 ± 0.031 | 0.33 | 0.604 | 0.637 | 0.606 |
| hybrid | 0.605 ± 0.049 | 0.233 | 0.84 | 0.673 | 0.673 |
| llm | 0.631 ± 0.045 | 0.233 | 0.823 | 0.798 | 0.669 |
| expel | 0.648 ± 0.034 | 0.365 | 0.703 | 0.826 | 0.699 |

Ordering `llm ≈ expel > hybrid > cluster` — "ExpeL is best" NOT supported (tied within error). All
four robustly trail FedAvg 0.738 (expel mean+2SD ~0.72 < 0.738). Loop's only robust edge = inverted
Tray1 (expel 0.365 via the cross-tray-consistent `PRI` rule). Default live config: seed 0,
fed_mode=mean, 16 examples/client, ≤4 rounds, llama-3.1-8b-instruct clients + gpt-oss-120b aggregator
via NaviGator, concurrency 8.

### 8.3 NEWEST PHASE (discovery/repr/hybrid) — NOT yet in RESULTS_LOG's R1–R68 table

These live in untracked JSONs (RESULTS_LOG.md is git-modified but its R-table still ends at R68).
Head held FIXED = StandardScaler + LogisticRegression (L2). LLM operator = gpt-oss-120b.

**Representation comparison** (`repr_comparison.json`, seed 0; `run_repr_comparison.py`).
LLM-discovered NOVEL features are the WORST representation on both protocols:

| representation | dims | in-fed | cold-LOTO mean | Tray1/Tray3/Tray4/Tray5 (cold) |
|---|---|---|---|---|
| raw | 300 | 0.908 | 0.803 | 0.567 / 0.865 / 0.922 / 0.859 |
| bspline | 10 | 0.936 | **0.862** | 0.792 / 0.757 / 0.961 / 0.939 |
| novel_llm (gate ON) | 14 | 0.688 | 0.604 | 0.292 / 0.640 / 0.716 / 0.768 |

  - `repr_comparison_datagrounded.json` (data block injected): novel_only in-fed 0.773, cold 0.59.
  - `repr_comparison_nogate.json` (gate DISABLED, llm_all): cold 0.616 vs novel_only 0.618 (gate
    removes 0–2 rediscoveries/fold, negligible accuracy effect).
  - FedAvg raw cold baseline reprinted as 0.738 in every file.

**Hybrid classification** (`hybrid_classification.json` seed 2; `_gpt-oss-120b.json` seed 0).
Cold-LOTO, pooled-train L1-logistic (a ceiling vs FedAvg). "known" = the named-index bank, "hybrid"
= known + novel:

| arm | Tray1 | Tray3 | Tray4 | Tray5 | cold MEAN |
|---|---|---|---|---|---|
| known | 0.408 | 0.784 | 0.931 | 0.798 | 0.730 |
| novel_only | 0.417 | 0.468 | 0.873 | 0.828 | 0.646 |
| hybrid | 0.400 | 0.811 | 0.922 | 0.798 | **0.733** |

  → adding LLM-novel features to the known bank gives at most a wash (0.730 → 0.733); novel-only is
  clearly worse. gpt-oss-120b variant: known 0.730 / novel_only 0.617 / hybrid 0.715.

**B-spline integration** (`bspline_integration.json` seed 2): bspline 0.862 → **bspline+novel 0.872**
cold mean (novel_smooth alone 0.601). Marginal lift when appended to the strong B-spline rep.

**Discovery survivorship** (`survival_rate.json`, 3 seeds, `run_survival_rate.py`).
De-duplicated cross-site survival of evolved NOVEL features per held tray:
Tray1 mean **0.083** (min 0, max 0.125) — failure mode `inverts_on_holdout` (15–22 of the novels);
Tray3 0.836, Tray4 1.0, Tray5 1.0. **Normal-tray (excl Tray1) mean survival = 0.945.** Qualitative
split robust across seeds: normal trays replicate; Tray1 fails by concept inversion, not by
spurious-feature prevalence — a THIRD independent confirmation of the Tray1 phenomenon.

**LLM discovery run** (`discovery_llm_gpt-oss-120b.json`): 8 LLM calls, 40 programs parsed, 0
fallback (100% LLM-authored), n_discovered 15, n_novel 15, n_promoted 14. Top fitness ~0.697
(`curv(660,720,780)`); all are structurally-rich curvature/continuum/composite forms.

**Feature-count sweep** (`featcount.json`, R58; 5 seeds): in-fed monotone up (0.767→0.829 for k=1→16);
cold Tray1 BELOW chance at every k (0.258/0.217/0.192/0.192/0.375) → no "less-is-more under shift"
crossing; the wall is feature-count-invariant.

**Flip-Tray1 oracle** (`flip_tray1.json`, R60): flipping ALL Tray1 labels backfires (destroys the 3
universal anchors to repair 4 tray-idiosyncratic inverters) → Tray1 is a **feature-subset inversion,
NOT a global label flip**; the AUC-sign safe set swaps `{ARI,PRI,nir_ratio_930_860}` →
`{CTR2,NDRE,nir_plateau_norm,red_trough_depth}` with zero overlap. First CAUSAL validation of the
transfer gate.

### 8.4 The synthesis takeaway on LLM-discovered features vs baselines

Across every arm of the newest phase, **LLM-discovered novel features do not beat classical
representations on accuracy**: as a standalone representation they are the WORST (repr cold 0.604 <
raw 0.803 < bspline 0.862); appended to a known bank they are a wash (hybrid 0.733 ≈ known 0.730);
appended to B-spline they add ~+0.010 (0.862→0.872). The DEFENSIBLE deliverables are elsewhere: the
5-stage gate cleanly separates rediscoveries from novels (FRR 0.0 on the planted set), and the
survival test is a rigorous cross-site-generalization audit that reproduces the Tray1 wall (0.083 vs
0.945). This is fully consistent with Thesis B (the LLM is representation-bound; value is
interpretability + transfer-safe selection + rigor, not accuracy) and R41–R43 (brute-force ≥ LLM on
feature synthesis; the LLM's data-free biology ranking is the WORST selector).

---

## 9. HARD CONSTRAINTS (docs/10 + CLAUDE.md, enumerated)

1. **`C:\Users\ziyou.tian\Desktop\Tomato Data 2024` is DATA-ONLY / READ-ONLY.** READ the CSVs via
   `load_dataset` only; never write/edit/delete there (no VCS there). All code/docs/outputs live in
   `Tomato Data FL`. `DEFAULT_DATA_DIR` = `data_spectra.py:38`. Milk data:
   `C:\Users\ziyou.tian\Desktop\Milk Near Infared Data`.
2. **NaviGator LLM has a HARD ~$25 per-key budget cap** (separate from TPM/RPM); gpt-oss reasoning
   burns it fast (hit once). Default to the deterministic MOCK for development; spend real API only
   on bounded, intended final runs. LLM discovery runs are deliberately small (2 islands × 6–8 pop ×
   2–3 gens).
3. **`LUMIR-repro/` (sibling Desktop folder) is an UNLICENSED clone** — never commit it into this
   repo, redistribute it, or copy its code. `sandbox.py`/`codegen.py` here are clean-room from
   behavior; `Custom28Domain` reconstructs the 28-D vector natively (not copied).
4. **`00_eda/RESULTS_LOG.md` is the single living results doc** — APPEND every experiment (an
   R-number section + a Run Log row); never overwrite. Persist actual prompts/demos and
   TP/FP/TN/FN confusion metrics in run output.
5. **The leakage invariant:** `_core_matrix` featurizes all of X then splits — safe ONLY because
   featurizers are row-independent. Any new featurizer must pass the `RowIndependent` gate
   (`agent/contracts.py`). (See §1.)
6. **cold-LOTO `Tray1` near chance is EXPECTED** (feature-subset inversion, not global; undetectable
   label-free; reproduced across ≥3 representations, every model/capacity/feature-count/representation
   axis) — do NOT "fix" it. A method claiming to crack Tray1 cold + label-free is almost certainly
   leaking. Legitimate levers: few labels from the new tray (R52 `local_logit` ~0.83@k=5) or
   in-federation (Tray1 seen).
7. **No recurring monitor crons** (the user checks runs by hand). Foreground/detached experiment runs
   are fine; recurring cron/scheduled monitors are not.
8. **Paper drafts are throwaway** — the user rewrites the paper from scratch; route durable findings
   into `RESULTS_LOG` + code, not draft prose.
9. **`Tray2_day5_diseased.csv` is a byte-identical MD5 duplicate of `Tray1_day5_diseased.csv`** —
   dropped by `drop_duplicate_files=True` (default). NEVER disable dedup (leaks Tray1 across splits).
   Post-dedup Tray2 is healthy-only.
10. **Feature order is contractual.** `features.FEATURE_SPECS` order == matrix column order == prompt
    order; append at the END. `_core_matrix`'s `ci = [names.index(n)…]` assumes each subset name
    appears exactly once (why `Custom28Domain` suffixes duplicate names `#k`).
11. **Working interpreter is `.venv-nvflare/` (Python 3.9);** `openai` (for NaviGator) may or may not
    be installed — 0-API experiments always work. `pytest` from repo root, ~333 collected / ~325
    green at last logged run.

### Audit corrections (RESULTS_LOG §17 / R68) that touch numbers
- **R68a:** `hybrid_ensemble.rule_proba` tie-break bug (no-fire rows `[0.5,0.5]` → `argmax`→class 0
  instead of `default_cls`=train-majority=1) INFLATED published PSH cold "transfer-safe rules"
  accuracy. Corrected toward ~0.60 (Tray3 0.676→0.604, Tray4 0.814→0.637, Tray5 0.849→0.606,
  Tray1 0.517→0.500). Match `RuleSet.predict`, not `np.argmax`.
- **R68b:** `clip_saturation` row-dependent leak (see §1.3). All numbers stand; flagged.
- **R68c:** the prompt-optimization track (R12/R13, §10) is backed by `tomato_fl/prompt_opt.py`,
  `RoundConfig.prompt_opt`, `scripts/run_promptopt_matrix.py` — NONE exist in the repo. R12/R13 are
  UNVERIFIABLE; do not build on `RoundConfig.prompt_opt`.
- Also fixed (no number effect): `sandbox.ast_gate` `from numpy import save` I/O-bypass; process-salted
  `hash()` RNG seeds in `run_gate_robustness`/`run_feature_source_ab` made deterministic;
  `black_box_llm` mock was neither feature-correlated nor deterministic as claimed; four docstrings
  mislabelled 70/30 in-fed as "80/20".
- Dead code: `conformal.py::federated_calibrate` coded + unit-tested but NEVER run (the pipeline pools
  the calibration fold); the agent codegen allowlist is "a decision on record, not an enforced gate".

---

## 10. LICENSE terms (where applicable)

- `tomato_fl/expel_core.py:11-12` — "Licensed under the Apache License, Version 2.0 (same as the
  upstream ExpeL repo); see http://www.apache.org/licenses/LICENSE-2.0 . This file is a derivative
  work". Has a byte-identical-behavior guard test.
- `LUMIR-repro/` (sibling folder) — UNLICENSED clone; do not commit/redistribute/copy its code
  (constraint #3). `sandbox.py`/`codegen.py`/`Custom28Domain` here are clean-room / native.
- No top-level `LICENSE` file in the repo root (only `requirements.txt`). Repo:
  https://github.com/TheThingsThat/Tomato-Spectroscopy-FL

---

## 11. Multi-seed practice

- Cold aggregator comparison: `compare_aggregators(..., seeds=(0,1))`; the definitive error bars used
  **5 seeds × 4 aggregators** (`multiseed.json`, 15,360 client + 914 aggregator live calls,
  RESULTS_LOG §2b). Each seed re-randomizes sampling, val splits, ExpeL shuffles, and picks up fresh
  LLM non-determinism.
- 0-API stress tests default to **5 seeds** (`run_gate_robustness.py --seeds 0 1 2 3 4`,
  `run_featcount.py --seeds 0..4`); survival uses **3 seeds** (`run_survival_rate` seeds=(0,1,2));
  conformal/ELM tables use **3 seeds**.
- **Single-seed LLM results are noisy** (movers evaporated under multiseed: R13 prompt-opt, R11↔R7
  expel PRI↔NDRE swing, R3 vs R2). Always multiseed a mover; budget cap makes LLM seeds ≤2–3 a real
  tension. `hash()`-salted seeds were an audited non-determinism bug (R68b) — fixed to deterministic
  offsets (`run_gate_robustness.py` `_AXIS_OFF`).
- Return values in `evaluation.py` are `round(...)`ed to 3–4 dp for logging; recompute from raw
  arrays for a paired significance test.

---

## 12. Datasets — quick facts

- Tomato CSVs are TRANSPOSED (row 0 int index skipped via `header=1`; row 1 header with first col
  `"wavelength"`; rows 2..N one wavelength each; `.T` to get samples×wavelengths). CLASS + TRAY come
  from the FILENAME (`Tray{n}_day5_{class}.csv`), NOT the misleading internal column names (healthy
  files reuse tray7-11 naming). `data_spectra.py` module docstring + `_parse_filename:117`.
- Raw 16-bit intensities (~2404..65535), `SATURATION=65535.0`; NOT 0–1 reflectance → raw magnitude
  does NOT transfer across trays → prefer SCALE-INVARIANT features (ratios, normalized differences,
  red-edge position, continuum depths).
- 30 named VIS/NIR indices (`features.FEATURE_SPECS`, 380–1021 nm, no SWIR). CORE (shown to LLM /
  used by rules) = 10: **PRI, CTR2, nir_ratio_930_860, NDRE, nir_plateau_norm, WBI,
  nir_ratio_950_800, red_trough_depth, ARI, NDWI970** (`features.py:86`).
- Universal transfer-safe anchors (agreed by AUC-sign gate R59, coef-sign R23, ALE R53) =
  **{PRI, ARI, nir_ratio_930_860}**; the inverting family on Tray1 = **{CTR2, NDRE, nir_plateau_norm,
  red_trough_depth}** (red-edge/chlorophyll). PRI is the one anchor no detector ever disputes.
- Per-tray single-feature AUC evidence (RESULTS_LOG §6): CTR2 = 0.17 on Tray1 vs 0.98/0.94/0.85 on
  Tray3/4/5 (inverts); PRI 0.22/0.25/0.17/0.08 (consistent).

---

## 13. Key function signatures / entrypoints (path:line)

- `evaluation._core_matrix(domain)` — `tomato_fl/evaluation.py:28`
- `evaluation.confusion_metrics(pred, y_true, positive=1)` — `evaluation.py:36`
- `evaluation.compare_baselines(domain, seed=0, val_frac=0.3)` — `evaluation.py:88`
- `evaluation.fedavg_logistic_cold_transfer(domain)` — `evaluation.py:106` (MEAN 0.738 bar)
- `evaluation.loto_cold_transfer(domain, base, strategies)` — `evaluation.py:150` (HEADLINE)
- `evaluation.loto_cold_transfer_regime(...)` — `evaluation.py:235`
- `evaluation.loto_personalized_eval(domain, global_ruleset)` — `evaluation.py:272` (ORACLE)
- `federated_eval.aggregate_scalars(vals, weights, mode="mean")` — `federated_eval.py:29`
- `federated_eval.fed_accuracy(ruleset, client_vals, names, mode)` — `federated_eval.py:45`
- `federated_eval.fed_rule_stat(rule, client_vals, names, min_support=5, min_precision=0.5, min_lift=0.05, mode)` — `federated_eval.py:57`
- `federated_nn.FedConfig` — `federated_nn.py:93`; `federated_standardizer` — `:122`; `federated_train` — `:215`
- `aggregator.select_global_insights(insights, client_vals, names, default_cls, k_cap=6, eps=0.005, mode="mean")` — `aggregator.py:374`
- `aggregator.make_aggregator(strategy, seed=0)` — `aggregator.py:360`
- `anchors.consistent_features(dual_train, names, subset, min_margin=0.05, min_agree=None)` — `anchors.py:30`
- `anchors.build_anchor_ruleset(...)` — `anchors.py:54`
- `discovery.gate.NoveltyGate(X, wl, y, groups, alpha=0.05, n_perm=1000, min_replication=None, min_margin=0.05, seed=0)` — `discovery/gate.py:96`; `.evaluate(candidates)` — `:177`
- `discovery.canonicalize.RediscoveryScreen(X, wl, n_random=400, n_pc=1, quantile=0.99, family_step=18.0, family_threshold=0.98, seed=0)` — `canonicalize.py:154`; `.score(col, spec)` — `:257`
- `discovery.stats`: `permutation_pvalue(col,y,groups,n_perm=1000,within_client=True,seed=0)` `:79`; `benjamini_hochberg(pvalues, alpha=0.05)` `:103`; `acat_combine` `:124`; `nested_cv_auc(col,y,groups,min_group_size=4)` `:143`
- `discovery.evolve.evolve(X, wl, y, groups, operator=None, config=None, top_k=20)` — `evolve.py:81`; `DiscoveryConfig` — `:28`
- `discovery.federated.holdout_survival(train_reports, holdout, names, alpha=0.05)` — `federated.py:109`; `assert_wire_safe` — `:63`
- `discovery.llm_operator.LLMOperator` — `llm_operator.py:145`; `.propose(...)` — `:216`
- `data_spectra.load_dataset(data_dir, drop_duplicate_files=True, clip_saturation=False, sort_wavelengths=True)` — `data_spectra.py:141`
- `data_spectra.SpectraDataset.leave_one_tray_out()` — `data_spectra.py:94`
- `spectra_task.SpectraTask.build_prompt/parse` — `spectra_task.py:56/74`
- `spectra_evaluator.SpectraEvaluator.llm_accuracy/rule_accuracy` — `spectra_evaluator.py:38/57`

### Newest-phase drivers
- `scripts/run_gate_acceptance.py` → `00_eda/gate_acceptance.json` (Stage-3 confusion, FRR, adversarial)
- `scripts/run_gate_robustness.py` → `gate_robustness.json` (E2 transfer-gate robustness)
- `scripts/run_featcount.py` → `featcount.json` (E1 feature-count floor/ceiling)
- `scripts/run_survival_rate.py` → `survival_rate.json` (Phase D cross-site survival)
- `scripts/run_flip_tray1.py` → `flip_tray1.json` (R60 oracle label-flip)
- `scripts/run_repr_comparison.py` → `repr_comparison*.json` (raw vs bspline vs novel_llm)
- `scripts/run_discovery_llm.py` → `discovery_llm_*.json` (live LLM-FE search)
- `scripts/run_hybrid_classification.py` → `hybrid_classification*.json` (known vs novel vs hybrid)
- `scripts/run_bspline_integration.py` → `bspline_integration.json` (bspline+novel)

---

## 14. Uncertainties / caveats for the synthesizer

- The discovery/gate/repr/hybrid/survival "Phase A–D" numbers (§8.3) are the CURRENT state but are
  NOT yet folded into RESULTS_LOG's R1–R68 Run Log (that table stops at R68; RESULTS_LOG.md is
  git-modified but the section wasn't updated as of this read). Treat them as the freshest artifacts,
  but note they lack the multi-seed error bars the R1–R68 numbers carry (repr/hybrid are seed-0/2
  single-seed; survival is 3-seed).
- The NVFlare arm (`spectra_task.py`/`spectra_evaluator.py`) is the LLM-classifier-as-prompt path; it
  is skimmed here — the classifier of record for the accuracy tables is classical (logistic / NN /
  ELM / RuleFit), consistent with Thesis B.
- Federated ELM + `train_frac` knob physically live in `agent/predictors.py`/`agent/task.py` (doc 05);
  I described the boundary contract, not the primary source.
- `evaluation.py` returns are rounded 3–4 dp; do not treat as full precision.
