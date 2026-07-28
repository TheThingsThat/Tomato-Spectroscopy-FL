# 10 — Landmines, Constraints & How to Work Here

**One-line:** The non-negotiable rules of this repo — where you may write, how the data is loaded/deduplicated/leaked, which "bugs" are expected physics, and which logged results are stale or unbacked — so a new agent does not silently break a published number or the leakage contract.

**Source files:**
- `tomato_fl/data_spectra.py` — the leakage-safe raw-spectra loader (dedup, saturation, tray-grouped splits, few-shot sampling).
- `tomato_fl/evaluation.py` — the cold-LOTO / in-fed evaluation protocols + the `_core_matrix` feature contract + `confusion_metrics`.
- `00_eda/RESULTS_LOG.md` — the single living results document (conventions, run log R1–R67, and the 2026-07-17 audit §17).
- `00_eda/PREREG_phase7.md` — the physics pre-registration for the 6-task cross-modality claim (what must NOT be reverse-engineered after the fact).
- (referenced, not owned here) `tomato_fl/domain.py`, `tomato_fl/agent/contracts.py` — the `DataDomain` wrappers and the `RowIndependent` gate that enforce the `_core_matrix` invariant.

**Read this when:**
- You are about to write a file, run the LLM, or add a featurizer/domain (steps that can silently break leakage).
- A cold-LOTO number looks "broken" on Tray1 and you are tempted to fix it.
- You are citing a logged result (some are stale/unbacked — check §17 audit first).
- You are wiring a new experiment's output (prompts/demos and confusion metrics are mandatory).

**Related guides** (companion docs in `docs/`, filenames may differ slightly as they are written in parallel):
- `docs/02_EVALUATION_AND_FEDERATION.md` — deep dive on the evaluation protocols this doc only summarizes.
- `docs/0X_DATA_AND_FEATURES.md` — the feature bank (`features.py`, `bspline_features.py`) and `DataDomain` subclasses.
- `docs/0X_AGENT_AND_CONTRACTS.md` — the `agent/contracts.py` gate suite (owns `RowIndependent`, referenced below).

---

## Purpose & role in the project

This subsystem is not a component you call — it is the set of guardrails every other component sits inside. Two files carry hard runtime invariants: `data_spectra.py` (the only sanctioned way raw CSVs enter the project, with MD5 dedup and tray-grouped splits that prevent train/test leakage) and `evaluation.py` (the headline metrics plus `_core_matrix`, which silently assumes each feature row depends only on its own spectrum). Two files carry documentary invariants: `RESULTS_LOG.md` (append-only truth about what has and has not been shown, including which claims the 2026-07-17 audit demoted) and `PREREG_phase7.md` (a pre-registration you must not retro-fit). Getting any of these wrong does not throw an error — it produces a plausible, wrong, publishable number.

---

## Module-by-module

### `tomato_fl/data_spectra.py`

- **What it does:** Loads every `Tray*_*.csv` from the read-only data directory into one deduplicated `SpectraDataset` on a common wavelength grid, and provides the tray-grouped split protocols and a balanced few-shot sampler. It is feature-agnostic — it returns raw 16-bit intensities plus metadata; feature engineering lives elsewhere (`tomato_fl/features.py`, `bspline_features.py`).
- **Data layout it decodes (critical):** each CSV is TRANSPOSED. Row 0 is an integer index header (skipped via `header=1`, `_load_one` line 131); row 1 is the header whose first column is literally `"wavelength"`; rows 2..N are one wavelength per row. A per-sample matrix therefore requires transposing (`vals.T`, line 137-138). CLASS and TRAY come from the FILENAME (`Tray{n}_day5_{class}.csv`), NOT the internal column names — healthy files reuse misleading `tray7-11` column names (module docstring lines 10-12; `_parse_filename` lines 117-124).
- **Key public API:**
  - `SpectraDataset` (dataclass, lines 44-64) — fields `X (n,w) float raw intensities`, `y (n,) int 1=diseased/0=healthy`, `trays (n,) str client key`, `src_file (n,)`, `spec_id (n,)`, `wavelengths (w,) ascending`, `dropped_files list`, `n_saturated int`, `notes list`.
  - `SpectraDataset.n_samples` / `.n_wavelengths` (properties, lines 67-73).
  - `SpectraDataset.class_balance() -> (n_diseased, n_healthy)` (line 75).
  - `SpectraDataset.unique_trays() -> List[str]` sorted (line 78).
  - `SpectraDataset.client_indices() -> Dict[tray, idx_array]` — the natural federated partition (line 81).
  - `SpectraDataset.summary() -> str` (line 85).
  - `SpectraDataset.leave_one_tray_out() -> Iterator[(held_tray, train_idx, test_idx)]` — the headline non-IID protocol; a tray is never split across train/test (line 94).
  - `SpectraDataset.group_kfold(n_splits=None) -> Iterator[(train_idx, test_idx)]` — `sklearn.model_selection.GroupKFold` grouped by tray; defaults to one fold per tray (line 102; lazy sklearn import line 106).
  - `load_dataset(data_dir=DEFAULT_DATA_DIR, drop_duplicate_files=True, clip_saturation=False, sort_wavelengths=True) -> SpectraDataset` (line 141) — the loader.
  - `balanced_sample(indices, y, n, rng) -> np.ndarray` — draws ≈50/50 diseased/healthy without replacement, up to `n`, class-balanced as far as the pool allows; caller supplies its own `np.random.Generator` (line 239).
- **Invariants / gotchas:**
  - `DEFAULT_DATA_DIR` (line 38) is imported from `tomato_fl/paths.py` (env-overridable; currently `/Users/timtian/Desktop/Projects/Data`) and is the READ-ONLY data folder. This module only ever READS it (`glob`, `open(...,"rb")`, `pd.read_csv`). Never add a write path here.
  - **Dedup by MD5 (lines 166-175).** With `drop_duplicate_files=True` (default), byte-identical CSVs are detected by content hash and only the first is kept. This is what drops `Tray2_day5_diseased.csv` (a byte-identical copy of `Tray1_day5_diseased.csv`). Dropped basenames land in `dropped_files`. **Never disable dedup** — the duplicate would leak Tray1's diseased rows into Tray2 and across splits.
  - After dedup, Tray2 retains only `Tray2_day5_healthy.csv` → Tray2 is a **single-class (healthy-only) client**, used only as a descriptor reference, never a dual-class fold. Dual-class folds are Tray1/Tray3/Tray4/Tray5.
  - `SATURATION = 65535.0` (line 40) is the 16-bit sensor ceiling; raw values are intensities in ~2404..65535, NOT 0-1 reflectance. `n_saturated` counts cells `>= SATURATION` (line 223).
  - **`clip_saturation` is a leak (lines 152-160, 224-226).** When True it winsorizes each band's top 0.5% down to that band's 99.5th percentile computed over ALL rows (`np.percentile(X, 99.5, axis=0)`), BEFORE the train/test split — so a train row's clipped value depends on the held-out test tray. The docstring is explicit: on the real data it moves 899 cells (only 4 truly at the ceiling), i.e. it reshapes real signal, and it sits UPSTREAM of `_core_matrix` where the contract suite never looks. Impact is small (max ~0.19 relative on 0.64% of cells, largely cancelled by band ratios) so numbers were NOT re-run; it is flagged, not fixed. See §17/R68b below and the `clip_saturation` default note under Gotchas.
  - **The loader's own default is `clip_saturation=False` (line 144), but every `DataDomain` wrapper defaults it to `True`** (`domain.py` `TomatoSpectraDomain.__init__` line 38, and all subclasses; `baselines.py:67` also passes `True`). Since the live pipeline enters through a domain, the **effective default in practice is clipping ON**. Do not "reconcile" these two defaults blindly — the audit (R68b) deliberately left them.
  - Common wavelength grid: if all files share an identical grid (the real case), no resampling; otherwise it intersects rounded grids and `np.interp`-interpolates each row (lines 186-209). `sort_wavelengths=True` sorts ascending.
  - `_parse_filename` capitalizes to `TrayN` (line 122) and maps `diseased->1`, else `0` (line 123). It `raise`s on an unparseable filename.
  - `balanced_sample` returns UP TO `n` indices, shuffled; it only backfills the positive count if positives are short (lines 254-255) — do not assume it returns exactly `n` or an exact 50/50 split when a class pool is small.
- **Depends on / used by:** stdlib (`glob`, `hashlib`, `os`, `re`), `numpy`; lazy `pandas` (`_load_one`) and lazy `sklearn` (`group_kfold`). Used by `tomato_fl/domain.py` (every domain calls `load_dataset`), `tomato_fl/baselines.py`, and scripts (`make_spectrum_figure.py`, `phase2_aggregation.py`, `run_bspline.py`, ...). `balanced_sample` is used by `round_loop.py`, `fewshot_demos.py`, and `run_fewshot_curve.py`.

### `tomato_fl/evaluation.py`

- **What it does:** Implements the evaluation protocols for the insight-refinement loop and its baselines: cold leave-one-tray-out (the headline), in-fed comparisons, the regime-conditional arm, an oracle personalization upper bound, a fair federated logistic baseline, and a conformal bridge. It also owns `_core_matrix` (the feature-extraction contract every eval path shares) and `confusion_metrics`.
- **Key public API:**
  - `_core_matrix(domain) -> (F, names, subset, Fc, y, groups, ci)` (line 28) — loads the domain, computes the full feature matrix `F`/`names`, then slices the `feature_subset()` columns into `Fc` with column indices `ci`. This 7-tuple is the shared contract; `agent/task.py:219` has a deliberate twin returning the SAME shape.
  - `confusion_metrics(pred, y_true, positive=1) -> dict` (line 36) — returns `tp/fp/tn/fn/n` ints plus `recall` (sensitivity), `specificity`, `precision`, `accuracy` (rounded, `None` when denominator 0). Derived FROM the predictions so it is consistent with any accuracy on the same predictions. Semantics: `FN` = missed disease, `FP` = false alarm; positive=1=diseased.
  - `compare_aggregators(domain, base, strategies=("cluster","hybrid","llm","expel"), seeds=(0,1)) -> List[dict]` (line 57) — each strategy's mean/std val acc, mean K, mean aggregator calls over seeds.
  - `pareto_size_vs_accuracy(insights, F_val, y_val, names, ks=range(1,9)) -> List[dict]` (line 73) — top-k insights (ranked by count then grounded_acc) vs held-out accuracy ("more is not better").
  - `compare_baselines(domain, seed=0, val_frac=0.3) -> dict` (line 88) — no-LLM depth-3 tree oracle on core features vs raw-spectra logistic, on a validation fold from `_build_validation_fold`.
  - `fedavg_logistic_cold_transfer(domain) -> dict` (line 106) — the FAIR privacy-respecting federated baseline (the number to beat, MEAN 0.738). Federated standardization via law-of-total-variance (lines 129-132), per-client logistic on globally-standardized spectra, FedAvg-averaged WEIGHTS (never pools raw rows), applied cold to each dual-class held tray; returns per-tray acc + `MEAN`.
  - `loto_cold_transfer(domain, base, strategies=(...)) -> dict` (line 150) — the HEADLINE metric: derive insights from the OTHER trays only, apply COLD to the held tray; returns `{"aggregators": {...}, "baselines": {...}, "trays": dual}`.
  - `apply_regime_conditional(res, Fc_te, *, return_telemetry=False)` (line 191) — cold routing for the regime arm: compute the held tray's label-free descriptor, match nearest training regime, return that branch's rules + cross-tray anchors as a `RuleSet` (+ optional telemetry). **No novelty gate** (removed; see docstring lines 194-196 and §3b).
  - `conformal_evaluate(*, ruleset=..., subset=..., client_vals=..., Fc_te=..., logistic=..., X_cal=..., y_cal=..., X_te=..., y_te=..., alpha=0.1, mondrian=True) -> dict` (line 208) — thin bridge to `tomato_fl.conformal`; pass EITHER the rule base OR the probabilistic base. `y_te` optional (coverage/selective-acc only when the test tray is labeled).
  - `loto_cold_transfer_regime(domain, base, strategies=(...), also_flat=True) -> dict` (line 235) — regime arm of the headline, with the flat loop on the same folds for ablation + per-fold telemetry.
  - `loto_personalized_eval(domain, global_ruleset) -> dict` (line 272) — ORACLE UPPER BOUND, NOT a real metric: assumes labels from the new tray; global vs local vs personalized per held tray.
- **Invariants / gotchas:**
  - `_core_matrix` computes `ci = [names.index(n) for n in subset]` (line 32) — it **assumes every `feature_subset()` name exists exactly once in `names`**. Duplicate names break the 1:1 lookup; this is why `Custom28Domain` suffixes duplicate names `#k` (`domain.py` line 269). A new domain that emits duplicate names will silently mis-map columns.
  - `_core_matrix` **silently assumes row independence**: `F, names = domain.compute_features(X, meta)` is treated as if `F[i]` depends only on `X[i]`. Nothing inside `_core_matrix` verifies this. Any batch-coupled featurizer (SNV over the batch, percentile clipping, batch normalization) violates it and can leak the held-out tray into training rows. Enforce it with the `RowIndependent` gate before wiring a featurizer (see contracts note below).
  - Multiple functions recompute `client_indices = {g: where(groups==g)}` and `dual = [t for t,idx in ... if len(set(y[idx]))==2]` (e.g. lines 90, 120-121, 162-163). "dual" = dual-class trays only; single-class Tray2 is excluded from every fold set by construction.
  - `default = 1 if (y[tr]==1).mean() >= 0.5 else 0` (e.g. line 172) — the ELSE/no-fire class for rule sets is the train-majority. This is the exact behavior a rule set's own `predict` uses; a tie-break that instead argmaxes `[0.5,0.5]` to class 0 is the R68a bug (see §17). Match `RuleSet.predict`, not `np.argmax`.
  - `fedavg_logistic_cold_transfer` skips single-class clients when fitting (line 137) and weights the average by client size. It shares only `(count, mean, var)` and coefficients — never raw rows. Do not "simplify" it into a pooled fit; pooling makes it an unrealizable ceiling (marked `*` in the log).
  - `loto_personalized_eval` and `compare_baselines` peek at held-tray / validation labels — they are diagnostics/oracles, not deployable metrics. The deliverable metric is `loto_cold_transfer`.
- **Depends on / used by:** imports `numpy`, `sklearn` (LogisticRegression, accuracy_score, pipeline, StandardScaler); `tomato_fl.features` (as `featmod`), `domain.DataDomain`, `regime.compute_regime_descriptor`, `rules.{RuleSet, fit_rule_oracle}`, `round_loop.{RoundConfig, run_insight_refinement, _build_validation_fold}`, `server_semantic.personalize`, and (lazily) `tomato_fl.conformal`. Consumed by scripts (`run_hybrid.py`, `run_multiseed.py`, `run_conformal.py`, `run_live_experiment.py`, `run_unified_benchmark.py`, `run_cross_tray_matrix.py`, `run_random_partition.py`, ...) and tests (`test_regime.py`, `test_hybrid.py`, `test_conformal.py`, `test_task.py`). **CORRECTED — the previously listed consumers were all wrong:** `round_loop.py` is a *dependency* of evaluation (evaluation imports `RoundConfig`/`run_insight_refinement`/`_build_validation_fold` from it), NOT a consumer; `domain.py` only names `evaluation.fedavg_logistic_cold_transfer` inside docstrings (`domain.py:94, 272`) and does not import it; there is **no `federated_nn.py`** in the repo; and `run_bspline.py` imports `data_spectra`, not `evaluation`. Separately, `confusion_metrics` is imported by many scripts (`run_allengines_fed.py`, `run_drift.py`, `run_featcount.py`, `run_milk*.py`, ...) to satisfy the "always store confusion metrics" rule.

### `00_eda/RESULTS_LOG.md`

- **What it does:** The single living results document. §0 conventions; §1 test suite; §2 flat aggregators; §3 regime layer; §4 anchors; §5 bugs; §6 scientific findings; §7 open questions; §8 in-federation (Arnab) reproduction; §9 append-only Run Log (R1–R67); §10 prompt-opt track; §11–16 phase detail tables; §17 the 2026-07-17 codebase audit.
- **Key facts an implementer must not contradict:**
  - **The number to beat is MEAN cold-LOTO 0.738** = FedAvg full-spectrum logistic (line 34-38). No interpretable-loop method has beaten it on the mean; the loop's defensible value is interpretability + Tray1 robustness, not raw accuracy (§6.4).
  - Headline metric = COLD LOTO over dual-class trays {Tray1, Tray3, Tray4, Tray5}; Tray2 is healthy-only, descriptor reference only (§0). Within-tray / personalization are oracle upper bounds, not the metric.
  - Default live config: seed 0, `fed_mode=mean`, 16 examples/client, ≤4 rounds, llama-3.1-8b-instruct clients + gpt-oss-120b aggregator via NaviGator, concurrency 8 (§0).
  - Tray1 is a CONCEPT (label-inversion) shift, not covariate — its class→feature direction flips (§6.2 per-tray AUC table; CTR2 0.17 on Tray1 vs 0.85-0.98 elsewhere). A label-free descriptor sees P(x) not P(y|x), so it **cannot** detect Tray1 cold (§6.3). Tray1 near chance cold is EXPECTED, reproduced across 3+ representations and every model/capacity/feature-count/representation axis tried.
  - Only rules + scalar scores (+ the ~44-number regime descriptor) cross the wire; any baseline that pools raw spectra is an unrealizable ceiling (marked `*`).
- **Invariants / gotchas (documentary):**
  - **Append, don't overwrite** (header line 4). New experiments get a §-section entry AND a Run Log (§9) row.
  - **Always persist prompts/demos and TP/FP/TN/FN + recall/specificity/precision** in run output (memory + `confusion_metrics`; `RoundConfig.capture_prompts` is the prompt sidecar, added in R27).
  - **Stale/superseded claims exist and are labeled** — do not cite a number without checking whether a later row or §17 demoted it. See "Open questions / dead-code" below for the concrete list.
- **Depends on / used by:** documentation only; the durable home for findings (paper drafts are throwaway — route findings here + into code, not into `paper/`).

### `00_eda/PREREG_phase7.md`

- **What it does:** Pre-registers, BEFORE running Phase-7, the claim that "one unchanged pipeline spans 6 tasks on 2 modalities, and the accuracy spread is a fact about CHEMISTRY, not engineering." It fixes the physically-predicted ordering and the falsifiers in advance.
- **Key content:**
  - Predicted in-fed ordering: **Fat > Prot > Lact > {Urea, SCC}** on NIR 960–1690 nm, with per-target physical justification (Fat = C–H overtones ~1210/1400 nm → 0.90–1.00; Urea's strong band ~2050 nm is OUTSIDE the window + trace concentration → 0.55–0.70; SCC has NO molecular band at any wavelength → 0.55–0.70; tomato bacterial spot ~0.90 in-fed / ~0.83 cold).
  - Pre-registered predictions: Fat−SCC ≥ 0.20; Urea and SCC both ≤ 0.70 for DIFFERENT reasons; every task's bank passes the contract suite; every task cold-LOTO ≤ in-fed (shift is the wall); all five milk targets median-binarised so 0.5 = chance.
  - Explicit refuters: numbers cluster (spread < 0.10); SCC ≈ Fat; Urea > Prot.
- **Invariants / gotchas:** This is a PRE-registration — its predictions are dated and must not be edited to match results after the fact. R67 (§16) records the actual outcome against it; reconcile there, do not rewrite the prereg.
- **Depends on / used by:** referenced by RESULTS_LOG §16 (R67). Documentation only.

---

## Data structures & contracts

- **`SpectraDataset`** (`data_spectra.py:44`): fields `X, y, trays, src_file, spec_id, wavelengths, dropped_files, n_saturated, notes`. `X` is raw 16-bit intensity, `y∈{0,1}`, `trays∈{"Tray1".."Tray5"}`.
- **`_core_matrix` 7-tuple** (`evaluation.py:28`): `(F, names, subset, Fc, y, groups, ci)` — `F` full feature matrix, `names` its column names, `subset` = `domain.feature_subset()`, `Fc = F[:, ci]`, `ci` = column indices of `subset` in `names`. Any new eval path or agent twin MUST return this exact shape (see `agent/task.py:219`).
- **`DataDomain` interface** (`domain.py:21-32`, referenced): `load() -> (X, y, groups, meta)`, `compute_features(X, meta) -> (F, names)`, `feature_subset() -> List[str]`, `class_names() -> {int:str}`. `_core_matrix` and every baseline depend on this contract.
- **`confusion_metrics` dict** (`evaluation.py:36`): `{tp, fp, tn, fn, n, recall, specificity, precision, accuracy}` — the mandatory confusion record for every run's output.
- **Insight/`RoundResult` fields evaluation reads** (from `round_loop`, referenced): `res.best_acc`, `res.best_selected`, `res.aggregator_calls`, `res.subset`, `res.matcher`, `res.branches`, `res.anchors.rules`, `res.default_cls`, `res.robust_descriptor`. A new aggregator/result type must expose these for the regime + cold-transfer functions to work.

---

## How it connects to the rest of the system

- Raw data enters ONLY through `data_spectra.load_dataset`, wrapped by a `DataDomain` (`domain.py`). Every domain calls `load_dataset(clip_saturation=True)` by default.
- `evaluation._core_matrix(domain)` is the funnel every metric shares: `domain.load()` → `domain.compute_features(X, meta)` → subset-slice. The row-independence assumption lives exactly at the `compute_features` call.
- The loop itself is `round_loop.run_insight_refinement(domain, cfg, include_groups=...)`; evaluation calls it per held-out tray and scores the returned `RuleSet` cold on `Fc[te]`. Boundary function from `round_loop` that evaluation imports directly: `_build_validation_fold` (`evaluation.py:24`). `_build_per_client_val` is NOT imported — it is only named in the `conformal_evaluate` docstring as the source of the caller-supplied `client_vals`.
- The federated privacy line is enforced in `fedavg_logistic_cold_transfer` (shares stats + weights, never rows) and by the "rules + scalar scores only" convention; `conformal_evaluate` bridges to `tomato_fl.conformal`.
- The `RowIndependent` gate (`agent/contracts.py:344`) is the machine-checkable guard for the `_core_matrix` assumption. `contracts.py:12-20` names it "THE LOAD-BEARING INVARIANT" and marks it MANDATORY for `kind="feature"` (wired in `default_suite`, `contracts.py:722-723`). Batch-fitting transforms (MSC/EMSC/OSC, PCA/PLS scores, band-wise standardisation, Fisher band selection) are, under this module's definition, **predictors not features**, and are routed to the `kind="predictor"` gate set (`default_suite`, `contracts.py:736-738`), which drops `RowIndependent` — the train/test split is then structural via `fit_predict(X_train, y_train, X_test)`. NOTE the `kind="preprocess"` branch (`contracts.py:726-735`) deliberately KEEPS `RowIndependent`; its comment is what explains why batch-fitting NIR preprocessors are pushed to `kind="predictor"` rather than left ungated.

---

## Gotchas & landmines specific to this subsystem

Each rule below is stated as **rule → why → how to comply**.

0. **⚠️ THE VENDORED SDAAP CORPUS IS ABSENT ON THIS MACHINE.** → `tomato_fl/sdaap/data/*.csv` and `*.xlsx` are **gitignored** (third-party data, re-fetchable), so they did not survive the zip-export migration. `corpus.load_corpus()` raises `FileNotFoundError` and takes ~18 files with it, including `run_sdaap_bootstrap`, `run_ab_multiseed`, `run_feature_source_ab`, `run_rulefit`, `run_showwork_eval`, `milk_index_proposer` and `discovery/canonicalize`. Discovered 2026-07-28 when B9 died on it. → **Two ways round it.** (a) Re-vendor: `python scripts/fetch_sdaap.py` (downloads the 4461-paper labelled corpus from the SDAAP GitHub repo — an external fetch, so decide deliberately). (b) Use a CACHED bank and skip retrieval: `00_eda/milk_sdaap_bank.json` holds pre-retrieved `Fat` and `SCC` feature sets, which is why `run_milk_discovery.py ... sdaap` works while `... sdaap fresh` does not. Prefer (b) when the experiment does not need fresh retrieval.


1. **`/Users/timtian/Desktop/Projects/Data` is DATA-ONLY.** → It is the source of truth for the raw CSVs; a stray write corrupts every downstream number and there is no VCS there. → READ its CSVs (via `load_dataset`) only. All code, docs, and outputs go under this repo. `DEFAULT_DATA_DIR` (`data_spectra.py:38`) re-exports it from `tomato_fl/paths.py` — the single source of truth, env-overridable via `TOMATO_DATA_ROOT`/`TOMATO_DATA_DIR`/`MILK_CSV`. Never hardcode a data path, and never add a write path keyed to it. Note both datasets now share this one folder, so tomato globs must be `Tray*.csv`.

2. **NaviGator has NO dollar budget cap.** → Every prior version of this doc set asserted a "HARD ~$25 per-key cap," and it is **false** — the user corrected it on 2026-07-27, saying the cap is effectively unlimited. That false constraint had teeth: it is the sole stated reason `docs/09` capped LLM seeds at 2–3, on the same page establishing that single-seed LLM results are noise, so it was suppressing the very replication the findings demand. → Do not refuse or downscale a run to protect a budget. **Still default to the mock (`mock=True` / `black_box_llm` stub) for development and plumbing tests** — it is deterministic, instant, and offline — but for those reasons, not cost.

   *Two honest caveats.* The user hedged ("as far as I know"), so confirm before a genuinely enormous spend. And **TPM/RPM rate limits are a separate mechanism that may still apply** — this doc previously claimed the cap "was hit once," citing a prior-session memory (`navigator-budget-cap`) that no longer exists; whatever was hit then was most likely a rate limit, not a dollar ceiling.

3. **`LUMIR-repro` is an UNLICENSED clone in a SEPARATE folder.** → It has no license; committing or copying it into this repo is a redistribution violation. → Never read from, copy, or reproduce its code here. When a file in THIS repo mentions LUMIR (e.g. `Custom28Domain` reconstructs a 28-D vector "natively", `domain.py:260`), describe only what THIS repo does; the reconstruction is native (`features.compute_feature_matrix` + two ported closed forms), not copied.

4. **`Tray2_day5_diseased.csv` is a BYTE-IDENTICAL duplicate of `Tray1_day5_diseased.csv`.** → It is Tray1's diseased rows under a Tray2 name; keeping it double-counts Tray1 and leaks across splits. → It is dropped by MD5 content hash with `drop_duplicate_files=True` (default; `data_spectra.py:166-175`). Never disable dedup. Consequence: post-dedup Tray2 is healthy-only and is never a dual-class fold.

5. **`clip_saturation` is a small, row-DEPENDENT leak upstream of `_core_matrix`.** → It winsorizes per-band using a percentile over ALL rows before splitting, so a train row's value depends on the held-out tray (`data_spectra.py:152-160, 224-226`; audit R68b). The contract suite never looks upstream of `_core_matrix`, so it will not catch this. → Know it exists; impact is small (largely cancelled by band ratios) and was deliberately left, so DO NOT "fix" it and silently re-number published results. Note the two defaults: loader default `False` (line 144) but every `DataDomain` default `True` — the live path clips.

6. **The row-independence invariant behind `_core_matrix` must hold for any new featurizer.** → `_core_matrix` treats `compute_features(X)[i]` as a function of `X[i]` alone; a batch-coupled featurizer leaks the test set into training rows and nothing in `_core_matrix` checks it (`agent/contracts.py:12-20, 345`). → Gate any new `kind="feature"` featurizer with `RowIndependent` (verifies `f(X)[i] == f(X[[i]])[0]`). If it legitimately needs the batch (MSC/EMSC/SNV), register it as `kind="predictor"` (whose gate set drops `RowIndependent`), not as a feature, and understand you are opting out of the leak guarantee.

7. **Cold-LOTO Tray1 near chance is EXPECTED, not a bug.** → Tray1 is concept-inverted (P(y|x) flips); it is undetectable label-free when held out, and has been reproduced across representations, model capacities, feature counts, and both LLM and classical heads (§6, R21/R22/R24/R45/R58). → Do not "fix" a ~chance cold Tray1. A method that claims to crack it cold, label-free, is almost certainly leaking. The legitimate levers are few labels from the new tray (R52 `local_logit` ~0.83@k=5) or in-federation (Tray1 seen).

8. **`TomatoBSplineDomain` and `Custom28Domain` `compute_features` IGNORE their `X` argument — latent landmine.** → Both precompute the feature matrix from `self.ds.X` in `__init__` and return it verbatim: `TomatoBSplineDomain.compute_features` returns `self._C` (`domain.py:116-118`), `Custom28Domain.compute_features` returns `self._F` (`domain.py:324-325`); their `load()` returns that same precomputed matrix AS `X`. → This is consistent inside `_core_matrix` (where `X == self._C/_F`), but any code that DEGRADES or PERTURBS `X` and re-calls `compute_features(X_perturbed, meta)` will silently get the ORIGINAL clean features. Degradation/drift experiments (`degrade.py`, `drift.py`) must not assume these two domains re-featurize; verify the perturbation actually flows through, or use a domain whose `compute_features` recomputes from `X` (e.g. `TomatoSpectraDomain`, `FeatureSourceDomain`, `SDAAPDomain`).

9. **Do NOT create recurring monitor crons.** → The user checks runs by hand (memory: `no-cron-monitoring`). → Experiment runs themselves are fine (foreground or detached), but do not stand up recurring cron/scheduled-task monitors.

10. **Paper drafts are throwaway.** → The user will rewrite the whole paper from scratch (memory: `paper-drafts-throwaway`); polishing `paper/` prose is wasted and can propagate stale claims. → Route durable findings into `RESULTS_LOG.md` (a §-section + a Run Log row) and into code, never into draft prose. §11 already lists the stale claims the drafts still carry so the rewrite does not inherit them.

11. **Always persist prompts/demos and confusion metrics in run output.** → Reconstruction after the fact is error-prone and lossy (memory: `save-experiment-prompts`, `save-confusion-metrics`). → Emit the actual client/aggregator prompts + demos (via `RoundConfig.capture_prompts`) and the full `confusion_metrics(...)` dict (TP/FP/TN/FN + recall/specificity/precision) per cell in every run's JSON.

---

## Open questions / TODO / dead-code observed

Verified against the code and the §17 audit (2026-07-17). Cite these when deciding whether a logged number is trustworthy:

- **R68c — prompt-optimization track is UNBACKED (`RESULTS_LOG.md:1021-1025`).** §10 and Run-Log rows R12–R13 describe a prompt-opt experiment as "IMPLEMENTED + LIVE-EVALUATED" backed by `tomato_fl/prompt_opt.py`, `RoundConfig.prompt_opt`, and `scripts/run_promptopt_matrix.py`. I confirmed **none of these exist** in the repo (no `tomato_fl/prompt_opt.py`, no `scripts/run_promptopt_matrix.py`, no `prompt_opt` reference in `round_loop.py`). Treat R12–R13 as unverifiable until the code is restored or the rows are marked as such. Do not build on `RoundConfig.prompt_opt`.

- **R68a — a published PSH cold number was inflated by a tie-break bug (`RESULTS_LOG.md:984-1002`).** `hybrid_ensemble.rule_proba` returned `[0.5,0.5]` for no-fire rows and `np.argmax` sent them to class 0, instead of the rule set's `default_cls` (train-majority=1). Fixed. Corrected cold transfer-safe-rule accuracies drop to ~0.60 (Tray3 0.676→0.604, Tray4 0.814→0.637, Tray5 0.849→0.606, Tray1 0.517→0.500). Any `safe_rules_acc` / PSH-cold-"general" figure predating the fix (parts of §8 and the Run Log) is inflated and should be regenerated.

- **`conformal.py::federated_calibrate` is dead code in the pipeline (`RESULTS_LOG.md:681`, and R54 line 446: "`federated_calibrate` unit-tested-only, never run").** It is coded and unit-tested but NEVER run — `run_conformal.py` pools the calibration fold. Reported conformal numbers use the pooled path; don't cite `federated_calibrate` as exercised.

- **Stale draft claims captured in §11 (`RESULTS_LOG.md:676-681`). NOTE: the drafts they refer to have since been DELETED** (`paper/intro_methods_draft.md`, `paper/DRAFT_conformal_hybrid_section.md`, `Report 7-13.md` — all confirmed absent 2026-07-27; the conformal draft survives only as `00_eda/DRAFT_conformal_hybrid_section.md`). Originally recorded as *intentionally not edited*: (a) `paper/intro_methods_draft.md` H1 "SDAAP 0.766 vs 0.773 (recovers hand-picked)" predates the R27 parse fix — corrected: static-PRI BEATS SDAAP on tomato (in-fed 0.812 vs 0.676; cold 0.749 vs 0.520); SDAAP helps only on milk fat (R44). (b) `paper/DRAFT_conformal_hybrid_section.md` §6 conformal numbers are stale R24-protocol; standardize on `conformal_full.json` (R54). (c) `Report 7-13.md` still asserts the stale few-label 0.785 — corrected figure is R52 (`local_logit` ~0.83@k=5; the 0.785 PSH anchor decayed 0.785→0.724→0.687).

- **Also fixed in the audit, no effect on logged numbers (`RESULTS_LOG.md:1012-1019`):** `sandbox.ast_gate` `from numpy import save` I/O-bypass closed; process-salted `hash()` RNG seeds in `run_gate_robustness`/`run_feature_source_ab` made deterministic; the `black_box_llm` mock was neither feature-correlated nor deterministic as claimed; four docstrings mislabelled the 70/30 in-fed split as "80/20"; `run_robustness` "four axes" (really five); `run_arnab_protocol` "8-dim" (really 10); two vacuous `test_pairwise_features` assertions made discriminative.

## Uncertainties

- The `clip_saturation` default discrepancy (loader `False` vs domain `True`) is real and confirmed in code; the audit R68b phrases it as "default True" because the live entry point is a `DataDomain`. I did not find a code path that loads via the bare `load_dataset` default in production, but `baselines.py:67` explicitly passes `True` — so I state the effective default is clipping ON, while flagging that a direct `load_dataset()` call (rare) would NOT clip. An implementer relying on either behavior should pass `clip_saturation` explicitly.
- `RowIndependent` and the `_core_matrix` invariant live in `agent/contracts.py`, which is another subsystem's guide; I described only the boundary contract as it touches `data_spectra`/`evaluation`. Consult the agent/contracts guide for the gate's exact tolerance parameters and the full gate-set assignment.
- Line numbers cited are from the file states read on 2026-07-17 (`data_spectra.py` 259 lines, `evaluation.py` 292 lines, `domain.py` as of the read); if these files are edited, re-anchor by symbol name rather than line.
