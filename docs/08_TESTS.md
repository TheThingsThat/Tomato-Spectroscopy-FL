# 08 — Tests

**One-line:** The `tests/` suite is the project's executable specification — ~333 deterministic, zero-network pytest checks that pin every subsystem's contract (leakage rules, band-math conventions, federated-exactness, sandbox containment) and, crucially, encode the *regressions* that past audits found, so a new agent can refactor without silently re-breaking them.

**Source files:** (all under `tests/`, at the repo root)
- `tests/test_pipeline.py` — Phase 0/1 foundation: dataset dedup, tray splits, feature determinism, rule oracle, aggregation, rule embedding/semantic aggregation
- `tests/test_conformal.py` — split-conformal layer (coverage, Mondrian, federated calibrate, inversion collapse)
- `tests/test_random_partition.py` — `RandomPartitionDomain` control
- `tests/test_federated_nn.py` — iterative FedAvg/FedProx/FedOpt torch trainer
- `tests/test_rule_verification.py` — coefficient-sign rule verification
- `tests/test_show_work.py` — SHOW-YOUR-WORK client prompt + multi-block parsers
- `tests/test_drift.py` — induced covariate-drift model
- `tests/test_degrade.py` — training-data degradation utilities
- `tests/test_ale.py` — Accumulated Local Effects
- `tests/test_bspline.py` — B-spline functional representation
- `tests/test_pairwise_features.py` — brute-force pairwise index constructor **(load-bearing: discriminative-power)**
- `tests/test_regime.py` — regime-conditional layer + `consistent_features` inverter drop
- `tests/test_insight_loop.py` — insight-refinement architecture (all six strategies, mock)
- `tests/test_sdaap.py` — SDAAP central-server bootstrap (RAG, index bridge, transfer gate)
- `tests/test_rulefit.py` — federated RuleFit head
- `tests/test_milk_index_rulefit.py` — LLM-proposed milk composite indices → RuleFit
- `tests/test_featsrc.py` — modular feature-source A/B (indices|bspline|both) + `confusion_metrics`
- `tests/test_hybrid.py` — Parameter-Space Hybrid (PSH) **(load-bearing: `rule_proba` argmax == ruleset)**
- `tests/test_sandbox.py` — codegen jail **(load-bearing: from-import denylist, execution-path timeout)**
- `tests/test_contracts.py` — contract oracle (NoLabelLeak, RowIndependent, ...)
- `tests/test_codegen.py` — contract-verified codegen loop (scripted `chat`)
- `tests/test_predictors.py` — predictor slot + federated ELM exactness
- `tests/test_spec.py` — merged band-math evaluator PORT-LOCKS
- `tests/test_registry.py` — grid→bank resolution + Phase-7 `run_agent` entrypoint
- `tests/test_task.py` — `SpectralTask`/`EvalProtocol`/`DomainBank` bit-identity adapter

**Read this when:**
- You are about to modify any `tomato_fl/` module and need to know what behaviour is contractually frozen.
- A test failed and you need to understand *why the assertion exists* (most tests carry a docstring naming the exact defect they guard).
- You want to run the suite, know the expected pass count, or understand why some tests skip.
- You are adding a new subsystem and want the house style for a zero-API, deterministic regression test.

**Related guides** (companion `docs/` set — reference the source modules if a guide is absent):
- Evaluation & federation core: `tomato_fl/evaluation.py`, `tomato_fl/federated_eval.py`, `tomato_fl/federated_nn.py` — the `_core_matrix` contract these tests assume.
- Agent package: `tomato_fl/agent/` (`contracts.py`, `sandbox.py`, `codegen.py`, `predictors.py`, `spec.py`, `registry.py`, `task.py`) — Phase R61–R67, most heavily tested subsystem.
- Domains & features: `tomato_fl/domain.py`, `tomato_fl/features.py`, `tomato_fl/bspline_features.py`, `tomato_fl/milk_features.py`.

---

## Purpose & role in the project

`tests/` is the single source of truth for *what the code is allowed to do*. Unlike a normal test suite that mostly checks happy paths, this one is written **defensively around discovered bugs**: nearly every test docstring names a concrete predecessor defect or audit finding and pins the fix so it cannot regress (see the R-numbers and "an audit found ..." docstrings throughout). Two properties are load-bearing for the whole research programme:

1. **Zero external cost.** No test makes a network or LLM/API call. Every LLM interaction is either fully absent (pure numeric tests) or *stubbed* — either the round-loop `mock=True` flag (which asserts `aggregator_calls == 0`) or an injected fake client/`chat` object whose `.complete()`/`chat()` returns scripted text. The suite is therefore runnable arbitrarily often, offline and for $0. (An earlier version of this doc justified that by a "hard ~$25 NaviGator budget cap" — that cap does not exist; determinism and offline-runnability are the real reasons.)
2. **Determinism.** Fixed seeds, fixed bases, `liblinear`/lstsq solvers, and permutation-invariant summaries mean the same inputs give byte-identical outputs, so regressions show up as hard assertion failures rather than flaky noise.

The suite doubles as documentation: the fastest way to learn a module's real (as opposed to intended) semantics is to read its test file's docstrings.

---

## How to run the suite

There is **no** `pytest.ini`, `pyproject.toml`, `setup.cfg`, `tox.ini`, or `conftest.py` at the repo root or in `tests/` (the old Windows `.venv-nvflare/` is gone; the venv is now `.venv/`, Python 3.14). Discovery is therefore pytest's default, and `sys.path` wiring is manual (see gotchas). Run from the **repo root**:

```
.venv/bin/python -m pytest                 # whole suite
.venv/bin/python -m pytest tests/test_hybrid.py -q          # one file
.venv/bin/python -m pytest tests/test_sandbox.py -k timeout # one test
```

Use `python -m pytest` (not bare `pytest`) so the current directory (repo root) is on `sys.path` and `import tomato_fl` resolves — `tomato_fl/` is a package at the repo root (`tomato_fl/__init__.py` exists). The presence of `.pytest_cache/` at the repo root confirms this is the intended working directory. **Do not actually run it as part of a documentation task** — this section is for the implementer who comes later.

**Expected passing count: 392 passed / 1 skipped** (measured 2026-07-27 on macOS/Python 3.14, with both datasets present). The older ~333 figure below predates both the macOS migration and later test additions.

**Historical note: ~333.** There are **302** base `def test_` functions across the 25 files; `@pytest.mark.parametrize` expands them to roughly **333 collected items** (parametrization adds ~31: e.g. `test_sandbox` +13, `test_spec` +6, `test_registry` +7, `test_contracts` +3, `test_task` +2). The exact number a given machine reports depends on the skips below.

### Skips (machine-dependent)
Several tests `skipif` a data file or directory is absent, so on a bare checkout the *collected* count stays ~333 but some are skipped rather than passed:
- ~~Milk CSV~~ **no longer skips.** The milk CSV is present at `/Users/timtian/Desktop/Projects/Data/Milk Composition Data Table.csv` and its path now comes from `tomato_fl/paths.py`, so these 6 tests RUN and pass. Formerly skipped 2 tests in `test_milk_index_rulefit.py` (`test_extra_specs_columns_and_meanings`, `test_composites_enter_rulefit_vocab`) and 4 in `test_registry.py` (`test_load_csv_task_*`, `test_all_five_milk_targets_load*`, `test_a_median_split_*`, `test_class_names_is_a_dict_*`).
- Predecessor clone cache `...\LUMIR-repro\generated_dsp\...`: skips `test_codegen.py::test_fisher_band_selection_was_registered_and_is_now_rejected` (a replay-of-old-cache test).
- `00_eda/sdaap_rag.json` absent: skips `test_spec.py::test_portlock_tomato_real_sdaap_bank_end_to_end`.
- `test_sdaap.py::test_gate_on_real_tomato_data` self-skips if the read-only tomato data dir is unavailable.

### 0-API vs mocked-LLM (both spend $0)
- **Pure 0-API (no LLM object at all):** `test_pipeline`, `test_conformal`, `test_random_partition`, `test_federated_nn`, `test_rule_verification`, `test_show_work`, `test_drift`, `test_degrade`, `test_ale`, `test_bspline`, `test_pairwise_features`, `test_hybrid`, `test_predictors`, `test_spec`, `test_registry`, `test_sandbox`, `test_contracts`, `test_task`.
- **Mocked-LLM (LLM stubbed or injected; still 0 real calls):**
  - Round-loop `mock=True` (asserts `aggregator_calls == 0`, and often `client_calls == 0`): `test_regime`, `test_insight_loop`, `test_conformal` (`test_conformal_evaluate_rule_zero_api_deterministic`), `test_rulefit` (`test_end_to_end_mock_random_partition`), `test_featsrc` (`test_bspline_loop_whitelist_gate_mock`), `test_milk_index_rulefit` (`propose_milk_indices(..., mock=True)`).
  - Injected fake client/LLM with a `.complete()` that raises or returns scripted text: `test_insight_loop` (`_Boom`, `_Capture`), `test_sdaap` (`_FakeLLM`).
  - Injected scripted `chat(prompt)`: `test_codegen` (`_scripted(...)` returns replies in order and records prompts — the entire generate→judge→repair loop runs offline).

---

## Module-by-module

Each subsection lists: what the file pins, the important surface it touches, and its landmines.

### `tests/test_sandbox.py` — the codegen jail (20 base tests)
- **What it does:** Pins `tomato_fl/agent/sandbox.py`: the AST static gate, the runtime-guarded subprocess jail, and the two execution paths (`evaluate_sandboxed`, `call_sandboxed`). Uses `ProbeData.from_arrays` on a 40-band synthetic grid.
- **Key surface exercised:** `sandbox.ast_gate(src, entrypoint, n_args) -> (ok, why)`; `sandbox.evaluate_sandboxed(src, name, kind, probe, timeout=) -> dict` (keys `ok`, `stage`); `sandbox.call_sandboxed(src, name, kind, X, wl, timeout=) -> (F, names)`; `sandbox.load_callable(src, name)`; `sandbox.sandboxed_callable(src, name, kind, wl, keep_cols=)`; `sandbox.as_suite_result(dict) -> SuiteResult` (with `.repair_prompt`); `sandbox.SandboxError`.
- **LOAD-BEARING #1 — from-import denylist regression** (`test_from_import_of_a_denied_io_name_is_blocked`, lines 86–95; parametrized over `save/load/fromfile/memmap/genfromtxt`): an audit found the qualified-path denial only inspected `Attribute` nodes (`np.save`), so `from numpy import save` imported the blocked function under a *bare* name and reached it unqualified — it actually wrote a `.npy` at runtime. This test asserts each such from-import is denied and the name appears in the reason. Companion: `test_wildcard_from_import_is_blocked` (98–103) blocks `from numpy import *`; `test_a_legitimate_from_import_still_passes` (106–112) guards against over-blocking (`from numpy import argmin, abs` must pass).
- **LOAD-BEARING (headline of the file) — timeout at EXECUTION not just validation** (`test_timeout_kills_a_hang_at_EXECUTION_not_just_validation`, 33–49): the predecessor timed only validation, then `restricted_exec`'d the validated source in the parent and called it on real data untimed — `while True: pass` on 12-row probe passes, then hangs forever on real rows. Both `evaluate_sandboxed` (returns `stage=="timeout"`) and `call_sandboxed` (raises `SandboxError` matching "timeout") must be timed.
- **Other invariants:** the `.replace` collateral fix (`test_str_replace_is_allowed_but_np_load_is_blocked`, 61–76) — deny module-*qualified* paths, not bare attribute names; runtime containment (guarded `__import__` blocks `os` even if the gate is bypassed, `open` absent from child builtins); child receives a **writable** array (`test_child_receives_a_WRITABLE_array`, 178–189) — `np.frombuffer` gives a read-only view and pywt needs writable, a harness bug once blamed on candidates; a crash is a verdict (`evaluate_sandboxed`) but an exception (`call_sandboxed`); AST rejection short-circuits before spawning a subprocess.
- **Depends on / used by:** imports `tomato_fl.agent.sandbox`, `tomato_fl.agent.contracts.ProbeData`. Guards the jail that `test_codegen.py` drives end-to-end.

### `tests/test_hybrid.py` — Parameter-Space Hybrid (7 base tests)
- **What it does:** Deterministic, uses the **real** tomato domain via `evaluation._core_matrix` for the inversion claims. Pins coefficient extraction/consensus, the sign detector, routed ensemble, and the rule-proba/ruleset agreement.
- **Key surface exercised:** `hybrid_coefficients.extract_per_client_coefficients(Fc, y, train_idx, clients, subset[, gmean, gstd]) -> (coefs, intercepts, (gmean,gstd))`; `consensus_coefficients(coefs, subset, sizes, exclude=) -> (coef, used)`; `detect_inverted_clients(coefs, subset) -> {flagged, scores, flips}`; `parse_coef_analysis(resp, clients, subset, names) -> {inverted, safe, rules}`; `hybrid_ensemble.PSHEnsemble(...)` with `predict_proba_infed`, `predict_proba_consensus`, `predict_proba_cold_safe`, `route_labels_infed`; `anchors.build_anchor_ruleset`, `anchors.consistent_features`.
- **LOAD-BEARING #2 — `rule_proba` argmax must AGREE with the ruleset** (`test_rule_proba_argmax_agrees_with_ruleset_default_cls`, 80–103): an audit found `rule_proba` returned `[0.5, 0.5]` for no-fire rows and `np.argmax` sent them to class 0, while the rule set's own `predict`/`predict_one` send them to `default_cls`. On inverted trays class 0 is right more often, so the bug **inflated** the published cold PSH `safe_rules_acc` (Tray5 reported 0.85 vs the ruleset's true 0.61). Pins `predict_proba_cold_safe(...).argmax(1) == rs.predict(...)` for **both** default classes (0 and 1).
- **Other headlines:** `test_sign_detector_flags_tray1` (34–42) — the coefficient-sign detector flags Tray1 as the sole inverter, with CTR2 in its flips; `test_consensus_excludes_inverted_lifts_normal`; `test_infed_routing_recovers_tray1` (routing Tray1 to its own model beats consensus by >0.15); `test_parse_coef_analysis` whitelists INVERTED/SAFE/RULES and drops off-whitelist features.
- **Depends on / used by:** `evaluation._core_matrix`, `domain.TomatoSpectraDomain`, `conformal` (for the wrap test). This is the PSH the paper's R23/R24 headline uses.

### `tests/test_pairwise_features.py` — pairwise index constructor (7 base tests)
- **What it does:** Pins `tomato_fl/pairwise_features.py`: enumeration of ratio/normalized-difference band pairs, materialization, diversity probes, and three selectors.
- **Key surface exercised:** `PW.band_grid(wl, step=)`; `PW.enumerate_pairwise(wl, step=) -> (specs, names)`; `PW.materialize(specs, X, wl) -> (M, names)`; `PW.effective_rank(M)`, `PW.mean_abs_corr(M)`; `PW.select_by_auc(M, names, y, train_idx, K=)`; `PW.select_random(names, k, rng)`; `PW.select_consistent(M, names, y, train_idx, dual, K=) -> (chosen, n_cons)`.
- **LOAD-BEARING #3 — discriminative-power selectors** (`test_select_by_auc_deterministic_and_finds_signal`, 71–93; `test_select_consistent_prefers_stable_and_pads`, 105–123): the old assertions were tautological / neutralised (the AUC test asserted selected *names* contained "750nm" bands — false, and defused with a trailing `or True`; the consistent test asserted `n_cons >= 0`, a tautology on a count). The rewrites assert *genuine* discriminative power: every selected feature has |AUC|>0.65, no unselected feature out-discriminates a selected one (`min(sel) >= max(unsel) - 1e-9`, tie-robust), and the transfer gate actually finds `n_cons >= K` cross-tray-consistent features on a shared 750 nm signal. Scale-invariance (`test_scale_invariance`, 34–43) verifies ratios/NDs cancel per-sample gain.
- **Depends on / used by:** imports `tomato_fl.features._R, EPS` for the manual cross-check.

### `tests/test_pipeline.py` — Phase 0/1 foundation (8 base tests)
- **What it does:** The oldest test file. Pins dataset loading, tray splits, feature computation, the rule oracle, median-threshold aggregation, and rule embedding/semantic aggregation.
- **Key surface exercised:** `data_spectra.load_dataset(clip_saturation=)` (`.n_samples`, `.class_balance()`, `.dropped_files`, `.unique_trays()`, `.leave_one_tray_out()`, `.client_indices()`); `features.compute_feature_matrix`, `features.FEATURE_NAMES`, `features.CORE_FEATURES`; `rules.fit_rule_oracle`, `RuleSet.accuracy`; `server_rules.aggregate_rules(rulesets, min_clients=)`; `rule_embedding.embed_rule`; `server_semantic.aggregate_rules_semantic`, `personalize`; `spectra_task.SpectraTask.parse`.
- **Invariants / gotchas:** dataset has **469 samples** after the duplicate diseased tray (`Tray2_day5_diseased.csv`) is dropped; class balance `(252, 217)`; five trays; wavelengths within (380, 1021.5). Rule-embedding stance equivalence: "high CTR2→diseased" and "low CTR2→healthy" have dot > 0.99 (same stance), opposite stances < -0.99. Median reconciliation: two `PRI<=0.00` / `PRI<=0.10` rules aggregate to threshold 0.05.
- **Depends on / used by:** the canonical feature bank every other test builds on.

### `tests/test_conformal.py` — split-conformal (9 base tests)
- **What it does:** Pins `tomato_fl/conformal.py` and the `conformal_evaluate` end-to-end path.
- **Key surface exercised:** `calibrate`, `coverage`, `coverage_by_class`, `predict_sets`, `prob_nonconformity_matrix`, `rule_nonconformity_matrix`, `federated_calibrate`, `selective_accuracy`, `set_size_distribution`, `conformal_report`, `_finite_sample_quantile`; `RuleSet.predict_scores`, `predict_scores_batch`; `evaluation.conformal_evaluate`.
- **Headline:** `test_coverage_collapses_on_inversion` (59–70) — same `P(x)`/scores, flipped labels (concept shift) collapse coverage from ~0.9 to <0.3. Also: IID coverage guarantee ≥ 1-α-0.03 over 40 trials; finite-sample order-statistic quantile with small-n `inf`; Mondrian per-class thresholds; single-client federated calibrate equals pooled; unlabeled report omits `coverage` but keeps `q`/`abstain_rate`; end-to-end `conformal_evaluate` is 0-API (`mock=True`) and deterministic (`rep1 == rep2`).

### `tests/test_random_partition.py` — control domain (2 base tests)
- **What it does:** Pins `domain.RandomPartitionDomain` — the IID control that isolates "tray structure" from "expressiveness" (R21/R24).
- **Invariants:** same seed → identical partition; clients `R0..R3`; every client dual-class (stratified round-robin); sizes near-equal (`max-min <= 2`); features/subset/raw-X **identical** to `TomatoSpectraDomain` (only the grouping differs).

### `tests/test_federated_nn.py` — iterative torch trainer (7 base tests)
- **What it does:** Pins `tomato_fl/federated_nn.py` (CPU torch, deterministic).
- **Key surface exercised:** `FedConfig(strategy, model, rounds, local_epochs, seed, mu=, server_momentum=, server_lr=)`; `federated_train(X, y, train_idx, clients, cfg[, gmean, gstd]) -> FittedGlobalModel` (`.predict`, `.predict_proba`, `.module`); `federated_standardizer`; `flatten_state`.
- **Invariants / gotchas:** FedProx(mu=0) matches FedAvg within `atol=1e-6` (`np.allclose`, not byte-exact); FedOpt(momentum=0, server_lr=1) collapses to FedAvg (`atol=1e-6`), momentum≠0 diverges; torch-logistic FedAvg matches a one-shot sklearn weight-average within 0.08 on IID; federated standardizer equals pooled mean/std (law of total variance); `predict` returns int shape `(n,)`, `predict_proba` sums to 1; `predict`/`predict_proba` take **raw** input (internal standardization).

### `tests/test_rule_verification.py` — coefficient-sign verification (5 base tests)
- **What it does:** Pins `tomato_fl/rule_verification.py` on the real tomato coefficients.
- **Key surface exercised:** `rule_diseased_direction(rule) -> {-1,+1}`; `feature_directions(coefs, subset) -> {feat: {consistent: bool, ...}}`; `verify_rule(rule, fd) -> {verdict}` (verdicts: `transfer_safe`, `infed_only`, `rejected`, `unknown`); `verify_rules(rules, coefs, subset) -> {transfer_safe, infed, reports}`.
- **Invariants:** CTR2 flips sign on Tray1 → `infed_only`; PRI consistent → `transfer_safe`; a rule contradicting the consensus sign → `rejected`; `transfer_safe ⊆ infed`; unknown feature → `unknown` (no crash); deterministic.

### `tests/test_show_work.py` — SHOW-YOUR-WORK prompt (6 base tests)
- **What it does:** Pins `insight_prompt.build_insight_prompt(show_work=)` and the multi-block parsers.
- **Key surface exercised:** `build_insight_prompt(feats, subset, show_work=)`; `parse_classification(resp) -> {0,1,None}`; `parse_explanation(resp, feats) -> (rules, why)`.
- **Invariants:** `show_work=True` injects real feature formulas (`CTR2 = R695/R760`, `PRI = (R531-R570)/(R531+R570)`) and a worked PRI calc; baseline (`show_work=False`) is **byte-identical** to the format-example prompt. Parsers aggregate over multiple CALCULATION/LABEL/RULES blocks — label is a **majority vote** (old "last-label wins" bug: 2 diseased + 1 healthy → diseased), and **all** rule blocks are extracted, not just the last.

### `tests/test_drift.py` — covariate-drift model (12 base tests)
- **What it does:** Pins `tomato_fl/drift.py`.
- **Key surface exercised:** `apply_drift(X, wl, rows=, gain=, tilt=, offset=, slope=, warp_nm=)`; `drift_spec(mode, severity, ref_scale=)`; `modes()`.
- **Invariants:** identity/empty-rows are no-ops; returns a copy (input not mutated); only `rows` touched; gain is pure multiplicative (cancels in a band ratio); offset additive; tilt distorts a ratio; `warp_nm` of one grid step shifts a ramp by one sample; level-0 spec is identity for every mode; specs monotone in severity; unknown mode raises `ValueError`.

### `tests/test_degrade.py` — degradation utilities (6 base tests)
- **What it does:** Pins `tomato_fl/degrade.py`.
- **Key surface exercised:** `subsample_balanced`, `mask_and_impute_bands`, `mask_contiguous_bands`, `add_spectral_noise`, `flip_labels`, `DegradedDomain(X, y, groups, wl)` (`.load()`, `.compute_features()`, `.feature_subset()`).
- **Invariants:** all degraders are **train-rows-only** (test rows byte-unchanged) — a leakage guard; balanced subsample preserves class ratio (±0.15); contiguous dropout is exactly one block ≈ fraction of the band axis; `flip_labels(0.2)` flips exactly 20%; `DegradedDomain` round-trips through the standard domain interface.

### `tests/test_ale.py` — Accumulated Local Effects (4 base tests)
- **What it does:** Pins `tomato_fl/ale.py`.
- **Key surface exercised:** `ale_1d(model, X, feat, bins=) -> (edges, ale)`; `ale_slope_sign(edges, ale) -> {-1,0,+1}`; `ale_per_group(models, X, groups, feat, bins=)`.
- **Invariants:** monotone-up model → slope +1, inverted → -1; Apley centering makes the data-weighted mean ≈0; an unused-but-correlated decoy feature gets a ~flat ALE (ptp<0.05); per-group ALE reveals a slope that flips A→B (concept shift); deterministic; constant feature → slope 0 (no crash).

### `tests/test_bspline.py` — B-spline representation (6 base tests)
- **What it does:** Pins `tomato_fl/bspline_features.py` and its domain wiring.
- **Key surface exercised:** `bspline_design(wl, n_basis=, degree=) -> (B, knots)`; `compute_bspline_matrix(X, wl, n_basis=, spectrum_norm=) -> (C, names)`; `reconstruction_error`; `domain.TomatoBSplineDomain`; `evaluation.fedavg_logistic_cold_transfer`.
- **Invariants:** design matrix clamped cubic, partition of unity (`B.sum(1)==1`), `len(knots)==n_basis+degree+1`; needs `n_basis >= degree+1` (else `ValueError`); coefficient names `bspline_c{i}`; fixed basis + lstsq → byte-identical; more basis → lower reconstruction error; `spectrum_norm="mean"` is scale-invariant; `TomatoBSplineDomain` exposes all 10 coeffs as both `names` and `subset`; the raw-index domain is untouched.

### `tests/test_regime.py` — regime-conditional layer (8 base tests)
- **What it does:** Pins the label-free regime descriptor, deterministic regime fitting/matching, the auto-anchor inversion drop, and the full mock loop.
- **Key surface exercised:** `regime.compute_regime_descriptor(rows, subset) -> RegimeDescriptor` (`.center`, `.spread`, `.corr`); `regime.fit_regimes(descs) -> (assignments, matcher)` with `matcher.match(desc) -> (regime, dist)`; `anchors.consistent_features`, `build_anchor_ruleset`; `evaluation.apply_regime_conditional(res, Fc, return_telemetry=)`; `round_loop.run_insight_refinement`, `RoundConfig`, `RegimeRefinementResult`; `expel_core` guard.
- **Headline:** `test_consistent_features_drops_inverter` (64–73) — with inverted Tray1 in training, unanimous-agreement anchors **exclude** CTR2 and `red_trough_depth` (flip on Tray1) but **include** PRI and `nir_ratio_930_860`. Descriptor is label-free (permuting/flipping y does not change it) and permutation-invariant. Novelty gate has been **removed** (`not hasattr(matcher, "is_novel")`, `"novel" not in telemetry`). `expel_core` public API guard: `ADD=2`, `AGREE +1` semantics still hold.

### `tests/test_insight_loop.py` — insight-refinement architecture (24 base tests)
- **What it does:** The broadest mock-LLM file. Pins ExpeL operators, grounding, parsing/whitelist, the insight store, federated selection, all six strategies, few-shot/CoT demo blocks, and aggregator-side prompt synthesis — all `mock=True`, 0-API.
- **Key surface exercised:** `expel_core.parse_rules`, `update_rules`; `grounding.validate_rule`; `insight.Insight`, `InsightStore` (`.add`, `.top_k`, `.downvote`); `insight_prompt.parse_classification`, `parse_explanation`, `mock_client_answer`, `build_insight_prompt(demo_block=, cot=)`; `aggregator.select_global_insights`, `ExpeLAggregator`, `ExpeLBankAggregator`, `ReasoningBankAggregator`, `LLMAggregator`, `_agg_fewshot_block`, `_hybrid_synth_prompt`, `_llm_synth_prompt`; `reasoningbank_core.parse_memory_items`, `system_for`; `fewshot_demos.build_fewshot_demo_block`; `cot_demos.build_cot_demo_block`; `round_loop._build_demo_by_tray`, `run_insight_refinement`; `federated_eval.aggregate_scalars`, `fed_accuracy`.
- **Invariants / gotchas:** `test_all_six_strategies_run` covers `cluster, hybrid, llm, expel, reasoningbank, expelbank`, each asserting `aggregator_calls == 0`. Parsers scope rules to the RULES: block (a reasoning preamble containing rule-like syntax must NOT be parsed as a rule), whitelist unknown features (FAKE dropped), and tolerate a truncated `WHY:`. CoT precedence: when both `fewshot` and `cot` are on, the CoT path is taken. Fake clients (`_Boom`) prove no `.complete()` is called; `_Capture` proves the aggregator prompt threads CoT/few-shot text.
- **Gotcha:** `_agg_synth_prompts_baseline_byte_identical` pins the **exact** wording of two synthesis prompts (multi-line string literals) — editing that prose breaks the test by design.

### `tests/test_sdaap.py` — SDAAP bootstrap (25 base tests)
- **What it does:** Pins the literature-RAG central-server bootstrap: TF-IDF retrieval, corpus loading, the index bridge (existing/new/out-of-range routing), the transfer gate, worked-example rendering, prompt wiring, and a large block of "review regression" edge cases.
- **Key surface exercised:** `sdaap.retrieval.TfidfRetriever(docs, min_df=).retrieve(q, k=)`; `sdaap.corpus.load_corpus`, `build_retrieval_docs`; `sdaap.index_bridge.finalize_candidates(raw, wl[, techniques]) -> (specs, dropped)`, `compute_new_columns`, `IndexSpec`; `sdaap.bootstrap.gate_and_template`, `build_worked_example`, `derive_threshold`, `save_rag`/`load_rag`; `sdaap.rag.extract_entities`, `synthesize`, `RagResult`, `Entities`, `_extract_json`, `_mock_synthesis`, `CAT_METHOD`; `insight_prompt.build_insight_prompt(worked_example=, extra_meanings=)`.
- **Invariants / gotchas:** OOR guard is **strict** — 1022 nm dropped (not snapped to 1020); compound/coefficient formulas (TCARI-style) rejected rather than force-fit to a template; alias matching avoids substring false positives ("spring index" ≠ PRI); a new index never shadows a base feature; new-index names sanitized to a `\w+` token ("GRR" from "Green/Red Ratio (GRR)"); `_extract_json` skips stray/in-string braces; off-schema entity JSON falls back to mock defaults; zero class-median gap → made-up threshold strictly off the real threshold. `_FakeLLM(reply)` provides the mocked `.complete()`.

### `tests/test_rulefit.py` — federated RuleFit head (9 base tests)
- **What it does:** Pins `tomato_fl/rulefit.py`.
- **Key surface exercised:** `RF.build_activation_matrix(F, names, vocab)`; `RF.assemble_vocabulary(client_rule_lists, tree_rules=, threshold_grid=, F_train=, names=)`; `RF.predicate_key`, `_threshold_grid_rules`; `RF.FederatedRuleFit(vocab, keys, names, coef, intercept, default)` (`.predict`, `.predict_proba`, `.readout`, `.n_active`, `.vocab_keys`); `RF.fit_federated_rulefit(F, names, y, train_idx, clients, vocab, C=, exclude=)`; `RF.extract_per_client_rule_coefficients`; `RF.tree_rules_per_client`; `RF.harvest_candidate_rules(dom, cfg, include_groups=, include_indices=)`.
- **Invariants / gotchas:** activation matrix is strictly 0/1 and equals manual `Rule.fires`; vocab dedup is class-free + threshold-aware (`PRI<=-0.005` diseased and healthy collapse to one column; distinct thresholds stay distinct; conjunction predicates sorted, kept), and column order is `sorted(keys)` (deterministic); `predict == sigmoid(A@coef+b).argmax`; readout is |w|-sorted with learned direction; federated fit equals size-weighted consensus of per-client L1 fits (`liblinear`, byte-identical); excluding a client moves the consensus; **leakage guard** — a rule firing only on held-out rows gets ~0 weight; conformal-ready. End-to-end uses `RandomPartitionDomain` with `mock=True`.

### `tests/test_milk_index_rulefit.py` — milk composite indices (6 base tests)
- **What it does:** Pins `milk_index_proposer.py` and the milk composite→RuleFit path. 2 of 6 (`test_extra_specs_columns_and_meanings`, `test_composites_enter_rulefit_vocab`) skip without the milk CSV; the other 4 use mock/`tmp_path` and always run.
- **Key surface exercised:** `MIP.propose_milk_indices(observed, target, mock=)`; `MIP.validate_index_dict(d, seen)`; `MIP._slug`; `MIP.observed_bands_from_showwork(path, target=)`; `MF.from_bank`, `MF.MILK_FEATURES`; `domain.MilkNIRDomain(csv, feature_mode="named", target=, extra_specs=)`; `run_rulefit.make_predictor("rulefit_linear", ...)`.
- **Invariants:** proposed indices are composites only (`ratio`/`normalized_difference`/`continuum_depth`), names unique; validator drops bad kind / wrong band count / OOR band / mis-ordered continuum (order is center, lo, hi); slugs unique and valid identifiers; extra specs become computed columns and the RuleFit basis; default milk domain unchanged (15 named features); composites actually reach the RuleFit readout.
- **Gotcha:** takes the milk CSV path from `tomato_fl.paths.MILK_CSV` (was a hardcoded Windows literal); inserts `scripts/` on `sys.path` inside `test_composites_enter_rulefit_vocab`.

### `tests/test_featsrc.py` — feature-source A/B (8 base tests)
- **What it does:** Pins `domain.FeatureSourceDomain` (source ∈ {indices, bspline, both}), the B-spline meaning/peak helpers, `evaluation.confusion_metrics`, the server-side whitelist gate, and the show-work prompt isolation.
- **Key surface exercised:** `confusion_metrics(pred, true) -> {tp,fp,tn,fn,n,accuracy,recall,specificity,precision}`; `round_loop._restrict_candidates(insights, subset)`; `BS.bspline_coef_meanings`, `bspline_peak_wavelengths`; `FeatureSourceDomain(source=, n_basis=)` (`.load`, `.compute_features`, `.feature_subset`, `.meanings`, `.worked_example`).
- **Invariants:** `confusion_metrics` positive=diseased; recall/precision are `None` when undefined (no positives), specificity 1.0; `_restrict_candidates` drops any rule citing an unshown feature (mixed conjunction with one unshown → dropped), keeps text-only insights; peaks ordered and clamped to grid ends; `source` only changes `feature_subset()` (full matrix always carries both blocks); B-spline-only prompt leaks **no** index name; bad source → `ValueError`.

### `tests/test_task.py` — SpectralTask adapter (16 base tests)
- **What it does:** Pins `tomato_fl/agent/task.py`. The headline is bit-identity between the new adapter and `evaluation._core_matrix`.
- **Key surface exercised:** `SpectralTask(X, wavelengths, y, groups, name=, class_names=, is_spectral=)` (`.labels`, `.clients()`, `.client_indices(dual_only=)`, `.from_domain`); `DomainBank(dom)` (`.subset()`, `.meanings()`); `core_matrix(task, bank) -> (F, names, subset, Fc, y, groups, ci)`; `EvalProtocol.cold_loto(task, train_frac=, seed=)`, `.in_fed(task, seed=, test_size=)`; `Fold`; `_sss`.
- **LOAD-BEARING (headline) — bit-identity** (`test_adapter_is_bit_identical_to_core_matrix`, 66–79; parametrized over `TomatoSpectraDomain`, `Custom28Domain`, `TomatoBSplineDomain`): routing a domain through `SpectralTask + DomainBank + core_matrix` must return **exactly** what `evaluation._core_matrix(domain)` returns — same array, same code path. Anything less means the adapter is lying and every reproduced number is suspect.
- **Invariants / gotchas:** constructor rejects length mismatch, and for spectral tasks a descending or wrong-width axis (`drift.apply_drift` needs ascending `xp`); non-spectral tasks (e.g. `Custom28Domain`, whose X is a 28-col feature matrix) **skip** the axis checks so columns are not reordered; `labels` come from `class_names`; single-class groups drop from `clients()`. `cold_loto(train_frac=1.0)` gives `val_idx is None` (tomato runner trains on 100% of every other client) while `train_frac=0.8` reserves a disjoint validation set (milk runner) — the two runner protocols disagree and this is made explicit. `test_in_fed_matches_run_showwork_eval_sss` cross-checks `agent.task._sss` against `run_showwork_eval._sss`.
- **Gotcha:** `from run_showwork_eval import _sss` (line 138) has **no** local `sys.path.insert` — see the sys.path landmine below.

### `tests/test_predictors.py` — predictor slot + federated ELM (16 base tests)
- **What it does:** Pins `tomato_fl/agent/predictors.py`. Headline: `fed_elm == pooled_elm` exactly.
- **Key surface exercised:** `fit_elm(F, y, train_idx, clients, seed=, n_hidden=, lam=, federated=) -> ELMModel|None` (`.predict_proba`, `.mu`, `.sd`, `.beta`, `.cond`, `.exact_ok`, `.n_hidden_used`, `.n_train`, `.n_rounds`); `fit_elm_proba`; `elm_fit_predict`; `exactness_error`, `federates_exactly`; `ELMModel`; constants `COND_EXACT_MAX`, `DEFAULT_HIDDEN`, `DEFAULT_LAM`; contract gates `BatchInvariantPrediction`, `NoLabelLeak`, `Deterministic`, `default_suite("predictor")`; `EvalProtocol.cold_loto`.
- **Invariants / gotchas:** exactness metric is **relative to solution norm**, not elementwise `allclose(rtol=1e-9, atol=1e-12)` (which falsely fails numerically-perfect ~1e-4 coefficients — a real 28-rep finding). `L` is **clamped below `n_train`** to keep H full-rank; `exact_ok` is derived from `cond <= COND_EXACT_MAX` and reported, not promised. The measured law `max|d| ≈ cond·1e-17` is pinned directly in linear algebra. Privacy claim stated precisely: only `(L,L)` Gram + `(L,2)` cross-term leave a client (payload L-shaped, not n-shaped); federated fit is `n_rounds==2` (moments, then Gram), pooled is 1. Single-class pool → `None`. `test_federated_elm_is_exact_on_the_REAL_28rep_cold_folds` runs every real cold-LOTO fold of `Custom28Domain`.

### `tests/test_contracts.py` — contract oracle (25 base tests)
- **What it does:** Pins `tomato_fl/agent/contracts.py`: the gate/property/suite machinery and the two headline leaks the *existing* gates miss.
- **Key surface exercised:** gates `Shape`, `Finite`, `NoInputMutation`, `Deterministic`, `ColumnwiseNonDegenerate`, `RowIndependent`, `NoLabelLeak`, `MonotoneAxis`, `BatchInvariantPrediction`, `SameShapeAsInput` (via codegen), `Reference`; properties `FeatureDriftStability`, `DriftRetention`; `ContractSuite(gates=, properties=)`, `default_suite(kind)`; `ProbeData.from_arrays(X, wl, y, kind=, m=, seed=)`, `.from_task`; every gate's `.check(fn, probe) -> Verdict` (`.ok`, `.detail`, `.evidence`, `.score`); `suite.evaluate(fn, probe) -> SuiteResult` (`.passed`, `.failed_gate`, `.verdicts`, `.scores`, `.repair_prompt`).
- **Headlines:** HEADLINE 1 — `return y` passes Shape/Finite/NoInputMutation/Deterministic/ColumnwiseNonDegenerate AND the transfer gate (AUC 1.0) but must fail `NoLabelLeak` (median_dev>0.45, "echoing its label"). HEADLINE 2 — a `[varying | constant]` matrix passes `ptp(F,0).max()<=0` but must fail `ColumnwiseNonDegenerate` (names the dead column). `RowIndependent` catches batch-standardisation (the silent leak `_core_matrix` assumes away) yet tolerates batched-lstsq float noise (<1e-9). The **retroactive audit**: every real featurizer (bspline over 4 norms, indices) must be RowIndependent. Properties **never block** (a feature can register while scoring badly on drift — R55: gating on drift robustness would delete B-splines). The Phase-6 negative finding is pinned: marginal `FeatureDriftStability` ranks the shape code *above* indices — backwards from classifier retention — so stability must never be used as an objective.

### `tests/test_codegen.py` — contract-verified codegen (22 base tests)
- **What it does:** Pins `tomato_fl/agent/codegen.py`. `chat` is injected (`_scripted`), so the whole generate→judge→repair loop runs with scripted replies; **0 API calls**.
- **Key surface exercised:** `codegen.cache_key(method, kind, description, model, papers_text, rtol=)`; `suite_digest(kind)`; `kind_spec(kind)`, `KINDS`, `UnknownKind`; `build_prompt(method, description, papers_text, kind)`; `generate_with_repair(chat, model, description, papers, kind, probe, max_rounds=) -> {passed, rounds, source, history, ...}`; `load_or_generate(chat, method, kind, probe, description=, model=, cache_dir=, max_rounds=) -> {passed, cached, key, source}`; `as_bank_entry(rec, wl)`; `replay(source, entrypoint, kind, probe, timeout=)`.
- **Invariants / gotchas:** cache key covers everything that changes output (description, model, papers, suite digest) — the predecessor hashed only `method|kind|contract_version` and silently reused stale functions; unknown kind raises `UnknownKind` *before* spending a token; repair prompt shows the model its own previous source + named contract + expected/observed numbers; an LLM exception is a "round" (`contract=="LLMError"`), not a crash; prose around the code block is tolerated and the first function-defining block wins; a tampered cache is re-judged; `preprocess` is deliberately narrower than the literature (batch-fitting MSC/EMSC rejected as row-dependent; band-axis-shrinking rejected as `SameShapeAsInput`).
- **THE PRE-REGISTERED FALSIFIER** (`test_the_suite_CANNOT_tell_a_correct_index_from_a_plausible_wrong_one`, 286–320): asserts, **on purpose**, that the suite registers a corrupted MTVI1 (changed coefficient, swapped bands, flipped sign) exactly like the published formula — structure is machine-checked, semantics are not. If someone makes this pass, that is the discovery, not a broken test.
- **Gotcha:** references the unlicensed predecessor clone cache path in a `skipif`-guarded replay test; that test is skipped unless the clone dir is present. (This guide does not reproduce or rely on that clone's contents.)

### `tests/test_spec.py` — merged band-math PORT-LOCKS (18 base tests)
- **What it does:** Pins `tomato_fl/agent/spec.py`, the evaluator that merges the two previously-divergent band-math implementations (tomato `index_bridge` vs `milk_features`). Every test locks the new evaluator to an *original* at `rtol=1e-12` on that original's own grid.
- **Key surface exercised:** `SpectralIndexSpec(name, kind, bands_nm, window_nm=, depth_form=, on=)`, `.from_index_bridge`, `.from_milk_feature`; `SpectralValidator(wl, eps=, kinds=)` (`.eval`, `.matrix`, `.validate`, `.filter`); `canon_kind`; constants `ARITY`, `KINDS`, `EPS_TOMATO=1e-9`, `EPS_MILK=1e-6`.
- **The five divergent axes it reconciles:** nearest-pixel vs window-mean; continuum band order; continuum form (ratio `1-rf/cont` for tomato vs difference `b0-cont` for milk); modality transform (`on="absorbance"` for milk); EPS. Silent-miscompute guard: a mis-ordered continuum `(lo, center, hi)` handed in as `(center, lo, hi)` must **raise** `ValueError("lo < center < hi")` — silently computing it is the failure mode that reaches the LLM prompt. Range is derived from the grid, not hardcoded; `allow_bands` collapses into the `kinds` set; `filter` returns a dropped list rather than printing.

### `tests/test_registry.py` — grid→bank resolution + Phase-7 entrypoint (26 base tests)
- **What it does:** Pins `tomato_fl/agent/registry.py` and `run_agent.load_csv_task`/`transfer_gate`. Milk-CSV tests skip without the CSV.
- **Key surface exercised:** `registry.resolve(task_or_grid) -> Modality` (`.key`); `bank_for(task) -> (bank, modality)`; `SpecBank(name, specs, wl, eps=, subset=)` (`.compute`, `.subset`, `.meanings`, `.validator`); `TomatoVisNirBank`; `Modality`, `MODALITIES`, `_milk_span`, `_tomato_span`, `_tomato_bank`; exceptions `NoBankForGrid`, `AmbiguousGrid`; allowlist `is_allowed`, `allowed`; `run_agent.load_csv_task(csv, target=, groups=, spectra_prefix=, wavelength_range=)`, `transfer_gate`.
- **Headline:** `test_a_tomato_index_computes_SILENT_NONSENSE_on_the_milk_grid` — `features._R` is `argmin|wl-target|` with no range guard, so "R680" on a 960–1690 nm grid returns the 960 nm edge band and a full 30-col tomato matrix computes finite, meaningless numbers; only the two `np.polyfit` features go non-finite. The registry's refusal (`NoBankForGrid`) is what stands between that and a reported result. Coverage is `covers()` = the bank's own bands fit inside the grid (a grid merely *containing* a bank's bands is a category error and refused); milk span is **derived** from `MILK_FEATURES`; tomato span is hardcoded `(400,1000)` and *that is stated* (red-edge shape features declare no band centres). `run_agent` checks: numeric (not lexical) spectral-column sort; `class_names` must be a dict (else `.labels` raises); median split does NOT guarantee balance (Urea: 97 rows tied at median → baseline 0.565, not 0.5); the transfer gate sees only training clients (poisoning held-out rows must not move its answer).
- **Gotcha — codegen allowlist:** `is_allowed`/`allowed` are unit-tested here (only `TLBO-ELM` is allowed; `novel_ndvi_variant` refused), but per project memory the allowlist is **not yet wired** into the runner's dispatch — the unit is proven, the integration is not asserted anywhere in the suite.
- **Gotcha:** module-level `sys.path.insert(0, .../scripts)` at line 13 — this is what puts `scripts/` on the path for the *whole* pytest process (see below).

---

## Data structures & contracts

Recurring shapes an implementer must match to keep these tests green:

- **`_core_matrix(domain) -> (F, names, subset, Fc, y, groups, ci)`** — the 7-tuple every domain-level test unpacks. `F` = full feature matrix `(n, len(names))`; `names` = column names; `subset` = the classifier basis (subset of names); `Fc = F[:, ci]`; `ci` = indices such that `names[ci[k]] == subset[k]`; `groups` = per-row client/tray labels; `y` = int labels. `core_matrix(task, bank)` (agent path) must be **bit-identical** to this (`test_task.py`).
- **`ProbeData.from_arrays(X, wavelengths, y, kind=, m=, seed=)`** — the contract-oracle probe. `kind ∈ {feature, supervised_feature, predictor, preprocess}`; `m` = probe row budget (some properties refuse `m` below a `MIN_N`).
- **Verdict** — every gate `.check` returns an object with `.ok: bool`, `.detail: str`, `.evidence: dict`, `.score: float` (NaN when a property refuses). `SuiteResult` from `.evaluate` has `.passed`, `.failed_gate` (a Verdict or None), `.verdicts` (list, short-circuits at first failure), `.scores` (dict), and `.repair_prompt(source, probe)`.
- **codegen result dict** — `generate_with_repair` returns `{passed, rounds, source, history, ...}`; `load_or_generate` adds `{cached, key}`. `history` items carry `{contract, ...}` (special values `"LLMError"`, `"RowIndependent(...)"`).
- **ELMModel** — `.predict_proba(F) -> (n,2)` sums to 1; `.mu`, `.sd` (standardizer), `.beta` `(L,2)`, `.cond`, `.exact_ok`, `.n_hidden_used`, `.n_train`, `.n_rounds`. `fit_elm(...) -> ELMModel | None` (None on single-class pool).
- **Rule / RuleSet** — `Rule(predicates: tuple[Predicate], cls: int, weight=1.0)` with `.fires(dict)`, `.text()`, `.key()` (all exercised on `Rule` instances in the tests); `Predicate(feature, op, threshold)`; `RuleSet(rules, default_cls)` with `.predict`, `.predict_one`, `.predict_scores`, `.predict_scores_batch`, `.accuracy(F, y, names)`. (The tests only ever call `.fires`/`.text()`/`.key()` on `Rule`, and `.predict*`/`.accuracy` on `RuleSet`.)
- **PSHEnsemble** — constructed with `subset, gmean, gstd, consensus_coef, consensus_intercept, transfer_safe_rules, per_client_models, flagged, default_cls`; the argmax of each `predict_proba_*` must agree with the underlying ruleset (the load-bearing #2 contract).

---

## How it connects to the rest of the system

The tests are the boundary between intent and implementation. Data/control flow in:

- **Real data in:** `domain.TomatoSpectraDomain`, `Custom28Domain`, `TomatoBSplineDomain`, `RandomPartitionDomain`, `MilkNIRDomain`, `FeatureSourceDomain` → `evaluation._core_matrix` / `agent.task.core_matrix`. Many tests build a `_real()`/`_core_matrix(dom)` fixture and assert on genuine tray behaviour (Tray1 inversion, PRI consistency).
- **Synthetic data in:** most numeric tests use `np.random.default_rng(seed)` fixtures (`_synth`, `_data`, `_toy`, `_xy`) so they run without the read-only data dir.
- **Runner code under test:** `scripts/run_showwork_eval.py` (`_sss`), `scripts/run_rulefit.py` (`make_predictor`), `scripts/run_agent.py` (`load_csv_task`, `transfer_gate`), and `scripts/run_allengines_fed.py`/`run_milk_cold_loto.py` are referenced from `test_task.py`, `test_milk_index_rulefit.py`, and `test_registry.py`. These couple the suite to `scripts/`.
- **LLM boundary (always stubbed):** the round loop's `mock=True` path and injected fakes (`_Boom`, `_Capture`, `_FakeLLM`, `_scripted`) stand in for `black_box_llm`. The invariant `res.aggregator_calls == 0` (and often `res.client_calls == 0`) is the machine-checkable proof that no real call happened.

Out: a failing test is the signal that a refactor changed frozen behaviour. There is no CI config in-repo; the developer runs pytest by hand (project memory: "don't create recurring monitor crons; user checks runs by hand").

---

## Gotchas & landmines specific to this subsystem

- **No `conftest.py` anywhere in-repo.** `sys.path` is wired manually. `import tomato_fl` works only because the repo root is the working directory — run with `python -m pytest` from the repo root.
- **`scripts/` is put on `sys.path` as a collection side effect.** `test_registry.py` (module-level, line 13) and `test_milk_index_rulefit.py` (inside a function) do `sys.path.insert(0, .../scripts)`. `test_task.py::test_in_fed_matches_run_showwork_eval_sss` does `from run_showwork_eval import _sss` with **no** local insert — it relies on `test_registry.py` having been imported first during collection. **Running `pytest tests/test_task.py` in isolation can raise `ModuleNotFoundError: run_showwork_eval`** because `test_registry.py` is never collected. Run the whole suite (or that one file together with `test_registry.py`) to be safe.
- **Hardcoded absolute paths — mostly FIXED.** The milk CSV path now comes from `tomato_fl/paths.py` (env-overridable), so those tests no longer skip. One deliberate holdout remains: the predecessor `LUMIR-repro` clone-cache constant in `test_codegen.py:19`, still a Windows literal because that clone is UNLICENSED and must not be reproduced here — its `skipif` keeping the test skipped is the correct outcome.
- **Byte-stable prompt assertions.** `test_insight_loop.py::test_agg_synth_prompts_baseline_byte_identical`, several `test_show_work.py`/`test_sdaap.py`/`test_featsrc.py` tests, and `build_insight_prompt` baseline checks assert **exact** prompt strings. Any prose edit to a prompt template breaks a test on purpose — update the expected literal deliberately, do not "fix" the assertion blindly.
- **Real-data tests encode specific tray facts.** CTR2/NDRE/`red_trough_depth` invert on Tray1; PRI and `nir_ratio_930_860` are transfer-safe. If the dataset or feature definitions change, these become the first failures — they are *load-bearing findings*, not arbitrary fixtures.
- **`rtol=1e-12` port-locks are unforgiving.** `test_spec.py` and `test_registry.py` diff the merged evaluator against the originals at 1e-12. A change of EPS, window, band order, or transform anywhere in the band math will break them — which is the point (the wrong number would flow into the LLM prompt via `build_worked_example`).
- **Determinism depends on solver choice.** RuleFit/coefficient tests assume `liblinear`; B-spline/ELM assume fixed-basis lstsq. Swapping a solver (or its default tolerance) can turn "byte-identical" assertions flaky.
- **Skips masquerade as passes.** A green run on a bare machine may have silently skipped ~8 tests (milk CSV + clone cache + `sdaap_rag.json`). Check the pytest summary for the skip count, not just "no failures".

## Open questions / TODO / dead-code observed

- **Stale bytecode for a deleted test.** `tests/__pycache__/test_prompt_opt.cpython-39-pytest-8.4.2.pyc` exists with **no** `tests/test_prompt_opt.py` source. The prompt-optimization test file was removed (consistent with project memory: "prompt_opt code gone; R12/R13 still claim it live"). The orphan `.pyc` is harmless (pytest ignores `__pycache__` without a source) but is dead and could be deleted.
- **Codegen allowlist tested but reportedly unwired.** `test_registry.py` unit-tests `registry.is_allowed`/`allowed`, but no test asserts the runner actually *routes* an allowlisted method into codegen. Per project memory the allowlist is "still UNWIRED" — an implementer wiring it up has no integration test to lean on yet; consider adding one.
- **`test_task.py` collection-order coupling** (above) is a latent bug, not a stale artifact — worth a one-line `sys.path` insert in `test_task.py` itself so the file is runnable in isolation.
- **The pre-registered falsifier is an intentional "failing" assertion of a negative.** `test_codegen.py::test_the_suite_CANNOT_tell_a_correct_index_from_a_plausible_wrong_one` asserts the suite *accepts* corrupted formulas. It is green today by design; if a future change makes any corruption get rejected, the test flips and that is a genuine capability discovery to investigate, not a regression to silence.
- **Uncertainty — exact collected count.** I did not (and was instructed not to) run pytest. The ~333 figure is derived: 302 `def test_` functions + ~31 parametrization expansions I counted by hand from the `@pytest.mark.parametrize` decorators. The precise number, and how many pass vs skip, depends on which data files are present on the running machine.
