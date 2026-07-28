# 07 — Scripts & Experiments

**One-line:** `scripts/` is the experiment layer — ~50 runnable entry points that wire the `tomato_fl` library (loaders, features, federation, rules, LLM prompting) into concrete benchmark runs, each writing a resumable JSON artifact under `00_eda/`.

**Source files (all under `scripts/`, at the repo root):**
- Shared eval harnesses (imported by others): `run_showwork_eval.py`, `run_milk.py`, `run_rulefit.py`, `run_arnab_multiseed.py`, `run_robustness.py`, `run_hybrid.py`
- Baselines / unified benchmark: `run_arnab_protocol.py`, `run_arnab_protocol_aggregators.py`, `run_paper_baselines.py`, `run_random_partition.py`, `run_unified_benchmark.py`, `run_allengines_fed.py`, `run_cross_tray_matrix.py`, `run_bspline.py`
- Hybrid / PSH: `run_hybrid.py` (also a shared harness), `run_flip_tray1.py`, `run_fewshot_curve.py`
- SDAAP: `fetch_sdaap.py`, `run_sdaap_bootstrap.py`
- Milk NIR: `run_milk.py`, `run_milk_cold_loto.py`, `run_milk_gradient.py`, `run_milk_gradient_showwork.py`, `run_milk_index_rulefit.py`, `run_milk_rulefit_linear.py`, `run_milk_showwork.py`
- Robustness / drift / conformal / ALE / selection / gate: `run_robustness.py`, `run_degrade_loto.py`, `run_drift.py`, `run_featcount.py`, `run_conformal.py`, `run_ale.py`, `run_selection_quality.py`, `run_gate_robustness.py`, `run_rule_verification.py`
- Agent: `run_agent.py`
- RuleFit / B-spline / feature-source A/B: `run_rulefit.py`, `run_feature_source_ab.py`, `run_featsrc_multiseed.py`, `run_ab_multiseed.py`, `run_zhou_showwork.py`, `analyze_feature_order.py`
- Multiseed / live runners: `run_multiseed.py`, `run_live_experiment.py`, `run_insight_loop_mock.py`, `smoke_mock.py`
- Detached orchestrators (Windows Scheduled Task wrappers): `run_multiseed_all.py`, `run_multiseed_detached.ps1`, `run_conformal_detached.py`, `run_prompting_ab_detached.py`, `run_prompting_combo_detached.py`, `run_random_partition_detached.py`, `run_unified_benchmark_detached.py`
- Plotting / figures / monitor: `make_spectrum_figure.py`, `plot_results.py`, `watch_progress.py`, `phase2_aggregation.py`

**Read this when:** you need to (a) reproduce or extend a published result, (b) find which script wrote a given `00_eda/*.json`, (c) add a new experiment following the house conventions (resumable atomic checkpoints, `_core_matrix` setup, in-fed vs cold-LOTO), or (d) understand which runs spend the NaviGator LLM budget vs which are free CPU.

**Related guides:**
- `docs/01_DATA_AND_FEATURES.md` — loaders/domains (`TomatoSpectraDomain`, `MilkNIRDomain`, `RandomPartitionDomain`, `SDAAPDomain`, `FeatureSourceDomain`, `Custom28Domain`), `compute_feature_matrix`, `bspline_features`, `pairwise_features`, `milk_features`.
- `docs/02_EVALUATION_AND_FEDERATION.md` — `_core_matrix`, `confusion_metrics`, the two protocols, `federated_nn` (FedAvg/FedProx/ELM), `fedavg_logistic_cold_transfer`.
- `docs/03_RULES_ANCHORS_HYBRID.md` — `RuleSet`, `fit_rule_oracle`, `anchors.consistent_features`, `hybrid_coefficients`, `hybrid_ensemble.PSHEnsemble`, `conformal`, `ale`, `rulefit`.
- `docs/04_SDAAP_LITERATURE.md` — the RAG bootstrap pipeline these scripts consume (`sdaap/bootstrap`, `SDAAPDomain`).
- `docs/05_AGENT_PACKAGE.md` — `tomato_fl.agent.*` that `run_agent.py` drives.
- `docs/06_LLM_PROMPTING_INSIGHT.md` — `round_loop.run_insight_refinement`, `RoundConfig`, show-work / reasoningbank / ExpeL prompting, `black_box_llm.BlackBoxLLM`.
- `docs/00_ORIENTATION.md` — the Tray1 shift story and the in-fed/cold vocabulary every script assumes.

---

## Purpose & role in the project

Everything in `tomato_fl/` is a library; `scripts/` is where research questions become runs. Each script is a thin driver that: builds the feature matrix + client partition via `_core_matrix` (or a domain-specific variant), loops over a grid of `{method × protocol × seed}` cells, checkpoints every completed cell atomically to a `00_eda/*.json`, and prints a summary table. The two protocols (in-fed per-client 70/30; cold-LOTO leave-one-tray-out) are re-implemented over and over with the same helpers, and a handful of scripts double as **shared libraries** — most notably `run_showwork_eval.py` (`eval_method`/`propose`/`atomic_write`/`_sss`), `run_milk.py` (`fit_logistic`/`fit_nn`/`fit_rulefit`/`in_fed`/`cross_client`), `run_rulefit.py` (`make_predictor`/`Head`/`_fed_l1`), and `run_arnab_multiseed.py` (`split_for_seed`/`fedavg_logistic_infed`). A new experiment almost always imports from those rather than re-deriving them.

Roughly a third of the scripts make **live NaviGator LLM calls** (there is **no** dollar cap — the "hard ~$25/key" claim was false, corrected 2026-07-27); most are marked `[0-API]` and run entirely on local CPU. Nearly every LLM script has a `--mock` (or `--no-llm` / `--fedavg-only`) flag that swaps in the deterministic stub for a wiring smoke. ⚠️ **REVERTED 2026-07-28 — the cap is REAL.** The API returns `budget_exceeded: Current cost 125.40, Max budget 25.0`. The 2026-07-27 retraction below was wrong; see CLAUDE.md constraint 2 and R107.

---

## Module-by-module

> **Convention legend used below.** `[0-API]` = never calls the LLM (local CPU only). `[LLM]` = spends NaviGator budget unless a mock flag is passed. `[LLM-opt]` = 0-API by default, LLM only for a specific method/flag. `[net]` = needs the public internet (not NaviGator). Every runner writes to `00_eda/<name>.json` unless `--out` overrides, and (unless noted) supports `--resume` with per-cell atomic checkpointing.

### The shared-harness dependency map (read first)

These four scripts are imported by most others. Two import idioms coexist and are a real gotcha:
- **Sibling import** (`sys.path.insert(0, scripts_dir); from run_X import ...`) — used by `run_ab_multiseed`, `run_featsrc_multiseed`, `run_feature_source_ab`, `run_milk*`, `run_robustness`, `run_degrade_loto`, `run_drift`, `run_featcount`, `run_fewshot_curve`, `run_flip_tray1`, `run_ale`, `run_allengines_fed`, `run_zhou_showwork`, `run_selection_quality`.
- **Package import** (`from scripts.run_X import ...`, needs repo root on `PYTHONPATH` and `scripts/` importable as a namespace package) — used by `run_hybrid`, `run_paper_baselines`, `run_random_partition`, `run_rule_verification`, `run_unified_benchmark`.

| Provider script | Public symbols reused elsewhere |
|---|---|
| `run_showwork_eval.py` | `METHODS`, `eval_method`, `propose`, `atomic_write`, `_sss` |
| `run_milk.py` | `fit_logistic`, `fit_nn`, `fit_rulefit`, `build`, `score`, `in_fed`, `cross_client`, `_ms`, `ALL` |
| `run_rulefit.py` | `make_predictor`, `Head`, `_fed_l1` |
| `run_arnab_multiseed.py` | `split_for_seed`, `fedavg_logistic_infed`, `atomic_write` |
| `run_robustness.py` | `AXES`, `CLASSICAL`, `degrade_cell`, `run_method`, `build_ctx` |
| `run_hybrid.py` | `build_hybrid` (used by `run_unified_benchmark`) |
| `run_milk_cold_loto.py` | `_best_f1_threshold` (used by `run_milk_index_rulefit`) |

---

### `scripts/run_showwork_eval.py` — [LLM] (shared harness)

- **What it does:** Single-seed evaluator for the "show-your-work" LLM rule methods on the tomato tray partition, computing **both** in-fed (per-tray 80/20) and cold-LOTO (mean of 4 held trays). Its `METHODS` dict and `eval_method`/`propose` functions are the backbone re-used by ~15 other scripts.
- **Run:** `python scripts/run_showwork_eval.py [--mock] [--methods llm_showwork rb_showwork ...] [--feat-src indices|bspline|both] [--sdaap --rag-artifact 00_eda/sdaap_rag.json] [--seed 0]`. Artifact: `00_eda/showwork_eval.json` (or `showwork_eval_<feat-src>.json`); prompt samples to `<out>.prompts.json`.
- **Key public API:**
  - `METHODS` — dict of **5** method configs: `verification` (reasoningbank propose → coefficient verify, ctok 128), `llm_showwork` (`llm` strategy + show-work, 512 tok), `rb_showwork` (reasoningbank + show-work), `sdaap` (reasoningbank + SDAAP bootstrap anchors), `llm_nofeat` (placebo: features masked). Each is `{strategy, show_work, verify, ctok, [sdaap], [mask]}`.
  - `propose(dom, Fc, subset, y, train_idx, clients, mcfg, seed, args) -> {"all": rules, "default": int, "prompts": [...], ["ver": {...}]}` — runs `run_insight_refinement`, returns grounded rules (+ coefficient-verification report if `mcfg["verify"]`).
  - `eval_method(name, mcfg, dom, Fc, subset, y, cidx, clients, seed, args) -> {"infed": {...}, "cold": {...}, "_prompts": [...]}` — the canonical single-cell evaluator returning per-tray + general accuracy, pooled + per-tray `confusion_metrics`, and (for verify methods) verified/unverified splits. **This is the function every A/B multiseed script calls per cell.**
  - `atomic_write(path, obj)` — tempfile + `os.replace` atomic JSON write (copied verbatim into ~20 scripts).
  - `_sss(idx, y, test_size, rs) -> (train_idx, test_idx)` — a single `StratifiedShuffleSplit` returning **original index arrays** (not positions).
- **Invariants / gotchas:** `args` passed to `eval_method`/`propose` is an `argparse.Namespace` the caller must populate with `client_model, aggregator_model, mock, concurrency, eval_examples, rounds, sdaap, capture_prompts` and optionally `feat_src, hide_values, attach_ranges` — callers build this Namespace by hand. `restrict_whitelist` is auto-enabled when `feat_src != "indices"`. `--feat-src bspline/both` is incompatible with `--sdaap` (mutually-exclusive feature bases; the script `sys.exit`s or drops the sdaap method). Positive class = diseased (1); default class = pooled-train majority.
- **Depends on / used by:** imports `round_loop`, `rules`, `rule_verification`, `hybrid_coefficients`, `evaluation._core_matrix`, domains. Used by `run_ab_multiseed`, `run_featsrc_multiseed`, `run_zhou_showwork`, `run_milk*_showwork`, `run_milk_cold_loto`, `run_flip_tray1`, `run_robustness`, `run_rulefit` (baseline_vote), and (`atomic_write`/`_sss` only) many more.

**— Baselines / unified benchmark —**

### `scripts/run_arnab_protocol.py` — [0-API]

- **What it does:** Reproduces Arnab Debnath's **in-federation** logistic protocol (no cold LOTO): per-tray local logistic, a cross-tray transfer matrix (model_i on tray_j), and FedAvg-in-federation, over CORE indices (C=10) and the full raw spectrum (C=1), averaged over `R=10` stratified splits. Prints his slides 9/10/13 as tables. No JSON output — console only.
- **Run:** `PYTHONPATH=<root> python scripts/run_arnab_protocol.py` (no args).
- **Invariants / gotchas:** `R` and `TEST_FRAC=0.3` are module constants. Dual-class trays only (Tray1/3/4/5); Tray2 (healthy-only byte-dup) excluded. FedAvg uses count/mean/var federated standardization then coefficient averaging — the same recipe copied into `run_arnab_multiseed.fedavg_logistic_infed`.

### `scripts/run_arnab_protocol_aggregators.py` — [LLM]

- **What it does:** The 6 LLM aggregators (`cluster, hybrid, llm, expel, reasoningbank, expelbank`) under Arnab's in-federation protocol at a **single** stratified split (seed 0, test 0.3), + a FedAvg-logistic baseline row. Derives one global ruleset from the pooled train splits, scores each tray's held-out test split.
- **Run:** `python scripts/run_arnab_protocol_aggregators.py [--aggregators ...] [--seed 0] [--resume] [--skip-preflight]`. Artifact: `00_eda/arnab_aggregators.json`.
- **Invariants / gotchas:** Per-aggregator atomic checkpoint. Preflight sends one live `gpt-oss-120b` "ok" probe unless `--skip-preflight`.

### `scripts/run_arnab_multiseed.py` — [LLM] (shared harness)

- **What it does:** Multiseed (default 5) version of the in-federation aggregator benchmark. Also the home of two widely-reused helpers.
- **Run:** `python scripts/run_arnab_multiseed.py [--seeds 5] [--aggregators ...] [--fewshot|--cot|--show-work] [--agg-cot|--agg-fewshot] [--resume]`. Artifact: `00_eda/arnab_multiseed<mode>.json` where `<mode>` encodes prompting flags (e.g. `_cot`, `_fewshot`, `_aggcot`).
- **Key public API:**
  - `split_for_seed(cidx, y, dual, seed) -> (train_idx, test_idx)` — per-tray `StratifiedShuffleSplit(test_size=0.3)` dict split. Reused by `run_hybrid`, `run_paper_baselines`, `run_random_partition`, `run_rule_verification`.
  - `fedavg_logistic_infed(X, y, train_idx, test_idx, dual, C=1.0) -> {"per_tray", "general_acc", "general_f1"}` — federated-standardized coefficient-averaged logistic scored on each tray's test split. Reused by `run_random_partition`.
  - `atomic_write` — local copy.
- **Invariants / gotchas:** Prompting flags append to the output filename so different arms don't collide on `--resume`. Cells store `history` (per-round val_acc), `demos`, `aggregator_calls`.

### `scripts/run_paper_baselines.py` — [0-API]

- **What it does:** Dense **ceiling** baselines (R22) matching Zhou 2025: a genuine iterative weight-based FL trainer (`tomato_fl.federated_nn`) sweeping `model{logistic,mlp} × strategy{fedavg,fedprox,fedopt,fedadam} × rep{raw,bspline10} × partition{tray,random} × protocol{infed,cold_loto} × seeds` (up to 192 cells). Answers whether NN+FedProx on B-spline(10) reproduces ~0.93 and whether NN capacity helps or hurts the concept-inverted Tray1. All local torch CPU.
- **Run:** `python scripts/run_paper_baselines.py --seeds 3 [--models mlp --strategies fedprox fedopt --reps bspline10 --partitions random --protocols infed] [--resume]`. Artifact: `00_eda/paper_baselines.json`.
- **Invariants / gotchas:** Cell plan orders fast logistic cells before mlp for monotone progress; writes a time-weighted `progress` block using measured per-type durations + `PRIOR_S`. Structured plan entries (never re-parses the key, since `cold_loto` itself contains `_`). Uses `split_for_seed` from `run_arnab_multiseed`. Stores pooled + per-tray `confusion` from the same NN predictions.

### `scripts/run_random_partition.py` — [LLM-opt]

- **What it does:** R21 control — every method under BOTH the real tray partition and a class-stratified `RandomPartitionDomain` (Tray1's inverted samples spread across clients), identical Arnab in-fed protocol, to isolate how much of each method's gap is tray *structure* vs rule *expressiveness*. Methods = top-3 in-fed LLM (`llm_cot`, `expelbank`, `reasoningbank`) + FedAvg-logistic raw + B-spline references.
- **Run:** `python scripts/run_random_partition.py --seeds 3 [--fedavg-only] [--resume]`. `--fedavg-only` computes just the free FedAvg cells (0-API). Artifact: `00_eda/random_partition_control.json`.
- **Invariants / gotchas:** Time-weighted `progress` block (FedAvg cells ~instant, CoT cells slow). `_core_matrix` gives the tray features; B-spline computed from `tray_dom.ds.wavelengths`.

### `scripts/run_unified_benchmark.py` — [LLM-opt]

- **What it does:** R24 headline table — **every** method under one fixed, conformal-wrapped protocol, spanning the 2×2 grid `{tray,random} × {train_all,hold_out}` = `infed / cold_loto / insample / generalization`. Methods: NN+FedProx & FedAvg-logistic (dense, B-spline10), reasoningbank / cot_llm / expelbank (LLM rules, core), PSH hybrid (`build_hybrid` from `run_hybrid`), one-shot logistic + pooled-central refs.
- **Run:** `python scripts/run_unified_benchmark.py --seeds 3` (full, live) or `--no-llm` (free dense-only) or `--mock`. Artifact: `00_eda/unified_benchmark.json`.
- **Key structures:** `PROTOCOLS` (name→(partition,structure)), `make_views` (one fit/cal/test "view" per fold: 64/16 inner split for the conformal cal fold), `eval_dense`/`eval_llm`/`eval_hybrid`.
- **Invariants / gotchas:** Robust proto parse (`cold_loto` has `_`): `proto = next(p for p in PROTOCOLS if key.startswith(p+"_"))`. Every cell is conformal-reported (`conformal_report`, alpha 0.1, mondrian). `pooled_central` is explicitly the illegal (non-federated) ceiling. Imports `build_hybrid` via the **package** idiom (needs `PYTHONPATH`). Detached companion: `run_unified_benchmark_detached.py`.

### `scripts/run_allengines_fed.py` — [0-API]

- **What it does:** Federates the "all-engines" 28-feature representation (`Custom28Domain`) through the cross-tray LOTO protocol: `fedavg_logistic`, `nn_fedprox`, `rulefit_linear`, `fedsvm_svagg` (NVFlare SVMAssembler support-vector aggregation, replicated natively), plus centralized logistic & RBF-SVM ceilings, plus a centralized random-split RBF-SVM reference (the ~0.977 sanity check). Shows how much of the easy-split headline survives federation + Tray1 inversion.
- **Run:** `python scripts/run_allengines_fed.py [--methods ...] [--seeds 0 1 2] [--resume]`. Artifact: `00_eda/allengines_fed.json`.
- **Invariants / gotchas:** `fedsvm_svagg`: each client fits a local RBF-SVM → its support vectors; server unions SVs and fits one global SVM (same C=10, gamma="scale" as the centralized arm). Imports `run_milk` fit fns + `run_showwork_eval.atomic_write`. Tomato is balanced (~0.54 pos) so accuracy is meaningful.

### `scripts/run_cross_tray_matrix.py` — [LLM]

- **What it does:** Rule analog of Arnab's slide-10: train ONE local insight set per tray (loop run as a single-client federation on that tray's train split) and apply it to every tray's test split. `cell[a][i][j]` = accuracy of aggregator `a`'s tray-`i` rules on tray-`j`. Diagonal = in-distribution, off-diagonal = transfer, sub-chance off-diagonal = inversion. A free deterministic `tree_oracle` matrix is computed first.
- **Run:** `python scripts/run_cross_tray_matrix.py [--aggregators cluster hybrid llm expel] [--resume]`. Artifact: `00_eda/cross_tray_matrix.json`.
- **Invariants / gotchas:** Same split as `run_arnab_protocol_aggregators` (seed 0, test 0.3) so diagonals line up. Per-(aggregator, source-tray) checkpoint.

### `scripts/run_bspline.py` — [0-API]

- **What it does:** B-spline representation study — compares feature *representations* head-to-head on non-LLM baselines under both protocols: raw 300-band, 30 named indices, 10 core indices (the script's `indices23`/`core8` JSON keys are stale labels — it slices all 30 / all 10 dynamically), B-spline(10) `{norm=mean, none}`, B-spline(13). Models: FedAvg-logistic (realizable), pooled-logistic (ceiling), depth-3 tree. Answers whether B-spline lifts normal trays toward 0.87–0.93 while the inverted Tray1 still collapses.
- **Run:** `python scripts/run_bspline.py --seeds 3 [--n-basis 10 13]`. Artifact: `00_eda/bspline_compare.json`.
- **Invariants / gotchas:** FedAvg helpers copied **verbatim** from `run_conformal.py` so numbers are byte-comparable; COLD FedAvg standardizes over dual-class training trays only (raw MEAN≈0.735, ~0.003 below `evaluation.fedavg_logistic_cold_transfer`'s 0.738 which folds in Tray2). IN-FED trains on the full 70% (raw MEAN≈0.836, the Arnab anchor, not run_conformal's calibration-reduced ~0.80). `_summ` attaches MEAN / NORMAL_MEAN (non-Tray1) / Tray1.

**— Hybrid / PSH —**

### `scripts/run_hybrid.py` — [LLM-opt] (shared harness)

- **What it does:** Parameter-Space Hybrid (R23) — clients share only logistic coefficients; a sign detector (`detect_inverted_clients`) flags the concept-inverted client; a routed `PSHEnsemble` predicts (consensus dense for normal, the inverter's own model in-fed, transfer-safe discrete rules cold), wrapped in conformal. Runs both partitions (tray, random) and both protocols (infed, cold_loto). `--llm` adds the aggregator-LLM coefficient-analysis ablation.
- **Run:** `python scripts/run_hybrid.py --seeds 3 [--llm] [--partitions tray random] [--protocols infed cold_loto] [--k-label 10] [--resume]`. Artifact: `00_eda/hybrid_psh.json` **regardless of `--llm`** (the output path is not suffixed; `--llm` only adds the LLM coefficient-analysis ablation into the same file — pass `--out` to keep the arms in separate files).
- **Key public API:** `build_hybrid(Fc, y, train_idx, clients, subset, llm=None) -> (PSHEnsemble, meta)` — extract per-client coefs → detect inverted → consensus(excluding flagged) + per-client models + transfer-safe anchor rules. **Reused by `run_unified_benchmark.eval_hybrid`.**
- **Invariants / gotchas:** Safe-feature selection includes the inverter (a feature is transfer-safe only if its direction holds even on the inverted regime), but rule thresholds come from NORMAL trays only. Imports `split_for_seed` via the **package** idiom.

### `scripts/run_flip_tray1.py` — [LLM-opt]

- **What it does:** ORACLE probe — invert Tray1's labels everywhere (train+test) and ask whether the wall disappears. Runs each method base vs flipped under both protocols. **How to read it:** held-out-Tray1-flipped is arithmetic (= 1−base, since Tray1 not in training); the REAL signals are cold-normals (Tray1 de-inverted as a training client) and in-fed. Mechanism probe / upper bound only (flipping needs labels — unavailable label-free).
- **Run:** `python scripts/run_flip_tray1.py [--methods fedavg_logistic nn_fedprox rulefit_linear rulefit_sdaap] [--seeds 0 1 2]`; `--methods rb_showwork_sdaap` adds the live LLM arm. Artifact: `00_eda/flip_tray1.json`.
- **Invariants / gotchas:** Default methods are all `[0-API]`; only `rb_showwork_sdaap` spends LLM. `INVERTED="Tray1"` is hard-coded — the flip is applied to *all* of Tray1's rows (train + test), so this is a **pure/global** concept-inversion oracle, not a subset probe. Reuses `run_milk.fit_logistic/fit_nn`, `run_rulefit.make_predictor`, `run_showwork_eval.propose`. (Cross-reference to a specific R-number / orientation claim is unverified from this file.)

### `scripts/run_fewshot_curve.py` — [LLM-opt]

- **What it does:** Few-shot recovery curve under concept shift — feed k labeled examples FROM the held-out inverted tray to each method and measure recovery on the remaining held-tray points. Arms: `global` (consensus logistic, label-free), `local_logit` (fit on the k labels), `psh_router` (route local if coefficient-sign inverted), `llm_icl` (gpt-oss-120b in-context, told to trust the examples over vegetation-index priors). k ∈ {0,2,5,10,20}.
- **Run:** `python scripts/run_fewshot_curve.py [--mock] [--seeds 0 1 2 3 4] [--llm-trays Tray1] [--ks 0 2 5 10 20]`. Artifact: `00_eda/fewshot_curve.json`.
- **Invariants / gotchas:** Classical arms 0-API over all 4 trays × N seeds; `llm_icl` spends LLM on Tray1 × 3 seeds only. Anchor result (R52): local_logit recovers Tray1 (~0.83@k5), llm_icl never does (~0.5, all-healthy), the old 0.785 PSH number is STALE. `_inversion_score` mirrors `PSHEnsemble._is_inverted_vs_consensus`.

**— SDAAP (literature retrieval) —**

### `scripts/fetch_sdaap.py` — [net, 0-LLM]

- **What it does:** One-time vendor of the SDAAP database (label corpus + released Q/label pairs + instructions) from GitHub into `tomato_fl/sdaap/data/`; converts the two xlsx to CSV (so runtime never needs openpyxl) and records source URLs + SHA256 in `PROVENANCE.md`.
- **Run:** `python scripts/fetch_sdaap.py [--force]`. Writes into `tomato_fl/sdaap/data/` (not `00_eda/`). Requires internet + `openpyxl`/`pandas`.
- **Invariants / gotchas:** `--force` re-downloads. Lands under `Tomato Data FL` only (never touches the read-only `Tomato Data 2024`).

### `scripts/run_sdaap_bootstrap.py` — [LLM]

- **What it does:** The central-server bootstrap (R26). Stage 1: RAG (`sdaap.bootstrap.run_rag`) — NL diagnosis need → entities (LLM1 = llama-3.1-8b) → retrieved papers → recommended indices (LLM2 = gpt-oss-120b). Stage 2: apply to the current federation — compute candidate features, per-candidate transfer-gate verdicts (survived/inverted with per-tray AUC), thresholds, and per-index CoT worked-examples the server would send clients.
- **Run:** `python scripts/run_sdaap_bootstrap.py --need "tomato leaf disease, VIS-NIR reflectance, unspecified disease" [--mock] [--min-margin 0.05]`. Artifacts: `00_eda/sdaap_rag.json` (the cacheable "once" RAG output every downstream eval consumes) **and** `00_eda/sdaap_bootstrap.json` (RAG applied to the federation).
- **Invariants / gotchas:** `--agg-max-tokens` default 4096 — gpt-oss returns EMPTY content below ~256 and 1024 was too low (silent fallback). `sdaap_rag.json` is the prerequisite artifact for the `sdaap` arm of `run_showwork_eval`/`run_ab_multiseed`, and for `SDAAPDomain(...)` in `run_robustness`/`run_drift`/`run_degrade_loto`/`run_flip_tray1`/`run_rulefit --domain sdaap`.

**— Milk NIR —**

### `scripts/run_milk.py` — [0-API] (shared harness)

- **What it does:** The full federated tomato stack ported to milk NIR mastitis via `MilkNIRDomain` (B-spline features; label = SCC>200; clients = week SET or cow). Methods: `fedavg_logistic`, `rulefit` (linear+tree over B-spline), `nn_fedprox`. Protocols: in_fed (60/20/20) + cross_client LOTO. Reports recall/precision/AUC (mastitis ~20% positive) + conformal selective-accuracy.
- **Run:** `python scripts/run_milk.py [--csv <path>] [--group SET|Cow_ID] [--cow-clients N] [--scc-thresh 200] [--methods ...] [--seeds 0 1 2]`. Artifact: `00_eda/milk_nir.json`. Default CSV is the hard-coded `Milk Near Infared Data\data_table.csv`.
- **Key public API (reused widely):**
  - `fit_logistic(F, y, tr, clients) -> proba_fn|None` — per-client coefficient consensus over all columns.
  - `fit_rulefit(F, subset, y, tr, clients, C=1.0) -> proba_fn|None` — `[standardized linear | tree-rule activations]` fed L1.
  - `fit_nn(F, y, tr, clients, seed) -> proba_fn` — FedProx MLP (40 rounds, 4 local epochs, mu=0.01).
  - `build(method, ...)`, `score(proba_fn, F, cal_idx, te_idx, y)`, `in_fed(...)`, `cross_client(...)`, `_ms(xs, k)`, `ALL`.
- **Invariants / gotchas:** `proba_fn` takes **feature-row arrays** (`F[idx]`), returns `(n,2)`. Positive = mastitis. Reused by `run_robustness`, `run_drift`, `run_featcount`, `run_flip_tray1`, `run_allengines_fed`, `run_milk_gradient`, `run_milk_cold_loto`.

### `scripts/run_milk_cold_loto.py` — [LLM-opt]

- **What it does:** Cold-LOTO mastitis across two partitions (week SET / cow Cow_ID). Methods: `fedavg_logistic`, `centralized_logistic` (ceiling), `nn_fedprox`, `rulefit_linear`, `fedsvm_svagg`, + `rb_showwork` (LLM rules over core4 named bands with `attach_ranges`). Metrics AUC/F1/recall/precision; `--tune-threshold` picks the decision threshold on a leakage-clean validation slice of the training clients and reports @0.5 vs tuned side by side.
- **Run:** `python scripts/run_milk_cold_loto.py --group SET` or `--group Cow_ID --cow-clients 5 --methods rb_showwork --resume [--tune-threshold]`. Artifact: `00_eda/milk_cold_loto[_tuned]_<group>.json`.
- **Key public API:** `_best_f1_threshold(pv, yv)` — validation-F1-maximizing threshold grid (reused by `run_milk_index_rulefit`).
- **Invariants / gotchas:** Classical arms 0-API (3 seeds); `rb_showwork` LLM (1 seed, hard rules → no AUC). Explicit disjoint-set assertions guard fit/validation/test leakage. `rb_showwork` skipped under `--tune-threshold` (no probability to threshold).

### `scripts/run_milk_gradient.py` — [0-API]

- **What it does:** Difficulty-gradient — same pipeline/samples/clients, sweeping the label across milk compounds (Fat/Prot/Lact/Urea via median split) + SCC_med + SCC>200. Point: NIR sees fat strongly, SCC weakly, so recovering the ordering fat>protein>lactose>urea>SCC turns the mastitis "failure" (~0.65 AUC) into the hard end of a systematic gradient. B-spline features computed once (label-independent), label swapped per target.
- **Run:** `python scripts/run_milk_gradient.py [--group SET] [--methods ...] [--targets Fat Prot ...]`. Artifact: `00_eda/milk_gradient.json`. Reuses `run_milk.in_fed/cross_client/_ms/ALL` verbatim.

### `scripts/run_milk_gradient_showwork.py` — [LLM]

- **What it does:** Layer-2 interpretability of the composition gradient — show the LLM the SAME neutral single-band NIR menu (fat/protein/lactose/water bands) with per-class training medians and natural labels (`low_fat/high_fat`, not disease), and test whether it **cites the physically-correct band** per target (fat→1210/1150, protein→1500/1020, lactose→1060).
- **Run:** `python scripts/run_milk_gradient_showwork.py [--mock] [--targets Fat Prot Lact] [--methods rb_showwork llm_showwork] [--seeds 0 1 2]`. Artifact: `00_eda/milk_gradient_showwork.json` (+ `.prompts.json`).
- **Invariants / gotchas:** `COMPOSITION_MENU`/`EXPECT` are module constants; hit = any cited menu feature ∈ `EXPECT[target]`. `attach_ranges` ON by default.

### `scripts/run_milk_index_rulefit.py` — [LLM-opt]

- **What it does:** LLM-composite-indices → RuleFit on milk. An LLM proposes complex composites (ratios/NDs/continuum-depths a tree can't invent) seeded from observed bands in a prior show-work run; RuleFit fits thresholds. Compares three bases per target: `composite` (LLM), `bank` (hand-named), `bspline` (raw). AUC + F1@0.5 + F1@val-tuned.
- **Run:** `python scripts/run_milk_index_rulefit.py [--mock] --target Fat [--seeds 0] [--force-propose]`. Artifacts: `00_eda/milk_index_rulefit_<target>.json`; proposed indices cached in `00_eda/milk_index_rag.json`.
- **Invariants / gotchas:** `--mock` uses a deterministic composite proposer (0-API); live spends LLM (proposal only). Reuses `run_rulefit.make_predictor`, `run_showwork_eval._sss`, `run_milk_cold_loto._best_f1_threshold`. Observation seed read from a `milk_gradient_showwork.json`/`milk_showwork_sweep.json`.

### `scripts/run_milk_rulefit_linear.py` — [0-API]

- **What it does:** Ports the tomato R31 headline config (`rulefit_linear` = B-spline linear backbone + named-rule overlay, which broke 0.90 on tomato) to milk, vs `rulefit_treeonly`, `dense_bspline`, `dense_named`. 3 seeds, in-fed (per-week 80/20) + cross-week LOTO; prints the learned named rules. Reuses `run_rulefit.make_predictor` verbatim.
- **Run:** `python scripts/run_milk_rulefit_linear.py [--target SCC|Fat] [--seeds 0 1 2]`. Artifact: `00_eda/milk_rulefit_linear.json`.
- **Invariants / gotchas:** All 15 named bands (`MF.FEATURE_NAMES`) as the rule menu; pooled cross confusion (tp/fp/tn/fn) summed over seeds for MCC.

### `scripts/run_milk_showwork.py` — [LLM]

- **What it does:** Ports the interpretable-rule LLM methods (rb_showwork/llm_showwork) to milk NIR via `MilkNIRDomain(feature_mode='named')` with a dairy-scientist persona and literature-grounded milk features. `--feature-source core` uses hand-curated `MILK_SUBSETS`; `--feature-source sdaap` synthesizes a bank from the retrieved SDAAP milk-NIR corpus. in-fed + cross-week LOTO.
- **Run:** `python scripts/run_milk_showwork.py [--mock] [--methods rb_showwork] [--subsets core8] [--feature-source core|sdaap] [--target SCC|Fat] [--attach-ranges] [--hide-values]`. Artifact: `00_eda/milk_showwork.json` (+ `.prompts.json`); SDAAP bank cached to `00_eda/milk_sdaap_bank.json`.

**— Robustness / drift / conformal / ALE / selection / gate —**

### `scripts/run_robustness.py` — [LLM-opt] (shared harness)

- **What it does:** Data-robustness stress test on the tomato RANDOM partition (no concept shift): degrade TRAIN rows only along 5 axes (`few_data, missing, noise, label, band_drop`), score every method on a FIXED clean test set, report degradation curves + retention. Methods: `fedavg_logistic, nn_fedprox, rulefit_linear, rulefit_sdaap` (all 0-API) + `rb_showwork` (LLM).
- **Run:** `python scripts/run_robustness.py [--mock] [--methods ...] [--axes ...] [--seeds 0..4] [--rb-seeds 3] [--resume]`. Artifact: `00_eda/robustness_curves.json`.
- **Key public API:** `AXES` (dict of axis→levels, index 0 = clean), `CLASSICAL`, `build_ctx(seed, K, sdom)`, `degrade_cell(axis, li, level, ctx, sdom, seed)`, `run_method(method, reps, y_fit, tr, ctx, X_rep, sdom, seed, rb_mock, rb_args)`. **`degrade_cell`/`run_method`/`AXES`/`CLASSICAL` reused by `run_degrade_loto`; `build_ctx` reused by `run_drift`.**
- **Invariants / gotchas:** Test set never degraded (clean-test scoring). `rb_showwork` wraps the degraded spectrum in `DG.DegradedDomain`. Uses `SDAAPDomain(--rag)` for the sdaap composites.

### `scripts/run_degrade_loto.py` — [0-API]

- **What it does:** B1 — the same degradations under **cold LOTO** (train on all-but-one tray, test the whole held tray). Hypothesis: on the inverted Tray1 a model fits the inverted training P(y|x) and is confidently wrong, so degrading the fit pushes predictions toward chance → retention goes non-monotone / >1 on Tray1 while staying <1 on normal trays (the wall flips the sign of robustness). Reuses `run_robustness.degrade_cell`/`run_method` unchanged; only the context is tray-LOTO.
- **Run:** `python scripts/run_degrade_loto.py [--methods CLASSICAL] [--held Tray1] [--seeds 0 1 2] [--resume]`. Artifact: `00_eda/degrade_loto.json`. Classical-only (0-API).

### `scripts/run_drift.py` — [0-API]

- **What it does:** Induced covariate-drift foil (the mirror of the Tray1 concept shift). Apply synthetic cross-instrument drift (`tomato_fl.drift`) to TEST rows only (P(x) changes, P(y|x) intact), train a federated logistic on clean train, measure per-representation retention for `Fc` (scale-invariant indices), `Cbs` (B-spline shape), `Fsc` (SDAAP composites), and the AUC-sign gate's flip-count. Thesis: under covariate drift the gate does NOT fire and scale-invariant indices retain more than shape-coding B-splines.
- **Run:** `python scripts/run_drift.py [--modes ...] [--seeds 0..4] [--resume]`. Artifact: `00_eda/drift_curves.json`. Reuses `run_milk.fit_logistic` + `run_robustness.build_ctx`.

### `scripts/run_featcount.py` — [0-API]

- **What it does:** E1 — rank the full index bank by single-feature |AUC−0.5| on training data, take top-k, fit a federated logistic, sweep k ∈ {1,2,4,8,16}. In-fed uses the random partition, cold uses LOTO. Question: does the in-fed "more features help" monotonicity REVERSE under cold transfer to Tray1 (accuracy peaks at small k, "less is more under shift")?
- **Run:** `python scripts/run_featcount.py [--seeds 0..4] [--n-clients 4]`. Artifact: `00_eda/featcount.json` (plain `json.dump`, not the atomic/resume pattern). Reuses `run_milk.fit_logistic`, `run_showwork_eval._sss`.

### `scripts/run_conformal.py` — [LLM-opt]

- **What it does:** Conformal prediction layer, COLD + IN-FED, both bases (`rule` = LLM aggregators' vote-margin nonconformity; `prob` = FedAvg-logistic 1−p(y|x)). Reports per tray coverage (target 1−alpha), abstain rate, selective vs hard accuracy, and (cold) few-label coverage at k∈{5,10,20}.
- **Run:** `python scripts/run_conformal.py --seeds 1 --protocol both --aggregators llm reasoningbank expel expelbank --alpha 0.1 [--mock] [--bases rule prob]`. Artifact: `00_eda/conformal_full.json` (`conformal_full_mock.json` when `--mock`).
- **Invariants / gotchas:** `prob` base is 0-API even live; only the `rule` base spends LLM. FedAvg helpers here are the canonical copy that `run_bspline` mirrors. Detached companion: `run_conformal_detached.py` (EXPECTED=120 cells).

### `scripts/run_ale.py` — [0-API]

- **What it does:** Per-tray ALE (Accumulated Local Effects) on the CORE features — a correlation-robust, coefficient-free view of the Tray1 inversion. Three arms: per-tray logistic ALE (validation: slope sign should match sign(AUC−0.5) and reproduce `detect_inverted_clients`), per-tray FederatedRuleFit ALE (new nonlinear inversion evidence), and global RuleFit ALE. Cross-checks the ALE inversion flag against the coefficient detector + per-tray AUC.
- **Run:** `python scripts/run_ale.py [--bins 8]`. Artifact: `00_eda/ale_curves.json`. Uses `tomato_fl.ale`, `tomato_fl.rulefit`, `anchors.per_tray_feature_auc`, `hybrid_coefficients.detect_inverted_clients`.

### `scripts/run_selection_quality.py` — [LLM-opt]

- **What it does:** E2 — does the LLM SELECT transferable features better than classical importance? Three selectors (LLM biology prior via one data-free gpt-oss-120b call; `reg` = |consensus coefficient|; `train_auc` = mean |AUC−0.5|) each rank the 30-feature bank WITHOUT seeing the held tray; scored against the held tray's TRUE transfer behavior (`train_direction × (AUC_held − 0.5)`) via Spearman + precision@K for non-inverting features.
- **Run:** `python scripts/run_selection_quality.py [--mock] [--K 8] [--margin 0.03]`. Artifact: `00_eda/selection_quality.json`. `--mock` uses a deterministic disease-pigment ranking (0-API); live spends ONE LLM call shared across folds.

### `scripts/run_gate_robustness.py` — [0-API] — **CURRENTLY BROKEN (NameError)**

- **What it does (intended):** E2 — how much training-data corruption before the transfer gate (`anchors.consistent_features`) stops isolating Tray1's inversion, i.e. drops a true anchor (false negative) or admits a Tray1-inverting feature into the "safe" set (false positive)? Degrade every dual-class tray, recompute core indices + gate, compare to the clean reference anchor set.
- **Run (intended):** `python scripts/run_gate_robustness.py [--seeds 0..4]`. Intended artifact: `00_eda/gate_robustness.json` (plain `json.dump`).
- **Invariants / gotchas:** **Line 66 references `_AXIS_OFF[axis]` which is never defined anywhere in the repo** — the RNG-offset loop will raise `NameError` on the first non-clean cell. The docstring/comment says a "fixed map" was meant to replace the per-process-salted `hash(str)`; the map itself is missing. A note in the file exists (`00_eda/gate_robustness.json`) suggesting it ran before, so the dict may have been dropped in an edit. **Verify before running; this script cannot execute as-is.**

### `scripts/run_rule_verification.py` — [LLM-opt]

- **What it does:** R25 — reasoningbank PROPOSES rules; per-client logistic coefficients VERIFY them for transfer-safety (`rule_verification.verify_rules` → SAFE/INFED/REJECT). COLD uses transfer_safe rules only; IN-FED uses accuracy+consistent. Measures whether verification improves cold transfer vs unverified reasoningbank; persists the per-rule verdict report + conformal selective-accuracy.
- **Run:** `python scripts/run_rule_verification.py --seeds 3 [--mock] [--protocols infed cold_loto]`. Artifact: `00_eda/rule_verification.json`. Imports `split_for_seed` via the **package** idiom.

**— Agent —**

### `scripts/run_agent.py` — [LLM-opt]

- **What it does:** Phase-7 single entrypoint — raw spectra + a free-text question → a federated result, driving the `tomato_fl.agent` package. Pipeline: ingest (CSV → `SpectralTask`, ascending grid enforced) → resolve (grid → curated bank via `registry.resolve`, refuses grids no bank covers) → **verify** the bank against the same contract suite that judges generated code → fit (`fedavg_logistic` / federated ELM / centralized reference) → **gate** (transfer-safety anchors, REPORT-ONLY, computed on TRAINING FOLDS ONLY, AFTER the fits) → report. `--llm` adds one framing call (target/class-name/detectability from the question).
- **Run:** `python scripts/run_agent.py --data <csv> --target SCC --groups SET --question "which cows have mastitis?" [--spectra-prefix Trans_Tot_ --wavelength-range 960 1690]` **or** `python scripts/run_agent.py --domain tomato --question "..."`. Writes the report JSON to `--out` (no default `00_eda` path; console table always printed).
- **Key public API:** `load_csv_task(...)`, `load_domain_task(domain, question)`, `verify_bank(task, bank)`, `transfer_gate(Fc, y, subset, tr, min_margin=0.05)`, `frame_with_llm(...)`, `run_task(task, meta, seeds, min_margin)`.
- **Invariants / gotchas:** `--data` (with `--target`+`--groups`) XOR `--domain` (mutually exclusive, required). Median binarization is strict (`tv > thr`) → ties fall to class 0, so `majority_baseline` (not 0.5) is the chance line reported; read accuracy against it. `--spectra-prefix` **requires** `--wavelength-range` (prefix columns carry no band centres; guessing would mis-place every band lookup). The gate is diagnostic (does NOT filter the fitted features) and computed after fits — the header explicitly disavows an earlier "gated result" framing. `cold_loto` at `train_frac=1.0` makes folds seed-independent → fedavg_logistic seed_sd is 0 by construction; only fed_elm varies. `class_names` must be a **dict** `{0:..,1:..}` (a tuple constructs silently but detonates later). See `docs/05_AGENT_PACKAGE.md`.

**— RuleFit / B-spline / feature-source A/B —**

### `scripts/run_rulefit.py` — [LLM-opt] (shared harness)

- **What it does:** Federated RuleFit vs LLM-vote baseline vs dense ceiling. The headline finding: LLM-rule vote caps ~0.81, dense/rules on named indices cap ~0.85, but the ~0.93 signal is LINEAR in B-spline shape coefficients — `rulefit_linear` (B-spline linear terms + interpretable named rules) recovers it. Protocols: in_sample (60/20/20) + generalization (leave-one-random-client-out), on the random partition (or `--domain tomato|sdaap` for the tray partition).
- **Run:** `python scripts/run_rulefit.py [--mock] --methods rulefit_treeonly dense_logistic rulefit_linear [baseline_vote rulefit_llm_tree rulefit_oracle] [--features core|all|bspline] [--domain random|sdaap|tomato] [--gate] [--seeds 0 1 2]`. Artifact: `00_eda/rulefit_random.json` (or `rulefit_sdaap[_gated].json` / `rulefit_tomato.json` per `--domain`).
- **Key public API:**
  - `@dataclass Head` — linear head over a precomputed matrix `M`; `.proba(idx)`, `.predict(idx)`, `.n_active()`, `.readout(top)` (weighted named rules). For `rulefit_linear`, `M = [linear terms | rule activations]` and `vocab` aligns to the last columns.
  - `make_predictor(method, feat, dom, args, seed, y, train_idx, clients) -> Head|None` — **the reused predictor factory**. `feat` is a dict `{Fc, subset, Cbs, Xf, xnames, [F, names]}`; `args` a Namespace with `C, threshold_grid, mock`. `dense_logistic` = FedAvg over `Xf`; `rulefit_linear` = the headline; `rulefit_treeonly`/`rulefit_llm_tree`/`rulefit_oracle` = rule-activation arms. **Reused by `run_milk`, `run_milk_cold_loto`, `run_milk_rulefit_linear`, `run_milk_index_rulefit`, `run_feature_source_ab`, `run_robustness`, `run_flip_tray1`.**
  - `_fed_l1(M, y, train_idx, clients, C)` — per-client L1 → size-weighted coefficient consensus (reused by `run_milk.fit_rulefit`).
- **Invariants / gotchas:** LLM only for `baseline_vote`/`rulefit_llm_tree`/`rulefit_oracle`; the 0-API methods run without a key. `--gate` applies `anchors.consistent_features` per fold on training trays only. `EPS=1e-9`, `VOCAB_CAP=400`.

### `scripts/run_feature_source_ab.py` — [0-API]

- **What it does:** E1 — does the LLM's CHOICE of complex feature beat other ways of sourcing the same class? Fixed learner (RuleFit tree-only and/or dense logistic), vary ONLY the input matrix across a prior-ladder: `A0_raw` (B-spline), `Rn_random` (random ratios, null floor), `Br_brute` (~1800 brute ratios→top-K), `L_llm`/`L_llm_fair` (LLM-synthesized composites), `E_expert`/`E_expert_ablate` (hand-bank ± the LLM's own proposals). Every arm re-selects features per fold on training trays only; transfer gate is an orthogonal axis (off & on). Metrics AUC + val-tuned F1 + diversity (effective rank / mean|corr|) + active-rule count.
- **Run:** `python scripts/run_feature_source_ab.py --mock` (0-API smoke) or `--seeds 0..4 --K 6 [--llm-artifact 00_eda/sdaap_rag_bactspot.json]`. Artifact: `00_eda/feature_source_ab.json`.
- **Invariants / gotchas:** Effectively 0-API — it consumes a **precomputed** LLM RAG artifact (`raw_indices`) or `MOCK_LLM_COMPOSITES`; it never calls the LLM live. `faithful_llm_compile` evaluates LLM formula strings safely (charset-whitelisted arithmetic + `R<nm>` tokens, empty namespace, no builtins). Deterministic fold offset uses `sorted(clients).index(held)` (NOT `hash(str)`, which is per-process salted). Reuses `run_rulefit.make_predictor`, `run_showwork_eval._sss/atomic_write`.

### `scripts/run_featsrc_multiseed.py` — [LLM]

- **What it does:** Multiseed A/B over the feature-SOURCE the LLM is SHOWN: `indices` (core index subset), `bspline` (B-spline coefficients via `FeatureSourceDomain`), `both`. Grid = methods{llm_showwork, rb_showwork} × sources × seeds. Non-`indices` arms gate the cited-rule whitelist to the shown subset.
- **Run:** `python scripts/run_featsrc_multiseed.py [--mock] [--sources indices bspline both] [--seeds 0 1 2] [--bspline-n 12] [--resume]`. Artifact: `00_eda/featsrc_ab_multiseed.json` (+ `.prompts.json`). Calls `run_showwork_eval.eval_method` per cell.
- **Invariants / gotchas:** The `indices` arm uses the plain `TomatoSpectraDomain` so it's byte-identical to the existing show-work run. Finding (R30): the LLM cites 0/12 raw B-spline coeffs when indices are present; bspline-only collapses to floor.

### `scripts/run_ab_multiseed.py` — [LLM]

- **What it does:** Multiseed A/B: static-PRI CoT (`static` arm) vs SDAAP-gated CoT (`sdaap` arm) on the show-work methods, with corrected parsers on both. Also carries the **feature-ordering confound test** (`--feature-order pri-first|pri-last|reverse|random`) that permutes where PRI sits in the SDAAP menu shown to the LLM.
- **Run:** `python scripts/run_ab_multiseed.py [--mock] [--arms static sdaap] [--seeds 0 1 2] [--feature-order ...] [--novel-only] [--resume]`. Artifact: `00_eda/sdaap_ab_multiseed.json` (or a custom name per feature-order used by `analyze_feature_order`). Requires `00_eda/sdaap_rag.json` for the `sdaap` arm.
- **Invariants / gotchas:** `state["config"]` records `sdaap_menu_order` + `pri_index` (audit trail of exactly what the LLM saw). Calls `run_showwork_eval.eval_method`.

### `scripts/run_zhou_showwork.py` — [LLM]

- **What it does:** Zhou-style RANDOM-partition eval of the static-PRI show-work methods — reproduces Zhou's in-sample (=our in-fed) and generalization (=our cold-LOTO) on the homogeneous class-stratified partition, each seed re-drawing the random partition. Static-PRI arm only (no SDAAP).
- **Run:** `python scripts/run_zhou_showwork.py [--mock] [--seeds 0 1 2] [--methods llm_showwork rb_showwork]`. Artifact: `00_eda/zhou_showwork.json`. Calls `run_showwork_eval.eval_method`; per-client breakdown is meaningless here (only the two headline numbers aggregated).

### `scripts/analyze_feature_order.py` — [0-API]

- **What it does:** Post-hoc analyzer for the feature-ordering confound test — reads three `00_eda/sdaap_order_{prifirst,prilast,random}.json` runs and reports (primary) citation stability (does rb_showwork cite PRI regardless of PRI's menu position?) and (secondary) whether accuracy spread across orders exceeds seed noise.
- **Run:** `python scripts/analyze_feature_order.py` (no args). Console only; reads existing JSONs (produced by `run_ab_multiseed --feature-order ... --out ...`).

**— Multiseed / live / mock runners —**

### `scripts/run_multiseed.py` — [LLM]

- **What it does:** Multiseed federated **cold-transfer** (LOTO): all 6 aggregators × N seeds → mean±SD, same pipeline/metric as `run_live_experiment`. Deterministic tree/pooled-logistic/FedAvg-logistic baselines computed once via `fedavg_logistic_cold_transfer`.
- **Run:** `python scripts/run_multiseed.py [--seeds 5] [--fewshot|--cot|--agg-cot|--agg-fewshot] [--resume]`. Artifact: `00_eda/multiseed<mode>.json`. Per-(aggregator, seed, fold) atomic checkpoint.

### `scripts/run_live_experiment.py` — [LLM]

- **What it does:** LIVE cold-transfer for ONE aggregator (run four times, one per aggregator). Per held-out tray: derive the global insight set from the OTHER trays, apply cold, record vs tree/logistic baselines. Atomic per-fold checkpointing (a 429 storm never loses completed folds). `--regime-conditional` routes insights by data regime + cross-tray anchors.
- **Run:** `python scripts/run_live_experiment.py --aggregator expel [--regime-conditional] [--fewshot|--cot] [--resume] [--budget N]`. Artifact: `00_eda/live_<aggregator><suffix>.json`.
- **Invariants / gotchas:** `preflight()` checks the `/models` list + a live gpt-oss "ok" probe. `--budget` caps aggregator calls. Concurrency default 8 (rate-limit-safe).

### `scripts/run_insight_loop_mock.py` — [0-API]

- **What it does:** End-to-end MOCK run of the insight-refinement loop (ZERO API) — prints a single-strategy (hybrid) per-round history, the aggregator comparison (`compare_aggregators`; the script labels it a "four-aggregator comparison"), size-vs-accuracy Pareto, baselines, cold-transfer LOTO, the regime-conditional ablation, and the oracle personalized upper bound. Asserts `res.aggregator_calls == 0`.
- **Run:** `PYTHONPATH=<root> python scripts/run_insight_loop_mock.py`. Console only (no artifact).

### `scripts/smoke_mock.py` — [0-API]

- **What it does:** End-to-end MOCK smoke of the client→server→prompt loop — load+dedup → features → per-tray rule oracle → server rule aggregation → LOTO eval → render prompts + mock-classify a few samples. Asserts the LLM is a mock with no api_key. Proves the pieces interlock before spending any NaviGator calls.
- **Run:** `PYTHONPATH=<root> python scripts/smoke_mock.py`. Console only.

**— Detached orchestrators (Windows Scheduled Task wrappers) —**

> These are thin, idempotent, multi-pass `--resume` self-heal wrappers launched by console-less `pythonw` via a Windows Scheduled Task so a run survives Claude Code session teardown and console Ctrl+C. Each loops `subprocess.run([...runner..., "--resume", "--skip-preflight", ...])` up to `MAX_PASSES` until an `EXPECTED` cell count is reached, appending to a `00_eda/*.log`. They do not compute anything themselves; they spend whatever budget the wrapped runner does.

### `scripts/run_multiseed_all.py` — [wrapper → LLM]
- Runs `run_multiseed.py` then `run_arnab_multiseed.py`, both `--resume --skip-preflight --seeds 3`. Log: `00_eda/multiseed_detached.log`.

### `scripts/run_multiseed_detached.ps1` — [wrapper → LLM]
- PowerShell equivalent of the above (cold `run_multiseed.py` then in-fed `run_arnab_multiseed.py`, `--resume --skip-preflight --seeds 3`). Same log file.

### `scripts/run_conformal_detached.py` — [wrapper → LLM]
- Drives `run_conformal.py --seeds 3 --protocol both --aggregators llm reasoningbank expel expelbank --bases rule prob`. `EXPECTED=120`, `MAX_PASSES=5`. Log: `00_eda/conformal_full.log`.

### `scripts/run_prompting_ab_detached.py` — [wrapper → LLM]
- Runs `run_arnab_multiseed.py --seeds 1` twice: once `--fewshot`, once `--cot --client-max-tokens 512`. `EXPECTED=7`. Outputs `arnab_multiseed_fewshot.json` / `arnab_multiseed_cot.json`. Log: `00_eda/prompting_ab.log`.

### `scripts/run_prompting_combo_detached.py` — [wrapper → LLM]
- Four client×aggregator prompting combos (hybrid+llm only): `fewshot+aggfewshot`, `cot+aggcot`, `fewshot+aggcot`, `cot+aggfewshot`. `EXPECTED=3`. Log: `00_eda/prompting_combo.log`.

### `scripts/run_random_partition_detached.py` — [wrapper → LLM]
- Fills the 18 live LLM cells of `run_random_partition.py --seeds 3` (FedAvg cells usually pre-present from a `--fedavg-only` pass). `EXPECTED=30`, `MAX_PASSES=5`. Log: `00_eda/random_partition_control.log`.

### `scripts/run_unified_benchmark_detached.py` — [wrapper → LLM]
- Fills the 36 live LLM cells of `run_unified_benchmark.py --seeds 3` (dense/ref/hybrid usually pre-present from `--no-llm`). `EXPECTED=96`, `MAX_PASSES=6`. Log: `00_eda/unified_benchmark.log`.

**— Plotting / figures / monitor / legacy —**

### `scripts/make_spectrum_figure.py` — [0-API]
- **What it does:** Presentation figure — mean healthy vs diseased VIS/NIR spectrum ±1 SD with the 928–953 nm NIR window highlighted. **Run:** `PYTHONPATH=<root> python scripts/make_spectrum_figure.py`. Outputs `figures/healthy_vs_diseased_spectrum.{png,svg}`. Uses `data_spectra.load_dataset(clip_saturation=True)`; deck palette hard-coded; needs Calibri/Carlito/DejaVu.

### `scripts/plot_results.py` — [0-API]
- **What it does:** Generates the multiseed visualizations from `00_eda/multiseed.json` + `00_eda/arnab_multiseed.json`: `training_trajectory.png/svg` (per-round val_acc by aggregator, mean±SD) and `multiseed_comparison.png/svg` (final cold + in-fed vs FedAvg bars). **Run:** `python scripts/plot_results.py`. Outputs under `00_eda/figures/`. Hard-codes FedAvg anchor lines 0.738 (cold) / 0.836 (in-fed).

### `scripts/watch_progress.py` — [0-API]
- **What it does:** Live terminal monitor (15 s refresh) reading `00_eda/multiseed.json` + `arnab_multiseed.json`, showing per-aggregator seeds done vs expected + currently-running cell. **Run:** `python scripts/watch_progress.py` (no PYTHONPATH needed). Read-only; Ctrl+C to stop. (Note: memory `no-cron-monitoring` — the user checks runs by hand; don't wire this into a cron.)

### `scripts/phase2_aggregation.py` — [0-API]
- **What it does:** Phase-2 (zero-API) study: does SEMANTIC rule clustering + personalization beat v0 structural consensus and recover the Tray1 gap? Protocol A = cross-client LOTO transfer (v0 struct | semantic | union | raw-logistic); Protocol B = federated personalization (global-only | local-only | personalized). Console only. **Run:** `PYTHONPATH=<root> python scripts/phase2_aggregation.py`. Uses `server_rules.aggregate_rules`, `server_semantic.aggregate_rules_semantic/personalize`, `fit_rule_oracle`. (Older-generation aggregation code — the current pipeline is `round_loop` + the 6 named aggregators.)

---

## Data structures & contracts

Implementers extending these scripts must match a few recurring shapes:

- **`_core_matrix(domain)` return tuple** (from `evaluation`): `(F, names, subset, Fc, y, groups, ci)` where `F` = full feature matrix, `names` = all feature names, `subset` = the core/menu subset, `Fc` = `F[:, core_idx]` (the matrix rules/logistics fit on), `y` = int labels (1 = positive/diseased/mastitis), `groups` = per-row client label array, `ci` = core column indices. **Every runner destructures exactly this.** After it, the near-universal idiom is `cidx = {g: np.where(groups==g)[0] ...}` then `clients = [c for c in sorted(cidx) if len(set(y[cidx[c]]))==2]` (dual-class clients only).
- **`eval_method(...)` return** (`run_showwork_eval`): `{"infed": {...}, "cold": {...}, "_prompts": [...]}`. `infed` (non-verify) = `{"per": {tray:acc}, "general": float, "rules": [text], "confusion": pooled+per_tray}`. `cold` = `{"held": {tray: {"all_acc", "n_all", "confusion", ...}}, "MEAN_all": float, "confusion": pooled}`. Verify methods add `unverified`/`verified` under `infed` and `MEAN_verified_safe` under `cold`.
- **`make_predictor(...)` returns a `Head`** (`run_rulefit`) with `.proba(idx)->(n,2)`, `.predict(idx)`, `.n_active()`, `.readout(top)`; `idx` are **row indices into the full dataset**, not row arrays.
- **`fit_*` predictors** (`run_milk`) return `proba_fn(F_rows)->(n,2)` taking **feature-row arrays** (`F[idx]`), or `None` if unfittable (single-class). Watch the index-vs-rows distinction between `run_rulefit` and `run_milk`.
- **`confusion_metrics(pred, y)`** (`evaluation`) → `{"accuracy","recall","specificity","precision","tp","fp","tn","fn"}`; positive = class 1. Stored per the standing rule (memory `save-confusion-metrics`).
- **Checkpoint JSON shape:** almost universally `{"cells": {<key>: <cell>}, "config": vars(args)[, "agg": {...}, "progress": {...}]}`. `--resume` reloads and skips present keys. Cell keys are pipe- or underscore-joined (`method|arm|seed`, `proto_part_method_sN`); underscore keys need care because `cold_loto` contains `_` (see `run_unified_benchmark`'s robust proto parse).
- **`RoundConfig`** (`round_loop`) is the LLM knob bundle every LLM script constructs — `strategy, client/aggregator provider+model, mock, concurrency, eval_examples_per_client, max_rounds, seed, fed_mode`, plus optional `show_work, client_max_tokens, fewshot/cot/*_k, agg_cot/agg_fewshot, sdaap_bootstrap, capture_prompts, mask_features, restrict_whitelist, hide_values, attach_ranges, regime_conditional`. See `docs/06_LLM_PROMPTING_INSIGHT.md`.

---

## How it connects to the rest of the system

- **In (data/features):** `TomatoSpectraDomain` / `MilkNIRDomain` / `RandomPartitionDomain` / `SDAAPDomain` / `FeatureSourceDomain` / `Custom28Domain` → `_core_matrix` → `(F, names, subset, Fc, y, groups, ci)`. B-spline via `bspline_features.compute_bspline_matrix(X, wl, n_basis, spectrum_norm)`; brute pairwise via `pairwise_features`; milk bands via `milk_features`.
- **Federation/learning:** `federated_nn.federated_train`/`FedConfig`/`federated_standardizer`, `agent.predictors.fit_elm_proba`, `hybrid_coefficients.extract_per_client_coefficients`/`consensus_coefficients`, and the script-local FedAvg helpers (`fit_fedavg_logit`, `fedavg_logistic_infed`).
- **Rules/anchors/hybrid:** `rules.RuleSet`/`fit_rule_oracle`, `anchors.consistent_features`/`per_tray_feature_auc`/`build_anchor_ruleset`, `hybrid_coefficients.detect_inverted_clients`, `hybrid_ensemble.PSHEnsemble`, `rulefit.*`, `conformal.*`, `ale.*`, `rule_verification.verify_rules`.
- **LLM boundary:** `round_loop.run_insight_refinement(dom, cfg, include_groups=, include_indices=)` is the single funnel; `black_box_llm.BlackBoxLLM(provider="navigator", model=...)` + `resolve_api_key()` are the preflight/probe. `sdaap.bootstrap.run_rag` (via `run_sdaap_bootstrap`) produces `00_eda/sdaap_rag.json` that the `sdaap`/`SDAAPDomain` arms consume.
- **Out (artifacts):** everything lands in `00_eda/*.json` (+ `.prompts.json` sidecars, `.log` files for detached runs); figures in `figures/` and `00_eda/figures/`. The single living results doc is `00_eda/RESULTS_LOG.md` (memory `results-log-doc`: append every experiment + a Run Log row).

---

## Gotchas & landmines specific to this subsystem

- **Two import idioms, easy to break.** Sibling-import scripts need to be run so `scripts/` is importable as itself (they `sys.path.insert` it); package-import scripts (`from scripts.run_arnab_multiseed import ...` in `run_hybrid`, `run_paper_baselines`, `run_random_partition`, `run_rule_verification`, `run_unified_benchmark`) need the **repo root** on `PYTHONPATH`. Mixing them up gives `ModuleNotFoundError`.
- **`run_gate_robustness.py` is broken** — undefined `_AXIS_OFF` at line 66 → `NameError` on the first degraded cell. Do not assume it runs.
- **In-fed vs cold-LOTO vs the FedAvg standardization set drift.** `run_bspline` documents that its COLD FedAvg (dual-class-train-only standardization, ~0.735) is ~0.003 below `evaluation.fedavg_logistic_cold_transfer` (0.738, which folds in single-class Tray2), and its IN-FED (full-70% train, 0.836) differs from `run_conformal`'s calibration-reduced in-fed (~0.80). Different scripts use subtly different FedAvg conventions — compare only within a script.
- **The default milk CSV path now comes from `tomato_fl.paths.MILK_CSV`** in every milk script (was a hardcoded Windows literal). Override per-run with `--csv`, or globally with the `MILK_CSV` / `TOMATO_DATA_ROOT` env vars.
- **Positive class = 1 everywhere** (diseased / mastitis / high-compound). Milk/SCC is ~20% positive, so accuracy ~0.80 is the trivial all-healthy floor — read recall/precision/AUC (the scripts say so repeatedly).
- **`hash(str)` is per-process salted** — several scripts explicitly avoid it for deterministic RNG offsets (`run_feature_source_ab` uses `sorted(clients).index(held)`; `run_gate_robustness` *tried* to via the missing `_AXIS_OFF`; the audit memory `audit-2026-07-17` mentions this class of bug). Don't reintroduce `hash()`-seeded reproducibility.
- **Preflight spends one live LLM call** (`gpt-oss-120b` "Reply with exactly: ok") unless `--skip-preflight`/`--mock`. The detached wrappers always pass `--skip-preflight`.
- **gpt-oss needs token headroom** — below ~256 tokens it returns EMPTY content (silent fallback). `run_sdaap_bootstrap` sets `--agg-max-tokens` 4096; show-work clients use 512.
- **`.prompts.json` sidecars** are written separately to keep prompt text out of the main JSON (bloat); `capture_prompts` defaults to 20 (memory `save-experiment-prompts` — always keep the prompt record).
- **Data dir is read-only.** Nothing here writes to `Tomato Data 2024`; all outputs go under `Tomato Data FL/00_eda` and `figures/` (memory `data-dir-readonly`).
- **No budget cap.** The "~$25/key NaviGator cap" was false (corrected 2026-07-27). Still prefer `--mock`/`--no-llm`/`--fedavg-only` for wiring checks — deterministic and instant — but for those reasons, not cost. ⚠️ **REVERTED 2026-07-28 — the cap is REAL.** The API returns `budget_exceeded: Current cost 125.40, Max budget 25.0`. The 2026-07-27 retraction below was wrong; see CLAUDE.md constraint 2 and R107.

---

## Open questions / TODO / dead-code observed

- **`run_gate_robustness.py` `_AXIS_OFF` is undefined** (line 66) — a genuine `NameError`. An existing `00_eda/gate_robustness.json` suggests the script previously ran, so the intended fixed axis→offset dict was likely dropped in an edit and needs restoring before the script can run. (Documentation-only; not fixed here per task constraints.)
- **`phase2_aggregation.py` is older-generation** — it uses `server_rules.aggregate_rules` / `server_semantic` directly rather than the current `round_loop` + named-aggregator pipeline. Still runnable and 0-API, but not the path new work should build on.
- **`run_feature_source_ab.py` never calls the LLM live** despite being an "LLM feature-source" study — it reads a precomputed RAG `raw_indices` artifact or falls back to `MOCK_LLM_COMPOSITES`. If you want a truly live L_llm arm you must first produce a fresh `sdaap_rag_*` artifact and pass `--llm-artifact`.
- **`run_featcount.py` and `run_gate_robustness.py` use plain `json.dump`** (no atomic write, no `--resume`) — fine for their fast 0-API grids, but not crash-safe like the rest; don't copy that pattern into a long/LLM run.
- **Anchor/result numbers are baked into print statements** across several scripts (e.g. `run_fewshot_curve`'s R52 anchors, `plot_results`' 0.738/0.836 lines, `run_milk`'s ~0.65 ceiling). These are hand-maintained reference values, not recomputed — they can go stale relative to `RESULTS_LOG.md` (cf. memory `tomato-fl-research-plan` noting the 0.785 few-label anchor was stale). Treat printed anchors as documentation, not ground truth.
- **`run_arnab_multiseed.py` has no `--mock`** (unlike the show-work multiseed scripts) — it always needs a NaviGator key for the aggregator cells; only the FedAvg baseline row is deterministic.

## Uncertainties

- I documented behavior from each script's docstring, argparse, `__main__`, and the helper functions they expose/import; I did **not** execute any script or line-trace the full `tomato_fl` library functions they call (`run_insight_refinement`, `PSHEnsemble`, `federated_train`, etc.) — those are covered in guides 02/03/06. Return shapes of *library* functions are described only where a script's usage makes them unambiguous.
- Exact per-artifact `EXPECTED` cell counts in the detached wrappers are transcribed from their constants; whether every wrapped runner still produces exactly that many cells depends on the current default grids (which I read but did not run to confirm).
- The LLM-vs-0-API marking reflects the default invocation; some scripts flip between them by flag (`--mock`, `--llm`, `--no-llm`, `--fedavg-only`, or a specific `--methods` choice), which I called out per entry.
