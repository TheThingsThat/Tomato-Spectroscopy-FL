# 06 — LLM, Prompting & Insight loop

**One-line:** The black-box LLM transport (NaviGator client + two deterministic mocks), the prompt builders and answer parsers, the `Insight`/`InsightStore` artifact, the regime / ReasoningBank / ExpeL machinery, and the federated round loop (`round_loop.RoundConfig` + `run_insight_refinement`) that ties clients → grounding → aggregator → selection together.

**Source files:**
- `tomato_fl/black_box_llm.py` — the query-only LLM client `f` (NaviGator transport, retry/backoff, sha1 mock)
- `tomato_fl/insight_prompt.py` — the static client prompt builder, answer parsers, the feature-correlated mock client
- `tomato_fl/insight.py` — the `Insight` dataclass + `InsightStore` importance-weighted accumulator
- `tomato_fl/grounding.py` — the no-LLM grounding gate (local, single-matrix)
- `tomato_fl/regime.py` — label-free regime descriptors + nearest-regime matcher
- `tomato_fl/reasoningbank_core.py` — vendored ReasoningBank distillation prompts + memory-item parser
- `tomato_fl/expel_core.py` — verbatim ExpeL rule operators + critique templates
- `tomato_fl/cot_demos.py` — Auto-CoT per-client demo builder
- `tomato_fl/fewshot_demos.py` — label-only few-shot demo builder
- `tomato_fl/round_loop.py` — `RoundConfig`, `client_phase`, `run_insight_refinement`, `run_insight_refinement_regime`

**Read this when:**
- You are wiring a new prompting mode (few-shot, CoT, show-your-work, hide-values, mask-features, attach-ranges) or a new dataset persona/labels into the client prompt.
- You need to know *exactly* which code paths hit the real NaviGator API and which are mocked (for latency and rate limits — there is **no** dollar budget cap; the "~$25/key" figure was false, see [10](10_LANDMINES_AND_CONSTRAINTS.md) §2). ⚠️ **REVERTED 2026-07-28 — the cap is REAL.** The API returns `budget_exceeded: Current cost 125.40, Max budget 25.0`. The 2026-07-27 retraction below was wrong; see CLAUDE.md constraint 2 and R107.
- You are adding or debugging an aggregator strategy, or the insight store / selection / rollback logic.
- You are working on the regime-conditional (domain-adaptation) branch or the SDAAP bootstrap path.
- You are parsing weak-8B classify+explain output (majority-label voting, multi-block RULES parsing, the hallucination whitelist).

**Related guides:**
- `docs/00_ORIENTATION.md` — project framing, the `Tray1` phenomenon, the glossary, budget/data landmines.
- `docs/01_DATA_AND_FEATURES.md` — `features.FEATURE_SPECS`/`CORE_FEATURES`, `render_features`, B-spline basis, the `DataDomain` implementations this loop consumes.
- `docs/02_EVALUATION_AND_FEDERATION.md` — `federated_eval` (`fed_accuracy`, `fed_rule_stat`, `aggregate_scalars`), the in-fed vs cold/LOTO protocols, `evaluation.apply_regime_conditional`.
- `docs/03_RULES_ANCHORS_HYBRID.md` — `rules.Rule`/`RuleSet`, `anchors.consistent_features`/`build_anchor_ruleset`, the aggregators in `aggregator.py`.
- `docs/04_SDAAP_LITERATURE.md` — the RAG bootstrap, `sdaap.bootstrap.gate_and_template`, `SDAAPDomain`.
- `docs/07_SCRIPTS_AND_EXPERIMENTS.md` — the runner scripts that construct `RoundConfig`s and call `run_insight_refinement`.

---

## Purpose & role in the project

This subsystem is the "LLM half" of the federated feature-discovery pipeline. Weak per-client LLMs (or a deterministic feature-correlated stub) read named spectral scalars for a balanced sample of leaves, emit a `LABEL / RULES / WHY` answer, and the structured threshold rules are extracted and *grounded on data* (no LLM) before anything is kept. A central aggregator LLM (or a deterministic stub) fuses the surviving per-client rules into candidate `Insight`s; a uniform greedy set-cover picks a minimal injected set that is fed back as priors next round. The first-class artifact is the `Insight` (a structured `Rule` + rationale + importance count), not raw model logits — the whole architecture is query-only/black-box by construction (`black_box_llm.py:1`).

The key research constraints this code encodes: (1) the LLM never sees raw spectra, only rounded named scalars (`insight_prompt.build_insight_prompt` + `features.render_features`); (2) every LLM-proposed rule must pass a data grounding gate before injection (`grounding.py`, `federated_eval.fed_rule_stat`); (3) a transfer-safe anchor / regime layer handles cross-tray shift; and (4) the entire loop runs offline with **zero** live queries in mock mode so experiments are reproducible and free.

---

## Module-by-module

### `tomato_fl/black_box_llm.py`

**What it does:** The query-only inference API `f`: text-in/text-out to the UF NaviGator OpenAI-compatible chat endpoint via raw `requests` (no `openai` SDK), with key resolution, retry/backoff, and an `n_calls` query-budget counter. Ported near-verbatim from the predecessor `LLM-Federated-Learning/feddtpt/black_box_llm.py` (`black_box_llm.py:9`). Callers only ever see parsed text, never logits/gradients.

**Key public API:**
- `resolve_api_key(explicit=None, env_var="NAVIGATOR_API_KEY", files=("~/.navigator_key",)) -> Optional[str]` — resolution order: explicit arg → env var → first existing key file; never hardcoded (`black_box_llm.py:23`).
- `class BlackBoxLLM` — the client. Constructor (`black_box_llm.py:45`):
  `BlackBoxLLM(model=None, provider="navigator", temperature=0.0, mock=None, base_url=DEFAULT_NAVIGATOR_BASE_URL, api_key=None, max_tokens=16, timeout=60, max_retries=6, max_backoff=30.0)`.
  - `mock` default: `None` → reads env `FEDDTPT_MOCK == "1"` (`black_box_llm.py:60`). Pass `mock=True/False` to force.
  - `provider="ollama"` → default model `"phi4"`, no key. `provider in ("navigator","openai")` → default model `DEFAULT_NAVIGATOR_MODEL`, resolves key (unless mock); raises `RuntimeError` if no key and not mock (`black_box_llm.py:74`).
- `complete(prompt: str) -> str` — increments `self.n_calls`, then routes to `_mock_complete` / `_ollama_chat` / `_openai_chat` (`black_box_llm.py:81`). The single entry point every caller uses.
- Module constants: `DEFAULT_NAVIGATOR_BASE_URL = "https://api.ai.it.ufl.edu/v1"` (`:19`), `DEFAULT_NAVIGATOR_MODEL = "llama-3.3-70b-instruct"` (`:20`).

**Invariants / gotchas:**
- **`max_tokens=16` class default is a trap for reasoning models.** gpt-oss returns a separate `reasoning_content` and can leave `content` empty/`None` when `max_tokens` is too small — the reasoning tokens silently burn the budget and the answer comes back blank. `_openai_chat` guards `content or ""` so a blank response cannot crash a long run (`black_box_llm.py:142-146`). The round loop overrides the default with `client_max_tokens=128` and `aggregator_max_tokens=1024` (`round_loop.py:57-59`); do **not** call `BlackBoxLLM` with the bare default for a gpt-oss aggregator.
- **The sha1 mock (`_mock_complete`) is meaningless — do NOT report accuracy from it.** It returns `"diseased" if (sha1(prompt) & 1) else "healthy"` (`black_box_llm.py:88-95`). The audit-corrected comment is explicit: it does *not* read features (an earlier comment falsely claimed it was "weakly correlated with the rendered features"), and it previously used per-process-salted `hash(prompt)` so "deterministic" was also false; the sha1 version is deterministic but its label is still meaningless. Its only job is to let the pipeline construct/route with zero queries.
- **This sha1 mock is essentially dead in the insight round loop.** The loop's mock paths use a *different*, feature-correlated stub (`insight_prompt.mock_client_answer`) and the aggregators' own deterministic stubs, chosen *before* `complete()` is ever called (`round_loop.py:222`, `aggregator.py:147/168/236`). `_mock_complete` only fires if some caller invokes `.complete()` on a `mock=True` instance directly — which happens in *other* subsystems (`sdaap/rag.py`, `spectra_evaluator.py`, `milk_index_proposer.py`), not in `client_phase`/aggregation. Flag: any accuracy that flows through `_mock_complete` is noise.
- **Retry/backoff:** `RETRYABLE = {400,408,409,429,500,502,503,504}`, `FATAL_AUTH = {401,403}` (`black_box_llm.py:120-121`). 401/403 raise immediately (bad key). Retryable statuses honor a `Retry-After` header else exponential backoff `2**attempt + jitter` capped at `max_backoff` (`:131-140`). After `max_retries` (default 6) failures it raises `RuntimeError` (`:150`).
- `n_calls` counts **calls**, not tokens or dollars. There is **no dollar budget cap** (the "~$25/key" claim was false, corrected 2026-07-27); TPM/RPM rate limits are a separate mechanism and are likewise not enforced here. `RoundConfig.query_budget` caps aggregator *calls* only (see round loop). ⚠️ **REVERTED 2026-07-28 — the cap is REAL.** The API returns `budget_exceeded: Current cost 125.40, Max budget 25.0`. The 2026-07-27 retraction below was wrong; see CLAUDE.md constraint 2 and R107.
- `provider` "navigator" and "openai" are identical code paths (`_openai_chat`, `:71`, `:86`).

**Depends on / used by:** stdlib `hashlib`/`os` (+ lazily-imported `requests`, `random`, `time`, `sys`, `ollama`). Instantiated in `round_loop.run_insight_refinement` / `run_insight_refinement_regime` (one client LLM, one aggregator LLM) and passed into `client_phase`, the aggregators, and `cot_demos.build_cot_demo_block`.

---

### `tomato_fl/insight_prompt.py`

**What it does:** Builds the STATIC client prompt (deliberately never "optimized"), parses the weak client's classify+explain answer with a strict output contract and a feature-name whitelist (hallucination gate), and provides the **feature-correlated** deterministic mock client used in mock mode.

**Key public API:**
- `VERBALIZER = {0: "healthy", 1: "diseased"}` (`:17`) — the canonical class-int → word map reused across the codebase (aggregator, demos).
- `build_insight_prompt(feats, feature_subset, global_text=None, sigfigs=3, demo_block=None, cot=False, show_work=False, worked_example=None, extra_meanings=None, mask_features=False, instruction=None, hide_values=False, labels=("healthy","diseased")) -> str` (`:66`). Assembles the prompt. Modes, in precedence order of the *output contract* appended last:
  - `mask_features=True` → PLACEBO: returns `_NO_FEATURES_PROMPT` immediately, ignoring `feats`/`subset`/`global_text` (no values, no menu, no example) (`:74-77`).
  - `hide_values=True` → FEATURE-MENU-ONLY: shows feature names/formulas/meanings but no per-sample values; the LLM proposes thresholds itself; the numeric worked example is dropped (`:110-120`).
  - `show_work=True` → prints each shown feature's formula/meaning (from `features.FEATURE_SPECS` merged with `extra_meanings`) plus a WORKED CALCULATION example; demands a `CALCULATION:` block per feature (`:91-103`, `:121-131`). `worked_example` (SDAAP-supplied) **replaces** the hard-coded PRI example.
  - `cot=True` → reasoning-FIRST contract (`REASONING:` before `LABEL:`) (`:132-140`).
  - else → baseline `LABEL/RULES/WHY` contract (`:141-144`).
  - `global_text` (validated cross-site insights) is injected as *priors, not truth* (`:81-85`). `instruction` overrides the tomato persona for other datasets (milk). `labels=(neg,pos)` are the class-0/class-1 words woven through every contract line.
- `parse_classification(text, labels=("healthy","diseased")) -> Optional[int]` (`:148`) — **majority vote** over *every* `LABEL:` line (the weak client may emit one `CALCULATION/LABEL` block per feature); ties break to the last label; if no `LABEL:` cue, falls back to a reverse line scan. Returns 0/1 or `None`.
- `parse_explanation(text, feature_names, labels=("healthy","diseased")) -> Tuple[List[Rule], str]` (`:179`) — extracts single-predicate `Rule`s from *every* `RULES:` block (sliced to the next section marker), **whitelisting** feature names against `feature_names` (hallucination gate #1); dedups by `Rule.key()`; also returns the `WHY:` rationale (last occurrence). `_norm_op` maps `<`/`<=`→`<=` and `>`/`>=`→`>` (`:175`).
- `mock_client_answer(feats, feature_subset) -> str` (`:234`) — the **feature-correlated** deterministic stub: `diseased = (CTR2 > 0.7) or (PRI < -0.005)`, emits a valid `LABEL/RULES/WHY` block. This is what mock-mode clients actually use (0 API), so mock runs produce real (if weak) signal.

**Invariants / gotchas:**
- Two different mocks live in this repo. `insight_prompt.mock_client_answer` (feature-correlated, used by the loop) vs `black_box_llm._mock_complete` (sha1, meaningless, bypassed by the loop). Keep them straight.
- The output contract line is appended **last** on purpose: a cue placed after the strict `LABEL/RULES/WHY` contract is ignored by the weak 8B, which is why CoT/show-work put reasoning *before* the label (`:132-134`).
- `parse_explanation`'s whitelist is *case-sensitive* on the original-case slices even though block detection is done on a lowercased copy (`:194`, `:210-213`). Feature names in `feature_subset` and in the model output must match case.
- `show_work` merges `extra_meanings` over the built-in `{f.name: f.meaning}` map (`:96-98`); an SDAAP/FeatureSource domain supplies formulas for indices not in `FEATURE_SPECS`.
- The worked example keys on **PRI, not CTR2** by design — CTR2 inverts on the concept-shifted tray, PRI's direction holds everywhere, so anchoring the client on PRI is transfer-safe (`:34-37`).
- `_RULE_LINE` (`:23`) is a module-level regex; the actual parse uses a `labels`-parameterized copy built inside `parse_explanation` (`:184-186`).

**Depends on / used by:** `features` (FEATURE_SPECS, render_features), `rules` (Predicate, Rule). Consumed by `round_loop.client_phase`, `cot_demos`, `fewshot_demos`, and `aggregator` (VERBALIZER, parse_explanation).

---

### `tomato_fl/insight.py`

**What it does:** Defines the `Insight` artifact and `InsightStore`, an importance-weighted accumulator (dedup by rule key, bump support, top-k, render for prompt injection) used by the hybrid/LLM/cluster/reasoningbank aggregation path.

**Key public API:**
- `@dataclass Insight` (`:20`): `rule: Optional[Rule]`, `text=""`, `source=""`, `support: frozenset=∅`, `count: int=2`, `grounded_acc: float=nan`.
  - `key() -> str` (`:28`) — `rule.key()` if ruled, else `text.strip().lower()`. This is the dedup identity.
  - `render() -> str` (`:31`) — `"- <rule text>  (why: ...)  [support: N sites]"` for injection.
- `@dataclass InsightStore` (`:40`): `insights: List[Insight]`, `cap: int=20`.
  - `add(insight)` (`:50`) — if `key()` exists, **agree**: `count += 1`, merge `support`, and upgrade a text-only entry to a ruled one; else append. Always `_prune()`s.
  - `downvote(key, strength=1)` (`:63`) — decrement `count`; prune.
  - `top_k(k)` / `all()` / `as_text(insights=None)` / `signature(k) -> frozenset` / `__len__` (`:76-91`).
  - `_prune()` (`:69`) — drop `count<=0`, sort by `(count, grounded_acc)` descending (NaN treated as 0), truncate to `cap`.

**Invariants / gotchas:**
- New insight default `count=2` (ExpeL convention); a fresh insight already outranks a once-downvoted one.
- Sorting tie-breaks on `grounded_acc` but NaN is coerced to 0, so ungrounded/unknown-acc insights sort below any with a real precision (`:71`).
- `signature(k)` is what the round loop uses to detect a *stable* set across rounds (part of the plateau stop).
- `add` mutates the existing entry in place (bumps count/support) — the `Insight` you pass in may be discarded if a same-key one exists.

**Depends on / used by:** `rules.Rule`. Instantiated per run (or per regime) in `round_loop`; the aggregators produce `Insight`s that get `add`ed; `select_global_insights` (in `aggregator.py`) consumes `store.all()`.

---

### `tomato_fl/grounding.py`

**What it does:** The no-LLM anti-hallucination / anti-echo-chamber gate over a *single* feature matrix. A rule is "grounded" iff it fires on enough samples and, among those, beats the base rate by a margin. Pure Python over `rules.py`.

**Key public API:**
- `@dataclass RuleStat` (`:20`): `fires_n`, `precision` (`P(y==cls | fires)`), `base_rate` (`P(y==cls)`), `lift` (`precision/base_rate`), `passes: bool`.
- `validate_rule(rule, F, y, feature_names, min_support=5, min_precision=0.5, min_lift=0.05) -> RuleStat` (`:32`) — `passes` iff `fires_n >= min_support` AND `precision >= min_precision` AND `precision - base_rate >= min_lift` (`:47`).
- `filter_grounded(rules, F, y, feature_names, min_support=5, min_precision=0.5, min_lift=0.05) -> List[Rule]` (`:51`) — keep passing rules, dedup by `Rule.key()`, highest precision wins.
- `held_out_accuracy(ruleset, F, y, feature_names) -> float` (`:66`) — thin wrapper over `RuleSet.accuracy`.

**Invariants / gotchas:**
- **`min_lift` is an ADDITIVE precision margin (`precision - base_rate >= min_lift`), not the multiplicative `lift` field.** The name collision bites: `RuleStat.lift` is the ratio `precision/base_rate`, but the *gate* uses the additive margin `min_lift=0.05`. This is deliberate — it lets an informative minority-direction rule (precision 0.61 vs base 0.46) pass where an absolute floor would reject it (`:36-38`).
- This module grounds against **one** `(F, y)` matrix. The *federated* grounding used by the loop is `federated_eval.fed_rule_stat` (each client scores privately, server aggregates scalars) — a different, majority-of-clients gate. `client_phase` uses `filter_grounded` locally on each tray's training rows; the aggregator/`select` path uses `fed_rule_stat`/`fed_accuracy`.
- Zero-fire rule returns `passes=False` with `lift=0.0` (`:43-44`); `base==0` yields `lift=inf` (`:46`).

**Depends on / used by:** `numpy`, `rules` (Rule, RuleSet). `federated_eval.fed_rule_stat` calls `validate_rule` per client with `min_support=1`; `round_loop.client_phase` calls `filter_grounded`.

---

### `tomato_fl/regime.py`

**What it does:** Unsupervised, privacy-safe REGIME descriptors + nearest-regime matching — the domain-adaptation layer for the regime-conditional loop. A "regime" ≈ a tray; each tray gets a **label-free** descriptor of its own core-feature distribution (median center, MAD spread, feature-feature correlation), which is what makes cold-time regime routing on an *unlabeled* tray possible.

**Key public API:**
- `@dataclass RegimeDescriptor` (`:26`): `center` (K,), `spread` (K,), `corr` (K(K-1)/2 upper-tri), `n`, `feature_order`.
- `compute_regime_descriptor(Fc_rows, subset, robust=True) -> RegimeDescriptor` (`:34`) — `robust=True` → median + MAD·1.4826; else mean/std. Correlation from `np.corrcoef` (identity if <2 rows). No `y` (`:36`).
- `aggregate_descriptors(descs) -> RegimeDescriptor` (`:55`) — n-weighted average of several tray descriptors.
- `class RegimeMatcher(mu_c, sd_c, mu_s, sd_s, w_corr, regimes, regime_desc=None)` (`:71`) — holds normalization + per-regime packed vectors.
  - `pack(d) -> np.ndarray` (`:85`) — z-scores center & spread, scales corr by `w_corr`, concatenates.
  - `match(d) -> Tuple[str, float]` (`:90`) — nearest regime id by L2 distance + the distance.
- `fit_regimes(tray_descriptors, w_corr=1.0, link_factor=0.5) -> Tuple[Dict[str,str], RegimeMatcher]` (`:100`) — each training tray is its own regime; **union-find merges** only pairs whose packed distance `< link_factor * mean_pairwise_distance`; returns `({tray→regime_id}, matcher)`.

**Invariants / gotchas:**
- **No novelty gate.** A label-free covariate descriptor cannot distinguish a concept-shifted tray (Tray1) from a normal one, so cold transfer always routes to the *nearest* regime and applies its branch + anchors — a novelty gate was tried, mis-fired on normal trays, and was removed (`:12-14`, `:73-76`).
- Descriptor is a small aggregate statistic (`K+K+K(K-1)/2` numbers) — privacy-safe, less than the FedAvg per-band mean/var baseline (`:6-9`).
- `spread` is floored at `1e-9` to avoid divide-by-zero; `_safe_sd` floors normalization SDs at 1.0 (`:45`, `:66-68`).
- `robust=True` here corresponds to `RoundConfig.robust_descriptor`; the *same* flag must be used at cold-time (`RegimeRefinementResult.robust_descriptor` is threaded into `evaluation.apply_regime_conditional`).

**Depends on / used by:** `numpy`. `round_loop.run_insight_refinement_regime` builds tray descriptors + `fit_regimes`; `evaluation.apply_regime_conditional` re-computes the held-out tray descriptor and calls `matcher.match`.

---

### `tomato_fl/reasoningbank_core.py`

**What it does:** Vendored + adapted ReasoningBank (Google Research, Apache-2.0; arXiv:2509.25140) distillation prompts + parser. Ports the method faithfully: **separate** distillation from SUCCESSFUL vs FAILED trajectories (their key ablation), the `{Title, Description, Content}` memory-item schema, and the "think WHY first / ≤3 items / no-overlap" guidelines. Adds a requirement that each item's Content end with a decision rule in the `FEATURE OP THRESHOLD -> healthy|diseased` format so it passes the same grounding gate as every other aggregator.

**Key public API:**
- `RB_SUCCESS_SI` / `RB_FAIL_SI` (`:34`, `:54`) — the two system prompts, with a `{features}` placeholder.
- `system_for(kind, subset) -> str` (`:74`) — returns the success or failure SI with `{features}` replaced by the comma-joined whitelist. `kind == "success"` selects `RB_SUCCESS_SI`, anything else `RB_FAIL_SI`.
- `parse_memory_items(text) -> List[Dict[str,str]]` (`:85`) — parses `# Memory Item i / ## Title / ## Description / ## Content` markdown into `[{title, description, content}]`; robust to missing headers (falls back to the raw chunk as content).

**Invariants / gotchas:**
- Dropped from the upstream method (documented `:15-23`): the embedding-based retrieval (our `select_global_insights` does the minimality) and the LLM-as-judge correctness signal (we have ground-truth labels, so a record's `correct` flag *is* the success/failure signal).
- `_field` (`:80`) regex tolerates `Title:` / `Title -` / `Title` header variants.
- This module is *prompts + parsing only*; the orchestration (which records are success vs fail, LLM call, grounding) lives in `aggregator.ReasoningBankAggregator`.

**Depends on / used by:** stdlib `re`. Used by `aggregator.ReasoningBankAggregator` (`system_for`, `parse_memory_items`).

---

### `tomato_fl/expel_core.py`

**What it does:** Verbatim port of ExpeL's (AAAI 2024, arXiv:2308.10144, Apache-2.0) insight-extraction operators and critique prompt templates, plus a thin domain-adaptation glue layer. The `parse_rules` / `retrieve_rule_index` / `is_existing_rule` / `update_rules` operators and the prompt templates are copied unchanged from the upstream repo; only the `{instruction}` system text and per-"trial" content are adapted to our single-step classifications (correct = success trial, incorrect = failed trial).

**Key public API (verbatim ExpeL, do not edit — `:24-26`):**
- `parse_rules(llm_text) -> List[Tuple[str,str]]` (`:27`) — regex-extract `(OPERATION, RULE_TEXT)` for REMOVE/EDIT/ADD/AGREE; filters empties, banned words, and requires a trailing period.
- `retrieve_rule_index(rules, operation)` (`:43`), `is_existing_rule(rules, text)` (`:50`) — substring-match a rule's text against the operation text.
- `update_rules(rules, operations, list_full=False) -> List[Tuple[str,int]]` (`:57`) — applies ops in order REMOVE→AGREE→EDIT→ADD; counts: ADD new = 2, AGREE +1, REMOVE −1 (−3 if `list_full`), EDIT rewrites and +1; drops count≤0; sorts by count desc.

**Key public API (domain glue):**
- `COMPARE_INSTRUCTION` / `ALL_SUCCESS_INSTRUCTION` / `TASK_LINE` (`:162-172`) — the `{instruction}` slots, requiring `FEATURE <=|> THRESHOLD -> healthy|diseased` rules ending with a period.
- `numbered_rules(rule_items) -> str` (`:175`) — render `(text, count)` list as the numbered EXISTING RULES block.
- `build_compare_prompt(existing, success_block, fail_block, list_full) -> str` (`:182`) — the contrastive success-vs-failure critique prompt.
- `build_all_success_prompt(existing, success_block, list_full) -> str` (`:192`) — the batch-of-successes critique prompt.
- Verbatim templates: `FORMAT_RULES_OPERATION_TEMPLATE` (`:111`), `CRITIQUE_SUMMARY_SUFFIX` (`:122`), `human_critique_existing_rules_all_success_template` (`:128`), `human_critique_existing_rules_template` (`:139`).

**Invariants / gotchas:**
- `update_rules` mutates the `operations` list in place and matches rules by **substring** (`is_existing_rule`), so rule texts must be reasonably distinctive — a rule text that is a substring of another can mis-match.
- `parse_rules` **requires the rule text to end with `.`** and rejects any op text containing "ADD"/"AGREE"/"EDIT" as a word (`:33`). A model that omits the period silently drops that operation.
- The operator order in `update_rules` (`REMOVE, AGREE, EDIT, ADD`, `:83`) is load-bearing — the upstream comment "Order is important" is preserved.
- `list_full` (whether the store is near capacity) is decided by the *aggregator* (`ExpeLAggregator._list_full`, `max_num_rules + 5 <= len`), not here.

**Depends on / used by:** stdlib `re`. Used exclusively by `aggregator.ExpeLAggregator` / `ExpeLBankAggregator`.

---

### `tomato_fl/cot_demos.py`

**What it does:** Builds the Auto-CoT demonstration block for the client prompt, adapting amazon-science/auto-cot natively (no sentence-transformers — leaves are already numeric). Four steps: (1) KMeans-cluster the client's own z-scored core-feature training leaves; (2) pick each cluster's leaf nearest the centroid; (3) generate a reasoning chain via zero-shot-CoT on the client LLM (or `mock_client_answer` in mock mode); (4) keep only demos whose predicted label matches ground truth, assemble into one prependable block.

**Key public API:**
- `build_cot_demo_block(Fc_train, y_train, feats_by_row, subset, client_llm, k, rng, mock, seed=0, sigfigs=3) -> str` (`:35`) — returns the assembled demo block, or `""` if no demo survives (caller falls back to baseline). `Fc_train` (n,d) core vectors align row-for-row with `feats_by_row`/`y_train`.

**Invariants / gotchas:**
- **Privacy-preserving + built once:** demos come only from each client's own training split, constructed once per run before the round loop (`:15-17`).
- **Label-correct filter uses ground truth** — a demo is dropped if `parse_classification(answer) != true` (`:62`, `:68`); upstream Auto-CoT can't do this (no labels).
- Mock branch calls `mock_client_answer` (0 API) and hand-writes a `REASONING:` line; live branch calls `client_llm.complete(_zero_shot_cot_prompt(...))` which builds a `cot=True` prompt (reasoning-first) (`:59-70`).
- **`rng` parameter is accepted but unused** — cluster determinism comes from `random_state=int(seed)` in KMeans (`:49`), not `rng`. Do not assume `rng` reseeds anything here.
- `KMeans(n_clusters=min(k,n), n_init=10)`; empty clusters are skipped (`:52-53`).

**Depends on / used by:** `numpy`, `sklearn.cluster.KMeans`, `features` (render_features), `insight_prompt` (VERBALIZER, build_insight_prompt, mock_client_answer, parse_classification). Called by `round_loop._build_demo_by_tray` when `cfg.cot` is on.

---

### `tomato_fl/fewshot_demos.py`

**What it does:** Builds a label-only, class-balanced few-shot demo block from a client's own training split — no LLM calls, deterministic given the RNG. Prepended to `build_insight_prompt` via its `demo_block` param when `RoundConfig.fewshot` is on.

**Key public API:**
- `build_fewshot_demo_block(train_rows, F, y, names, subset, k, rng, sigfigs=3) -> str` (`:19`) — draws `k` class-balanced exemplars via `data_spectra.balanced_sample`, renders each `"LEAF FEATURES: <...> => LABEL: <word>"`. Returns `""` if empty.

**Invariants / gotchas:**
- Uses `VERBALIZER[int(y[i])]` for the label word (`:33`) — always tomato "healthy/diseased" wording regardless of the domain's `labels`, unlike the query contract which is `labels`-parameterized. (A mismatch to watch if you reuse this for the milk composition framing.)
- `train_rows` are indices into `F`/`y` (not a sub-matrix). `subset` selects which features are rendered.
- No LLM, no API — safe/free even outside mock mode.

**Depends on / used by:** `numpy`, `features` (render_features), `data_spectra.balanced_sample`, `insight_prompt.VERBALIZER`. Called by `round_loop._build_demo_by_tray` when `cfg.fewshot` is on (and `cfg.cot` is off — CoT takes precedence).

---

### `tomato_fl/round_loop.py`

**What it does:** The federated insight-refinement round loop. Each round: clients classify+explain a balanced sample → their rules are grounded → the aggregator fuses them into candidate `Insight`s → uniform set-cover selection picks the minimal injected set → rollback-on-degradation → stop on plateau/round-cap/budget. Two `BlackBoxLLM`s: a client (local Ollama or NaviGator) and an aggregator (NaviGator gpt-oss-120b). In mock mode neither hits the network.

**Key public API:**
- `@dataclass RoundConfig` (`:39`) — the single config surface. Fields (defaults):
  - Core: `strategy="hybrid"` (`hybrid|llm|cluster|expel|expelbank|reasoningbank`), `client_provider="ollama"`, `client_model="llama3.1:8b"`, `aggregator_provider="navigator"`, `aggregator_model="gpt-oss-120b"`, `k_cap=6`, `max_rounds=5`, `patience=3`, `eps_acc=0.005`, `query_budget=None` (aggregator-call cap), `eval_examples_per_client=12`, `val_frac=0.3`, `min_support=5`, `min_precision=0.5`, `min_lift=0.05`, `fed_mode="mean"` (`mean|min|worst2`), `concurrency=1`, `client_max_tokens=128`, `aggregator_max_tokens=1024`, `seed=0`, `mock=True`.
  - Regime-conditional (`:62-68`): `regime_conditional=False`, `robust_descriptor=True`, `w_corr=1.0`, `regime_link_factor=0.5`, `anchor_min_margin=0.05`, `anchor_min_agree=None` (None → UNANIMOUS).
  - Client prompting (`:69-76`): `fewshot=False`, `fewshot_k=4`, `cot=False`, `cot_k=4`, `show_work=False`. (If both `cot` and `fewshot`, CoT wins.)
  - SDAAP / prompting extras (`:77-92`): `sdaap_bootstrap=False`, `capture_prompts=0`, `mask_features=False`, `restrict_whitelist=False`, `hide_values=False`, `attach_ranges=False`.
  - Aggregator-side prompting (`:93-96`): `agg_cot=False`, `agg_fewshot=False`, `agg_fewshot_k=2`.
- `run_insight_refinement(domain, cfg, include_groups=None, include_indices=None) -> RefinementResult` (`:321`) — the main entry. `include_groups` restricts the federation to *training* trays (cold/LOTO must exclude the held-out tray); `include_indices` restricts every client to a row subset (in-fed train split). Delegates to the regime variant when `cfg.regime_conditional`.
- `run_insight_refinement_regime(domain, cfg, include_groups=None) -> RegimeRefinementResult` (`:483`) — the regime-conditional variant: builds label-free per-tray regimes + auto-detected anchors once, then runs an independent aggregator/`InsightStore` per regime each round; per-tray priors inject that tray's regime branch + anchors.
- `client_phase(domain, F, y, names, subset, train_idx, global_text, client_llm, cfg, rng, global_text_by_tray=None, demo_by_tray=None, sdaap_worked_example=None, sdaap_meanings=None, rule_whitelist=None, capture_sink=None, instruction=None, labels=("healthy","diseased")) -> (client_rulesets, client_records, accs)` (`:200`) — runs all clients for one round; fans out per-leaf calls through a `ThreadPoolExecutor(max_workers=cfg.concurrency)` (live) or serially (mock/concurrency≤1).
- Dataclasses: `RoundState` (`:100`), `RefinementResult` (`:113`), `RegimeRefinementResult` (`:125`).
- Helpers: `_build_per_client_val` (`:171`), `_get_aggregator` (`:190`), `_build_demo_by_tray` (`:275`), `_restrict_candidates` (`:298`), `_agg_kwargs` (`:310`), `_rules_text` (`:464`), `_regime_fed_accuracy` (`:469`). (`_build_validation_fold` (`:151`) is a pooled variant kept for display helpers; the loop uses `_build_per_client_val`.)

**Invariants / gotchas — WHICH PATHS HIT THE REAL API:**
- **Mock (`cfg.mock=True`): zero network.** In `client_phase`, `cfg.mock` selects `mock_client_answer` *before* `client_llm.complete` is reached (`round_loop.py:222-234`); every *LLM-using* aggregator checks `mock or llm is None` and uses its deterministic stub (`aggregator.py:147/168/236/247/306`) — `ClusterAggregator` is deterministic/no-LLM regardless (it never calls `.complete`, see `aggregator.py:66-74`). Result: `aggregator_llm.n_calls == 0` and `client_llm.n_calls == 0` for a mock run.
- **Live client calls** (`cfg.mock=False`): `client_llm.complete(prompt)` at `round_loop.py:234` (one call per sampled leaf per round, fanned out at `cfg.concurrency`) and `client_llm.complete(...)` inside `cot_demos.build_cot_demo_block` (`cot_demos.py:66`, once per surviving CoT demo at build time). With the default `client_provider="ollama"` these are **local/free**; scripts that set `client_provider="navigator"` (e.g. show-work / SDAAP experiments) make the *client* spend NaviGator budget too.
- **Live aggregator calls** (`cfg.mock=False`): `llm.complete(prompt)` inside the aggregators (`aggregator.py:151/179/236/247/310`) — this is gpt-oss-120b, the primary API spend. `cfg.query_budget` caps the aggregator **call count** (`round_loop.py:451`), not tokens or dollars. There is no dollar cap to enforce (the "~$25/key" claim was false, corrected 2026-07-27); TPM/RPM rate limits are external and unenforced in code. ⚠️ **REVERTED 2026-07-28 — the cap is REAL.** The API returns `budget_exceeded: Current cost 125.40, Max budget 25.0`. The 2026-07-27 retraction below was wrong; see CLAUDE.md constraint 2 and R107.
- `capture_prompts` only fills `prompt_sink` in **non-mock** runs — the capture guard is `prompt is not None` and `prompt` is `None` in the mock branch (`round_loop.py:222`, `:258`). So mock runs capture nothing even with `capture_prompts>0`.

**Invariants / gotchas — loop mechanics:**
- **Leakage:** per-client validation folds (`_build_per_client_val`, stratified, `val_frac=0.3`) stay client-side; only aggregated scalars leave (`round_loop.py:171-187`, `:340-342`). `include_groups` must exclude the held-out tray for a true cold protocol; `include_indices` keeps an external test split out of the federation.
- **Single-class clients are skipped** for rule proposal (e.g. Tray2 healthy-only) — `if len(set(y[tidx]))<2: continue` (`:213`, `:286`).
- **Hallucination gate is applied twice.** Client-side: `parse_explanation(ans, wl, ...)` where `wl = rule_whitelist or names` — the whitelist tightens to the *shown subset* when `sdaap_bootstrap` or `restrict_whitelist` is set (`:254`, `:408`). Server-side: `_restrict_candidates(cand, subset)` drops any synthesized insight citing a feature outside `subset`, preventing the aggregator from grounding an unshown-feature rule on the full matrix and leaking its name into next round's priors (`:298-307`, `:413-416`).
- **SDAAP bootstrap (`sdaap_bootstrap=True`)** runs once before the loop: `sdaap.bootstrap.gate_and_template(subset, F, y, names, train_idx, meanings, min_margin=anchor_min_margin, labels=...)` gates the candidate subset by cross-tray AUC-sign consistency (leakage-clean — only training trays), restricts `subset` to survivors, and builds the per-survivor worked example that **replaces** the hard-coded PRI example (`:346-361`). Pair with a `SDAAPDomain` and `show_work=True`.
- **General domain hooks:** any domain may expose `.meanings()`, `.worked_example()`, `.instruction()`, `.client_labels()` to enrich the show-work prompt / override persona / set label words; SDAAP-built values take precedence (`:350-370`).
- **`attach_ranges=True`** appends each shown feature's training 5–95% range + per-class medians to its meaning (train-only → leakage-clean; class medians are aggregate stats), so the LLM picks in-scale thresholds (`:372-387`).
- **Round accounting:** `default_cls` is the training-majority label (an aggregate count, not raw rows) (`:344`). Per round: `client_phase` → `aggregator.aggregate(...)` → optional `_restrict_candidates` → `store.add` each candidate → `select_global_insights` → `fed_accuracy` on the selected ruleset → downvote non-selected insights → rollback (only adopt priors if `val_acc` strictly improves) → stability signature. Stop when `plateau` (`rounds_since_improve >= patience AND stable_rounds >= 2`) or `round_idx >= max_rounds` or `query_budget` hit (`:400-454`).
- **Rollback:** on a non-improving round the loop keeps the previous best `global_text` as priors (`:434-437`), so a degrading round cannot poison the next.
- `RegimeRefinementResult.best_selected` is a **flat-shim property** (flattening all branch insights) so callers expecting a `RefinementResult` don't crash — but the *cold* metric must go through `evaluation.apply_regime_conditional`, not `best_selected` (`:144-148`).
- The regime loop uses `make_aggregator(strategy, seed)` for an **independent** aggregator instance per regime (ExpeL is stateful) (`:523`, `aggregator.py:360`).

**Depends on / used by:** `aggregator`, `anchors`, `black_box_llm`, `domain`, `federated_eval`, `grounding`, `insight`, `insight_prompt`, `regime`, `rules`, `data_spectra`, and lazily `features` + `sdaap.bootstrap`. Called by many `scripts/run_*.py` (showwork, milk_showwork, multiseed, unified_benchmark, live_experiment, etc.) and `tomato_fl.evaluation` (cold-transfer harnesses).

---

## Data structures & contracts

- **`Insight`** (`insight.py:20`): `{rule: Optional[Rule], text: str, source: str, support: frozenset[str], count: int, grounded_acc: float}`. Dedup identity = `key()` (rule key or lowercased text). `source` strings actually emitted by the aggregators: `"cluster"` (`aggregator.py:71`), `"synth:hybrid:c{ci}"` (`:153`), `"synth:llm"` (`:182`), `"expel"` / `"expelbank"` (the `source_tag`, `:203`/`:349`), `"reasoningbank:success"` / `"reasoningbank:failure"` (`:316`). (The `"client:Tray3"` / `"prior"` strings in the `insight.py:23` docstring are illustrative examples, **not** produced by any aggregator in this loop.)
- **`Rule` / `Predicate` / `RuleSet`** (`rules.py`): `Predicate(feature, op∈{"<=",">"}, threshold)`; `Rule(predicates: Tuple[Predicate,...], cls∈{0,1}, weight=1.0)`; `Rule.key()` = `"feat op ... => cls"` (threshold-insensitive dedup key). `RuleSet(rules, default_cls)` votes by summed weights, ties/no-fire → `default_cls`. The insight loop produces **single-predicate** rules (parsers emit one predicate per rule line).
- **Client-phase returns** (`round_loop.client_phase`): `client_rulesets: {tray: RuleSet}` (grounded), `client_records: {tray: List[record]}`, `accs: {tray: float}`. A `record` = `{"feats": dict, "true": int, "pred": Optional[int], "rule_arrow": str, "correct": bool}` (`round_loop.py:263-265`). ExpeL/ReasoningBank aggregators consume `rule_arrow` and `correct`.
- **`client_vals`**: `{client_id: (F_val_c, y_val_c)}` — per-client validation folds, conceptually held client-side; only aggregated scalars leave (`federated_eval.py:9-11`).
- **`RegimeDescriptor`** (`regime.py:26`): `{center (K,), spread (K,), corr (K(K-1)/2,), n, feature_order}`.
- **`RefinementResult`** (`round_loop.py:113`): `{best_selected: List[Insight], best_acc: float, history: List[dict], store: InsightStore, aggregator_calls: int, client_calls: int, demos: Optional[dict], prompts: list}`. `prompts` entries = `{tray, true, pred, prompt, response}` (only when `capture_prompts>0` and non-mock).
- **`RegimeRefinementResult`** (`round_loop.py:125`): `{branches: {regime_id: List[Insight]}, anchors: RuleSet, matcher: RegimeMatcher, assignment: {tray: regime_id}, train_descriptors: {tray: RegimeDescriptor}, consistent: List[str], default_cls, best_acc, history, aggregator_calls, client_calls, robust_descriptor, subset}` + `best_selected` shim property.
- **ExpeL rule store**: `List[Tuple[text: str, count: int]]` (verbatim ExpeL structure), maintained inside `ExpeLAggregator` across rounds.
- **ReasoningBank memory item**: `{title, description, content}` (`reasoningbank_core.parse_memory_items`).

---

## How it connects to the rest of the system

Boundary functions (in → out):
- **Domain in:** the loop calls `domain.load()` → `(X, y, groups, meta)` and `domain.compute_features(X, meta)` → `(F, names)`, `domain.feature_subset()` → the shown feature list; optional hooks `domain.meanings()`, `domain.worked_example()`, `domain.instruction()`, `domain.client_labels()` (see `docs/01`/`docs/04`). Row order across `load`/`compute_features` must be 1:1.
- **Prompt out / answer in:** `client_phase` → `insight_prompt.build_insight_prompt` → `client_llm.complete` → `insight_prompt.parse_classification` + `parse_explanation` → `grounding.filter_grounded`.
- **Aggregation:** `aggregator.<Strategy>.aggregate(client_rulesets, client_records, client_vals, names, aggregator_llm, mock=..., fed_mode=..., **_agg_kwargs)` → `List[Insight]`; each candidate grounded via `federated_eval.fed_rule_stat` (federated) inside the aggregator's `_ground`.
- **Selection:** `aggregator.select_global_insights(store.all(), client_vals, names, default_cls, k_cap, eps, mode)` → minimal `List[Insight]`; scored by `federated_eval.fed_accuracy`.
- **Regime cold-transfer:** `run_insight_refinement_regime` produces a `RegimeRefinementResult`; `evaluation.apply_regime_conditional(res, Fc_te, ...)` computes the held-out tray's descriptor, `matcher.match`es it, and returns `RuleSet(branch + anchors, default_cls)` — the only correct way to read a cold number off the regime result.
- **Anchors:** the regime loop calls `anchors.consistent_features` + `anchors.build_anchor_ruleset` (see `docs/03`).

Control flow: a `scripts/run_*.py` builds a `RoundConfig` + a `DataDomain`, calls `run_insight_refinement(dom, cfg, include_groups=..., include_indices=...)`, and reports `RefinementResult` (in-fed / cold protocol handled by *which* groups/indices are passed). The regime path is selected purely by `cfg.regime_conditional`.

---

## Gotchas & landmines specific to this subsystem

- **Two mocks, one meaningless.** `black_box_llm._mock_complete` (sha1) is a routing stub whose label is meaningless and which the insight loop bypasses; `insight_prompt.mock_client_answer` (CTR2/PRI thresholds) is the real, feature-correlated mock. Never report accuracy that came from the sha1 path.
- **`max_tokens=16` default vs reasoning models.** Leaving `max_tokens` at the class default with a gpt-oss aggregator returns empty `content` (reasoning tokens eat the budget); the loop's `128`/`1024` overrides exist for this reason. The `content or ""` guard hides the failure as a blank answer, not a crash — so a silently-blank aggregator answer looks like "no rules parsed", not an error.
- **No dollar budget to exhaust.** `n_calls` and `query_budget` count *calls*; the "hard ~$25/key cap" this doc used to cite does not exist (corrected 2026-07-27). What a long non-mock run *can* still hit is TPM/RPM rate limiting, which is enforced nowhere in code either. ⚠️ **REVERTED 2026-07-28 — the cap is REAL.** The API returns `budget_exceeded: Current cost 125.40, Max budget 25.0`. The 2026-07-27 retraction below was wrong; see CLAUDE.md constraint 2 and R107.
- **`min_lift` is an additive margin, not the ratio.** Don't reuse the `RuleStat.lift` field as the gate threshold.
- **Whitelist case-sensitivity.** `parse_explanation` matches feature names case-sensitively; a domain that renames features must keep the model-visible names and the whitelist in the same case.
- **Client vs local vs federated grounding.** `client_phase` grounds each tray's rules with the *local* `grounding.filter_grounded` (single matrix); the aggregator/selection use the *federated* `fed_rule_stat`/`fed_accuracy` (majority-of-clients). They are different gates with different `min_support` semantics (federated passes `min_support=1` per client, then sums).
- **CoT precedence.** Setting both `cot` and `fewshot` silently uses CoT only (`_build_demo_by_tray`, `round_loop.py:288-294`).
- **Prompt-mode precedence inside `build_insight_prompt`:** `mask_features` short-circuits everything; then `hide_values` > `show_work` > `cot` > baseline for the trailing output contract. Combining flags does not "stack".
- **`fewshot_demos` label wording is hard-coded tomato.** It uses `VERBALIZER`, not the domain `labels`, so a non-tomato few-shot block would show "healthy/diseased" even when the query contract uses `low_x/high_x`.
- **`cot_demos` `rng` argument is unused** — determinism is via the KMeans `seed`, not the passed generator.
- **Regime path has no novelty gate** — cold transfer always routes to the nearest known regime; do not add a covariate-based novelty gate (it was removed after mis-firing on normal trays).

## Open questions / TODO / dead-code observed

- **`_mock_complete` is effectively dead in the insight loop.** It is reachable only via direct `.complete()` on a `mock=True` client in *other* subsystems (`sdaap/rag.py`, `spectra_evaluator.py`, `milk_index_proposer.py`); within `round_loop`/aggregators the mock branches never reach it. Not a bug, but a maintenance trap: "fixing" the sha1 mock to be feature-correlated would change nothing in the insight loop and would only affect those other callers.
- **`cot_demos.build_cot_demo_block` accepts `rng` but never uses it** (`cot_demos.py:37`) — a latent inconsistency (few-shot uses its `rng`, CoT does not); harmless today but worth noting if you unify the demo builders.
- **`_build_validation_fold`** (`round_loop.py:151`) is a pooled-fold variant "kept for evaluation/display helpers" while the loop uses `_build_per_client_val`; verify a caller still needs it before removing.
- **`DEFAULT_NAVIGATOR_MODEL = "llama-3.3-70b-instruct"`** (`black_box_llm.py:20`) is the class default but is *not* what the loop runs — `RoundConfig` overrides client (`llama3.1:8b` via ollama) and aggregator (`gpt-oss-120b`). The class default only applies if you construct a `BlackBoxLLM` yourself without a `model`.
- **No per-call cost/token accounting** anywhere in this subsystem. With no dollar cap this is not currently a gap; if a spend limit is ever imposed, token counting would need to be added at the `_openai_chat` boundary. ⚠️ **REVERTED 2026-07-28 — the cap is REAL.** The API returns `budget_exceeded: Current cost 125.40, Max budget 25.0`. The 2026-07-27 retraction below was wrong; see CLAUDE.md constraint 2 and R107.

---

*Uncertainties:* I did not exhaustively read every `scripts/run_*.py` that constructs a `RoundConfig`; the "which scripts set `client_provider="navigator"`" claim is verified for `run_showwork_eval.py` (`scripts/run_showwork_eval.py:66`) and stated generally for the show-work/SDAAP family — confirm per-script before assuming the client is local/free. All line citations are against the file contents as read in this session.
