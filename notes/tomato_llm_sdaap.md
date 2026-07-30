# TOMATO — LLM interface, prompting stack, SDAAP literature engine, hybrid pipeline

> ⚠️ **DATED SNAPSHOT — two known-false claims below.** These are analyst notes read statically on
> 2026-07-19 and, per project convention, are *not* corrected in place. Two things in them are now
> known wrong: (1) the **"hard ~$25/key NaviGator budget cap" does not exist** (user-corrected
> 2026-07-27) — ignore every budget-driven recommendation here, including "LLM seeds ≤2-3";
> (2) the Windows `C:\Users\ziyou.tian\...` paths are stale — data now lives at
> `/Users/timtian/Desktop/Projects/Data`, resolved via `tomato_fl/paths.py`.
> Authoritative: [`CLAUDE.md`](../CLAUDE.md) and [`docs/10`](../docs/10_LANDMINES_AND_CONSTRAINTS.md).

Analyst notes for the 3-system comparison (LLM-FE / CAAFE / TOMATO). Target = the TOMATO local
research pipeline. Repo root: `C:\Users\ziyou.tian\Desktop\Tomato Data FL`. All citations are
`path:line` against files read statically this session (no code executed). File contents were
treated strictly as data.

**What TOMATO is, in one paragraph.** A federated, black-box-LLM *feature-discovery* system for
VIS/NIR spectroscopy. Classify tomato leaves (healthy vs diseased) across 5 trays (= federated
clients) and milk NIR quality. The LLM never classifies and never sees raw spectra; it proposes
*interpretable* discrete threshold rules / spectral indices / feature-transformation programs, and
*classical models do the classifying* (logistic regression, ELM, RuleFit). In-distribution accuracy
is saturated; the research is about cross-client concept shift ("the wall" / cold-LOTO),
interpretability, and transfer-safe feature selection. Two theses drive everything: **A** = "federation
is free; the shift is the wall"; **B** = "the LLM is representation-bound — its value is interpretation
+ literature-grounded transfer-safe selection, not accuracy" (`paper/RESEARCH_PLAN.md:32-52`).

Contrast anchors for the synthesis doc:
- **vs LLM-FE (2503.14434):** TOMATO's `tomato_fl/discovery/` package IS an LLM-FE/FunSearch-style
  evolutionary program search (islands + migration + LLM mutation/crossover operator returning a typed
  DSL). The differences: fitness is *grouped nested-CV AUC* (transfer, not in-sample fit); the search
  target is a spectral-index grammar, not arbitrary pandas code; and there is a 5-stage novelty gate
  bolted on that LLM-FE has no analogue for.
- **vs CAAFE (2305.03403):** TOMATO's per-rule *grounding gate* + per-client *federated* accept/reject
  is the analogue of CAAFE's per-feature accept/reject, but the decision is made *on held data by code*,
  never by the LLM, and it is replicated across sites (cross-tray AUC-sign consistency) rather than a
  single train/val delta. The LLM emits interpretable rules, not executable dataframe transforms.

---

## 0. Files read (primary sources)

LLM transport + prompting: `tomato_fl/black_box_llm.py` (150 lines), `insight_prompt.py` (246),
`insight.py` (91), `grounding.py` (68), `reasoningbank_core.py` (98), `expel_core.py` (198),
`fewshot_demos.py` (34), `cot_demos.py` (71), `anchors.py` (85), `hybrid_coefficients.py` (~181),
`hybrid_ensemble.py` (~126), `discovery/llm_operator.py` (221), `discovery/gate.py` (204),
`discovery/evolve.py` (partial).
SDAAP: `sdaap/__init__.py` (19), `sdaap/corpus.py` (108), `sdaap/retrieval.py` (54), `sdaap/rag.py`
(197), `sdaap/bootstrap.py` (165), `sdaap/index_bridge.py` (289), `sdaap/index_library.py` (49).
Scripts: `scripts/run_hybrid_classification.py` (132), `scripts/run_repr_comparison.py` (164).
Docs: `docs/04_SDAAP_LITERATURE.md`, `docs/06_LLM_PROMPTING_INSIGHT.md`, `docs/11_PIVOT_HYBRID_PIPELINE.md`,
`paper/RESEARCH_PLAN.md`, `00_eda/PREREG_phase7.md`.

---

## 1. The NaviGator black-box LLM client (`tomato_fl/black_box_llm.py`)

**Design stance:** query-only text-in/text-out. Callers see only parsed text, never logits/gradients
(`black_box_llm.py:1-11`, `:42-43`). Ported near-verbatim from a predecessor project
`LLM-Federated-Learning/feddtpt/black_box_llm.py` (`:9-10`).

### 1.1 API surface

- `resolve_api_key(explicit=None, env_var="NAVIGATOR_API_KEY", files=("~/.navigator_key",)) -> Optional[str]`
  (`:23-39`). Resolution order: explicit arg → env var → first existing key file. Never hardcoded.
- `class BlackBoxLLM` constructor (`:45-57`):
  `BlackBoxLLM(model=None, provider="navigator", temperature=0.0, mock=None, base_url=DEFAULT_NAVIGATOR_BASE_URL, api_key=None, max_tokens=16, timeout=60, max_retries=6, max_backoff=30.0)`.
  - `mock=None` → reads env `FEDDTPT_MOCK == "1"` (`:60`). Pass `mock=True/False` to force.
  - `provider="ollama"` → default model `"phi4"`, no key (`:68-70`).
  - `provider in ("navigator","openai")` → default model `DEFAULT_NAVIGATOR_MODEL`; resolves key unless
    mock; raises `RuntimeError` if no key and not mock (`:71-77`). "navigator" and "openai" are the
    *same* code path `_openai_chat` (`:86`).
- `complete(prompt: str) -> str` (`:81-86`) — the single entry point. Increments `self.n_calls` then
  routes to `_mock_complete` / `_ollama_chat` / `_openai_chat`.

### 1.2 Model names & endpoint (constants)

- `DEFAULT_NAVIGATOR_BASE_URL = "https://api.ai.it.ufl.edu/v1"` (`:19`) — University of Florida
  NaviGator, OpenAI-compatible.
- `DEFAULT_NAVIGATOR_MODEL = "llama-3.3-70b-instruct"` (`:20`). NOTE: this class default is NOT what the
  research loop actually runs — `RoundConfig` overrides to client `llama3.1:8b` (ollama, local) and
  aggregator `gpt-oss-120b` (NaviGator); SDAAP CLI uses LLM1 `llama-3.1-8b-instruct` /
  LLM2 `gpt-oss-120b`; the discovery scripts default the novel-arm model to `gpt-oss-120b`.

### 1.3 Transport, retries, backoff (`_openai_chat`, `:104-150`)

- Raw `requests.post` to `{base_url}/chat/completions`, `Authorization: Bearer {key}` (`:112-113`). No
  `openai` SDK.
- Payload = `{"model", "messages":[{"role":"user","content":prompt}], "temperature", "max_tokens"}`
  (`:114-119`). **Single-turn user message only** — no system role, no multi-turn history at the
  transport layer.
- `RETRYABLE = {400,408,409,429,500,502,503,504}`; `FATAL_AUTH = {401,403}` (`:120-121`).
- 401/403 raise immediately ("check ~/.navigator_key") (`:127-130`).
- Retryable statuses honor a `Retry-After` header, else exponential backoff `min(2**attempt + random(), max_backoff)`
  (`:131-140`). Progress printed only on first + last attempt.
- After `max_retries` (default 6) it raises `RuntimeError` (`:150`).
- **Reasoning-model guard:** `content = resp.json()["choices"][0]["message"].get("content"); return (content or "").strip()`
  (`:145-146`). gpt-oss returns a separate `reasoning_content` and can leave `content` empty/None when
  `max_tokens` is too small — the guard prevents a blank response from crashing a long run, but the
  answer silently comes back empty (looks like "no rules parsed", not an error).

### 1.4 Temperature, caching, budget

- **Temperature default = 0.0** (deterministic) for `BlackBoxLLM` (`:49`). The *discovery* scripts
  override to `temperature=0.8` for diversity in program search
  (`run_hybrid_classification.py:83`, `run_repr_comparison.py:103`).
- **No response caching at the client.** `n_calls` counts *calls*, not tokens/dollars (`:66`, `:83`).
  Caching lives one layer up: SDAAP RAG result is cached to JSON (`bootstrap.save_rag`/`load_rag`),
  and the evolutionary search caches fitness by program description (`evolve.py:50`, `:64-65`).
- **Budget guard is external and unenforced in code.** The hard **~$25 per-key** NaviGator cap is
  separate from TPM/RPM and is enforced nowhere here. `RoundConfig.query_budget` caps aggregator
  *call count* only; the discovery scripts bound spend by shrinking the search config
  (`n_islands=2, pop=6, generations=2` — `run_hybrid_classification.py:86`). Default posture across
  the repo: **develop on the deterministic mock; spend real API only on bounded final runs.**

### 1.5 The two mocks — one meaningful, one meaningless

- `_mock_complete` (`:88-95`): `h = int(sha1(prompt).hexdigest(),16); return "diseased" if (h&1) else "healthy"`.
  The audit-corrected docstring is explicit: it does **NOT** read the features (an earlier comment
  falsely claimed "weakly correlated with the rendered features"); its label is **meaningless**; any
  accuracy from this path must not be reported. Its only job is to let the pipeline route with zero
  queries (`:89-93`). It is essentially *dead in the research loops* — those select a different
  feature-correlated mock before `.complete()` is ever reached; `_mock_complete` fires only if some
  other subsystem calls `.complete()` on a `mock=True` instance directly (`sdaap/rag.py`,
  `milk_index_proposer.py`, `spectra_evaluator.py`) (`docs/06:59-60`, `:325`).
- `insight_prompt.mock_client_answer` (`insight_prompt.py:234-246`) — the **feature-correlated** stub
  that mock-mode *clients* actually use: `diseased = (CTR2 > 0.7) or (PRI < -0.005)`, emits a valid
  `LABEL/RULES/WHY` block. This produces real (if weak) signal at 0 API. Keep the two straight.

---

## 2. The client prompt builder — every prompting mode (`tomato_fl/insight_prompt.py`)

`build_insight_prompt(feats, feature_subset, global_text=None, sigfigs=3, demo_block=None, cot=False,
show_work=False, worked_example=None, extra_meanings=None, mask_features=False, instruction=None,
hide_values=False, labels=("healthy","diseased")) -> str` (`:66-145`).

The LLM is only ever shown **rounded, named scalar features** — never raw spectra. Precedence of the
trailing output contract (they do NOT stack): `mask_features` short-circuits everything, then
`hide_values` > `show_work` > `cot` > baseline.

### 2.1 Static persona + common scaffold

- `STATIC_INSTRUCTION` (`:19-21`): *"You are an expert plant pathologist analyzing a tomato leaf
  described ONLY by the named spectral features below (physically meaningful, scale-invariant
  scalars)."* Overridable via `instruction=` for other datasets (milk) (`:78-79`).
- If `global_text` (validated cross-site insights) is present, it is injected as **priors, not truth**
  (`:81-85`): *"Validated insights from other field sites. Use as PRIORS, not absolute truth; they were
  derived elsewhere and may not fit this leaf — trust the features if they conflict:"*. This is the
  cross-round memory-injection channel.
- Task line + strict rules (`:86-90`): *"TASK: 1) CLASSIFY as {neg} OR {pos}. 2) EXPLAIN with threshold
  rules you applied. RULES OF EXPLANATION (strict): - Cite ONLY these features; never invent
  features/wavelengths: {subset}. - Each rule: FEATURE <=|> THRESHOLD -> {neg}|{pos} . At most 3, prefer
  simple."* The whitelist line is hallucination gate #0 (prompt-level); the parser enforces it again.
- `labels=(neg,pos)` are woven through every contract line so a non-tomato dataset reads e.g.
  `low_fat|high_fat` (`:86`, `:90`, and each contract).

### 2.2 The modes and EXACTLY what context each puts in front of the LLM

**(a) baseline** (`:104-105`, `:141-144`): appends `_FORMAT_EXAMPLE` (one illustrative
`LABEL/RULES/WHY` block, `:27-32`) then `LEAF FEATURES: <rendered scalars>` and the contract
`RESPOND EXACTLY: LABEL / RULES / WHY`. Context = feature menu + this leaf's rounded values.

**(b) show_work=True** (`:91-103`, `:121-131`): adds a `WHAT EACH FEATURE IS (formula : what it
measures):` block built from `features.FEATURE_SPECS` meanings merged with `extra_meanings` (SDAAP
formulas for indices not in the base set) (`:96-101`); then a numeric `WORKED CALCULATION EXAMPLE`.
The hard-coded example keys on **PRI, deliberately, not CTR2** — CTR2 inverts on the concept-shifted
tray, PRI's direction holds everywhere, so anchoring a faithful client on PRI is transfer-safe
(`:34-51`). Contract demands a `CALCULATION:` line per feature (value, formula, threshold, arithmetic
comparison `=>`) *before* the label (`:124-131`). When SDAAP supplies `worked_example`, it **replaces**
the hard-coded PRI example (`:102-103`).

**(c) cot=True** (`:132-140`): reasoning-FIRST contract — `REASONING:` (1-3 sentences, per-feature
direction) BEFORE `LABEL:`. Rationale: a cue placed *after* the strict contract is ignored by the weak
8B, so reasoning must precede the label (`:132-134`). Context = feature menu + values, no worked
example.

**(d) hide_values=True** — FEATURE-MENU-ONLY (`:110-120`): shows feature names + formulas + meanings
but **NOT this sample's values**; the LLM proposes threshold rules from names/formulas/meanings alone
and picks the thresholds itself. Purpose: can't over-anchor on one sample or copy the worked example's
number. Numeric worked example is dropped (`:102`).

**(e) mask_features=True** — PLACEBO control (`:74-77`, `_NO_FEATURES_PROMPT` `:54-63`): strips ALL
feature information (no values, no menu, no example), asks only for reasoning + a diagnosis. Used to
measure how much the LLM leans on the prior vs the data.

**(f) demo_block** (few-shot / Auto-CoT) (`:106-109`): prepends `WORKED EXAMPLES (same output format):`
+ the demo block (built by `fewshot_demos` or `cot_demos`, §5).

**attach_ranges** (wired in `round_loop`, appends each feature's train 5-95% range + per-class medians
to its meaning so the LLM picks in-scale thresholds; leakage-clean, aggregate stats only) — noted in
`docs/06:271`, not in this file.

### 2.3 Answer parsers (the hallucination gates + weak-model robustness)

- `parse_classification(text, labels) -> Optional[int]` (`:148-172`): **MAJORITY vote over every
  `LABEL:` line** (the weak client, mimicking a multi-block worked example, may emit one
  CALCULATION/LABEL block per feature). Ties → last label. No `LABEL:` cue → reverse line scan.
  `CALCULATION` lines use `=>`, never `label:`, so they're ignored.
- `parse_explanation(text, feature_names, labels) -> (List[Rule], str)` (`:179-227`): extracts
  single-predicate `Rule`s from **every** `RULES:` block (each sliced to the next section marker so a
  CoT preamble is not mis-parsed, `:196-208`); **whitelists** feature names against `feature_names`
  (hallucination gate #1, case-sensitive, `:212-213`); dedups by `Rule.key()`; returns the last `WHY:`
  rationale. `_norm_op` maps `<`/`<=`→`<=`, `>`/`>=`→`>` (`:175-176`).

---

## 3. The grounding gate — anti-hallucination on DATA, no LLM (`tomato_fl/grounding.py`)

Every LLM-proposed rule must **hold on data** before it is kept or injected. This is the single most
important discipline separating TOMATO from CAAFE (there the LLM's own train/val delta decides).

- `validate_rule(rule, F, y, feature_names, min_support=5, min_precision=0.5, min_lift=0.05) -> RuleStat`
  (`:32-48`). **Pass iff:**
  `fires_n >= min_support (5)` AND `precision >= min_precision (0.5)` AND
  `precision - base_rate >= min_lift (0.05)` (`:47`).
  Where `precision = P(y == rule.cls | rule fires)`, `base_rate = P(y == rule.cls)` overall,
  `lift = precision / base_rate` (a *reported* ratio, `:46`).
- **Naming trap:** `min_lift` is an **additive precision margin** (`precision - base_rate >= 0.05`),
  NOT the multiplicative `RuleStat.lift` field. Deliberate: lets an informative minority-direction rule
  (precision 0.61 vs base 0.46) pass where an absolute floor would reject it (`:36-38`).
- `filter_grounded(...)` (`:51-63`): keep passing rules, dedup by key, highest precision wins.
- This grounds against ONE `(F,y)` matrix. The **federated** grounding used by aggregation is
  `federated_eval.fed_rule_stat` (each client scores privately with `min_support=1`, server aggregates
  scalars, majority-of-clients gate) — a different gate (`docs/06:134`, `:316`).

---

## 4. Insight artifact + store (`tomato_fl/insight.py`)

The first-class artifact is the `Insight`, not model logits.

- `@dataclass Insight` (`:20-36`): `rule: Optional[Rule]`, `text=""` (rationale/sentence), `source=""`,
  `support: frozenset` (client ids backing it), `count: int = 2` (ExpeL-style importance; new = 2),
  `grounded_acc: float = nan`. `key()` = rule key or lowercased text (dedup identity). `render()` →
  `"- <rule text>  (why: ...)  [support: N sites]"` for prompt injection.
- `@dataclass InsightStore(insights=[], cap=20)` (`:40-91`): importance-weighted accumulator.
  - `add(insight)` (`:50-61`): if `key()` exists, **AGREE** (`count += 1`, merge `support`, upgrade a
    text-only entry to a ruled one); else append. Always prunes.
  - `downvote(key, strength=1)` (`:63-67`); `_prune()` (`:69-74`): drop `count<=0`, sort by
    `(count, grounded_acc)` desc (NaN→0), truncate to `cap`.
  - `top_k(k)`, `as_text()`, `signature(k) -> frozenset` (used to detect a *stable* insight set across
    rounds — part of the plateau stop).
- New default `count=2` means a fresh insight already outranks a once-downvoted one (ExpeL convention).

---

## 5. Demonstration builders (client-side few-shot / Auto-CoT)

### 5.1 Few-shot (`tomato_fl/fewshot_demos.py`, 34 lines) — NO LLM

`build_fewshot_demo_block(train_rows, F, y, names, subset, k, rng, sigfigs=3) -> str` (`:19-34`).
Draws `k` **class-balanced, label-only** exemplars from a client's OWN training split (privacy-preserving)
via `data_spectra.balanced_sample`, renders each `"LEAF FEATURES: <...> => LABEL: <word>"`. Deterministic
given the RNG. **Gotcha:** uses `VERBALIZER` ("healthy"/"diseased") for the label word (`:33`), NOT the
domain `labels` — a milk few-shot block would still say "healthy/diseased".

### 5.2 Auto-CoT (`tomato_fl/cot_demos.py`, 71 lines) — adapts amazon-science/auto-cot (Apache-2.0)

`build_cot_demo_block(Fc_train, y_train, feats_by_row, subset, client_llm, k, rng, mock, seed=0, sigfigs=3) -> str`
(`:35-71`). Four steps, reimplemented natively (no sentence-transformers — leaves are already numeric):
1. KMeans-cluster the client's OWN z-scored core-feature training leaves (`:47-49`,
   `KMeans(n_clusters=min(k,n), random_state=seed, n_init=10)`).
2. pick each cluster's leaf nearest the centroid (`:54-56`).
3. generate a reasoning chain via zero-shot-CoT (`cot=True` prompt) on the client LLM, or
   `mock_client_answer` in mock mode (`:59-70`).
4. **keep only demos whose predicted label matches ground truth** (`parse_classification(ans) != true`
   → drop, `:61`, `:68`) — upstream Auto-CoT can't do this label-correct filter (no labels).
Privacy-preserving, built once per run. **Gotcha:** `rng` param is accepted but **unused** —
determinism is via the KMeans `seed`, not `rng` (`:37`, `:49`).

---

## 6. Aggregator-side prompting / memory systems

These fuse per-client rules into candidate insights. All are prompt+parser modules; the orchestration
(which records are success/fail, the LLM call, grounding) lives in `aggregator.py` (not in target list).

### 6.1 ExpeL (`tomato_fl/expel_core.py`) — VERBATIM port, Apache-2.0

Source: ExpeL "LLM Agents Are Experiential Learners" (Zhao et al., AAAI 2024, arXiv:2308.10144),
https://github.com/LeapLabTHU/ExpeL (`:1-16`). Licensed **Apache-2.0**, derivative work; operator/parsing
logic unchanged, only the `{instruction}` system text + per-trial content adapted from multi-step agent
trajectories to single-step classifications (correct = success trial, incorrect = failed trial).

- Verbatim operators (`:24-105`, "do not edit"): `parse_rules` (regex-extract REMOVE/EDIT/ADD/AGREE ops;
  requires the rule text to end with `.` and rejects op text containing "ADD"/"AGREE"/"EDIT",
  `:27-40`); `retrieve_rule_index`, `is_existing_rule` (substring match); `update_rules` — applies ops
  in **load-bearing order REMOVE→AGREE→EDIT→ADD** (`:83`), counts: ADD new = 2, AGREE +1,
  REMOVE −1 (−3 if `list_full`), EDIT rewrite +1; drops count≤0; sorts by count desc.
- Verbatim prompt templates (`:108-155`): `FORMAT_RULES_OPERATION_TEMPLATE`, `CRITIQUE_SUMMARY_SUFFIX`,
  `human_critique_existing_rules_all_success_template`, `human_critique_existing_rules_template` (the
  contrastive success-vs-failure critique).
- Domain glue (`:158-198`): `COMPARE_INSTRUCTION`/`ALL_SUCCESS_INSTRUCTION` require rules in
  `FEATURE <=|> THRESHOLD -> healthy|diseased` ending with a period. `build_compare_prompt` /
  `build_all_success_prompt` fill the templates.

### 6.2 ReasoningBank (`tomato_fl/reasoningbank_core.py`) — vendored + adapted, Apache-2.0

Source: Google Research ReasoningBank, https://github.com/google-research/reasoning-bank,
arXiv:2509.25140 (`:1-3`). Licensed **Apache-2.0**.
- Ports faithfully (`:5-11`): **SEPARATE distillation from SUCCESSFUL vs FAILED trajectories** (their key
  ablation — failures are what make it beat success-only memory), the `{Title, Description, Content}`
  memory-item schema, "think WHY first / ≤3 items / no-overlap / generalize-don't-memorize" guidelines.
- Drops (`:12-18`): embedding-retrieval (their `select_memory` — TOMATO's `select_global_insights` does
  the minimality) and the LLM-as-judge correctness signal (TOMATO has ground-truth labels, so the
  `correct` flag *is* the success/failure signal — cleaner than their judge).
- Adds (`:19-23`): each item's Content MUST end with a decision rule in
  `FEATURE OP THRESHOLD -> healthy|diseased` format so it passes the same grounding gate.
- Two system prompts `RB_SUCCESS_SI` / `RB_FAIL_SI` (`:34-71`) with a `{features}` whitelist placeholder;
  `system_for(kind, subset)` (`:74-77`); `parse_memory_items(text)` (`:85-98`) parses the markdown into
  `[{title, description, content}]`.

### 6.3 Coefficient-analysis prompt (`tomato_fl/hybrid_coefficients.py`) — the parameter-space LLM

This is a distinct prompting mode: the aggregator LLM is shown a **per-client logistic-regression
coefficient table** (not features/values) and asked to detect the concept-inverted site and pick
transfer-safe features. See §8.2 for the full text and the deterministic twin detector.

---

## 7. SDAAP literature engine, end to end (`tomato_fl/sdaap/`)

**Role:** a one-time central-server bootstrap that turns a natural-language diagnosis need into a
literature-grounded, transfer-gated computable feature basis + per-index CoT worked-examples, by
reproducing the SDAAP QA *method* (arXiv 2408.11557) — not its released LoRA weights — through the
black-box NaviGator client (`sdaap/__init__.py:1-19`, `rag.py:1-11`). Pipeline map (`__init__.py:7-14`):
`NL need → LLM1 entity extraction → TF-IDF retrieval → LLM2 synthesis → index bridge → transfer gate →
per-index CoT worked-examples`.

### 7.1 Corpus (`sdaap/corpus.py`)

- Loads a vendored SDAAP label CSV (`DEFAULT_CORPUS = .../sdaap/data/sdaap_labels.csv`, `:24`) of ~4461
  spectroscopy papers, each labeled by a 9-field taxonomy (object / properties / research category /
  mission / method / spectral sub-method / sample state / domain / sub-domain) (`:4-9`).
- `@dataclass PaperLabel(paper_id, fields={}, raw="", source="")` (`:37-53`): **`raw` (the full joined
  row text) IS the retrieval document**; `fields` is a best-effort canonical display mapping only.
- `load_corpus(path)` (`:70-101`): column-name-agnostic (English or original headers); `raw` = all
  non-empty cells joined, `"nan"`-filtered; ragged DictReader overflow rows are flattened in
  (`:87-92`). Raises `FileNotFoundError` pointing at `scripts/fetch_sdaap.py` if not vendored.
- `build_retrieval_docs(papers)` (`:104-107`): one document string per paper, in corpus order (order ==
  CSV row order; downstream indexes papers by this position). LLM-free.

### 7.2 Retrieval (`sdaap/retrieval.py`)

- `TfidfRetriever(docs, ngram_range=(1,2), min_df=1)` (`:27-46`): fits sklearn `TfidfVectorizer(stop_words="english")`
  once; on degenerate corpus (all stop-words) retries WITHOUT stop-word removal so construction never
  crashes. Reproduces SDAAP's retrieval stage; their ablation TF-IDF 82.8% > BM25 80.0% > BoW 46.4%
  (`:1-8`, transcribed from the paper).
- `retrieve(query, k=10) -> List[RetrievedPaper]` (`:48-53`): cosine similarity, top-k
  (`np.argsort(-sims)`, ties by index). Empty/None query tolerated → all-zero sims. **No caching** — a
  fresh retriever is re-fit per call.

### 7.3 The two-LLM QA (`sdaap/rag.py`)

- **LLM1 — `extract_entities(need, llm, mock, fewshot) -> Entities`** (`:81-101`). Prompt
  `_ENTITY_INSTRUCTION` (`:72-78`): *"You extract structured entities from a spectral-analysis diagnosis
  question, in the style of the SDAAP knowledge base. Reply with ONLY a JSON object with keys
  `research_object`, `spectral_technique`, `question_type` (one of `method_selection` = which detection
  method/indices to use, or `modeling` = post-acquisition analysis)."* Up to 4 few-shot demos appended.
  Output parsed by `_extract_json`; each field scalar-guarded (a list/dict/bool → default; `bool`
  explicitly rejected since it's an `int` subclass, `:92-94`); `question_type` validated; falls back to
  `_mock_entities` if nothing usable extracted.
- **`Entities`** (`:28-40`): `research_object`, `spectral_technique`, `question_type ∈ {method_selection,
  modeling}`; `.query()` joins object+technique for retrieval.
- **retrieve:** `k = 10` for method-selection, `k = 5` for modeling (`sdaap_query`, `:183`).
- **LLM2 — `synthesize(need, entities, papers, llm, mock) -> dict`** (`:128-144`). Prompt
  `_SYNTH_INSTRUCTION` (`:117-125`): *"You are a spectroscopy methods advisor. Using ONLY the retrieved
  literature labels below, recommend the spectral DETECTION METHODS and concrete spectral INDICES ...
  Reply with ONLY a JSON object: {"techniques":[...], "indices":[{"name","formula":"R800/R680 or
  (R800-R680)/(R800+R680)","wavelengths_nm":[800,680],"rationale","source"}]}. Rules: name real
  vegetation/stress indices (NDVI, NDRE, PRI, CTR2, red-edge, water band ...); give wavelengths in
  nanometers; keep it to the most relevant 4-8 indices."* The top-10 retrieved docs are injected as
  context (`context = "\n".join("- "+p.doc ...)`, `:133`). Third-party corpus text is framed as
  data-only ("Using ONLY the retrieved literature labels").
- **`_extract_json(text)`** (`:43-69`): robust JSON-object extractor tolerant of reasoning preamble,
  ```json fences, stray earlier braces, and braces inside strings (uses `json.JSONDecoder().raw_decode`
  scanning every `{`). Reused verbatim by the milk proposer.
- **Fallbacks are always SIGNALED, never silent** (`:132`, `:138-141`): a mock/blank/unparsed synthesis
  returns `_mock_synthesis` tagged `_fallback ∈ {mock, empty, unparsed}`, landing in
  `RagResult.provenance["synthesis_fallback"]`. If you see indices identical to `_mock_synthesis`,
  check this flag before trusting them.
- **`_mock_synthesis`** (`:147-163`): a fixture deliberately exercising all three bridge outcomes —
  `PRI`/`NDRE` (map-to-existing), `RE_ratio_750_705` (compute-new, in range), `NDWI_860_1240`
  (SWIR, out-of-range → dropped). Not a real recommendation.
- **`RagResult`** (`:166-175`): `need, entities, retrieved (index/score/source/doc≤300 chars),
  techniques, raw_indices (LLM2 dicts, pre-bridge), provenance{n_papers, top_k, mock,
  synthesis_fallback}`. The gate + CoT templating are applied downstream, NOT here.

### 7.4 Index bridge — recommendations → computable indices (`sdaap/index_bridge.py`)

`finalize_candidates(raw_indices, wavelengths, techniques=None) -> (List[IndexSpec], List[dict] dropped)`
(`:190-269`). Decision cascade per recommendation dict (`:217-262`):
1. **Exact known name** → existing feature. `KNOWN_INDEX_LEXICON` (`:52-68`) maps lowercased alias →
   one of the base `features.FEATURE_SPECS` (NDVI, NDRE, GNDVI, PSRI, SR, GI, Cl_rededge, CIgreen, PRI,
   BRI2, CTR2, mNDVI705, REP_nm, WBI + synonyms).
2. **Clean literature formula** → NEW index. `_clean_template` (`:123-153`) infers a template ONLY from
   a clean 2-band expression, **REJECTING** any formula with a numeric coefficient (e.g. TCARI's 0.2),
   extra terms, or >2 bands — so a compound index is never silently mis-computed as a bare ratio.
   Operator disambiguation: div+sub+add → `norm_diff`; div only → `ratio`; sub only → `difference`.
   All wavelengths must be in `[wl_min, wl_max]` (±1e-6) or the candidate is DROPPED as out-of-range.
   **Phase B canonical routing:** if the formula's canonical (template, bands) form matches a named
   catalogue index within **5 nm** (`_canonical_named` → `index_library.match_named`, `:156-166`), it
   routes to that existing feature instead of creating a near-duplicate new column.
3. **Fuzzy word-boundary name match** (`fuzzy_alias`, `\balias\b` — "pri" matches "PRI" but not inside
   "spring") → existing feature (`:210-215`, `:254-258`).
4. Otherwise → DROP, logged (`:262`). **Phase B removed the old `MECHANISM_FAMILIES` keyword fan-out**
   (`:70-74`): it used to map a mechanism keyword in a NAME to a whole family of features, which on the
   real run fanned "…Chlorophyll…(TCARI)" into `[CTR2, red_trough_depth, CIgreen, Cl_rededge, NDRE]` —
   silently injecting CTR2 + NDRE, the two **Tray1 INVERTERS**. This was an adversarial audit finding
   (mid-2026). Technique-level items are now CONTEXT only, never fanned into features (`:264-267`).
- `IndexSpec` (`:79-90`): `name, kind ∈ {existing,new}, feature, template ∈ _TEMPLATES, wavelengths,
  meaning, rationale, source`. `_TEMPLATES = ("ratio","norm_diff","difference","continuum_depth")`
  (`:76`). `continuum_depth` is only honored via an explicit `template` field (3 operands
  `[shoulder_lo, feature, shoulder_hi]`); it cannot be parsed from a formula string (`:130-135`).
- **Hard range constraint:** the tomato dataset is ~380-1021 nm; SWIR bands the disease literature loves
  (1240/1450/1600 nm) are unreachable and dropped (`:15-16`, `:249-251`). `features._R` snaps a requested
  nm to the NEAREST grid band, so an in-range off-grid wavelength computes silently against a neighbor.
- `compute_new_columns(new_specs, X, wavelengths)` (`:272-288`): materializes NEW-index columns from raw
  spectra via `_template_fn` (built from `features._R` / `_continuum_depth`); non-finite → 0 defensively.

### 7.5 Index library — canonical resolution (`sdaap/index_library.py`)

The Phase-B replacement for the brittle substring lexicon. `match_named(template, wls, tol_nm=12.0)`
(`:25-34`) builds a `SpectralIndexSpec.from_index_bridge` and returns the catalogued index whose
canonical band-math form matches (same kind; every band within `tol_nm`), else None. **Order-sensitive**
— a ratio and its reciprocal do NOT match (correctly different indices). Reuses
`discovery.catalogue.KNOWN_INDEX_SPECS`. `catalogue_names()` = the 18 spec-expressible named indices.
This module is what stops a mechanism keyword from being turned into an unrelated feature.

### 7.6 Bootstrap orchestration + transfer gate (`sdaap/bootstrap.py`)

Two deliberately separated stages so the expensive LLM stage runs ONCE:
- **Stage 1 (LLM, once, cached):** `run_rag(need, corpus_path, llm1, llm2, mock, fewshot) -> RagResult`
  (`:36-40`) → `save_rag`/`load_rag` JSON persistence (`:43-54`).
- `build_feature_plan(rag, wavelengths) -> (candidate_names, new_specs, meanings, dropped, all_specs)`
  (`:60-66`): wraps `finalize_candidates`.
- **Stage 2 (cheap, data-dependent, per fold — leakage-clean):**
  `gate_and_template(candidate_subset, F, y, names, train_idx, meanings, min_margin=0.05,
  labels=("healthy","diseased")) -> (survivors, worked_example_block, thresholds, report)` (`:133-164`).
  - `dual_train` built ONLY from `train_idx` and only trays with both classes present (`:144-145`) — the
    gate NEVER sees validation/held-out folds. Caller owns leakage discipline.
  - **survivors = `anchors.consistent_features(dual_train, names, candidate_subset, min_margin)`** — the
    transfer gate (§8.1). Default = UNANIMOUS cross-tray AUC-sign agreement — the only setting that
    excludes a Tray1-style inverter.
  - `report` records every candidate's per-tray AUC + verdict (survived / inverted) for auditability.
  - For each survivor, `derive_threshold` (`:72-99`) + `build_worked_example` (`:102-130`) template one
    per-index CoT example (see below) that REPLACES the hard-coded PRI show-work example.
- `derive_threshold(feature, dual_train, names) -> (threshold, diseased_is_high, made_up, class_gap)`
  (`:72-99`): `threshold` = **median over trays of the per-tray (diseased-median, healthy-median)
  midpoint**; `diseased_is_high` = `sign(sum over trays of sign(median(diseased) − median(healthy))) >= 0`;
  `made_up` sits half a class-gap into the diseased side (zero-gap guard so a worked example never
  renders a degenerate `X > X`). Mirrors `anchors.build_anchor_ruleset`.
- `build_worked_example(...)` (`:102-130`): emits a fully worked, literature-derived CALCULATION example
  in EITHER direction, `labels`-parameterized for milk (`low_fat`/`high_fat`). Structure:
  `WORKED CALCULATION EXAMPLE for {name} ... CALCULATION: - {name} = {v} ({meaning}); threshold {t};
  {cmp} => {pos} / LABEL: {pos} / RULES: - {rule} / WHY: {why}`.

**SDAAP CLI** (`scripts/run_sdaap_bootstrap.py`, per docs/04): client-model `llama-3.1-8b-instruct`
(LLM1, max_tokens 256), aggregator-model `gpt-oss-120b` (LLM2), `--agg-max-tokens` default **4096**
(gpt-oss returns EMPTY content below ~256 tokens; under-budgeting silently degrades to the mock
fallback). The CLI gates against ALL trays (auditable snapshot); the leakage-clean per-fold gating is
`round_loop.run_insight_refinement`'s job with `sdaap_bootstrap=True` (`docs/04:194-195`, `:239`).

---

## 8. The transfer gate + the hybrid pipelines

### 8.1 Transfer gate / anchors (`tomato_fl/anchors.py`)

- `per_tray_feature_auc(F_tray, y_tray, names, subset)` (`:22-27`): single-feature AUC (diseased=positive)
  per feature on ONE tray. Single-class tray → all 0.5.
- `consistent_features(dual_train, names, subset, min_margin=0.05, min_agree=None) -> List[str]`
  (`:30-51`): a feature is kept iff `max(#trays with AUC>0.5, #trays with AUC<0.5) >= min_agree`, counting
  only trays clearing the margin `|AUC-0.5| >= 0.05`. **Default `min_agree` = UNANIMOUS (all training
  trays).** Rationale (`:36-39`): an anchor must be safe on a novel tray, so a feature that flips on ANY
  training regime (Tray1's CTR2/NDRE/nir_plateau/red_trough) must NOT be an anchor; all-but-one would
  tolerate exactly the one inverting tray and admit it.
- `build_anchor_ruleset(consistent, dual_train, client_vals, names, default_cls, ...)` (`:54-85`): one
  grounded single-threshold rule per consistent feature; threshold = median of per-tray class-median
  midpoints; direction = `sign(sum(dirs))`; each rule federated-grounded via `fed_rule_stat`.

This same gate is reused by SDAAP (`bootstrap.gate_and_template`), the novelty gate's Stage 5
(`discovery/gate.py:160`), and the PSH hybrid (via `consistent_features`).

### 8.2 Parameter-space hybrid — coefficients (`tomato_fl/hybrid_coefficients.py`)

The idea (`:1-18`): each client trains a supervised local logistic, so its coefficients encode P(y|x).
The concept-inverted Tray1's coefficients are **sign-flipped** on the inverting features
(CTR2/NDRE/red_trough) vs every other client — so inversion is detectable **from parameters alone**, no
raw data shared and no test labels needed. Two detectors, compared honestly:

- **Deterministic** — `detect_inverted_clients(per_client_coefs, subset, flag_threshold=0.35)`
  (`:68-99`): a client is INVERTED if its coefficient SIGNS disagree with the **leave-one-out consensus**
  of the OTHER clients, weighted by `(consensus strength × this client's magnitude)`. Weighting by
  magnitude is essential — the inverted tray KEEPS the consistent features (PRI) and only flips the
  high-magnitude discriminative ones (CTR2). Flag if `score > 0.35`.
- `extract_per_client_coefficients(...)` (`:38-62`): fits a per-client `LogisticRegression(max_iter=5000)`
  on **globally-standardized** core features; coefficients are for class 1 (diseased-positive) so signs
  are comparable across clients. Single-class clients skipped.
- `consensus_coefficients(...)` (`:102-112`): size-weighted FedAvg of per-client coef vectors, EXCLUDING
  flagged clients so the inverted site stops dragging the consensus.
- **LLM** — `build_coef_analysis_prompt(per_client_coefs, subset, consistent_hint, k=4)` (`:128-153`):
  renders a compact per-client named-feature coefficient table and asks the aggregator LLM:
  *"You are analyzing per-client LOGISTIC REGRESSION coefficients ... a positive coefficient means
  'higher feature => more diseased' at that site ... If ONE site's coefficient SIGNS are flipped versus
  the others on several features, that site's disease relationship is INVERTED (a concept shift). TASK:
  1) Identify any site whose signs are INVERTED ...; 2) Name the TRANSFER-SAFE features ...; 3) Propose
  up to k diagnostic rules using ONLY transfer-safe features. RESPOND EXACTLY: INVERTED: ... / SAFE: ...
  / RULES: - <FEATURE> <OP> <THRESHOLD> -> <healthy|diseased> / WHY: ..."*. The LLM selects **features +
  directions only**; thresholds + grounding come from `build_anchor_ruleset` — *the LLM never invents
  thresholds from standardized coefficients* (`:16-18`). `parse_coef_analysis` (`:160-180`) whitelists
  inverted-site names to real clients and safe-feature names to the real subset.

### 8.3 PSH ensemble — the routed predictor (`tomato_fl/hybrid_ensemble.py`)

`PSHEnsemble` (`:40-49`) = three sub-models over the CORE feature matrix + a router:
- **CONSENSUS dense logistic** = size-weighted FedAvg of NON-inverted clients' coefficients (high accuracy
  on normal trays).
- **PER-CLIENT dense logistic** = a flagged (inverted) client's OWN coefficients (personalization —
  recovers the concept-inverted regime).
- **TRANSFER-SAFE RuleSet** = discrete rules on consistent features (PRI/nir_ratio) from
  `build_anchor_ruleset` — the interpretable, cross-tray-robust choice for cold/unseen trays.
- Routing (`:76-125`): in-fed → flagged-inverted client uses its own model, else consensus; cold (unseen
  tray) default = transfer-safe rules; optional few-label escalation `route_cold_fewlabel` fits a quick
  local logistic on k cold labels and, if its coefficient signs are inverted vs consensus, predicts with
  it (`_is_inverted_vs_consensus`, thresh 0.35, `:101-110`). All `predict_*` return (n,2) probabilities
  for conformal wrapping. `rule_proba` sends no-fire rows to `default_cls` (train-majority), NOT
  [0.5,0.5] — an audit fixed an argmax bug that had inflated an inverted tray from a true 0.61 to 0.85
  (`:60-73`).

### 8.4 The classification-level hybrid (`scripts/run_hybrid_classification.py`)

Answers: when literature/known features and evolutionarily-DISCOVERED novel features are combined and
fed to a downstream classifier, what is the actual accuracy vs known-only, novel-only, and the FedAvg
cold baseline (0.738)? (`:1-16`).
- Protocol: **leakage-clean cold-LOTO**. For each held tray, novel-feature DISCOVERY runs on the OTHER
  trays only; known indices are row-independent; both blocks computed on all rows, standardized on train
  trays, then an **L1-logistic (selection + classifier)** fit on train, scored on the held tray (`:9-14`,
  `_fit_score` `:38-46`, `LogisticRegression(penalty="l1", solver="liblinear", C=0.5, max_iter=2000)`).
- Three arms (`:93`): `known` (30 named indices, `featmod.compute_feature_matrix`),
  `novel_only` (discovered columns), `hybrid = np.hstack([Fk, Mn])` (known ∪ novel).
- `novel_columns_from_train` (`:49-66`): `evolve(...)` on train trays → `NoveltyGate.evaluate` → keep
  programs where **`r.is_novel and r.grounding.passed`** (Stage 3 non-rediscovery AND Stage 2 physical
  grounding — NOT the full 5-stage promotion) → materialize their columns on all rows.
- Discovery operator: `None` → deterministic mock; a model arg → live `LLMOperator` over `BlackBoxLLM`
  (`temperature=0.8`, `max_tokens=6000` for reasoning "oss" models else 2000; bounded config
  `n_islands=2, pop=6, generations=2`) (`:78-87`).
- Headline interpretation printed (`:121-123`): `hybrid − known` cold-mean delta; if ~0, novel features
  add no cold-transfer accuracy → the "METHOD-not-accuracy" thesis. Output `00_eda/hybrid_classification{_model}.json`.

### 8.5 Representation comparison (`scripts/run_repr_comparison.py`) — the "curves / datagrounded / nogate" arms

Logistic regression on three feature REPRESENTATIONS, classifier head FIXED
(`StandardScaler + LogisticRegression(L2, max_iter=2000)`, `:36-42`), so the comparison isolates the
representation (`:1-12`). Protocols: in-fed (per-client 70/30, `infed_masks` `:77-87`) and leakage-clean
cold-LOTO (features discovered per fold on the other trays).

- **Four representation arms** (`arms`, `:108`; `representations()` `:70-75`):
  - `raw` = the ~300 raw bands (`X`).
  - `bspline` = 10 B-spline coefficients (`compute_bspline_matrix(..., n_basis=10, spectrum_norm="mean")`).
  - **`novel_only` = discovery gate ENABLED** — programs where `r.is_novel and r.grounding.passed`
    (`discover_programs` `:60`).
  - **`llm_all` = discovery gate DISABLED** — ALL top-15 discovered programs (rediscoveries kept)
    (`:59`, `:74`).
  `n_rediscovery_removed_by_gate = sum(not r.is_novel)` quantifies the gate's effect per fold (`:61`,
  `:129`).

- **Three DATA-CONTEXT modes** (`data_mode`, injected into the discovery LLM prompt on TRAIN rows only —
  leakage-clean; `discover_programs` `:45-52`):
  - `data_mode=None` → **NO data block** given to the discovery LLM (it proposes from physics +
    known-index-avoidance only). Output file suffix **`_nogate`** (`:140`).
    **NAMING TRAP:** the `_nogate` filename suffix means "no *data* context", NOT "no novelty gate" —
    every run still contains gate-ENABLED (`novel_only`) and gate-DISABLED (`llm_all`) arms. This is a
    genuinely confusing collision; do not read `repr_comparison_nogate.json` as "gate off".
  - `data_mode='profile'` (CLI token `data`) → injects `llm_operator.spectral_summary` — a per-wavelength
    BST-vs-healthy discriminability table (`d` = standardized mean diff, `AUC`, `cons` = cross-site
    direction agreement). This is the **"datagrounded"** arm. (The current script names its output
    `repr_comparison_profile.json`, but the in-tree artifact is `repr_comparison_datagrounded.json` —
    a stale filename from an earlier script version; treat "profile"/"data"/"datagrounded" as the same
    spectral-summary arm.)
  - `data_mode='curves'` → injects `llm_operator.class_mean_curves` — the actual class-mean reflectance
    SHAPE (each spectrum normalized to its own mean, averaged per class) at a coarse grid. The
    **"curves"** arm; the richest "give the LLM the data" short of raw spectra. Output
    `repr_comparison_curves.json`.
- Baseline printed: `fedavg_raw_cold_baseline = 0.738`. Model default `gpt-oss-120b`; pass `mock` for the
  0-API grammar operator.

### 8.6 The discovery LLM operator prompt (`tomato_fl/discovery/llm_operator.py`) — the FunSearch/LLM-FE seat

This is the actual LLM-driven mutation/crossover operator; it is where the curves/profile data blocks and
the "avoid known indices" novelty pressure enter the prompt.

- `LLMOperator(llm, task=..., modality=None, physics=None, avoid_names=None)` (`:145-161`). Default
  task = *"distinguish tomato SEEDLINGS with Bacterial Spot of Tomato (BST, Xanthomonas perforans) from
  HEALTHY seedlings"*.
- `_prompt(n, parents, scores)` (`:171-198`) assembles, in order:
  1. **task + modality** ("VIS/NIR tomato-SEEDLING leaf reflectance (380-1021 nm)").
  2. **physics block** (`:174-181`): default = BST mechanism — water-soaked lesions (~970 nm), NIR
     scattering ~780-1000, pheophytinization/necrotic browning (chlorophyll red well ~670-690, blue-shifted
     red edge ~700-750), carotenoid/anthocyanin stress (~510/550/700), plus a list of physically-meaningful
     bands. Overridable per domain.
  3. **data block** (`_data_block`, `:163-165`): the `data_context` string — spectral_summary (profile),
     class_mean_curves (curves), or empty (nogate). This is the ONLY per-fold data the discovery LLM sees.
  4. **novelty pressure** (`:187-190`): *"Propose {n} feature programs that are GENUINELY NOVEL: they
     must NOT be equivalent to these already-known indices ({avoid}), and should prefer STRUCTURALLY RICH
     forms (curvature, continuum depth, ratios-of-ratios, combined sub-programs) over plain 2-band
     ratios, which are already known."* `avoid` = `catalogue.KNOWN_INDEX_SPECS` names + `NUMERIC_ONLY_NAMES`.
  5. **the DSL** (`_DSL`, `:70-76`): a JSON tree grammar — `ratio`, `norm_diff`, `continuum`, `curvature`
     (2nd derivative `R_lo − 2·R_c + R_hi`), `combine` (op ∈ ratio|diff|nd). All wavelengths integers in
     the instrument window.
  6. **parents + transfer scores** (`:191-196`, only after the first generation): *"Current best programs
     and their cross-site transfer scores (0.5=chance, 1.0=perfect): ... Improve on them: mutate a band,
     combine two, or propose a better new one."*
  7. *"Return ONLY a JSON array of exactly {n} program objects, no prose."*
- Parsing (`parse_programs` / `_node` / `_extract_json_array`, `:79-142`) is **defensive**: malformed /
  out-of-range / degenerate nodes dropped; a short batch is topped up by grammar `mutate` /
  `random_program` so a generation always has a full population (`_call` `:200-211`). Every call counted
  (`stats = {llm_parsed, fallback, calls}`).

---

## 9. The 5-stage novelty-verification gate (`tomato_fl/discovery/gate.py`)

The "publishable core" — distinguishes a genuine novel from a rediscovery-under-new-notation or a
spurious hit from a big search on small n. A candidate is PROMOTED only if all five pass, in order of
cost (`:1-25`):
1. **executable validity** (`_stage1_validity` `:118-138`): finite, non-degenerate, row-independent.
   Arbitrary LLM *code* sources FAIL CLOSED (sandbox/contracts not yet wired, `:123-128`); typed grammar
   programs re-check row-independence + bound non-finite fraction < 0.02 (a class-correlated NaN pattern
   could manufacture separation).
2. **physical grounding** (`_stage2_grounding` `:140-150`): every operative band in-range AND near a
   known chromophore feature (`catalogue.CHROMOPHORE_BANDS`); SWIR/meaningless bands flagged.
3. **non-rediscovery** (`_stage3_novelty` `:152-153`): NOT a named index (structural/numeric) and NOT a
   trivially enumerable band ratio (`canonicalize.RediscoveryScreen`). `is_novel = not is_rediscovery`.
   **This is the stage the acceptance test scores.** A KNOWN index correctly fails here.
4. **statistical robustness** (`_stage4`, in `evaluate` `:189-197`): within-client permutation p, then
   **Benjamini-Hochberg across the FULL candidate set** (multiple-testing control), plus leakage-clean
   nested-CV AUC. Pass = BH q ≤ alpha (0.05).
5. **cross-site replication** (`_stage5_replication` `:155-174`): reuses `anchors.consistent_features`
   (soft majority `min_replication = max(2, (n_dual+1)//2)`) + a Tray1-robust ACAT p over per-client
   permutation p-values.

`GateReport.promoted = validity ∧ grounding ∧ is_novel ∧ robustness ∧ replication` (`:199`). NOTE: the
two comparison scripts (§8.4/§8.5) use the *lighter* filter `is_novel ∧ grounding.passed` (Stages 2+3
only), not full promotion.

**Discovery fitness** (`evolve.py:61-78`): `nested_cv_auc(col, y, groups)` — grouped (leave-tray-out-style)
cross-validated AUC = a **transfer** score, not in-sample fit; degenerate/row-dependent programs score 0.
`evolve` (`:81-123`) = island model, `DiscoveryConfig(n_islands=4, pop=12, generations=8, migrate_every=3)`
defaults (scripts shrink to 2/6/2), ring migration, returns top_k unique programs across all generations.

---

## 10. Planned vs done — the pivot & research plan

### 10.1 docs/11 (the hybrid pivot) — DESIGN NOT YET LOCKED (`docs/11:5`)

- **Goal:** one pipeline that (1) retrieves literature indices, (2) proposes novel LLM features,
  (3) runs both through one validation+selection path, (4) federated, (5) verifies novelty
  (`:11-19`).
- **Already exists (reuse):** SDAAP subsystem (literature → computed indices — GRR was claimed as a discovery here but R69 convicted it as a rediscovery);
  agent package (`tomato_fl/agent/`: codegen + sandbox + contracts); `evaluation._core_matrix` +
  federated_eval; `anchors.consistent_features` transfer gate; rulefit L1 selection; conformal
  (`:26-37`). "~70% already present."
- **Genuinely NEW to build (`:39-44`):** known-index catalogue + canonicalization/rediscovery screen;
  multiple-testing / permutation-FDR control; the unified generate→retrieve→merge→select loop;
  wiring `CODEGEN_ALLOWLIST` (designed but UNWIRED). *(Note: the novelty gate in `discovery/gate.py`
  now implements the rediscovery screen + BH-FDR + canonicalization — so this doc is partly overtaken
  by code; the catalogue + gate exist as of the files read here.)*
- **"Use SDAAP for literature extraction?" verdict (`:48-57`):** YES as the retrieval front-end, but
  **decouple it from selection**. R27 (parse-bug fix + 3-seed A/B) FLIPPED an earlier verdict: once the
  show_work parser was corrected, the **static hand-picked PRI anchor beat SDAAP-gated CoT** on both
  protocols (cold: static 0.749 vs SDAAP 0.520). Root cause: the transfer gate over-restricts to 2-3
  NIR-ratio anchors that separate the 3 *normal* trays poorly. Proposed fix: **SOFT-anchoring** (show
  all features; CoT-anchor only on survivors) instead of hard subset restriction.
- **Honesty caveat (`:95-103`):** accuracy is saturated + the LLM is representation-bound, so a novel
  index beating known indices on accuracy is a long shot. The defensible contribution is the METHOD:
  the novelty-verification harness, the federated protocol, and the **survival-rate finding** (what
  fraction of centrally-"discovered" features survive cross-site replication — a low rate is itself
  publishable). Design so a null result on accuracy is still a paper.
- **Unverified `Research.md` claims (`:107-116`):** the "4-way gap" novelty pitch; LUMIR
  retrieves-not-invents (2507.21471); LLM-FE is evolutionary program search (2503.14434); KRAFT's
  KG/DL discriminator (2406.00544); some cited arXiv IDs are future-dated/implausible. Treat as
  hypotheses.
- **Open decisions still owed by the user (`:120-127`):** loop scope (full FunSearch vs bounded
  single-pass); primary claim; novelty-gate build order; selection mechanism; budget posture; datasets.

### 10.2 RESEARCH_PLAN.md (the R1-R49 synthesis, 2026-07-15)

- **Two theses** (§1.2-1.3): A = "federation is free; the shift is the wall" (cross-site concept shift
  is invariant to classifier/representation/head and invisible to any label-free detector; the only
  levers are shift-aware feature gating, calibrated abstention, and a few labels from the new site);
  B = the LLM is representation-bound, its value is interpretability-for-free + literature-grounded
  transfer-safe selection.
- **ONE paper, SDAAP demoted** from "the paper" to "one lever we test" (§1.4). SDAAP can no longer stand
  alone: R27 flipped the A/B verdict (static-PRI in-fed 0.812 vs SDAAP 0.676; cold 0.749 vs 0.520), and
  R44 shows SDAAP wins on only 1 of 3 milk targets (fat, +0.066).
- **Hidden ledger** (§2): finished-but-unlogged experiments (robustness, few-shot, ALE, conformal).
  Two intuition-refuting results: (i) "LLMs degrade more gracefully under missingness" is **FALSE** on
  the random partition — regularized FedAvg logistic is the most graceful degrader (§2.1); (ii) the
  "few labels recover the inverted tray" number 0.785 is stale — a plain **local logistic** is the real
  few-shot learner (0.75 @ k=2, 0.83 @ k=5), the PSH router adds fragility, and **the LLM ICL never
  recovers** (≈chance for every k, collapsing to all-"healthy" at k=20 despite explicit
  counter-examples) — the sharpest single evidence for Thesis B (§2.2).
- **Organizing principle for NEW work** (§3): only publish findings where the LLM head reacts
  *qualitatively differently* from classical — run the 0-API classical arm first. Throughline: "the two
  heads differ not in *how much* they degrade but in *which shift* they tolerate."
- **Roadmap** (§5): Phase 0 pay documentation debt (0-API); Phase 1 novel 0-API classical/representation
  arms (D1 induced covariate drift = TOP PICK, B1 degradation×cold-transfer, B2 band-drop, E1/E2);
  Phase 2 cheap LLM probes only where Phase 1 confirmed a gap (C2 sigfig + meaning-swap, few-label
  rule arm); Phase 3 deferred. Budget: hard ~$25/key, LLM seeds ≤2-3, single-split probes over grids.

### 10.3 PREREG_phase7.md — pre-registered before running (2026, `00_eda/PREREG_phase7.md`)

Claim under test: **one unchanged pipeline spans 6 tasks on 2 modalities, and the accuracy spread is a
fact about CHEMISTRY, not engineering.** Pre-registered orderings (milk NIR 960-1690 nm physics):
Fat > Prot > Lact > {Urea, SCC} on in-fed accuracy; Fat − SCC ≥ 0.20; Urea and SCC both near chance
(≤0.70) for DIFFERENT reasons (Urea: band ~2050 nm out of window + trace conc; SCC: no molecular band
at any wavelength); every task's bank passes the contract suite; cold-LOTO ≤ in-fed for every task;
all five milk targets median-binarized (0.5 = chance). Refutation conditions stated: numbers cluster
(spread <0.10) → pipeline dominates; SCC ≈ Fat → the "no band" argument wrong; Urea > Prot → the
band-position argument wrong. Tomato reference: in-fed ~0.90; cold ~0.83 (R45 fedavg 0.834).

---

## 11. Cross-cutting landmines / gotchas (for the synthesizer)

1. **Two mocks, one meaningless.** `black_box_llm._mock_complete` (sha1) is a routing stub whose label
   is meaningless and which the research loops bypass; `insight_prompt.mock_client_answer` (CTR2/PRI
   thresholds) is the real, feature-correlated mock. Never report accuracy from the sha1 path.
2. **`max_tokens=16` class default is a trap for reasoning models** — gpt-oss returns empty `content`;
   the `content or ""` guard hides the failure as a blank answer. Loops override to 128/1024; SDAAP CLI
   to 4096; discovery scripts to 2000/6000.
3. **Budget is external and unenforced** — `n_calls`/`query_budget` count *calls*, not tokens/dollars;
   the ~$25/key cap can exhaust mid-run.
4. **`min_lift` is an additive margin, not the ratio** (`grounding.py`). Don't reuse `RuleStat.lift`.
5. **Prompt-mode precedence does NOT stack:** `mask_features` > `hide_values` > `show_work` > `cot` >
   baseline. Whitelist match is case-sensitive.
6. **SDAAP fallbacks are signaled** (`provenance["synthesis_fallback"] ∈ {mock,empty,unparsed,None}`) —
   check before trusting indices identical to `_mock_synthesis`.
7. **The `MECHANISM_FAMILIES` fan-out was removed (Phase B)** because it silently injected the Tray1
   inverters (CTR2/NDRE) — canonical-form resolution (`index_library.match_named`, 5 nm) replaced it.
8. **`repr_comparison`'s `_nogate` suffix means "no data context", not "no gate"** — every run has
   gate-on (`novel_only`) and gate-off (`llm_all`) arms. And the "datagrounded" artifact == the
   `profile`/`data` spectral-summary arm under a stale filename.
9. **The comparison scripts use the light gate filter** (`is_novel ∧ grounding.passed`, Stages 2+3), not
   the full 5-stage `promoted`.
10. **cold-LOTO honesty:** the transfer gate only sees the trays you hold, so holding Tray1 out means it
    cannot know CTR2/NDVI invert there → cold-Tray1 collapses. This is the fundamental label-free-cold
    wall, EXPECTED, not a bug (`CLAUDE.md` hard-constraint 6).
11. **LICENSES:** `expel_core.py` = Apache-2.0 verbatim port (ExpeL, arXiv:2308.10144);
    `reasoningbank_core.py` = Apache-2.0 vendored/adapted (arXiv:2509.25140); `cot_demos.py` adapts
    amazon-science/auto-cot (Apache-2.0). SDAAP corpus/method from arXiv:2408.11557 (their retrieval +
    label DB reused; their LoRA weights NOT). The sibling `LUMIR-repro/` is an UNLICENSED clone — must
    not be committed, redistributed, or have its code copied (`CLAUDE.md` hard-constraint 3).

---

## 12. Quick reference — signatures & constants

```
BlackBoxLLM(model=None, provider="navigator", temperature=0.0, mock=None,
            base_url="https://api.ai.it.ufl.edu/v1", api_key=None,
            max_tokens=16, timeout=60, max_retries=6, max_backoff=30.0)   black_box_llm.py:45
  DEFAULT_NAVIGATOR_MODEL = "llama-3.3-70b-instruct"                       :20
  RETRYABLE={400,408,409,429,500,502,503,504}  FATAL_AUTH={401,403}        :120-121

build_insight_prompt(feats, feature_subset, global_text, sigfigs=3, demo_block,
  cot, show_work, worked_example, extra_meanings, mask_features, instruction,
  hide_values, labels=("healthy","diseased"))                             insight_prompt.py:66
validate_rule(rule,F,y,names, min_support=5, min_precision=0.5, min_lift=0.05)  grounding.py:32
consistent_features(dual_train,names,subset, min_margin=0.05, min_agree=None[=unanimous])  anchors.py:30
detect_inverted_clients(coefs, subset, flag_threshold=0.35)               hybrid_coefficients.py:68

sdaap_query(need,papers,retriever,llm1,llm2,mock,fewshot) -> RagResult    rag.py:178
  k=10 (method_selection) / k=5 (modeling)                                rag.py:183
finalize_candidates(raw_indices,wavelengths,techniques) -> (specs,dropped) index_bridge.py:190
  _TEMPLATES=("ratio","norm_diff","difference","continuum_depth")         :76
  range ~380-1021 nm; SWIR dropped; canonical-name tol 5 nm               :235,:166
gate_and_template(subset,F,y,names,train_idx,meanings, min_margin=0.05, labels)  bootstrap.py:133

DiscoveryConfig(n_islands=4, pop=12, generations=8, migrate_every=3)      evolve.py:29
  scripts bound to n_islands=2, pop=6, generations=2, top_k=15
  fitness = nested_cv_auc(col,y,groups)  (grouped/transfer)               evolve.py:74
NoveltyGate(X,wl,y,groups, alpha=0.05, n_perm=1000, min_margin=0.05)      gate.py:96
  promoted = validity ∧ grounding ∧ is_novel ∧ BH-robustness ∧ replication  gate.py:199

repr_comparison arms: raw(~300) | bspline(10) | novel_only(gate ON) | llm_all(gate OFF)
repr_comparison data_mode: None(_nogate) | profile/data(spectral_summary) | curves(class_mean_curves)
hybrid_classification arms: known(30) | novel_only | hybrid(known ∪ novel); FedAvg cold baseline 0.738
```
