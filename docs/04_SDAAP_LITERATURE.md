# 04 — SDAAP Literature Retrieval (pivot-central)

**One-line:** A one-time central-server bootstrap that turns a natural-language diagnosis need into a literature-grounded, transfer-gated spectral-feature basis + per-index chain-of-thought worked-examples, by reproducing the SDAAP QA *method* (arXiv 2408.11557) — vendored 4461-paper labeled corpus + TF-IDF retrieval + a two-LLM extract→synthesize pipeline — through our black-box NaviGator client.

**Source files:**
- `tomato_fl/sdaap/__init__.py` — package docstring / pipeline map (no code)
- `tomato_fl/sdaap/corpus.py` — load the vendored SDAAP label CSV into retrieval documents
- `tomato_fl/sdaap/retrieval.py` — TF-IDF cosine retrieval over the labels
- `tomato_fl/sdaap/rag.py` — the two-LLM QA pipeline (LLM1 entity-extract → retrieve → LLM2 synthesize)
- `tomato_fl/sdaap/index_bridge.py` — map recommended indices/methods to COMPUTABLE spectral indices over the real grid
- `tomato_fl/sdaap/bootstrap.py` — orchestration: RAG (once) → transfer-safety gate → per-index CoT anchors
- `tomato_fl/milk_index_proposer.py` — the milk-NIR analogue that reuses the SDAAP corpus + retriever + JSON extractor
- `tomato_fl/sdaap/data/PROVENANCE.md`, `tomato_fl/sdaap/data/Instruction.md` — data provenance + the SDAAP 9-label taxonomy
- `scripts/fetch_sdaap.py` — one-time vendoring of the SDAAP DB from GitHub
- `scripts/run_sdaap_bootstrap.py` — CLI that runs the whole bootstrap and writes the two JSON artifacts

**Read this when:**
- You are building on the "retrieved-features" half of the research pivot (literature → computable indices → transfer-safe anchors).
- You need to add/adjust the alias lexicon, mechanism families, or the compute-new-index templates.
- You are wiring a new dataset/domain into the RAG (e.g. the milk proposer pattern) or debugging why a recommended index was dropped.
- You need to understand `SDAAPDomain`, `cfg.sdaap_bootstrap`, or the `sdaap_rag.json` / `sdaap_bootstrap.json` cache files.

**Related guides:**
- `docs/00_ORIENTATION.md` — project mental model; §5 frames this subsystem as the "retrieved features" half of the pivot.
- `docs/01_DATA_AND_FEATURES.md` — `features.FEATURE_SPECS`/`_R`/`_continuum_depth`, `milk_features.from_bank`, the domain wrappers this bridge targets.
- `docs/02_EVALUATION_AND_FEDERATION.md` — `evaluation._core_matrix`, the in-fed / cold-LOTO protocols the gate feeds into.
- `docs/03_RULES_ANCHORS_HYBRID.md` — `anchors.consistent_features` / `per_tray_feature_auc` (the transfer gate this subsystem reuses) and the anchor threshold logic.
- `docs/05_AGENT_PACKAGE.md` — the "novel features" half of the pivot; `agent/spec.py` generalizes `milk_index_proposer.validate_index_dict` and consumes `bootstrap.gate_and_template`.
- `docs/06_LLM_PROMPTING_INSIGHT.md` — the `BlackBoxLLM` NaviGator client + deterministic mock that occupy the LLM1/LLM2 seats.
- `docs/07_SCRIPTS_AND_EXPERIMENTS.md` — the runner scripts that instantiate `SDAAPDomain`.

---

## Purpose & role in the project

SDAAP (arXiv 2408.11557) is a published literature-QA system over a labeled corpus of 4461 spectroscopy papers. This subsystem reproduces its **method** — not its released weights — to answer one question for the federated clients: *given a diagnosis need, which spectral detection methods and concrete indices does the literature recommend, and which of those are actually computable and transfer-safe on our real wavelength grid?* SDAAP's own LLM1 (entity extractor) and LLM2 (synthesizer) are fine-tuned LoRA models whose weights are unreleased and whose fine-tuning conflicts with our inference-only design, so we keep their TF-IDF retrieval + their label corpus verbatim and drop our black-box NaviGator models into the two LLM seats (`tomato_fl/sdaap/rag.py:1`, `tomato_fl/sdaap/__init__.py:16`).

The output is a *feature plan*: a set of computable `IndexSpec`s (map-to-existing / compute-new), which the federated loop then narrows to a transfer-safe subset via the same cross-tray AUC-sign gate that isolates the Tray1 inverters (`docs/00_ORIENTATION.md` §4). This is a **one-time, central-server initialization layer** — the expensive LLM stage runs once and is cached to JSON; the cheap, data-dependent gate + CoT templating runs per fold so it only ever sees training trays.

---

## Module-by-module

### `tomato_fl/sdaap/__init__.py`

- **What it does:** Package docstring only — no code, no exports. Documents the end-to-end pipeline (NL need → LLM1 → TF-IDF → LLM2 → index bridge → transfer gate → CoT worked-examples) and states the "reproduce the method, not the LoRA weights" design decision (`tomato_fl/sdaap/__init__.py:7`, `:16`).
- **Key public API:** none. Importing the package is side-effect-free.
- **Invariants / gotchas:** Do not expect `from tomato_fl.sdaap import X` to resolve anything; import the submodules directly (`from tomato_fl.sdaap import bootstrap`).
- **Depends on / used by:** —.

### `tomato_fl/sdaap/corpus.py`

- **What it does:** Loads the vendored SDAAP label CSV into `PaperLabel` rows and builds one TF-IDF retrieval document per paper by concatenating that paper's label cells. LLM-free (`corpus.py:1`).
- **Key public API:**
  - `DEFAULT_CORPUS` — module constant, absolute path to `tomato_fl/sdaap/data/sdaap_labels.csv` (`corpus.py:24`).
  - `@dataclass PaperLabel(paper_id, fields={}, raw="", source="")` — one paper; `raw` is the full row text (the retrieval document), `fields` is a best-effort canonical mapping for display/debug only (`corpus.py:37`).
  - `PaperLabel.doc(use_fields=None) -> str` — retrieval document: the full `raw` row text by default, or a join of the named canonical fields when `use_fields` is passed and present (falls back to `raw` if the join is empty) (`corpus.py:46`).
  - `load_corpus(path=DEFAULT_CORPUS) -> List[PaperLabel]` — read the CSV; raises `FileNotFoundError` pointing at `scripts/fetch_sdaap.py` if the corpus has not been vendored (`corpus.py:70`).
  - `build_retrieval_docs(papers, use_fields=None) -> List[str]` — one document string per paper, in corpus order (`corpus.py:104`).
- **Invariants / gotchas:**
  - **Column-name agnostic by design** (`corpus.py:11`). The retrieval document is the FULL joined row text, so English or original-language headers both work. `_FIELD_PATTERNS` (`corpus.py:27`) only best-effort-maps a few display fields (object/properties/technique/domain/mission/ml_method); `_map_columns` takes the first pattern hit per header and dedupes so each canonical field is assigned once (`corpus.py:56`).
  - `raw` is built from **all** non-empty cells, lowercased-`"nan"` filtered; ragged rows (DictReader's `None`-key overflow list) are flattened in (`corpus.py:87`). This is deliberate: the whole labeled row is the searchable text.
  - `paper_id`/`source` come from the first of `paper_id/id/index/doi/title` columns if present, else the row index (`paper_{i}`) (`corpus.py:82`, `:98`). `source` == `paper_id`.
  - Retrieval-document ORDER == CSV row order; downstream code indexes papers by this position (`RetrievedPaper.index`), so do not re-sort the list between load and retrieve.
- **Depends on / used by:** stdlib `csv` only. Used by `retrieval.TfidfRetriever` (via `build_retrieval_docs`), `bootstrap.run_rag`, and `milk_index_proposer.retrieve_milk_context`.

### `tomato_fl/sdaap/retrieval.py`

- **What it does:** Deterministic TF-IDF cosine retrieval over the label documents — the retrieval stage of SDAAP's QA system (their ablation: TF-IDF 82.8% > BM25 80.0% > BoW 46.4%, so TF-IDF is what we mirror) (`retrieval.py:1`).
- **Key public API:**
  - `@dataclass RetrievedPaper(index, score, doc)` — `index` is the corpus position, `score` is cosine similarity, `doc` is the document text (`retrieval.py:20`).
  - `TfidfRetriever(docs, ngram_range=(1,2), min_df=1)` — fits `TfidfVectorizer(stop_words="english")` once and stores the sparse matrix; on `ValueError` (degenerate corpus, e.g. all stop-words) it retries WITHOUT stop-word removal / `min_df` so construction never crashes (`retrieval.py:34`). Raises `ValueError("empty corpus")` on empty input (`retrieval.py:37`).
  - `TfidfRetriever.retrieve(query, k=10) -> List[RetrievedPaper]` — vectorize the query, rank all docs by cosine, return the top `k` (clamped to `[1, len(docs)]`), highest first (`retrieval.py:48`).
- **Invariants / gotchas:**
  - `TfidfVectorizer` L2-normalizes rows, so cosine == the notebook's ranking (`retrieval.py:30`).
  - Empty/`None` query is tolerated (`self.vectorizer.transform([query or ""])`) and yields all-zero similarities → arbitrary but stable top-k order (`retrieval.py:49`).
  - Ranking is `np.argsort(-sims)` (descending); ties break by original index order.
  - No caching of the fitted vectorizer/matrix beyond the object's lifetime — each `TfidfRetriever(...)` construction re-fits. `run_rag` and `retrieve_milk_context` both build a fresh retriever per call.
- **Depends on / used by:** `numpy`, `sklearn` (`TfidfVectorizer`, `cosine_similarity`). Used by `rag.sdaap_query`, `bootstrap.run_rag`, `milk_index_proposer.retrieve_milk_context`.

### `tomato_fl/sdaap/rag.py`

- **What it does:** The SDAAP RAG pipeline with NaviGator models in the LLM seats: LLM1 extracts entities from the NL need → TF-IDF retrieves top-k papers → LLM2 synthesizes a structured technique/index recommendation from the retrieved labels. Fully deterministic mock path when `mock=True` or `llm=None` (`rag.py:1`).
- **Key public API:**
  - `CAT_METHOD = "method_selection"`, `CAT_MODELING = "modeling"` — the two SDAAP question categories; method-selection is our use case (`rag.py:24`).
  - `@dataclass Entities(research_object="", spectral_technique="", question_type=CAT_METHOD)` with `.query()` (joins object + technique into a retrieval query) and `.as_dict()` (`rag.py:28`).
  - `extract_entities(need, llm=None, mock=False, fewshot=None) -> Entities` — **LLM1**. Mock/`llm is None` → `_mock_entities`. Live: `_ENTITY_INSTRUCTION` + up to 4 few-shot demos + the question → `llm.complete` → `_extract_json`; scalar-guards each field (a list/dict/bool off-schema value → default), validates `question_type` into `{method,modeling}`, and falls back to `_mock_entities` if neither object nor technique was extracted (`rag.py:81`).
  - `synthesize(need, entities, papers, llm=None, mock=False) -> dict` — **LLM2**. Mock/`llm is None` → `_mock_synthesis` tagged `_fallback="mock"`. Live: `_SYNTH_INSTRUCTION` + need + entities + top-10 retrieved docs → `llm.complete` → `_extract_json`; if nothing parseable or no `"indices"` key, returns `_mock_synthesis` tagged `_fallback="empty"` (blank reply) or `"unparsed"`. Filters `indices` to dict elements and defaults `techniques` to `[]` (`rag.py:128`).
  - `@dataclass RagResult(need, entities, retrieved, techniques, raw_indices, provenance={})` — the cacheable one-time output; the gate + CoT templating are applied downstream, NOT here (`rag.py:166`).
  - `sdaap_query(need, papers, retriever, llm1=None, llm2=None, mock=False, fewshot=None) -> RagResult` — end-to-end glue: extract → retrieve (`k=10` for method-selection, `k=5` for modeling) → synthesize → assemble `RagResult`, popping the synth `_fallback` into `provenance["synthesis_fallback"]` (`rag.py:178`).
  - `_extract_json(text) -> Optional[dict]` — robust JSON-object extractor tolerant of reasoning preamble, ```` ```json ```` fences, stray earlier braces, and braces inside string values (uses `json.JSONDecoder().raw_decode`, scanning every `{`). **Reused verbatim by `milk_index_proposer`** (`rag.py:43`).
- **Invariants / gotchas:**
  - **Fallbacks are always signaled, never silent** (`rag.py:141`): a mock/failed synthesis is tagged `_fallback` so a safe recommendation is never mistaken for a real literature answer. The tag lands in `RagResult.provenance["synthesis_fallback"]` (values: `mock` / `empty` / `unparsed` / `None`).
  - `provenance["mock"]` is `bool(mock or llm2 is None)` — driven by LLM2's presence, not LLM1's (`rag.py:194`).
  - The retrieval query is `ent.query() or need` — if the LLM extracted nothing usable, the raw need string is retrieved on directly (`rag.py:184`).
  - Retrieved docs are truncated to 300 chars in the `RagResult` (`rag.py:189`); the top-10 docs handed to LLM2 are NOT truncated (`rag.py:133`).
  - `_mock_synthesis` (`rag.py:147`) is a **fixture that deliberately exercises all three bridge outcomes**: `PRI`/`NDRE` (map-to-existing), `RE_ratio_750_705` (compute-new, in-range), `NDWI_860_1240` (out-of-range → dropped by the bridge). Do not treat these four as a real recommendation.
  - `_mock_entities` (`rag.py:104`) is a keyword heuristic: tomato/leaf/plant → object; raman / nir / vis / reflectance → technique; model/preprocess/regression → `modeling`.
  - `_scalar` explicitly rejects `bool` (a Python `bool` is an `int` subclass) so `true`/`false` never becomes a field value (`rag.py:92`).
- **Depends on / used by:** `corpus.PaperLabel`, `retrieval.RetrievedPaper`/`TfidfRetriever`, an LLM object exposing `.complete(prompt) -> str` (the NaviGator `BlackBoxLLM`, doc 06). Used by `bootstrap.run_rag`; `_extract_json` used by `milk_index_proposer`.

### `tomato_fl/sdaap/index_bridge.py`

- **What it does:** Turns LLM2's index/technique recommendations into `IndexSpec`s the client loop can actually evaluate, three ways: (1) known index NAME → one of our existing `features.FEATURE_SPECS`; (2) clean literature FORMULA → a NEW index computed fresh from raw spectra via a parameterized template; (3) mechanism/technique KEYWORD → a family of existing features. Any recommended wavelength outside the dataset range is dropped and logged (`index_bridge.py:1`).
- **Key public API:**
  - `@dataclass IndexSpec(name, kind, feature=None, template=None, wavelengths=(), meaning="", rationale="", source="")` — `kind ∈ {"existing","new"}`; `feature` set for existing, `template`+`wavelengths` set for new (`index_bridge.py:91`).
  - `KNOWN_INDEX_LEXICON: Dict[str,str]` — lowercased alias → existing feature name (NDVI, NDRE, GNDVI, PSRI, SR, GI, Cl_rededge, CIgreen, PRI, BRI2, CTR2, mNDVI705, REP_nm, WBI, plus spelled-out synonyms) (`index_bridge.py:52`).
  - `MECHANISM_FAMILIES: Dict[str,List[str]]` — mechanism/technique keyword → list of existing features (e.g. `"red edge"` → `[NDRE, Cl_rededge, REP_nm, mNDVI705]`, `"water"` → `[WBI, water970_depth]`, `"nir"` → NIR-shape features) (`index_bridge.py:71`).
  - `_TEMPLATES = ("ratio","norm_diff","difference","continuum_depth")` — the compute-new formula templates (`index_bridge.py:88`).
  - `finalize_candidates(raw_indices, wavelengths, techniques=None) -> (List[IndexSpec], List[dict])` — the main entry point. Maps each recommendation dict to an `IndexSpec`; returns `(specs, dropped)` where `dropped` logs every rejected candidate with a reason (`index_bridge.py:196`).
  - `compute_new_columns(new_specs, X, wavelengths) -> (M[n_samples, m], names, meanings)` — materialize the NEW index columns from raw spectra; non-finite values → 0 defensively; empty → `(n,0)` matrix (`index_bridge.py:278`).
- **The `finalize_candidates` decision cascade** (per recommendation dict, in order — `index_bridge.py:223`):
  1. **Exact known name** (`KNOWN_INDEX_LEXICON.get(name.lower())`) → `add_existing` (`index_bridge.py:231`).
  2. **Clean literature formula** → NEW index. `_clean_template` (`index_bridge.py:135`) infers a template ONLY from a clean band expression; the wavelengths must ALL be in `[wl_min, wl_max]` (± 1e-6) or the candidate is dropped as out-of-range (`index_bridge.py:241`). **Name-collision guard:** if the sanitized name equals an existing feature name, it routes to that existing feature so a new column can never shadow a base column (`index_bridge.py:243`).
  3. **Fuzzy word-boundary name match** (`fuzzy_alias`, `\balias\b`) → `add_existing` — so `"pri"` matches "PRI" but NOT inside "spring", `"ctr"` not inside "electric" (`index_bridge.py:216`, `:257`).
  4. **Mechanism/technique keyword** (`_family_for`, first substring hit) → add every feature in that family, tagged `rationale="mechanism:..."` (`index_bridge.py:263`).
  5. Otherwise → `dropped` with reason `"unmappable / no clean computable formula"` (`index_bridge.py:268`).
  Finally, each entry in `techniques` is mapped through `_family_for` → families (`index_bridge.py:271`).
- **Invariants / gotchas:**
  - **Hard range constraint: this dataset is ~380–1021 nm** (per `features.py:8`). `wl_min`/`wl_max` come from `min/max(wavelengths)` at call time (`index_bridge.py:204`). SWIR bands the disease literature loves (1240, 1450, 1600 nm) are unreachable and dropped — this is why `_mock_synthesis`'s `NDWI_860_1240` disappears.
  - **`_clean_template` is conservative on purpose.** It REJECTS (→ `None`) any formula carrying a numeric coefficient (e.g. TCARI's `0.2`), extra terms, or anything not reducible to exactly a 2-band ratio / norm_diff / difference, so a compound index is never silently mis-computed as a bare 2-band ratio (`index_bridge.py:135`, the leftover-digit check at `:154`). Operator disambiguation: div+sub+add → `norm_diff`; div only → `ratio`; sub only → `difference` (`index_bridge.py:158`).
  - **`continuum_depth` cannot be parsed from a formula string** — it is honored ONLY via an explicit `template` field on the recommendation dict, and needs 3 operands `[shoulder_lo, feature, shoulder_hi]` (`index_bridge.py:143`, `_n_operands` `:192`).
  - `_parse_wavelengths` matches `R<nm>` with 3–4 digit numbers, order-preserving + de-duplicated (`index_bridge.py:124`). `_normalize` folds unicode dashes/hyphens (U+2010–2015, U+2212) to ASCII `-` so LLM output like `Red‑Edge` matches ASCII aliases (`index_bridge.py:30`).
  - `_safe_name` prefers a parenthetical acronym (`"Green/Red Ratio (GRR)"` → `GRR`), else slugifies to `\w+`, else the fallback; a leading digit gets an `idx_` prefix (`index_bridge.py:39`). GRR — once credited as a discovery, **convicted as a rediscovery by R69** — arrives via this path, NOT the lexicon.
  - **Dedup** is by a shared `seen` set across existing feature names AND new-column names, so a feature is emitted at most once (`index_bridge.py:207`, `add_existing` at `:209`).
  - `_template_fn` builds the compute lambda from `features._R` / `features._continuum_depth` + `features.EPS` (`index_bridge.py:175`). Because `features._R` snaps to the NEAREST band (`features._bi`, argmin — `features.py:98`), an in-range wavelength that isn't exactly on the grid still computes (silently snapped); the range check only guards the endpoints, not grid gaps.
  - `compute_new_columns` skips any spec with `kind != "new"` (`index_bridge.py:286`), so it is safe to pass the full spec list; only new specs produce columns.
- **Depends on / used by:** `tomato_fl.features` (`FEATURE_SPECS`, `FEATURE_NAMES`, `_R`, `_continuum_depth`, `EPS`). Used by `bootstrap.build_feature_plan` and `domain.SDAAPDomain.compute_features` (`domain.py:241`, which calls `compute_new_columns` at `:244`).

### `tomato_fl/sdaap/bootstrap.py`

- **What it does:** Central-server orchestration in two deliberately separated stages: **stage 1** `run_rag` (the expensive LLM step, run once, cached to JSON); **stage 2** `gate_and_template` (cheap, data-dependent, run per federation/fold so it only ever sees training trays). The gate reuses `anchors.consistent_features` (unanimous cross-tray AUC-sign) and mirrors `anchors.build_anchor_ruleset`'s median-of-per-tray-class-median thresholds (`bootstrap.py:1`).
- **Key public API:**
  - `run_rag(need, corpus_path=DEFAULT_CORPUS, llm1=None, llm2=None, mock=False, fewshot=None) -> RagResult` — load corpus → build retriever → `sdaap_query` (`bootstrap.py:36`).
  - `save_rag(rag, path)` / `load_rag(path) -> RagResult` — JSON persistence of the `RagResult` (`asdict` dump / field-wise reload) (`bootstrap.py:43`, `:49`).
  - `build_feature_plan(rag, wavelengths) -> (candidate_names, new_specs, meanings, dropped, all_specs)` — wraps `finalize_candidates`; splits out the new specs and the name→meaning map (`bootstrap.py:60`).
  - `derive_threshold(feature, dual_train, names) -> (threshold, diseased_is_high, made_up, class_gap)` — threshold = median over trays of the per-tray (diseased-median, healthy-median) midpoint; direction = sign of median(diseased)−median(healthy); `made_up` sits half a class-gap into the diseased side (with a zero-gap guard so the worked example never renders a degenerate `X > X`) (`bootstrap.py:72`).
  - `build_worked_example(name, meaning, threshold, diseased_is_high, made_up, sigfigs=3, labels=("healthy","diseased")) -> str` — a fully worked CALCULATION example for one index in either direction; the dynamic, literature-derived analogue of the hard-coded show-work example. `labels=(neg,pos)` lets milk targets read `low_fat`/`high_fat` (`bootstrap.py:102`).
  - `gate_and_template(candidate_subset, F, y, names, train_idx, meanings, min_margin=0.05, labels=("healthy","diseased")) -> (survivors, worked_example_block, thresholds, report)` — gate candidates through cross-tray AUC-sign consistency, then template one CoT worked-example per survivor. `report` records every candidate's per-tray AUC + verdict (survived / inverted) for auditability; `worked_example_block` is `None` if no survivor (`bootstrap.py:133`).
- **Invariants / gotchas:**
  - **Leakage rule:** `dual_train` is built ONLY from `train_idx`, and only from trays that have ≥1 sample AND both classes present (`bootstrap.py:144`). The gate never sees validation or held-out folds. Callers must pass a train-only `train_idx`.
  - `candidate_subset` is filtered to names actually present in `names` before gating (`bootstrap.py:146`); unknown names are silently ignored. If `dual_train` is empty or nothing survives filtering, it returns the (filtered) subset ungated with `None` worked-example and empty report (`bootstrap.py:147`) — i.e. no dual-class training trays ⇒ no gating.
  - `survivors` come straight from `anchors.consistent_features(..., min_margin=min_margin)`, whose default `min_agree` is **unanimous across training trays** — the only setting that actually excludes a Tray1-style inverter (`anchors.py:30`).
  - Threshold direction is decided by `sign(sum(dirs)) >= 0` (ties → diseased-is-high) (`bootstrap.py:94`). Thresholds are rounded to 6 dp in the returned dict; worked-example numbers use `features._round_sig(x, 3)` (`bootstrap.py:162`, `:113`).
  - `save_rag` `os.makedirs` the parent dir; `load_rag` reconstructs `RagResult` field-by-field (tolerant of missing keys via `.get`) (`bootstrap.py:44`, `:52`).
- **Depends on / used by:** `numpy`; `features` (`_round_sig`); `anchors.consistent_features` / `per_tray_feature_auc`; `corpus` (`load_corpus`/`build_retrieval_docs`/`DEFAULT_CORPUS`); `index_bridge` (`compute_new_columns`/`finalize_candidates`); `rag` (`sdaap_query`/`RagResult`); `retrieval.TfidfRetriever`. Used by `scripts/run_sdaap_bootstrap.py`, `domain.SDAAPDomain` (`build_feature_plan`, `load_rag`), and `round_loop.run_insight_refinement` (`gate_and_template`, `round_loop.py:357`).

### `tomato_fl/milk_index_proposer.py`

- **What it does:** The milk-NIR analogue of the tomato bridge: an LLM proposes COMPOSITE milk-NIR indices (ratios / normalized-differences / continuum-depths) to serve as the RuleFit feature basis ("the LLM picks the axes, RuleFit fits the thresholds"). It reuses the SDAAP corpus + TF-IDF retriever for the literature half and `rag._extract_json` for parsing. Because the proposal carries an explicit `kind` + `bands_nm`, there is **no formula-string parsing** — validation replaces the tomato `index_bridge` role for milk (`milk_index_proposer.py:1`).
- **Key public API:**
  - `retrieve_milk_context(target, k=10, corpus_path=None, max_chars=700) -> List[str]` — top-k milk-NIR paper docs from the SDAAP corpus for a target (`Fat`/`Prot`/`Lact`/`SCC` have canned queries in `_MILK_QUERIES`); the literature half of the prompt. LLM-free, deterministic (`milk_index_proposer.py:63`).
  - `validate_index_dict(d, used, wl_range=(960.0,1690.0), allow_bands=False) -> Optional[dict]` — return a cleaned `from_bank` dict or `None` (printing why). Checks: `kind ∈ {ratio, normalized_difference, continuum_depth}` (+`band` if `allow_bands`), numeric bands, band count matches `_KIND_NEED`, all bands in range, and continuum ordering `lo < center < hi` (`milk_index_proposer.py:84`).
  - `propose_milk_indices(observed_seed, target, llm=None, mock=False, n_max=8, wl_range=(960,1690), context="", allow_bands=False) -> List[dict]` — mock/`llm is None` → deterministic `MOCK_INDICES` (+`MOCK_BANDS` if `allow_bands`); else `llm.complete(_prompt(...))` → `_extract_json` → validate each; falls back to the mock set if the LLM returns nothing parseable (`milk_index_proposer.py:147`).
  - `observed_bands_from_showwork(path, menu=None, target=None) -> List[str]` — substring-scan a show-work run's grounded rule text (`cells[*].infed.rules`) for cited feature names; the "observation" seed for the prompt (`milk_index_proposer.py:171`).
  - `load_or_propose(cache_path, target, observed_seed, llm=None, mock=False, n_max=8, force=False, context="", allow_bands=False) -> List[dict]` — per-target JSON cache `{target: [dicts]}`; runs the LLM step once. `force` re-proposes ONLY `target` (others preserved). **Raises** rather than silently returning MOCK when a proposal is needed but no `llm` and not `mock` (`milk_index_proposer.py:189`).
  - Module fixtures: `MOCK_INDICES` (4 composites), `MOCK_BANDS` (2 single-band anchors), `_BAND_REF` (the known-milk-band reference text), `_MILK_QUERIES`, `_KINDS`, `_KIND_NEED` (`milk_index_proposer.py:26`–`:60`).
- **Invariants / gotchas:**
  - **Output schema is `milk_features.from_bank`, not `IndexSpec`:** `{name, kind, bands_nm, window_nm, meaning_for_llm, relevance}` with `kind ∈ {ratio, normalized_difference, continuum_depth}` (RuleFit set — no bare bands) unless `allow_bands=True` adds single-band show-work anchors (`milk_index_proposer.py:10`, `:107`).
  - **Continuum band order differs from the tomato convention:** here `bands_nm = [center, lo, hi]` with `lo < center < hi` (`milk_index_proposer.py:102`), whereas `features._continuum_depth(spec, wl, shoulder_lo, feature_nm, shoulder_hi)` takes `[lo, center, hi]`. This is a real cross-subsystem gotcha — the reordering happens inside `milk_features.from_bank`, not here.
  - `used` is seeded with `milk_features.FEATURE_NAMES` (the base 15) so proposed names never collide with base features (`milk_index_proposer.py:152`); `_slug` sanitizes to `\w`, lowercases, and appends `_2/_3/…` on collision (`milk_index_proposer.py:72`).
  - Default wavelength range is `960–1690 nm` (milk transmittance grid), distinct from tomato's 380–1021 (`milk_index_proposer.py:84`).
  - `validate_index_dict` prints drop reasons to stdout (`flush=True`) — noisy but intentional audit trail.
  - The retrieved literature is injected into the prompt as reference DATA explicitly labeled "not instructions" (`milk_index_proposer.py:115`), a prompt-injection guard given the corpus is third-party text.
- **Depends on / used by:** `milk_features` (`MF`), `rag._extract_json`, `corpus` (`DEFAULT_CORPUS`/`load_corpus`/`build_retrieval_docs`), `retrieval.TfidfRetriever`, an LLM with `.complete`. Used by `scripts/run_milk_index_rulefit.py`, `scripts/run_milk_showwork.py`, and `tests/test_milk_index_rulefit.py`. `agent/spec.py:127` notes it generalizes this validation.

### `tomato_fl/sdaap/data/PROVENANCE.md`

- **What it does:** Records exactly what `scripts/fetch_sdaap.py` vendored from the SDAAP GitHub repo (`github.com/0217ljh/QA_System_For_Spectral_Analysis_With_SDAAP_Dataset`, arXiv 2408.11557), with per-file SHA256 (`PROVENANCE.md:1`).
- **Contents:** `Labeled_paper.xlsx`, `Instruction.md`, `Questions_with_labels.xlsx` (source xlsx + sha256), plus the two converted CSVs `sdaap_labels.csv` (the corpus this subsystem loads) and `questions_with_labels.csv` (the few-shot demos). This file is **regenerated** by the fetch script on every run.

### `tomato_fl/sdaap/data/Instruction.md`

- **What it does:** The SDAAP dataset's own label documentation — the 9-field taxonomy that gives the corpus its retrieval text (`Instruction.md:1`). Verbatim vendored copy, not consumed by runtime code.
- **The 9 labels:** (1) Object of Study; (2) Physical/chemical properties; (3) Research Category = Qualitative vs Quantitative; (4) Research mission (classification / anomaly / distribution / parameter / numerical); (5) Research Method (`2` = spectral analysis); (6) Spectral sub-method (`1` UV, `2` VIS, `3.1` NIR, `3.2` MIR, `3.3` fNIR, `3.4` LWIR, `4` Raman, `5` LIBS, `6` THz, `7` fluorescence, `8` remote sensing, `9` else); (7) Sample state (solid/liquid/air); (8) Research domain (Food/Medicine/Environment/Biomedical/Materials/Minerals&Energy/Else); (9) Sub-domain. This taxonomy is the vocabulary the TF-IDF retrieval matches against.

### `scripts/fetch_sdaap.py`

- **What it does:** One-time vendoring: downloads the label corpus + released question/label pairs + the taxonomy doc from the SDAAP GitHub raw endpoint, converts the two `.xlsx` files to CSV (so runtime never needs `openpyxl`), and writes `PROVENANCE.md` with source URLs + SHA256 (`fetch_sdaap.py:1`).
- **Key surface:**
  - `python scripts/fetch_sdaap.py` (download+convert) / `--force` (re-download even if present) (`fetch_sdaap.py:7`).
  - `BASE` = the SDAAP repo raw URL; `FILES` maps repo path → local filename; `CONVERT` maps xlsx → csv (`fetch_sdaap.py:21`–`:34`).
  - `DATA_DIR` = `tomato_fl/sdaap/data/` (`fetch_sdaap.py:36`).
- **Invariants / gotchas:** Data lands under `Tomato Data FL` only — the read-only `Tomato Data 2024` dir stays untouched (`fetch_sdaap.py:10`). Requires `pandas` + `openpyxl` for conversion (`fetch_sdaap.py:11`, exits with a hint if missing). Network access — do NOT run it as part of doc/analysis work.

### `scripts/run_sdaap_bootstrap.py`

- **What it does:** The CLI that runs the full bootstrap end-to-end and writes the two cache artifacts under `00_eda/`. Stage 1 runs the RAG (once) → `sdaap_rag.json`; stage 2 applies it to the current federation (compute candidate features + gate + template) → `sdaap_bootstrap.json` (`run_sdaap_bootstrap.py:1`).
- **Key surface:**
  - `--need` (required NL diagnosis need); `--mock` (0-API deterministic smoke); `--corpus`; `--min-margin` (default 0.05); `--rag-out` / `--out` overrides (`run_sdaap_bootstrap.py:63`).
  - `--client-model` default `llama-3.1-8b-instruct` (LLM1, `max_tokens=256`); `--aggregator-model` default `gpt-oss-120b` (LLM2); `--agg-max-tokens` default **4096** (gpt-oss returns EMPTY content below ~256 tokens and needs headroom for reasoning + JSON — 1024 was too low and caused silent fallback) (`run_sdaap_bootstrap.py:67`).
  - `_load_fewshot(path, n=4)` reads `question → entities` demos from `questions_with_labels.csv` (best-effort column detection) to ground LLM1 (`run_sdaap_bootstrap.py:35`).
  - Live LLMs require a NaviGator key (`~/.navigator_key`); exits with a `--mock` hint if absent (`run_sdaap_bootstrap.py:84`).
- **Control flow:** `bs.run_rag(...)` → `bs.save_rag(rag, sdaap_rag.json)` → `SDAAPDomain(rag_out)` → `evaluation._core_matrix(dom)` → `train_idx = {tray: indices}` over ALL groups → `bs.gate_and_template(subset, F, y, names, train_idx, dom.meanings(), min_margin=...)` → write `sdaap_bootstrap.json` (need, entities, retrieved[:10], techniques, candidate_features, computable_specs, dropped, gate{survivors,thresholds,report,min_margin}, cot_worked_examples, provenance) + human summary (`run_sdaap_bootstrap.py:91`–`:143`).
- **Invariants / gotchas:** In this CLI, `train_idx` is built from **every** tray (`np.where(groups == t)` over all groups — `run_sdaap_bootstrap.py:103`), i.e. the gate is run against the whole federation as an auditable snapshot, NOT a leave-one-out fold. The leakage-clean per-fold gating happens instead in `round_loop.run_insight_refinement` (which holds the real train split). Reconfigures stdout to UTF-8 for the em-dashes in worked examples (`run_sdaap_bootstrap.py:24`).

---

## Data structures & contracts

An implementer must match these shapes exactly (they cross the JSON-cache boundary):

- **`PaperLabel`** (`corpus.py:37`): `paper_id: str`, `fields: Dict[str,str]`, `raw: str` (the retrieval doc), `source: str`.
- **`RetrievedPaper`** (`retrieval.py:20`): `index: int` (corpus position), `score: float` (cosine), `doc: str`.
- **`Entities`** (`rag.py:28`): `research_object: str`, `spectral_technique: str`, `question_type: str ∈ {"method_selection","modeling"}`.
- **LLM2 recommendation dict** (the `raw_indices` element contract — `rag.py:117` prompt, consumed by `index_bridge.finalize_candidates`): `{"name": str, "formula": str, "wavelengths_nm": [float,...], "template"?: str, "rationale": str, "source": str}`. `formula` example: `"(R800-R680)/(R800+R680)"`; `template` (optional) is one of `_TEMPLATES` and is the ONLY way to request `continuum_depth`.
- **`RagResult`** (`rag.py:166`) / `sdaap_rag.json`: `need: str`, `entities: Dict[str,str]`, `retrieved: List[{index:int, score:float, source:str, doc:str(≤300 chars)}]`, `techniques: List[str]`, `raw_indices: List[dict]`, `provenance: {n_papers, top_k, mock, synthesis_fallback}`.
- **`IndexSpec`** (`index_bridge.py:91`): `name`, `kind ∈ {"existing","new"}`, `feature: Optional[str]` (existing only), `template: Optional[str]` (new only), `wavelengths: Tuple[float,...]` (new only), `meaning`, `rationale`, `source`.
- **`dropped` entry** (`index_bridge.py:252`, `:268`): `{"name": str, "wavelengths"?: [...], "reason": str}` — reasons are `"out-of-range (dataset {lo}-{hi} nm)"` or `"unmappable / no clean computable formula"`.
- **`gate_and_template` return** (`bootstrap.py:137`): `(survivors: List[str], worked_example_block: Optional[str], thresholds: Dict[str,{"threshold":float,"diseased_is_high":bool}], report: List[{"feature":str,"verdict":str,"per_tray_auc":Dict[tray,float]}])`.
- **`sdaap_bootstrap.json`** (`run_sdaap_bootstrap.py:110`): the RagResult applied to the federation — adds `candidate_features`, `computable_specs` (serialized `IndexSpec`s), `dropped`, `gate{...}`, `cot_worked_examples`.
- **milk `from_bank` dict** (`milk_index_proposer.py:107`): `{"name": str, "kind": "ratio"|"normalized_difference"|"continuum_depth"|"band", "bands_nm": [float,...], "window_nm": float, "meaning_for_llm": str, "relevance": str}`; continuum bands ordered `[center, lo, hi]`.

---

## How it connects to the rest of the system

**Inbound (data acquisition):** `scripts/fetch_sdaap.py` vendors `sdaap_labels.csv` under `tomato_fl/sdaap/data/`. `corpus.load_corpus` reads it; `retrieval.TfidfRetriever` indexes it.

**Stage 1 (LLM, once):** `scripts/run_sdaap_bootstrap.py` (or any caller) → `bootstrap.run_rag` → `rag.sdaap_query` (LLM1 `extract_entities` → `TfidfRetriever.retrieve` → LLM2 `synthesize`) → `RagResult` cached to `00_eda/sdaap_rag.json` via `bootstrap.save_rag`. The LLM seats are the NaviGator `BlackBoxLLM` (doc 06); `mock=True` gives a fully offline path.

**Bridge + domain:** `domain.SDAAPDomain(rag_artifact)` (`domain.py:209`) calls `bootstrap.load_rag` then `bootstrap.build_feature_plan(rag, ds.wavelengths)` → `index_bridge.finalize_candidates`. Its `compute_features` appends NEW literature-index columns via `index_bridge.compute_new_columns` (`domain.py:244`); `feature_subset()` returns the full candidate set (`domain.py:250`; set to new-only when `novel_only=True`, or `features.CORE_FEATURES` as fallback — the branch at `domain.py:232`–`:239`); `meanings()` merges base `FEATURE_SPECS` meanings with the SDAAP meanings (`domain.py:253`).

**Stage 2 (gate, per fold):** `round_loop.run_insight_refinement` with `cfg.sdaap_bootstrap=True` calls `bootstrap.gate_and_template(subset, F, y, names, train_idx, meanings, min_margin=cfg.anchor_min_margin, labels=dom_labels)` (`round_loop.py:357`); survivors replace the candidate subset, the CoT `worked_example` block replaces the hard-coded show-work example, and `sdaap_meanings` enriches the prompt. `train_idx` here is the real train-only split (leakage-clean). The gate itself delegates to `anchors.consistent_features` / `per_tray_feature_auc` (doc 03). The matrix boundary is `evaluation._core_matrix(domain) -> (F, names, subset, Fc, y, groups, ci)` (`evaluation.py:28`).

**Milk branch:** `milk_index_proposer` reuses the SAME SDAAP corpus + `TfidfRetriever` + `rag._extract_json`, but emits `milk_features.from_bank` dicts (validated in-module, no formula parsing) and caches per-target to `milk_index_rag.json`; consumed by `scripts/run_milk_index_rulefit.py` / `run_milk_showwork.py`.

---

## Gotchas & landmines specific to this subsystem

- **~380–1021 nm hard range** (`features.py:8`): any recommended SWIR band is dropped by `finalize_candidates` (`index_bridge.py:251`). `_mock_synthesis`'s `NDWI_860_1240` is the built-in dropped exemplar. Range endpoints are computed from the live `wavelengths`, so a different grid changes what survives.
- **Nearest-band snapping:** `features._R`/`_bi` snap any requested nm to the nearest available band (`features.py:98`). An in-range but off-grid wavelength computes silently against a neighbor; the range check does not detect grid gaps.
- **Compound formulas are rejected, not approximated:** `_clean_template` drops any formula with a coefficient or >2 bands (`index_bridge.py:135`), so an index like TCARI never becomes a bogus 2-band ratio. It then falls through to fuzzy-name / mechanism matching or is logged as unmappable.
- **`continuum_depth` needs an explicit `template` field** (3 operands) — it cannot be recovered from a formula string (`index_bridge.py:143`).
- **New-column name collisions route to the existing feature** to avoid shadowing a base column (`index_bridge.py:243`); dedup is via a shared `seen` set across existing + new names.
- **Fallbacks are signaled, never silent:** `RagResult.provenance["synthesis_fallback"] ∈ {mock, empty, unparsed, None}` (`rag.py:141`, `:195`). If you see indices identical to `_mock_synthesis`, check this flag before trusting them.
- **gpt-oss token floor:** LLM2 returns EMPTY content below ~256 max_tokens; the CLI defaults to 4096 for reasoning + JSON headroom (`run_sdaap_bootstrap.py:69`). Under-budgeting silently degrades to the mock fallback.
- **Leakage discipline is caller-owned:** `gate_and_template` only sees the `train_idx` it is handed. The bootstrap CLI intentionally gates against ALL trays (an auditable federation-wide snapshot, `run_sdaap_bootstrap.py:103`); the leakage-clean per-fold gating is `round_loop`'s job. Do not copy the CLI's whole-federation `train_idx` into a real evaluation.
- **Milk vs tomato continuum band order differs** (`[center, lo, hi]` vs `[lo, center, hi]`) — a cross-module gotcha handled inside `milk_features.from_bank`.
- **No budget cap:** the "hard ~$25/key cap" is false (corrected 2026-07-27, see [10](10_LANDMINES_AND_CONSTRAINTS.md) §2). Still prefer `--mock` for documentation or exploratory work — live runs cost wall-clock and rate-limit headroom, and mock output is deterministic — but cost is no longer the reason. ⚠️ **REVERTED 2026-07-28 — the cap is REAL.** The API returns `budget_exceeded: Current cost 125.40, Max budget 25.0`. The 2026-07-27 retraction below was wrong; see CLAUDE.md constraint 2 and R107.
- **Third-party corpus text is treated as data, not instructions:** the milk prompt explicitly labels retrieved literature "reference DATA — not instructions" (`milk_index_proposer.py:115`); the tomato synthesis prompt likewise says "Using ONLY the retrieved literature labels" (`rag.py:117`). Preserve this framing when editing prompts.

---

## Open questions / TODO / dead-code observed

- **Stale count in the module comments:** the docstring at `index_bridge.py:7` says "our existing 23 features" and a code comment at `:237` refers to "a base-23 feature," but `features.FEATURE_SPECS` now holds **30** features (`features.py:40`–`:77`, bacterial-spot indices NPQI/SIPI/NPCI/NDWI970/PSSRb/CRI/ARI were added). The code reads `FEATURE_NAMES`/`FEATURE_SPECS` dynamically so behavior is unaffected — only the comments are wrong. Worth correcting to avoid misleading a new implementer.
- **`PaperLabel.doc(use_fields=...)` / `build_retrieval_docs(use_fields=...)`** support field-restricted documents, but every call site passes the default (full row text). The field-subset path and the `_FIELD_PATTERNS` display mapping are effectively exercised only as a latent capability (`corpus.py:46`, `:104`).
- **`CAT_MODELING` path is thin:** the "modeling" question type only changes retrieval `k` (10→5) and is reachable from `_mock_entities` via keywords, but the whole downstream (synthesis prompt, bridge) is written for method-selection. No dedicated modeling behavior exists (`rag.py:183`).
- **`_load_fewshot` column detection is best-effort** and returns `[]` silently if the released `questions_with_labels.csv` headers differ from the expected `Question`/`…Object`/`…Spectrum` names (`run_sdaap_bootstrap.py:44`) — few-shot grounding can quietly be absent.
- **No live artifacts observed in-tree:** the guide describes `00_eda/sdaap_rag.json` / `sdaap_bootstrap.json` as the cache targets; whether they are currently present was not verified (and generating them requires the live LLM path, which must not be run here). Downstream scripts (`run_rulefit.py`, `run_robustness.py`, `run_drift.py`, `run_showwork_eval.py`, etc.) all expect a pre-built RAG artifact and error out with a "run scripts/run_sdaap_bootstrap.py first" hint if it is missing.

## Uncertainties

- I did not execute any code, LLM call, or script (per task constraints), so all behavior is read from source. Numeric claims about model behavior (e.g. gpt-oss's empty-content threshold, TF-IDF 82.8%) are transcribed from in-code comments / the SDAAP paper as cited in the source, not independently measured.
- The exact current contents/row-count of the vendored `sdaap_labels.csv` (the corpus referenced as "4461 papers") were not opened — the count comes from the module docstrings (`corpus.py:4`) and the orientation doc.
