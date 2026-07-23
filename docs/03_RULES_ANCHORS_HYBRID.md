# 03 — Rules, Anchors & Hybrid

**One-line:** The interpretable, cross-client-shift-aware prediction stack — discrete if-then rule classifiers, the anchor "transfer gate" that keeps only cross-tray-consistent features, RuleFit (L1 over rule activations), the Parameter-Space Hybrid (share logistic *coefficients*, detect the sign-inverted client, route personal/consensus/cold-safe), plus conformal abstention and ALE effect curves.

**Source files:**
- `tomato_fl/rules.py` — Predicate / Rule / RuleSet + tree→rules oracle
- `tomato_fl/anchors.py` — per-tray AUC-sign transfer gate + anchor ruleset builder
- `tomato_fl/rulefit.py` — federated L1 linear model over rule activations
- `tomato_fl/hybrid_coefficients.py` — per-client coefficient extraction + inversion detector + LLM coef-analysis prompt
- `tomato_fl/hybrid_ensemble.py` — `PSHEnsemble`, the routed predictor
- `tomato_fl/rule_verification.py` — coefficient-sign transfer-safety verifier for LLM rules
- `tomato_fl/server_rules.py` — v0 structural rule consensus (legacy)
- `tomato_fl/server_semantic.py` — FedDTPT-style semantic rule clustering (live aggregator)
- `tomato_fl/rule_embedding.py` — feature-stance rule embedding
- `tomato_fl/conformal.py` — split-conformal prediction sets / abstention
- `tomato_fl/ale.py` — Accumulated Local Effects (correlation-robust feature effect)

**Read this when:** you are working on any interpretable/rule head, the cold-transfer (`Tray1`) inversion machinery, the PSH hybrid, conformal abstention, or ALE; when you need to know the exact shapes/contracts these modules pass to each other; or when adding a new "rule-flavored" method that must stay leakage-clean and federation-safe.

**Related guides:**
- `docs/00_ORIENTATION.md` — project mental model; §4 states the *correct* `Tray1` inversion claim (partial/feature-localized, R60) that supersedes the older "concept-inverted" wording in these files' docstrings.
- `docs/01_DATA_AND_FEATURES.md` — where `subset`/`names`/`Fc` (the core feature matrix) come from.
- `docs/02_EVALUATION_AND_FEDERATION.md` — `_core_matrix`, `federated_standardizer`, `fed_rule_stat`, the in-fed vs cold-LOTO protocols these modules are scored under.
- `docs/04_SDAAP_LITERATURE.md` — reuses `anchors.consistent_features` / the median-class-midpoint threshold logic as its transfer gate.
- `docs/06_LLM_PROMPTING_INSIGHT.md` — `parse_explanation`, the client rule proposer feeding `harvest_candidate_rules`.

---

## Purpose & role in the project

This subsystem is the "interpretable head + shift handling" half of the project. Its core objects are **discrete rules** (`rules.py`) — the spectroscopy analogue of a discrete token prompt — that are human-readable, evaluable without an LLM, and embeddable so the server can cluster them. On top of rules sit three shift-aware mechanisms: (1) the **anchor transfer gate** (`anchors.py`), which keeps only features whose disease-direction is unanimous across training trays, so a rule built from them stays safe on an unseen (possibly inverted) tray; (2) the **Parameter-Space Hybrid** (`hybrid_coefficients.py` + `hybrid_ensemble.py`), which shares per-client logistic *coefficients*, detects the sign-inverted client from parameters alone, and routes each prediction to a consensus / personal / cold-safe sub-model; and (3) **RuleFit** (`rulefit.py`), which turns the LLM's weak "unweighted vote of stumps" into a weighted L1-sparse linear model over a large pool of named rules. `conformal.py` wraps any of these into calibrated prediction sets / abstention, and `ale.py` gives a correlation-robust picture of a feature's learned direction (the coefficient-free view of the inversion).

---

## Module-by-module

### `tomato_fl/rules.py`

- **What it does:** Defines the discrete-rule data model (`Predicate`, `Rule`, `RuleSet`) and a no-LLM oracle that extracts a faithful `RuleSet` from a shallow decision tree. This is the shared currency every other module in this guide reads or produces.
- **Key public API:**
  - `Predicate(feature: str, op: str, threshold: float)` — frozen dataclass; `op` is `"<="` or `">"` (`rules.py:27-40`).
  - `Predicate.evaluate(feats: Dict[str,float]) -> bool` — NaN/missing feature → `False` (`rules.py:33-37`).
  - `Rule(predicates: Tuple[Predicate,...], cls: int, weight: float = 1.0)` — frozen; `cls` ∈ {0 healthy, 1 diseased} (`rules.py:43-48`).
  - `Rule.fires(feats) -> bool` — conjunction (all predicates true); **ignores `cls`** (`rules.py:49-50`).
  - `Rule.text() -> str` — `"IF … AND … THEN diseased"` (`rules.py:52-54`).
  - `Rule.key() -> str` — structural identity = feature+op sequence `=> cls`, **threshold-INSENSITIVE** (`rules.py:56-58`). Used for structural dedup/consensus.
  - `RuleSet(rules: List[Rule], default_cls: int = 0)` — weighted-vote classifier (`rules.py:61-69`).
  - `RuleSet.predict_one(feats) -> int` — sum firing rules' weights per class; **tie or no-fire → `default_cls`** (`rules.py:72-79`).
  - `RuleSet.predict_scores(feats) -> Dict[int,float]` / `predict_scores_batch(F, names) -> (n,2)` — raw per-class vote sums; exposed for conformal only (`rules.py:81-95`).
  - `RuleSet.predict(F, names) -> np.ndarray[int]`, `.accuracy(...)`, `.metrics(...)` (returns `accuracy`, `recall_diseased`, `specificity_healthy`, `n_rules`), `.text()` (`rules.py:97-117`).
  - `rules_from_tree(tree, feature_names, min_samples=3) -> RuleSet` — each root→leaf path becomes a conjunctive `Rule` voting the leaf majority, `weight = round(leaf purity, 3)`; `default_cls = argmax(root value)` (`rules.py:123-152`).
  - `fit_rule_oracle(F, y, feature_names, max_depth=3, min_samples=3) -> RuleSet` — fit `DecisionTreeClassifier(max_depth, random_state=0)` then extract (`rules.py:155-161`).
- **Invariants / gotchas:**
  - `RuleSet.predict_scores_batch`/`predict` build a per-row `dict(zip(feature_names, row))`, so **the `feature_names` you pass must match the column order of `F`** exactly (`rules.py:93,98`).
  - `argmax(predict_scores)` **only** equals `predict_one` if you replicate the `default_cls` tie-break yourself — a naive `np.argmax` of a `[0,0]` no-fire row silently returns class 0. This exact bug motivated the `PSHEnsemble.rule_proba` fix (see below) (`rules.py:82-84`).
  - `rules_from_tree` assumes modern sklearn where `tree_.value` is **class proportions summing to 1.0**; sample counts come from `n_node_samples` (`rules.py:136-141`). Leaves with `< min_samples` or empty predicate lists are dropped (`rules.py:142`).
  - `Rule`/`Predicate` are frozen (hashable) — safe as dict keys.
- **Depends on / used by:** No internal deps (numpy only). Used by essentially every other file here, plus `round_loop.py`, `aggregator.py`, `evaluation.py`, `sdaap/`.

### `tomato_fl/anchors.py`

- **What it does:** The **transfer gate**. Selects features whose single-feature disease-direction (sign of AUC−0.5) is consistent across training trays, then builds one grounded single-threshold rule per selected feature. This is what excludes red-edge inverters (CTR2/NDRE/red_trough on `Tray1`) and keeps the universal anchors (PRI, `nir_ratio_930_860`).
- **Key public API:**
  - `per_tray_feature_auc(F_tray, y_tray, names, subset) -> Dict[str,float]` — single-feature AUC (diseased = positive) per feature on ONE tray; single-class tray → all `0.5` (`anchors.py:22-27`).
  - `consistent_features(dual_train, names, subset, min_margin=0.05, min_agree=None) -> List[str]` — keep feature `f` iff, among trays where `|AUC−0.5| ≥ min_margin`, the majority sign count `≥ min_agree`. **`min_agree=None` defaults to UNANIMOUS (all trays)** (`anchors.py:30-51`, default at `:42-43`).
  - `build_anchor_ruleset(consistent, dual_train, client_vals, names, default_cls, min_support=5, min_precision=0.5, min_lift=0.05, mode="mean") -> RuleSet` — one rule per consistent feature (`anchors.py:54-85`).
- **Invariants / gotchas:**
  - `dual_train` shape is `{tray: (F_rows, y)}` of **dual-class training trays only**; `names` must index the columns of those `F_rows` (both `per_tray_feature_auc` and `build_anchor_ruleset` call `names.index(f)`, `anchors.py:27,64`). Callers pass either the full feature matrix + full `names` (`round_loop.py:510-513`) or the core matrix `Fc` + `subset` as `names` (`run_hybrid.py:63-64`).
  - Threshold per tray = **midpoint of class medians** `(median(diseased) + median(healthy))/2`; direction `= sign(median(diseased) − median(healthy))` (`anchors.py:70-72`). Final threshold = **median of per-tray thresholds** (a scalar, privacy-safe) (`anchors.py:75`).
  - Rule direction: `sign(sum(dirs)) >= 0` → `f > thr → diseased`, else `f <= thr → diseased` (`anchors.py:77-80`). Note the `>= 0` means a net-zero direction defaults to the `>` form.
  - Every candidate rule is passed through the federated grounding gate `fed_rule_stat` (support/precision/lift on per-client val folds); **only grounded rules are kept** (`anchors.py:81-84`).
  - Single-class trays are silently skipped inside the per-tray threshold loop (`anchors.py:68`); a feature with no valid tray is dropped (`anchors.py:73-74`).
  - `min_agree` "all-but-one" is deliberately NOT the default — it would tolerate the one inverting tray and admit CTR2/NDRE (`anchors.py:36-39`).
- **Depends on / used by:** imports `federated_eval.fed_rule_stat` and `rules.{Predicate,Rule,RuleSet}`. Used by `round_loop.py` (builds anchors once per federation, `:513-517`), `run_hybrid.py.build_hybrid` (`:64,69`), `pairwise_features.py:174`, `sdaap/bootstrap.py:150` (gate) — and its threshold logic is mirrored (not imported) in `sdaap/bootstrap.py:76-78`. Referenced by `agent/contracts.py` as the transfer probe.

### `tomato_fl/rulefit.py`

- **What it does:** Federated RuleFit head. Assembles a large deduped rule vocabulary (LLM grounded stumps + depth-3 tree conjunctions + a quantile threshold grid), turns each rule into a 0/1 activation column, fits a per-client L1 logistic over activations, and FedAvgs the weights. The nonzero L1 weights ARE the interpretable weighted named-rule list.
- **Key public API:**
  - `predicate_key(rule) -> str` — threshold-AWARE, class-FREE column identity = sorted `Predicate.text()` conjunction. Dedups on activation, learns direction from coefficient sign; deliberately NOT `Rule.key()` which collapses distinct thresholds (`rulefit.py:37-44`).
  - `assemble_vocabulary(rule_lists, tree_rules=(), threshold_grid=0, F_train=None, names=None, cap=None) -> List[Rule]` — union → dedup by `predicate_key` (first wins) → deterministic sort → optional `cap` truncation; skips no-predicate "always" rules (`rulefit.py:66-89`).
  - `build_activation_matrix(F, names, vocab) -> np.ndarray (n, n_rules)` — `A[i,j] = 1.0` iff `vocab[j].fires(row i)` (`rulefit.py:95-103`).
  - `extract_per_client_rule_coefficients(A, y, train_idx, clients, vocab_keys, C=1.0) -> ({client:{key:coef}}, {client:intercept})` — per-client L1 (`liblinear`, `random_state=0`, `max_iter=5000`); class-1 coefficients; single-class clients skipped (`rulefit.py:109-131`).
  - `FederatedRuleFit(vocab, vocab_keys, names, coef, intercept, default_cls=0)` — dataclass classifier; `.predict_proba(F) -> (n,2)`, `.predict`, `.n_active()`, `.readout(top=8) -> List[str]` (`rulefit.py:134-173`).
  - `fit_federated_rulefit(F, names, y, train_idx, clients, vocab, C=1.0, exclude=()) -> FederatedRuleFit` — activations → per-client L1 → size-weighted FedAvg of coef + intercept via `consensus_coefficients` (`rulefit.py:176-197`).
  - `harvest_candidate_rules(domain, cfg, include_groups=None, include_indices=None) -> {client:[Rule]}` — runs one `client_phase` to get the PRE-minimization grounded pool (LLM path; honors `mock`) (`rulefit.py:203-229`).
  - `tree_rules_per_client(Fc, y, subset, train_idx, clients, max_depth=3, min_samples=3) -> List[Rule]` — union of per-client depth-≤3 tree rules; the only interaction terms (`rulefit.py:232-246`).
- **Invariants / gotchas:**
  - **No per-client standardization** in the rule path — columns are already common-scale 0/1; standardizing per client would rescale rare-rule columns and break FedAvg comparability (`rulefit.py:114-119`). This is the deliberate difference from the dense `hybrid_coefficients` path.
  - `predict_proba` returns a **constant default-class column** when the head is empty or all-zero (`rulefit.py:150-152`), so it drops cleanly into conformal without NaNs.
  - `vocab_keys` alignment: `fit_federated_rulefit` recomputes `vocab_keys = [predicate_key(r) for r in vocab]` — coef vector ordering follows `vocab` order, which follows the sorted dedup in `assemble_vocabulary` (`rulefit.py:183,86`).
  - `harvest_candidate_rules` deliberately taps `client_phase` (train-only, leakage-safe) rather than `InsightStore`, which caps at ~20 and dedups threshold-insensitively (`rulefit.py:206-208`).
- **Depends on / used by:** imports `hybrid_coefficients.consensus_coefficients`, `hybrid_ensemble._sigmoid_proba`, `rules.{...,fit_rule_oracle}`; lazily imports `black_box_llm` + `round_loop` inside `harvest_candidate_rules`. Used by `scripts/run_rulefit.py`, `scripts/run_ale.py:52`, `scripts/run_showwork_eval.py`.

### `tomato_fl/hybrid_coefficients.py`

- **What it does:** Parameter-space analysis for PSH. Fits per-client logistics on globally-standardized core features, then (a) detects the sign-inverted client from coefficients alone and (b) optionally renders the coefficient table for an aggregator LLM to analyze.
- **Key public API:**
  - `extract_per_client_coefficients(Fc, y, train_idx, clients, subset, gmean=None, gstd=None) -> ({client:{feat:coef}}, {client:intercept}, (gmean,gstd))` — per-client `LogisticRegression(max_iter=5000)` (default L2) on `(Fc - gmean)/gstd`; class-1 (diseased-positive) coefficients; single-class clients skipped (`hybrid_coefficients.py:38-62`).
  - `detect_inverted_clients(per_client_coefs, subset, flag_threshold=0.35) -> {scores, flagged, consensus_sign, flips}` — leave-one-out coefficient-sign disagreement, weighted by `|consensus_mean_of_others| * |this client's coef|` (`hybrid_coefficients.py:68-99`).
  - `consensus_coefficients(per_client_coefs, subset, sizes, exclude=()) -> (coef_vector, used_clients)` — size-weighted FedAvg excluding flagged; falls back to ALL if everything is excluded (`hybrid_coefficients.py:102-112`).
  - `render_coef_table_for_llm(...)`, `build_coef_analysis_prompt(per_client_coefs, subset, consistent_hint, k=4) -> str` (`hybrid_coefficients.py:118-153`).
  - `parse_coef_analysis(text, clients, subset, names) -> {inverted, safe, rules, why}` — whitelists parsed site/feature names to real ones; rules via `parse_explanation` (`hybrid_coefficients.py:160-180`).
- **Invariants / gotchas:**
  - The detector's weighting is the whole trick: a plain fraction-of-features-flipped misses the signal, because the inverted tray KEEPS the consistent features (PRI) and only flips discriminative ones (CTR2/red_trough). Weighting each flip by mutual magnitude makes the high-|coef| CTR2 flip dominate (`hybrid_coefficients.py:70-78`).
  - `consensus_sign[f]` is `sign(sum over ALL clients)` — computed across everyone, not leave-one-out (`hybrid_coefficients.py:97`).
  - `score = num/den` with `den = Σ w`; `den==0 → score 0.0`. `flag_threshold=0.35` is shared verbatim with `PSHEnsemble._is_inverted_vs_consensus` (`hybrid_coefficients.py:94-96`, `hybrid_ensemble.py:101`).
  - In the LLM path the LLM selects **features + directions only**; thresholds always come downstream from `anchors.build_anchor_ruleset` — the LLM never invents thresholds from standardized coefficients (`hybrid_coefficients.py:16-17,132`).
- **Depends on / used by:** imports `federated_nn.federated_standardizer`, `insight_prompt.parse_explanation`, `rules.Rule`. Used by `run_hybrid.py`, `run_rulefit.py`, `run_rule_verification.py`, `run_showwork_eval.py`, `run_unified_benchmark.py`, `run_fewshot_curve.py`; `consensus_coefficients` is reused by `rulefit.fit_federated_rulefit`.

### `tomato_fl/hybrid_ensemble.py`

- **What it does:** `PSHEnsemble` — the routed hybrid predictor (PSH Stage 3). Three sub-models over the core matrix `Fc`, plus per-row routing. All `predict_*` return `(n,2)` probabilities so any output is conformal-wrappable.
- **Key public API:**
  - `_sigmoid_proba(z) -> (n,2)` — module-level helper (`hybrid_ensemble.py:35-37`).
  - `PSHEnsemble` dataclass fields: `subset, gmean, gstd, consensus_coef, consensus_intercept, transfer_safe_rules: RuleSet, per_client_models: {client:(coef,intercept)}, flagged: List[str], default_cls=0` (`hybrid_ensemble.py:40-49`).
  - `predict_proba_consensus(Fc_rows) -> (n,2)` — dense consensus logistic (`:57-58`).
  - `rule_proba(Fc_rows) -> (n,2)` — transfer-safe rules' vote margin → probability (`:61-73`).
  - `predict_proba_infed(Fc_rows, clients_of_rows) -> (n,2)` — per row: flagged client with an own model → its model, else consensus (`:76-85`).
  - `route_labels_infed(clients_of_rows) -> List[str]` — `"personal:c"` / `"consensus"` traceability (`:87-90`).
  - `predict_proba_cold_safe(Fc_rows)` = `rule_proba`; `predict_proba_cold_dense(Fc_rows)` = consensus (`:93-99`).
  - `route_cold_fewlabel(Fc_lab, y_lab, Fc_rows) -> (proba, telemetry)` — fit a quick local logistic on k held-out-tray labels; if its signs are inverted vs consensus predict LOCAL (recovers the inverted tray) else consensus; single-class labels → safe rules (`:112-125`).
- **Invariants / gotchas:**
  - **The audit fix lives here.** `rule_proba` sets `p1 = default_cls` for **no-fire rows** (`tot == 0`), NOT `0.5` (`hybrid_ensemble.py:61-73`). Emitting `0.5` and letting `argmax` break the tie sent every no-fire row to class 0, inflating inverted-tray accuracy (Tray5 reported 0.85 vs the ruleset's true 0.61). `p1 = default_cls` makes the proba's argmax agree with `RuleSet.predict_one` exactly. Do not "simplify" this back to 0.5.
  - `_dense_proba` standardizes with the ensemble's stored `gmean/gstd` (`:53-55`) — feed it RAW core rows, not pre-standardized ones.
  - `_is_inverted_vs_consensus(local_coef, thresh=0.35)` (`:101-110`) duplicates the detector math against `consensus_coef`; `run_fewshot_curve.py:71` reimplements the same formula inline (a known small duplication).
  - `per_client_models` only contains the flagged clients (populated in `run_hybrid.build_hybrid:86`); an unflagged or model-less client always routes to consensus.
- **Depends on / used by:** imports `rules.RuleSet`. Assembled by `run_hybrid.build_hybrid` (`:87-88`); also used by `run_unified_benchmark.py`, `run_fewshot_curve.py`. `_sigmoid_proba` is imported by `rulefit.py` and `run_rulefit.py`.

### `tomato_fl/rule_verification.py`

- **What it does:** The missing transfer-safety axis for LLM-proposed rules. The synthesis loop grades rules for ACCURACY (via `fed_rule_stat`), but accuracy is measured on the consensus distribution and is blind to cross-client direction. This module classifies each rule using per-client coefficient sign-consistency.
- **Key public API:**
  - `feature_directions(per_client_coefs, subset, min_abs=0.1) -> {feat: {consensus_sign, consistent, per_client}}` — `consensus_sign = sign(Σ coefs)`; `consistent` = all signs among significant clients (`|coef| ≥ min_abs`) identical (`rule_verification.py:30-44`).
  - `rule_diseased_direction(rule) -> int` — single-predicate: `+1` "high feature → diseased", `−1` "low → diseased"; combines op side with `cls` (`:47-53`).
  - `verify_rule(rule, feat_dirs) -> {rule, features, verdict, consistent, direction_match, consensus_signs}` — verdict ∈ `transfer_safe | infed_only | rejected | unknown` (`:56-76`).
  - `verify_rules(rules, per_client_coefs, subset, min_abs=0.1) -> {transfer_safe, infed, reports, feature_dirs}` — `infed = transfer_safe ∪ infed_only` (`:79-90`).
  - `render_verdicts(reports) -> str` (`:93-99`).
- **Invariants / gotchas:**
  - Verdict logic: feature not in probe → `unknown`; not sign-consistent across clients → `infed_only` (safe only when the client is seen); consistent but direction contradicts consensus → `rejected`; consistent + direction match → `transfer_safe` (`:59-73`).
  - `direction_match` is only computed for **single-predicate** rules; multi-predicate rules default `direction_match=True` and hinge only on `consistent` (`:64-67`).
  - `min_abs=0.1` is the significance floor for calling a feature's sign; features nobody weights are trivially consistent-vacuous handling: `consistent = bool(sig_signs) and len(set(...))==1`, so no significant client → `consistent=False` (`:41`).
  - The design premise is generator/verifier split: the LLM (generator) is a poor verifier — it calls the inverting CTR2 "safe" — so coefficients, not the LLM, decide transfer-safety (`:9-12`).
- **Depends on / used by:** imports `rules.Rule`. Used by `scripts/run_rule_verification.py:56`, `scripts/run_showwork_eval.py:82` (both pass `extract_per_client_coefficients` output).

### `tomato_fl/server_rules.py`

- **What it does:** v0 **structural** rule consensus — the embedding-free predecessor to `server_semantic`. Groups client rules by `Rule.key()`, reconciles thresholds positionally by median, keeps groups with support ≥ `min_clients`.
- **Key public API:**
  - `aggregate_rules(client_rulesets, min_clients=2) -> RuleSet` — group by structural key; `support` = number of distinct clients; per-position `threshold = median` across members; `weight = mean purity`; keep `support ≥ min_clients` else best-supported fallback; `default_cls` = majority of client defaults (`server_rules.py:26-59`).
- **Invariants / gotchas:**
  - Structural key means it **collapses when clients key on different features** (different feature+op sequences never group) — this is exactly the failure that motivated `server_semantic` (`server_rules.py:12-14`, `server_semantic.py:2-3`).
  - `default_cls` majority rule is `1 if sum(defaults)*2 > len(defaults) else 0` (strict majority) (`:58`).
- **Depends on / used by:** imports `rules.{Predicate,Rule,RuleSet}`. **Legacy** — only `scripts/phase2_aggregation.py`, `scripts/smoke_mock.py`, and `tests/test_pipeline.py` import it; the live `aggregator.py` uses `server_semantic.aggregate_rules_semantic` instead.

### `tomato_fl/server_semantic.py`

- **What it does:** The live server-side rule aggregation — FedDTPT Algorithm 2 generalized from tokens to rules. Embeds rules, computes cross-client attention, DBSCAN-clusters, keeps the max-attention representative per cluster, and returns noise (low-consensus) rules separately for personalization.
- **Key public API:**
  - `attention_weights(E, client_ids) -> (n,)` — softmax over the sum of cosine similarity to all OTHER clients' rules (FedDTPT Eq. 5-6) (`server_semantic.py:37-45`).
  - `elbow_eps(E, k=4) -> float` — k-distance elbow for DBSCAN `eps` (`:48-61`).
  - `AggregationResult(global_ruleset, clusters, noise_rules, diagnostics)` dataclass (`:64-69`).
  - `aggregate_rules_semantic(client_rulesets, feature_names, embed_fn=None, eps=None, min_samples=2) -> AggregationResult` — embed → attention → DBSCAN on L2-normalized embeddings → per non-noise cluster keep the max-attention rule; drop DBSCAN noise (label −1) into `noise_rules` (`:72-127`).
  - `personalize(global_rs, client_rs) -> RuleSet` — global consensus rules PLUS the client's own local rules, deduped by `Rule.key()`, **client rule wins ties**; `default_cls` = client's own (`:130-136`).
- **Invariants / gotchas:**
  - **Safety valve:** never returns an empty global set — if DBSCAN yields no clusters it keeps the single globally-max-attention rule (`:113-115`).
  - Default `embed_fn` is the feature-stance embedding (`rule_embedding.make_embed_fn`), so two logically-equivalent phrasings (`CTR2 > 0.70 → diseased` vs `CTR2 <= 0.63 → healthy`) cluster together (`:82-83`, and `rule_embedding.py:5-10`).
  - `diagnostics` carries `n_rules_in, n_clusters, n_noise, eps, cluster_supports` (distinct-client counts per cluster) (`:117-124`).
  - `aggregate_rules_semantic` returns rules but does NOT ground them — grounding happens in the caller (`aggregator._ground` via `fed_rule_stat`).
- **Depends on / used by:** imports `rule_embedding.make_embed_fn`, `rules.{Rule,RuleSet}`, lazily `sklearn.cluster.DBSCAN` / `sklearn.neighbors`. Used by `aggregator.ClusterAggregator` (`aggregator.py:68`) and `HybridAggregator` (`aggregator.py:139`, which iterates `res.clusters` for per-cluster LLM synthesis).

### `tomato_fl/rule_embedding.py`

- **What it does:** Embeds a `Rule` into a vector over the union feature space so rules can be clustered by agronomic MEANING (which feature, which direction) rather than phrasing. Deterministic, torch-free.
- **Key public API:**
  - `embed_rule(rule, feature_names) -> np.ndarray` — component `[f] += stance(op,cls) * weight` per predicate, then L2-normalized (`rule_embedding.py:44-51`).
  - `embed_rules(rules, feature_names) -> (n_rules, n_features)` (`:54-57`).
  - `make_embed_fn(feature_names, text_embed_fn=None) -> Callable[[Rule], np.ndarray]` — default feature-stance; pass `text_embed_fn` (e.g. an SBERT encoder on `rule.text()`) to override (`:60-67`).
- **Invariants / gotchas:**
  - `_stance(op, cls)` maps to "does HIGH feature indicate diseased?": `<=`+diseased → `−1`, `>`+diseased → `+1` (and mirror for healthy) (`:33-41`). This makes opposite-phrased-but-equivalent rules embed to the SAME direction.
  - A rule using a feature not in `feature_names` contributes nothing (component skipped) (`:48-49`); an all-zero vector is returned un-normalized (`:51`).
- **Depends on / used by:** imports `rules.Rule`. Used by `server_semantic.aggregate_rules_semantic`.

### `tomato_fl/conformal.py`

- **What it does:** Split-conformal wrapper over any classifier here. Delivers calibrated prediction sets / abstention with a finite-sample coverage guarantee, and (with labels) uses conformal coverage-collapse as a concept-shift diagnostic.
- **Key public API:**
  - `rule_nonconformity_matrix(vote_scores) -> (n,2)` — from `RuleSet.predict_scores_batch` vote sums; column `c` = scale-normalized margin against label `c`; **no rule fires → `[0,0]`** (both labels equally plausible) (`conformal.py:32-40`).
  - `prob_nonconformity_matrix(proba) -> 1 - proba` — for probabilistic models (`:43-45`).
  - `calibrate(cal_nonconf, cal_y, alpha=0.1, mondrian=True, scorer="rule") -> ConformalCalibrator` — threshold at each point's nonconformity **at its TRUE label**; Mondrian computes a per-class `q` (`:71-81`).
  - `federated_calibrate(client_cal, scorer="rule", alpha=0.1, mondrian=True, mode="mean") -> ConformalCalibrator` — per-client `q` aggregated via `federated_eval.aggregate_scalars`; only scalars leave the client (`:84-111`).
  - `predict_sets(test_nonconf, cal, mondrian=True) -> List[frozenset]` — include class `c` iff `nonconformity[c] ≤ threshold(c)` (`:115-120`).
  - `coverage`, `coverage_by_class`, `set_size_distribution` (`empty_rate/singleton_rate/abstain_rate/mean_set_size`), `selective_accuracy` (`selective_acc/accept_rate`) (`:123-152`).
  - `conformal_report(cal_nonconf, cal_y, test_nonconf, test_y=None, *, alpha=0.1, mondrian=True, scorer_name="rule", hard_pred=None) -> dict` — always returns `q` + set-size dist; coverage/selective/hard-accuracy ONLY when `test_y` is given (`:163-182`).
- **Invariants / gotchas:**
  - `ConformalCalibrator(q, q_by_class={}, alpha=0.1, n_cal=0, scorer="rule")` dataclass (`:62-69`).
  - `_finite_sample_quantile` returns `+inf` when `n` is too small to guarantee `1−alpha` (then the set includes that label unconditionally) (`:49-59`). `_san` converts inf/nan → `None` for JSON round-tripping (`:155-160`).
  - Binary set semantics: `{}` = OOD/no plausible label, `{0}`/`{1}` = confident singleton, `{0,1}` = abstain (`:12-16`).
  - `federated_calibrate` is an explicit APPROXIMATION — the pooled-mixture quantile ≠ weighted aggregate of per-client quantiles; exact pooling would require exchanging per-sample scores (privacy-forbidden) (`:90-92`).
  - **Honest limit (documented):** a concept shift with normal P(x) (Tray1) keeps a confidently-wrong classifier at LOW nonconformity on its wrong label, so it is undetectable label-free cold; detection needs labels (in-fed coverage collapse or a few held-out labels) (`:17-19`).
  - Two scorer families give slightly different no-fire behavior: `rule_nonconformity_matrix` emits `[0,0]` (both classes admitted at any `q ≥ 0`), whereas `PSHEnsemble.rule_proba` routes no-fire to `default_cls`. They serve different consumers; don't conflate.
- **Depends on / used by:** lazily imports `federated_eval.aggregate_scalars`. Bridged by `evaluation.conformal_evaluate` (`evaluation.py:208-232`) and driven directly by `run_hybrid.py`, `run_rulefit.py`, `run_unified_benchmark.py`, `run_rule_verification.py`.

### `tomato_fl/ale.py`

- **What it does:** Accumulated Local Effects — the one feature-effect method that stays unbiased under correlated features (our NDVI/NDRE/SR all share R800). Model-agnostic, numpy-only. The per-group variant is the coefficient-free view of the `Tray1` inversion (a slope that flips per tray).
- **Key public API:**
  - `ale_1d(predict, X, j, bins=10, center=True) -> (edges, ale)` — accumulate local prediction differences within quantile bins (replace a point's feature `j` with the bin edges, keep its other features), optional Apley mean-centering; length `K+1` aligned to `edges` (`ale.py:22-55`).
  - `ale_slope_sign(edges, ale, eps=1e-9) -> int` — `sign(ale[-1]-ale[0])`: `+1` rising, `−1` falling, `0` flat; centering-invariant, directly comparable to a coefficient sign or `sign(AUC−0.5)` (`:58-65`).
  - `ale_per_group(predict_by_group, X, groups, j, bins=10) -> {group: (edges, ale)}` — ALE within each group's own rows; `predict_by_group` is either `{group: predict_fn}` (per-group models — the arm that can REVEAL inversion) or a single callable (one global model's direction) (`:68-84`).
- **Invariants / gotchas:**
  - `predict` must be a callable `X(m,p) -> score(m,)` (returns one scalar per row); runners pass `lambda X: model.predict_proba(X)[:,1]` (`run_ale.py:53`).
  - Bins use unique quantile edges; a constant/degenerate feature (`< 2` unique edges) → flat zero curve (`:32-34`). Empty bins are skipped (`:41-43`).
  - `ale_per_group` skips groups without a model when `predict_by_group` is a dict (`:80`).
- **Depends on / used by:** numpy only. Used by `scripts/run_ale.py` (`ale_1d`/`ale_per_group`/`ale_slope_sign`), which builds `predict_by_group` from both a per-group logistic and a per-group `FederatedRuleFit`.

---

## Data structures & contracts

- **`Predicate`** (frozen): `feature:str, op:{"<=",">"}, threshold:float`.
- **`Rule`** (frozen): `predicates:Tuple[Predicate,...], cls:int∈{0,1}, weight:float=1.0`. `fires` ignores `cls`; `key()` is threshold-insensitive; `predicate_key()` (in `rulefit.py`) is threshold-aware + class-free.
- **`RuleSet`**: `rules:List[Rule], default_cls:int`. Contract that binds this whole subsystem: **no-fire / tie → `default_cls`** (`rules.py:77-78`); any proba adapter must honor it (see `hybrid_ensemble.rule_proba`).
- **Per-client coefficients**: `{client: {feature: coef}}` + `{client: intercept}`, class-1 (diseased) positive, on globally-standardized `Fc`. The universal currency of PSH — produced by `extract_per_client_coefficients`, consumed by `detect_inverted_clients`, `consensus_coefficients`, `feature_directions`.
- **`detect_inverted_clients` return**: `{"scores":{client:float}, "flagged":[client], "consensus_sign":{feat:±1.0}, "flips":{client:[feat]}}`.
- **`PSHEnsemble`** fields (must all be provided at construction): `subset, gmean, gstd, consensus_coef, consensus_intercept, transfer_safe_rules:RuleSet, per_client_models:{client:(coef,intercept)}, flagged:List[str], default_cls`. All `predict_*` → `(n,2)`.
- **`FederatedRuleFit`** fields: `vocab:List[Rule], vocab_keys:List[str], names:List[str], coef:np.ndarray, intercept:float, default_cls`. `coef` aligns to `vocab_keys` aligns to `vocab`.
- **`AggregationResult`**: `global_ruleset:RuleSet, clusters:List[List[Rule]], noise_rules:List[Rule], diagnostics:Dict`.
- **`ConformalCalibrator`**: `q:float, q_by_class:{int:float}, alpha:float, n_cal:int, scorer:str`.
- **Nonconformity matrix**: `(n,2)`, column `c` = nonconformity of label `c`, higher = more nonconforming. Two producers: `rule_nonconformity_matrix` (vote margins) and `prob_nonconformity_matrix` (`1−p`).
- **`verify_rules` return**: `{"transfer_safe":[Rule], "infed":[Rule], "reports":[dict], "feature_dirs":{feat:dict}}`.

---

## How it connects to the rest of the system

- **Feature matrix in:** everything keys off `Fc` + `subset` (core index matrix + names) from `evaluation._core_matrix` (doc 02). `names.index(f)` / `dict(zip(names,row))` are the join, so column order is load-bearing everywhere.
- **Anchors, once per federation:** `round_loop.run_insight_refinement` builds the anchor ruleset once (`round_loop.py:509-517`) via `consistent_features` + `build_anchor_ruleset`, using `cfg.anchor_min_margin`, `cfg.anchor_min_agree`, and the grounding thresholds `cfg.min_support/min_precision/min_lift/fed_mode`.
- **PSH assembly:** `run_hybrid.build_hybrid` (`run_hybrid.py:53-90`) is the canonical wiring: `extract_per_client_coefficients` → `detect_inverted_clients` → `consistent_features` over ALL present clients (safe-feature selection must include the inverter) → `build_anchor_ruleset` over NORMAL trays only (the inverter's direction would corrupt thresholds) → `consensus_coefficients(exclude=flagged)` → `PSHEnsemble`. Cold few-label escalation is `route_cold_fewlabel`.
- **Server aggregation:** `aggregator.ClusterAggregator`/`HybridAggregator` call `aggregate_rules_semantic` and then ground each surviving rule with `_ground` → `fed_rule_stat` (`aggregator.py:68,139,55`). `server_semantic.personalize` realizes the shared+personal split.
- **Verification overlay:** `run_rule_verification.py` / `run_showwork_eval.py` take the round's grounded rules + per-client coefs and call `verify_rules` to split transfer_safe vs infed_only vs rejected.
- **RuleFit head:** `run_rulefit.py` assembles a vocabulary (LLM pool via `harvest_candidate_rules`, tree rules via `tree_rules_per_client`, grid) and fits `fit_federated_rulefit`; `run_ale.py` wraps a `FederatedRuleFit` as an ALE `predict` callable.
- **Conformal out:** any `(n,2)` output (rule votes or model proba) → `conformal.conformal_report` (directly, or via `evaluation.conformal_evaluate`) for coverage / abstain-rate / selective-accuracy.

---

## Gotchas & landmines specific to this subsystem

- **No-fire routing (the audit bug).** `PSHEnsemble.rule_proba` MUST send no-fire rows to `default_cls`, not `0.5` (`hybrid_ensemble.py:61-73`). The old `0.5` + `argmax` silently sent them to class 0 and inflated inverted-tray accuracy. Any new rule→proba adapter must replicate `RuleSet.predict_one`'s tie-break.
- **Column-order coupling.** `names`/`subset` must match the physical column order of the `F`/`Fc`/activation matrix at every call (`names.index`, `dict(zip(...))`). A reordered `subset` silently corrupts coefficients, anchors, and activations with no error.
- **Standardize dense, NOT rules.** Dense coefficient paths standardize with a shared `(gmean,gstd)` for cross-client sign comparability; the RuleFit path deliberately does NOT standardize its 0/1 columns (`rulefit.py:114-119`). Don't cross these.
- **Safe-feature vs threshold client sets differ.** Transfer-safe feature selection includes the flagged inverter (consistency must hold even on it); rule thresholds/directions use only the normal trays (`run_hybrid.py:61-69`). Getting this backwards corrupts the anchors.
- **Unanimity is the default and it matters.** `consistent_features` default `min_agree = n_trays`; "all-but-one" would admit the inverter (`anchors.py:36-43`). At n=3–4 trays/fold this is the only setting that isolates the inverter.
- **`Rule.key()` vs `predicate_key()`.** `key()` collapses distinct thresholds (used for structural consensus/personalization); `predicate_key()` keeps thresholds and drops class (used for activation-column dedup). Using the wrong one either loses threshold diversity or merges opposite-vote columns.
- **Two no-fire conventions.** `conformal.rule_nonconformity_matrix` → `[0,0]` (admit both), `PSHEnsemble.rule_proba` → `default_cls`. Same "no rule fired" event, different downstream semantics — intentional.
- **Detector needs ≥2 dual-class clients.** `detect_inverted_clients` / `consistent_features` are only meaningful with ≥2 present clients; `run_hybrid.build_hybrid` guards this and falls back to "flag nothing / all features safe" (`run_hybrid.py:58,64`).
- **Docstring wording vs the corrected claim.** Several files say "concept-inverted `Tray1`" / "P(y|x) inverted." Per `docs/00_ORIENTATION.md` §4 (R60), the causally-correct statement is a **partial, feature-localized** inversion (red-edge family flips; PRI/ARI/`nir_ratio_930_860` agree). The code behavior is consistent with that; only the prose is loose.
- **`federated_calibrate` is approximate.** Aggregating per-client conformal quantiles is not exact pooled conformal; it's reported for comparison, not as the guarantee (`conformal.py:90-92`).

---

## Open questions / TODO / dead-code observed

- **`server_rules.aggregate_rules` is legacy.** Its own docstring says `server_semantic` "Replaces" it (`server_semantic.py:2`), and no library code imports it — only `scripts/phase2_aggregation.py`, `scripts/smoke_mock.py`, and `tests/test_pipeline.py`. Candidate for retirement once those callers move to the semantic aggregator.
- **`_is_inverted_vs_consensus` is duplicated.** The magnitude-weighted sign-disagreement formula exists in three places: `hybrid_coefficients.detect_inverted_clients`, `hybrid_ensemble.PSHEnsemble._is_inverted_vs_consensus`, and inline in `scripts/run_fewshot_curve.py:70-72` (which even names the duplication in a comment). Not wrong, but a refactor target.
- **`server_semantic.aggregate_rules_semantic` Phase-2 note is now the reality.** `server_rules.py`'s "Phase 2 will REPLACE the structural key…" comment (`:12-14`) has already happened; the comment is stale.
- **`make_embed_fn` SBERT hook is unused.** The `text_embed_fn` override path (`rule_embedding.py:60-67`) is plumbed but no caller passes it — the feature-stance embedding is always used. Kept as a deliberate extension point.
- **`build_anchor_ruleset(mode=...)` / `min_precision` / `min_lift` are pass-through only** to `fed_rule_stat`; the anchor builder itself has no other use for them. Confirm intended grounding strictness when tuning.
- **Uncertainties:** I did not exhaustively read every runner (`run_selection_quality.py`, `run_gate_robustness.py`, `run_live_experiment.py`, `run_milk.py`, `pairwise_features.py`) — I confirmed they import these APIs but did not verify each call site's argument order. The module-level contracts above are read directly from source; downstream misuse in a specific runner, if any, is not ruled out.
