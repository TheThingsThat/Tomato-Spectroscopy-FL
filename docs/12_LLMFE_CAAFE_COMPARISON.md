# 12 — LLM-FE & CAAFE vs. the Tomato feature-discovery engine

**One-line:** A structural / methodological / code-level comparison of two published LLM feature-engineering
systems — **LLM-FE** (arXiv 2503.14434, TMLR 2026) and **CAAFE** (arXiv 2305.03403, NeurIPS 2023) — against this
repo's `tomato_fl/discovery` + `tomato_fl/agent` stack, followed by a prioritized, **adversarially-verified**
list of improvements.

> **How to read this.** The headline is counter-intuitive: on the axes that matter for *this* project
> (cross-client shift, leakage safety, novelty rigor, interpretability), **Tomato is already ahead of both
> papers**, and most of their famous mechanisms are either already present here in a stronger form or have been
> *empirically falsified on this data* (see §6, "What NOT to copy"). The genuinely useful transplants are
> narrow and mostly about **method rigor, research infrastructure, and interpretability reporting — not accuracy.**
> That is the honest conclusion, and it is load-bearing: §5 (What Tomato already does better) and §6 exist so you
> do not spend budget re-deriving dead ends.
>
> **Provenance.** Produced by a multi-agent workflow (7 deep-readers over both PDFs + both repos + this codebase,
> 4 cross-dimension comparators, 3 suggestion lenses, then one adversarial-verifier per surviving suggestion —
> 27 agents, 0 errors). Every suggestion in §7 carries the verifier's verdict. LLM-FE numbers are from the PDF;
> CAAFE numbers were cross-read from the arXiv HTML + the repo (a couple of per-classifier decimals are
> "table-read" — re-verify against the PDF before quoting in a paper). Tomato `path:line` citations were
> independently confirmed against the working tree.

---

## 1. TL;DR — the verdict and the action list

**Structurally**, the three systems answer "what is a candidate feature?" completely differently, and everything
else follows from that one fork:

| | **CAAFE** | **LLM-FE** | **Tomato** |
|---|---|---|---|
| Candidate = | a free **pandas code block** (adds/drops one column) | a free **Python function** `modify_features(df)->df` | a **typed grammar tree** (`Ratio/NormDiff/Continuum/Curvature/Combine`), emitted as JSON DSL |
| Search = | greedy single-candidate hill-climb + self-repair | FunSearch-style **island evolutionary** program search | FunSearch-style **island evolutionary** search over the grammar |
| Fitness = | Δ(mean ROC-AUC + mean ACC) of the **downstream model** on RepeatedKFold, in-distribution | downstream **XGBoost** accuracy on an IID 80/20 split | **univariate** leave-one-tray-out **cross-client transfer AUC** (`stats.nested_cv_auc`) |
| Acceptance = | keep iff the sum-of-deltas `> 0` | greedy best-of-budget (top score wins) | separate **5-stage NoveltyGate** (validity → grounding → rediscovery → BH-FDR → cross-site replication) |
| Executes LLM code? | yes, in-process behind an **AST whitelist** | yes, **in-process, timeout commented out** | **no** on the live path (grammar is safe by construction); a hardened jail exists but is **unwired** |
| Tests / mock | 0 real tests, live `NameError` at HEAD | 0 tests | **~346 tests**, dual deterministic mocks, `n_calls` budget counter |
| Optimizes for | in-distribution accuracy | in-distribution accuracy | **cross-client transfer + interpretability** (accuracy is saturated & explicitly *not* the goal) |

**The prioritized improvement list** (full detail + adversarial review in §7):

| # | Improvement | Type | Effort | Verdict | Priority |
|---|---|---|---|---|---|
| 1 | **Complementarity-aware fitness** — score a candidate by the cold-LOTO AUC it *adds* over a fixed anchor base, staged behind a 0-API diagnostic first | evaluation | S→M | adapt | **P1** |
| 2 | **Discovery run-ledger + 0-API re-gate** — persist prompts/replies/programs; re-score old runs for free (closes a `CLAUDE.md` rule-4 gap) | infra | S→M | adapt | **P1** |
| 11 | **Algebraic simplification before rediscovery canonicalization** — catch composites that reduce to a known 2-band ratio (`Combine` has no `to_spec`) | novelty-rigor | S→M | adapt | P2 |
| 5 | **Complexity reporting** — surface `Program.complexity()` (defined but never read) next to each promoted feature | interpretability | S | adapt | P2 |
| 6 | **Deterministic physics provenance** — persist the gate's `{band → chromophore}` map (CAAFE's `# Usefulness`, but machine-checked) | interpretability | S | adapt | P2 |
| 7 | **Context-blinding ablation** — CAAFE's Semantic Blinding, adapted to measure raw *proposal* quality (the controlled Thesis-B test) | evaluation | S→M | adapt | P2 |
| 8 | **Evidence-based avoid-list from SDAAP** — feed gate-flagged inverters into the discovery prompt's avoid slot (monotone; never a scaffold menu) | prompting | S | adapt | P2 |

**Rejected as dead-on-this-data** (§6 — read this before you build anything): worst-tray/OOD fitness, gate-verdict
feedback into the prompt (CAAFE's core loop — *refuted by R80*), mock→LLM cascade, anchor warm-start seeding, and
per-client "convergence vote" federation. Each is killed with a specific code or results citation.

---

## 2. The three systems in one paragraph each

**LLM-FE** (Abhyankar, Shojaee, Reddy; MIT license) is DeepMind's **FunSearch** retargeted from equation
discovery to tabular feature engineering. An LLM writes a `modify_features(df)->df` Python function; XGBoost
scores it on a validation split; the best functions live in a 3-island "experience buffer" that is resampled as
few-shot examples (Boltzmann cluster sampling, best-shot ordering) to condition the next generation. Mutation and
crossover are *implicit* — they happen because the prompt shows prior high-scorers. Budget is 20 LLM samples/fold.
Headline: **best mean rank (1.42 on 19 classification datasets)** vs CAAFE/OpenFE/AutoFeat/FeatLLM. Its ablation
(§notable) proves the *evolutionary refinement* matters most (0.687 → 0.587 without it), domain knowledge second,
raw-data examples least.

**CAAFE** (Hollmann, Müller, Hutter; Apache-2.0 per LICENSE, but with a conflicting non-commercial classifier in
`setup.py` — check before reuse) is a **greedy, context-aware, per-feature-verified** loop wrapped as a
scikit-learn estimator. Over 10 iterations the LLM is shown a natural-language **dataset description** + per-column
dtype/NaN%/sample summary and asked for **one** pandas block (add/drop a column) prefixed by a free-text
`# Usefulness:` rationale. The block is kept iff `mean(ΔROC) + mean(ΔACC) > 0` over `RepeatedKFold(10×2)`. Its
signature experiment is **Semantic Blinding**: hide the feature names + description and GPT-4's gain collapses
(0.822 → 0.800), proving the value is the *context*, not the LLM as a generic combinator. Note: the repo ships a
live `NameError` at HEAD (`caafe.py:141`) and **zero tests**.

**Tomato** (`tomato_fl/discovery` + `tomato_fl/agent`) casts feature discovery as **FunSearch over a typed,
row-independent grammar**, scored by **leave-one-tray-out cross-client transfer AUC**, with a separate **5-stage
NoveltyGate** adjudicating which survivors are genuinely new. It is federated (5 trays = clients), spectroscopy-
aware (chromophore-band physics + SDAAP literature retrieval), and disciplined (346 tests, deterministic mocks,
an append-only `RESULTS_LOG` with mandatory confusion metrics). Crucially, its research finding is a **negative
one**: on this data the LLM is *representation-bound* — its novel features are the **worst** representation for
accuracy (cold-LOTO 0.604 vs raw 0.803 vs B-spline 0.862, R79), so the contribution is the **method** (novelty
verification + federated survival protocol), not a new index.

---

## 3. Structural differences (architecture & code)

### 3.1 The candidate-representation fork drives everything

This is the single most important architectural difference. CAAFE and LLM-FE both make the candidate an
**arbitrary executable Python artifact**. That choice *forces* three hard downstream problems onto them —
(a) parsing/extraction robustness, (b) a code-execution sandbox, (c) an implicit and unchecked leakage assumption
that featurize-then-split is safe. Tomato's candidate is a **typed dataclass grammar** (`program.py:42-170`) that
is **row-independent and canonicalizable by construction**, which *dissolves* all three problems on the live path:
parsing is "drop malformed JSON nodes" (`llm_operator.py:135-142`), no code executes, and the leakage invariant is
a structural guarantee (re-checked anyway via `is_row_independent`, `program.py:181-194`).

The cost of Tomato's choice is **expressivity**: the 5-node grammar cannot express a wavelet transform, a
derivative-ratio, an area-under-curve, or any cross-feature aggregation that free Python can. Tomato *has* an
arbitrary-code arm (`agent/codegen.py` + `agent/sandbox.py`, a genuinely hardened subprocess jail) but it is
**built, tested, and green yet UNWIRED** — `registry.CODEGEN_ALLOWLIST` is "a decision on record, not an enforced
gate" (`registry.py:33-41`), and `run_discovery*` never import `codegen`/`sandbox`. So in practice the papers can
discover a transform Tomato's grammar can't. (Whether that matters is answered in §6: the representation ceiling
here is *narrowness of the discovered set*, not the grammar's expressivity — R80 shows even the gate-free full set
is weak.)

### 3.2 Marquee structural contrasts

- **Scale & intent.** LLM-FE (~2.1k LOC, 13 files) and CAAFE (~2.1k LOC, 15 files) are compact, **dataset-agnostic**
  single-purpose tools — drop in a CSV + a metadata/description file and run. Tomato (~26k LOC, ~159 files, 4
  subpackages) is a **domain-specific research platform** hard-wired to VIS/NIR spectroscopy; onboarding a new
  modality is a code change (`registry.Modality`), not configuration.
- **Packaging vs. research-swarm.** CAAFE is a pip-installable `CAAFEClassifier` sklearn estimator; LLM-FE is a
  self-contained CLI + specs/data bundle. Tomato has no `setup.py`, no `LICENSE`, and ~61 ad-hoc `scripts/run_*.py`
  drivers — but that is the correct shape for an experiment platform, and it is offset by real hygiene (below).
- **Separation of concerns.** Tomato cleanly isolates **proposer** (`operator`), **objective**
  (`stats.nested_cv_auc`), **novelty adjudication** (`gate`), and **classifier of record** (swappable heads).
  LLM-FE bakes XGBoost into every spec's `@evaluate.run` harness; CAAFE folds proposal + selection + column-drop
  into one LLM step. Tomato's modularity is *why* it can swap the mock for the LLM operator with zero changes to
  `evolve`, and why the gate can be re-run 0-API.
- **The cleanest abstraction worth borrowing from each.** From LLM-FE: the **island `ExperienceBuffer` with
  best-shot demo ordering** (`llmfe/buffer.py`) — programs shown to the LLM sorted worst→best so it sees an
  improvement gradient. From CAAFE: the **`CAAFEClassifier` sklearn wrapper ergonomics** (`sklearn_wrapper.py`) —
  `fit`/`predict` that replays accepted code. (Tomato needs neither wholesale; see §7 for the narrow pieces.)

### 3.3 Engineering hygiene — Tomato's clear structural win

| | CAAFE | LLM-FE | Tomato |
|---|---|---|---|
| Tests | 0 (`test_sklearn_wrapper.py` is 0 bytes) | 0 | **~346** `def test_` (~333 collected) |
| Offline/mock path | none (live `NameError` at HEAD) | none | **two** mock layers (`black_box_llm.py:88` sha1 stub; `MockOperator`, `mock_operator.py:98`) |
| Determinism / seeds | `random_state=0` on CV only; LLM temp uncontrolled | outer/inner seed 42; **decode temp uncontrolled** (server default) | seeds threaded through configs; mock is byte-deterministic |
| Budget accounting | none | none | **`llm.n_calls`** counter + `operator.stats` parsed/fallback (call counts only — there is no dollar cap to account against) | ⚠️ **REVERTED 2026-07-28 — the cap is REAL.** The API returns `budget_exceeded: Current cost 125.40, Max budget 25.0`. The 2026-07-27 retraction below was wrong; see CLAUDE.md constraint 2 and R107.
| Results discipline | pickled dumps | tensorboard + `samples_*.json` | append-only `RESULTS_LOG` with **mandatory TP/FP/TN/FN** + captured prompts |

---

## 4. Methodological differences (search & evaluation)

### 4.1 The objective is a different *kind* of thing

Both papers maximize **in-distribution** downstream-model validation performance on a **single IID split**
(LLM-FE: XGBoost 80/20 accuracy; CAAFE: `mean(ΔROC)+mean(ΔACC)` over `RepeatedKFold`). Tomato's fitness is a
**leakage-clean cross-client leave-one-tray-out transfer AUC** — `stats.nested_cv_auc` fits a 1-D logistic *inside
the training trays only* and scores the held tray (`stats.py:143-166`). The search itself targets
**generalization-under-shift**, which neither paper has any notion of. This is Tomato's deepest methodological
advantage and it is not cosmetic: it is the only one of the three whose optimizer ever sees out-of-distribution
data.

### 4.2 Two real methodological *gaps* in Tomato (the honest ones)

1. **Fitness is UNIVARIATE (filter-style), not downstream-wrapper.** `_Evaluator.fitness` feeds a *single* column
   to `nested_cv_auc` (`evolve.py:74` → `stats.py:151` `col.reshape(-1,1)`). Both papers score a candidate *inside
   the multivariate model that will consume it* (LLM-FE's XGBoost; CAAFE's `ΔROC+ΔACC`), so they capture
   **complementarity** — a feature that is weak alone but strong alongside the others. Tomato's search cannot see
   this, so on the collinear vegetation axis it rewards re-finding chlorophyll/greenness *twins* of the 30 known
   indices. This is the mechanism behind the headline wash (novel-only is the worst representation, R79; hybrid ≈
   known-only, R77). **This is the target of improvement #1** — but note the adversarial finding: an L1 selector on
   `known ∪ novel` already captures complementarity at *evaluation* time, so the realistic accuracy upside is small
   and the true value is a *fair test of Thesis B* (see §7.1).

2. **No self-repair of malformed candidates.** CAAFE feeds the Python traceback back to the LLM and claims it
   "recovered from all errors" (`caafe.py` error branch); Tomato silently drops malformed DSL nodes and tops up
   with deterministic grammar mutation (`llm_operator.py:208-210`). Tomato *has* a repair loop
   (`codegen.py:210-248`, `SuiteResult.repair_prompt`) — but only in the unwired codegen arm. This is genuinely
   missing on the discovery path, though it matters less than it looks (the grammar's parse-failure rate is low and
   the top-up keeps populations full).

### 4.3 Acceptance rigor — Tomato's methodological win

CAAFE accepts on `sum-of-deltas > 0` (ties rejected, no significance test); LLM-FE accepts greedy best-of-budget
(no null model). Both are exposed to **winner's-curse** selection on a big search space. Tomato's `NoveltyGate`
(`gate.py:177-203`) is an all-must-pass 5-stage adjudicator with:

- **within-client permutation p-values** (preserves non-IID structure; `stats.py:79-97`),
- **Benjamini-Hochberg FDR across the full candidate set** (`stats.py:103-118`) — reported as a *replication* q,
  not a discovery q, because selection already happened,
- **ACAT Cauchy cross-client p-combination** (`stats.py:124-137`, robust to the inverted Tray1),
- **physical grounding** (every band near a real chromophore) and **rediscovery screening** (below).

Neither paper has any of this. The gate's own reliability is *measured, not claimed*: on 35 planted known + 6
synthetic novel features it hit tp/fp/tn/fn = 35/0/6/0 (R69), and its false-novelty boundary is quantified (it
misses a 0.957-corr NDVI twin, R73).

### 4.4 Novelty & rediscovery — a concept the papers lack entirely

Because CAAFE and LLM-FE optimize accuracy, they will happily **re-derive NDVI and sell it as a new feature** —
they have no notion of "is this already a known index?" Tomato's `RediscoveryScreen` (`canonicalize.py:154`) scores
each candidate's structural and numeric similarity to 30 named indices + an enumerated ratio family against a
**data-driven null** (calibrated ~0.97 threshold, *not* a fixed corr cut, because vegetation indices are collinear
by construction). This is the differentiator that makes "novel" a decidable property here. It also has a
**documented, measured limitation** (`canonicalize.py:169-178`): "novel" ≈ "structurally richer than a simple
ratio and not a named index," and a noisy structurally-rich twin can slip through. **Improvement #11 tightens
exactly this.**

### 4.5 Distribution-shift & robustness testing — absent in both papers

Tomato's evaluation battery has no analog in either paper: the **cold-LOTO** headline protocol
(`evaluation.py`), induced covariate **drift** (`drift.py`, 5 modes), sensor-**degradation** stress
(`degrade.py`, `run_gate_robustness.py`), a **wire-safe federated survival test** (`federated.py`,
`assert_wire_safe`, `holdout_survival`: normal-tray 0.945 vs Tray1 0.083, R72/R73), and disease-aware
**TP/FP/TN/FN** persisted every run. LLM-FE has a single Gaussian-noise sweep; CAAFE has none. Where the papers
*are* ahead is **external validity**: LLM-FE spans 29 datasets, CAAFE 14, both with 5-seed error bars and
cross-predictor generalizability tables; Tomato's newest discovery/repr numbers are largely **single-seed on one
5-tray set**, and its cross-instrument cohort (`external_domain.py`, PMC10175501) is wired but **data-pending**.
This is a real reproducibility gap and it motivates improvement #2 (make multi-seed affordable).

---

## 5. What Tomato already does better (do not "add" these — they exist)

The suggestion lenses proposed several of the papers' famous mechanisms; the adversarial pass found them
**already present, often in a stronger form**. Recording them so nobody rebuilds them:

- **Island evolutionary search** — already the core (`evolve.py`: 4 islands × 12 pop × 8 gen, ring migration every
  3 gens). Tomato *is* the FunSearch topology; it does not need LLM-FE's buffer bolted on.
- **Scored-parent few-shot conditioning** — `llm_operator.py:191-196` already shows the LLM the current best
  programs with their transfer scores and says "Improve on them."
- **Anti-rediscovery instruction in the prompt** — `_known_context` already lists all 30 known indices as an
  avoid-list and says "prefer STRUCTURALLY RICH forms over plain 2-band ratios" (`llm_operator.py:167-190`).
- **Worst-case-over-clients selection** — `anchors.consistent_features` (`anchors.py:30-51`) already keeps a
  feature only if its AUC-sign agrees across training trays (default *unanimous*, stricter than a "worst-tray"
  aggregation), wired into gate Stage 5.
- **A hardened execution sandbox** — `agent/sandbox.py` (subprocess + wall-clock timeout, import allow-list,
  dunder ban, module-qualified I/O denial, base64-not-pickle transport, child re-gating) is **strictly stronger**
  than CAAFE's in-process AST whitelist (escapable via `df.apply(lambda …)`, no resource cap) and LLM-FE's
  raw in-process `exec` with the timeout commented out. Tomato's problem is the opposite of the papers': its jail
  is too good to be sitting *unwired*.
- **A machine-checked leakage invariant** — `contracts.RowIndependent` catches the `return y` featurizer that
  passes every check CAAFE and LLM-FE have. Neither paper has any row-independence gate.
- **Deterministic offline development** — the `MockOperator` runs the entire evolutionary search 0-API and
  reproducibly; both external repos rely on live API calls in infinite silent-retry loops.
- **Physics/context in the prompt** — Tomato already injects chromophore-band physics, a train-only
  discriminability profile (`spectral_summary`), and class-mean curves (`class_mean_curves`), and retrieves domain
  literature (SDAAP TF-IDF over ~4461 papers). It **never serializes raw data rows**, unlike LLM-FE (10 rows) and
  CAAFE (up to 10 values/column, *including ~10 target values* — a context-level leak).

---

## 6. What NOT to copy — five plausible transplants that are dead on this data

These are the highest-value part of this document: each is an "obvious" idea that the adversarial pass killed with
a specific citation. Skipping them saves real budget.

1. **Gate-verdict feedback into the prompt (CAAFE's core accept/reject loop).** *This was the single most obvious
   transplant* — feed the cheap novelty/grounding/inversion verdicts back into the next `propose()` so the model
   stops re-proposing rediscoveries. **Refuted by R80:** removing rediscoveries from the LLM feature set changed
   cold accuracy by 0.002 (0.618 vs 0.616), and the base live run already has **0 rediscoveries among survivors and
   0 fallback**. Grounding is already a *hard fitness gate* (`evolve.py:67`); per-tray inversion is already what the
   fitness penalizes; parents already carry transfer scores. R81 shows the LLM re-derives known features because the
   disease signal is *finite and already captured by known indices*, not for lack of a reject signal. Steering it
   away from rediscoveries steers it away from PRI — the one universal transfer anchor. Only worth reconsidering on
   the **pending external cross-instrument cohort**, where "novel beats known" has not yet been falsified.

2. **Worst-tray / OOD-native fitness (min or gap-penalized aggregation).** Worst-case-over-clients selection
   *already is* the project signal (`anchors.consistent_features`, unanimous — stronger than "worst-of-4"). The wall
   is objective-invariant (R21/R22/R56/R58). Worst-of-{Tray3,4,5} cannot predict held-Tray1 because Tray1 is a
   *discrete concept inversion*, not the tail of normal-tray spread (R60). And the band-drop-in-loop variant has a
   **leakage trap** (`degrade.mask_contiguous_bands` mean-imputes with a cross-row train mean, the same class as the
   documented `clip_saturation` leak, R68b). At most a 0-API *confirmatory* probe that the promoted-novel count
   collapses as the aggregator hardens — a second derivation of `survival_rate.json`, not a needle-mover.

3. **Mock-explores → LLM-refines cascade.** The premise ("the LLM restates opaque mock composites as readable
   forms") is false: mock survivors are **already symbolic, grounded DSL indices** in the same language the LLM
   emits. Worse, "simplify to interpret" *fights the gate* — a simplified 2-band form is auto-flagged `family` and
   demoted. And the LLM is representation-bound (live ceiling 0.697 < mock floor 0.84), so refine can only
   match-or-lose. At most a one-shot natural-language *caption* on the already-promoted features, clearly labeled,
   not a search step.

4. **Warm-start an island from the transfer-safe anchors (FunSearch seed program).** Under the *single-feature*
   fitness the anchors are a **fitness attractor, not a launchpad** — they maximize `nested_cv_auc`, so a seeded
   island collapses onto the anchor and its twins. Offspring can't occupy the claimed sweet spot: ~70% of anchor
   mutations stay simple ratios (auto-flagged `family`), and the composites that escape move off the anchor's
   transfer profile. Only coherent as a *sub-component* of #1 (anchors as a fixed reference base for a
   complementarity score), never as competing population members.

5. **Per-client "convergence vote" federation (promote features multiple trays independently rediscover).**
   **Degenerate as written:** `evolve()` on a single client = a single group, so `nested_cv_auc` has no held-out
   group and returns 0.5 for *every* program — the per-client "search" becomes a pure RNG walk over the fixed band
   pool, independent of the client's spectra, and with a shared seed every client emits the identical population
   ("consensus" = 100%, data-independent). A direction-*blind* vote would systematically promote the Tray1
   inverters (they discriminate in-distribution at every tray). Direction-*aware* cross-client agreement already
   exists (`anchors.consistent_features`, unanimous — its docstring explicitly handles the n=3-4-tray inverter case
   this vote gets wrong).

---

## 7. Recommended improvements (adversarially verified)

Each carries the verifier's verdict and the **sharpest surviving version** (often smaller than first proposed).
All respect the hard constraints: leakage invariant, mock-first development (for determinism, not cost — there is no dollar cap), interpretability-as-product, ⚠️ **REVERTED 2026-07-28 — the cap is REAL.** The API returns `budget_exceeded: Current cost 125.40, Max budget 25.0`. The 2026-07-27 retraction below was wrong; see CLAUDE.md constraint 2 and R107.
cross-tray focus (in-distribution accuracy is saturated and *not* a goal), Python 3.9 / no heavyweight deps.

### 7.1 — P1 — Complementarity-aware transfer fitness *(adapt; source: both papers)*

**The gap.** Fitness is strictly univariate (§4.2). Both papers score a candidate inside the model that consumes
it; Tomato never measures what a feature *adds* to the set.

**Sharpest version (staged, so the L-effort is gated by a cheap check):**
1. **First**, build `stats.marginal_transfer_auc(col, base_cols, y, groups)` — the exact leave-one-group-out loop of
   `nested_cv_auc` (`stats.py:154-166`) but fitting a small fixed-C L2 logistic on `np.hstack([base_cols, col])`,
   returning `mean(AUC_with) − mean(AUC_base_alone)`. Run it **0-API as a diagnostic** over the *already-discovered*
   gate-passing novels vs a **1–3 anchor base** (PRI = `NormDiff(531,570)`, `nir_ratio_930_860` = `Ratio(930,860)`;
   `catalogue.py:50,58`). If some novels carry positive marginal cold-LOTO AUC over the base but were truncated by
   the univariate `top_k` before the downstream L1 saw them → the rewire is justified. If none do → **you have a
   fair null for free** and stop.
2. **Only then** wire it into `_Evaluator` behind an **OFF-by-default** `DiscoveryConfig` flag (keeps the univariate
   path as the comparable default), cache by `describe()` + base-signature, keep the reported `nested_cv_auc` and the
   5-stage gate unchanged.

**Files:** `stats.py`, `evolve.py`, `catalogue.py`, `run_repr_comparison.py`, `run_hybrid_classification.py`.
**Effort:** S (diagnostic) → M (full rewire). **Leakage-safe** (both base and candidate columns are
row-independent; the multivariate fit is at fitness time within training trays, exactly as `nested_cv_auc` already
does). **0-API.**

**Honest impact.** The realistic *accuracy* upside is small — the mean wash is dragged by the inverted Tray1 (0.40,
expected) and near-ceiling Tray4 (0.93), which no fitness change can move, and an L1 selector on `known ∪ novel`
already captures complementarity at evaluation (hybrid already beats known-only on Tray3, 0.811 vs 0.784). **The
real value is methodological:** it closes the univariate-fitness confound that LLM-FE (XGBoost-in-loop) and CAAFE
(`ΔROC+ΔACC`) both avoid, making a null a *fair* test of Thesis B. Frame the writeup as that, **not** as a bid to
beat the 0.738 bar, and report per-tray.

### 7.2 — P1 — Discovery run-ledger + 0-API re-gate *(adapt; source: both papers)*

**The gap.** The live LLM discovery path persists **only the final top-15** — `LLMOperator._call`
(`llm_operator.py:200-211`) calls `llm.complete` and immediately parses, storing nothing. So re-running the gate
with a tweaked α, or re-scoring under the new complementarity fitness (#1), **re-spends the whole live-LLM run** (wall-clock and rate-limit headroom — there is no dollar cap, corrected 2026-07-27); ⚠️ **REVERTED 2026-07-28 — the cap is REAL.** The API returns `budget_exceeded: Current cost 125.40, Max budget 25.0`. The 2026-07-27 retraction below was wrong; see CLAUDE.md constraint 2 and R107.
multi-seed error bars — the most-cited weakness of the current single-seed results — are unaffordable; a crash
loses everything. This is also a concrete **`CLAUDE.md` rule-4 gap** (prompts must be persisted). The codegen arm
already proves the pattern in-repo (atomic content-addressed cache, `codegen.py:117-143`), just on the wrong path.

**Sharpest version (the adversarial pass shrank this substantially — drop the "prompt cache for multi-seed"
framing, which is *counterproductive*: at temp 0.8 multi-seed error bars exist to capture API variance, and a
content cache replaying stored replies eliminates exactly that variance; cross-seed prompts also differ because
parents diverge, so cache hit-rate is ~2/8 anyway):**
1. A **run ledger** (`discovery/ledger.py`) persisting, per LLM call: full prompt + raw reply + parsed programs +
   the grammar-fallback programs' `describe()` strings, as JSONL to `00_eda/discovery_cache/`.
2. A **0-API `scripts/regate_from_ledger.py`** that rebuilds columns row-independently and re-runs
   `NoveltyGate.evaluate` offline, emitting the same `discovery_llm_*.json` shape. The gate is *already* pure-numpy
   0-API (`gate.py:177-203`), so this is the genuine enabler.
3. **Cheapest sufficient variant:** since `Program.describe()` is fully invertible, have `evolve()` dump *all*
   evaluated programs (`ev.programs`, `evolve.py:59`) as DSL into the existing output, add a ~40-line
   `describe → Program` parser, and re-gate from that — no cache, no raw-reply ledger. S-M effort, captures most of
   the value.

**Files:** `discovery/ledger.py` (new), `regate_from_ledger.py` (new), `llm_operator.py`, `run_discovery_llm.py`.
**Effort:** S→M. **Impact:** instrumental, not a needle-mover on its own — but it is the **enabler** for #1 and #7
(re-score old paid runs for free) and fixes the single credibility weakness (single-seed) undermining every current
discovery/repr/hybrid number. Add the `RESULTS_LOG` R-section + a test that a ledger round-trips to identical gate
verdicts.

### 7.3 — P2 — Algebraic simplification before rediscovery canonicalization *(adapt; source: novel)*

**The gap (verified firing in practice).** `Combine` has **no `to_spec` override** — it inherits the base
`to_spec → None` (`program.py:48-49`; `Combine` at `:147-170` defines column/bands/complexity/describe but not
`to_spec`). So the rediscovery screen's *structural* tier never sees a composite, and a composite that is
*algebraically* a simple index in disguise escapes as "novel." Real example from `00_eda/discovery.json`:
`nd(R930/R700, R700/R930)` — a normalized-difference of a ratio and its own reciprocal, i.e. a monotone
reparameterization of the single ratio `R930/R700` — is flagged novel. Wrap GRR (`R573/R696`, correctly caught
today because its *ratio* spec fires `structural_family`) as a `Combine` and it would escape.

**Sharpest version (scoped from the actual output, not textbook rules):**
- Add `Program.canonical_spec()` implementing only **provably-exact, positivity-safe collapses** derived from
  `discovery.json`: ratio-of-ratios sharing a band (`Combine('ratio', Ratio(a,b), Ratio(c,b)) → Ratio(a,c)`) and
  reciprocal-pairs (`nd(Ratio(a,b), Ratio(b,a))` canonicalizes to `Ratio(a,b)`'s spec).
- **Guard on leaf positivity** — `Combine('ratio')` uses `a/(abs(b)+EPS)` (`program.py:158`) which only matches
  `Ratio`'s `a/(b+EPS)` for positive operands, so *only* collapse when every leaf is a plain `Ratio` over raw
  reflectance bands (never `Curvature`/`Continuum`/`NormDiff`, which can go negative).
- Pure **spec rewrite**: change `evolve.py:121` `spec=p.to_spec()` → `spec=p.canonical_spec()`; leave `to_column`
  (fitness, row-independence) untouched. Drop the degenerate `diff(X,X)→0` / `nd(identical)→const` rules — those
  columns are already filtered by `evolve.py:71`/`:118` and gate Stage 1.

**The experiment IS the deliverable:** add ~4 planted collapsible composites to `run_gate_acceptance.py`'s KNOWN
set, show current fp > 0 (escaping as novel) → post-fix fp = 0, logged with TP/FP/TN/FN.
**Files:** `program.py`, `canonicalize.py`, `evolve.py`, `tests/`, `run_gate_acceptance.py`. **Effort:** S→M.
**Impact:** an interpretability/novelty-*rigor* gain — it strengthens the "these are genuinely new indices" claim
that is Tomato's key differentiator from LLM-FE/CAAFE (which would re-derive NDVI). Cleanly separate it from the
genuinely-unfixable statistical-noise boundary already documented at `canonicalize.py:169-178`.

### 7.4 — P2 — Complexity reporting *(adapt; source: LLM-FE)*

**The gap.** `Program.complexity()` is fully defined (`program.py:54,120,140,166-167`) but **called nowhere**. The
search is biased toward complexity (mock `rich_bias=0.65`; gate auto-flags simple ratios), so every promoted
feature is a rich composite, yet the pipeline never surfaces *how* complex. Interpretability is the product.

**Sharpest version (the adversarial pass killed the sort-key surgery — a default tie-break is inert because
`nested_cv_auc` almost never ties exactly, and any `parsimony > 0` penalty applied in-loop corrupts parent
selection and starves the rich-composite discovery the gate exists to produce). Keep ONLY the reporting half:**
- Add `complexity` to the `Discovered` dataclass (`evolve.py:39-46`) via `d.program.complexity()` — **change no sort
  key**.
- Emit it in the row dicts of `run_discovery.py` / `run_discovery_llm.py`, printed next to the gate category, so the
  writeup can state e.g. "promoted novels span complexity 3–7; the simplest transfer-surviving novel is
  `diff(R570/R531, R940/R531)` at complexity 3."

**Files:** `evolve.py`, `run_discovery*.py`. **Effort:** S (~2 lines/driver). **Impact:** makes the "few named
rules vs 300 weights" interpretability claim concrete, zero risk to the search or the headline number. (If a
genuine parsimony *ablation* is ever wanted, scope it as a separate experiment applying the penalty **only** at the
final sort `evolve.py:122`, mock-first, verifying `n_promoted` doesn't collapse — cost it as M.)

### 7.5 — P2 — Deterministic physics provenance *(adapt; source: CAAFE)*

**The idea.** CAAFE ships a per-feature `# Usefulness:` rationale — but it is *unverified free text* (its own
acknowledged weakness). Tomato can do strictly better because it already machine-computes the physics.

**Sharpest version (the adversarial pass found the machine-check mostly *already exists* — gate Stage 2 computes
every band's `{band → chromophore}` label via `cat.band_grounding` and `GateReport.to_dict` already emits it,
`gate.py:82-93,140-150`; `run_discovery_llm.py:50-52` just **discards** it, keeping only the `grounded` bool):**
1. In `run_discovery_llm.py`, persist `r.to_dict()`'s grounding map per feature — every promoted feature carries
   its `{band → chromophore}` provenance. Zero LLM calls, deterministic, works in the mock AND CI, grounded by
   construction.
2. Render a **deterministic template one-liner** from `describe()` + that map, e.g.
   `"depth(730;680,770): continuum depth at 730 nm between chlorophyll_red_well and red_edge shoulders."` This is the
   machine-checkable audit line CAAFE's `# Usefulness` wants, without the brittleness.
3. **Only if** a mechanistic causal hypothesis is still wanted, add an *optional, report-only* LLM `why` via a
   side-channel dict keyed by `describe()` (never a field on the frozen `Program`) — but first fix the label
   taxonomy (`band_grounding(940)` = `nir_scatter_dip`, not water, so a naive `why_grounded` check on "the 940 nm
   water dip" would wrongly fail), and gate the extra prompt line behind a flag to protect rate-limit headroom (not a dollar cap — that was false, corrected 2026-07-27) and the ⚠️ **REVERTED 2026-07-28 — the cap is REAL.** The API returns `budget_exceeded: Current cost 125.40, Max budget 25.0`. The 2026-07-27 retraction below was wrong; see CLAUDE.md constraint 2 and R107.
   JSON-batch parse.

**Files:** `run_discovery_llm.py` (+ optional `llm_operator.py`, `gate.py`). **Effort:** S (deterministic half).
**Impact:** every promoted feature ships a physics-cross-checked provenance line — serves the interpretability
pillar and paper figures directly. (Report-only: it must never influence promotion, or the LLM learns to write
grounding-flavored prose to game the gate.)

### 7.6 — P2 — Context-blinding ablation *(adapt; source: CAAFE)*

**The idea.** CAAFE's most incisive experiment is Semantic Blinding (hide names+description → GPT-4 gain collapses
0.822 → 0.800). Tomato asserts the mirror-image **Thesis B** ("the LLM is representation-bound; its value is
interpretation + transfer-safe selection, not accuracy") but has **never run the controlled ablation** that would
nail it. The `physics` and `avoid_names` knobs are *already* constructor args (`llm_operator.py:154`; only
`run_milk_discovery` ever swaps them) — `run_repr_comparison` varies only the orthogonal *data* block.

**Sharpest version (the adversarial pass found the naive design confounded — post-gate survivor metrics are
*floored* by `require_grounded` + `fitness = transfer`, so grounding ≈ 1.0 and transfer stays high in every cell
regardless of blinding). Fix the measurement:**
- Make the **primary signal the LLM's raw *proposal* distribution before selection**: grounding-rate and
  rediscovery-rate of the *parsed proposals*, plus `operator.stats` topup fraction (higher topup under blinding =
  the prompt *was* load-bearing). Set `require_grounded=False` for the ablation (as `run_milk_discovery` already
  does) so the LLM's own grounding tendency shows through instead of being culled.
- Add a **task-string-blind** level too (`llm_operator.py:152-153` still names *Xanthomonas perforans* in every
  cell) — label the whole thing **"context-detail blinding," not "semantic blinding."**
- **Pin `data_mode=None`** for all cells (else the discriminability profile hands over the discriminative bands and
  swamps the physics-text effect).
- Make **multiseed (≥5) mandatory** → hard dependency on the ledger (#2), else n=15 single-seed is uninterpretable.

**Files:** `llm_operator.py` (knobs exist — code effort S), `scripts/run_semantic_blinding.py` (new), `RESULTS_LOG`.
**Effort:** S→M. **Impact:** produces the publishable for/against-Thesis-B evidence the central claim currently
lacks — the CAAFE-style mechanism-of-value ablation, run on the transfer axis Tomato uniquely owns. **Do this after
#2** (needs free multi-seed).

### 7.7 — P2 — Evidence-based avoid-list from SDAAP *(adapt; source: novel)*

**The idea.** The discovery prompt never sees the SDAAP literature engine's output (they run as separate
experiments). `docs/11:57` recommends coupling them.

**Sharpest version (the adversarial pass killed the "scaffold" half — re-listing literature index *forms* invites
rediscoveries and anchors the generator on generic vegetation-index priors that R42/R30/R40 show the LLM
ignores/anti-selects; and under cold-LOTO holding Tray1, the gate sees CTR2/NDRE as consistent on 3/4/5 and would
offer the very inverters R27 warned about). Keep ONLY a monotone AVOID augmentation:**
- Take the transfer gate's **INVERTED** verdicts from `bootstrap.gate_and_template`'s report (`bootstrap.py:150-156`)
  run over the cached `sdaap_rag.json` + current federation, and append any gate-flagged inverters **not already
  catalogued** to the existing `avoid_names` string (`llm_operator.py:159,183`). It can only *expand* the avoid-list,
  never add a menu to copy.

**Files:** `llm_operator.py`, `run_discovery_llm.py`, `sdaap/bootstrap.py`. **Effort:** S. **0-API** (cache + mock +
pure-numpy gate). **Impact:** interpretability/provenance (citable literature lineage; encodes the R60/R27 finding
into the generator) — **frame it as that, not a cold-transfer accuracy play** (that lever is already negative).
Gate it on a 0-API pre-check: run discovery with vs without the augmented avoid-list on the mock; spend live budget
only if the discovered *set* measurably changes. **If you actually want to move the needle**, do `docs/11`'s real
recommendation instead — merge SDAAP-computed indices + novel features into **one candidate pool** for a soft
L1/transfer-gated *selector* (`bootstrap.build_feature_plan` + `rulefit`), which is where R38's gate-essential
(+0.078) evidence lives.

---

## 8. Suggested sequencing

1. **#2 (ledger + 0-API re-gate) first** — it is the enabler. Once old paid runs can be re-scored for free, #1 and
   #7 become cheap, and every single-seed number can go multi-seed.
2. **#1 diagnostic (S)** — the 0-API marginal-transfer-AUC probe over already-discovered novels. It either justifies
   the full fitness rewire or hands you a fair Thesis-B null for free.
3. **#11, #5, #6 in parallel** — all 0-API, low-risk, independent; they harden the novelty claim and the
   interpretability deliverable (the paper's actual contribution) without touching the search.
4. **#7 (blinding) after #2** — needs free multi-seed to be publishable.
5. **#8** — smallest of all; do it whenever, framed as provenance not accuracy.

Everything above respects the constraint spine: none chases in-distribution accuracy (saturated), none violates the
row-independence invariant, none multiplies live LLM calls without a mock-first/caching story, and each appends an
R-section + Run Log row with prompts and TP/FP/TN/FN per the results discipline.

---

## 9. Cross-references

- The engine under review: [`05_AGENT_PACKAGE.md`](05_AGENT_PACKAGE.md) (contracts/sandbox/codegen/registry),
  `tomato_fl/discovery/` (evolve/gate/canonicalize/stats/program/llm_operator/mock_operator).
- The pivot this feeds: [`11_PIVOT_HYBRID_PIPELINE.md`](11_PIVOT_HYBRID_PIPELINE.md).
- The findings that constrain every suggestion: [`09_FINDINGS_AND_DECISIONS.md`](09_FINDINGS_AND_DECISIONS.md),
  [`00_eda/RESULTS_LOG.md`](../00_eda/RESULTS_LOG.md) (R69–R83 = the discovery/gate/repr narrative).
- Hard constraints: [`10_LANDMINES_AND_CONSTRAINTS.md`](10_LANDMINES_AND_CONSTRAINTS.md).
