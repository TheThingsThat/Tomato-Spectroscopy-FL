# TODO — Claims Hardening Program

**Mission.** Make two paper claims defensible. Work top-to-bottom; the order encodes real
dependencies.

- **Claim A** — *An LLM emitting labels in-context from numeric spectral features never matched a
  classical head on the same values, at either protocol, on either modality. Under distribution
  shift it collapses to the majority class rather than degrading gracefully.*
- **Claim B** — *LLM-proposed band-math features are competitive with standard chemometric
  representations at substantially lower dimensionality and with physical interpretability. They do
  not beat classical construction on accuracy, and the advantage is modality-dependent.*

Claim A drops any "weak-signal" scope (weak signal is perfectly confounded with distribution shift
in this evidence base). Claim B is **not** an accuracy-win claim — it is parity + parsimony +
interpretability.

**Target: a 5-page paper.** Every result must earn its space. Prefer one strong figure and one
strong table per claim over exhaustive dumps.

---

## Before you start

Read `CLAUDE.md`, then `docs/10_LANDMINES_AND_CONSTRAINTS.md`. Non-negotiables that will bite:

| Rule | Detail |
|---|---|
| **Interpreter** | `.venv/bin/python` (3.14). Docstrings saying `.venv-nvflare/Scripts/python.exe` are stale — that Windows venv does not exist. |
| **Data is READ-ONLY** | `/Users/timtian/Desktop/Projects/Data`. Never write there. Never hardcode it — import from `tomato_fl/paths.py`. |
| **Both datasets share one folder** | Tomato globs must be `Tray*.csv`, never `*.csv`. |
| **Leakage invariant** | Featurizers must be row-independent; anything with fitted state (MSC, PCA) fits on **train rows only, per fold**. |
| **RESULTS_LOG is authoritative** | Every experiment gets an R-number **and** a §9 Run Log row. |
| **cold-LOTO Tray1 near chance is EXPECTED** | Feature-subset inversion. Do not "fix" it. |
| **⚠️ BUDGET CAP IS REAL AND EXCEEDED** | The API returns `budget_exceeded: Current cost 125.40, Max budget 25.0` — live calls are REJECTED (**R107**). A 2026-07-27 note here claimed the cap was false; that was wrong. **Read the BODY of any HTTP 400** — six were misread as proxy flakiness across a whole session. Default to the mock. |
| **`LUMIR-repro/` is unlicensed** | Absent on this machine. Never vendor, copy, or depend on it. |

### Baseline that must never regress

```bash
.venv/bin/python -m pytest -q
```
→ **493 passed, 1 skipped** (start 392/1; +14 P0.2, +11 P0.3, +14 P0.4, +45 B1, +6 A1/A2, +6 B3, +5 empty-completion guard).
Runtime is now ~2.5 min (pairwise_brute at 1890 features is the long pole in test_reps.py). The 1 skip is
the LUMIR-repro cache test; that is correct. **This count grows as tasks add tests** — the gate is
"no pre-existing test regressed," not a fixed number. Update this line whenever you add tests, and
record the new count in `00_eda/CLAIMS_PROGRAM_STATE.md`.

```bash
.venv/bin/python -c "from tomato_fl.domain import TomatoSpectraDomain; from tomato_fl.evaluation import fedavg_logistic_cold_transfer; print(fedavg_logistic_cold_transfer(TomatoSpectraDomain()))"
```
→ **Tray1 0.292 / Tray3 0.919 / Tray4 0.912 / Tray5 0.828 / MEAN 0.738**, exactly. This is the
numeric-integrity canary. If it moves, stop and diagnose before doing anything else.

### Progress protocol (for the goal loop)

Maintain `00_eda/CLAIMS_PROGRAM_STATE.md`. After each task append one line:
`<TASK-ID> | DONE|BLOCKED|PARTIAL | <commit sha> | <one-line result or blocker>`.
Read it first on every loop iteration to find the next unstarted task. Commit after each task with
the task ID in the message. **Never mark DONE without meeting the stated Definition of Done.**

---

# PHASE 0 — Blockers

Nothing downstream is trustworthy until all four land.

---

## P0.1 — Finish the macOS migration (5 files still hold Windows paths)

**Priority: highest. Blocks every milk task in both tracks.**

Commit `b31f8a3` migrated only backslash literals (`C:\`). These use **forward slashes** and were
missed. Verify the breakage first:

```bash
.venv/bin/python -c "from research_loop.sweep import load_task; load_task('milk')"
```
→ currently `FileNotFoundError`.

**Fix** — replace the literal with `from tomato_fl.paths import MILK_CSV` in:

| File | Line |
|---|---|
| `research_loop/sweep.py` | 30 |
| `research_loop/exp_003_milk_llm.py` | 35 |
| `scripts/run_milk_mastitis.py` | 22 |
| `scripts/run_milk_discovery.py` | 37 |
| `scripts/regate_from_ledger.py` | 38 (milk branch) |

Then re-audit with a **corrected pattern** that catches both separators:
```bash
grep -rnE 'C:[\\/]' --include='*.py' .
```
Expected survivors, all intentional — do not change them: `tests/test_codegen.py:19`
(LUMIR-repro clone cache, correctly `skipif`-guarded), two provenance docstrings in
`tomato_fl/__init__.py:9` and `tomato_fl/black_box_llm.py:9`, and dead scratch paths in
`research_loop/experiments/exp_03[67]*/` (spent one-off drivers — leave, but note in the commit).

**Definition of Done**
- `load_task('milk')` returns shape `(1224, …)`; `load_task('tomato')` unchanged at `(469, 300)`.
- Corrected grep shows only the intentional survivors.
- Test baseline holds.

---

## P0.2 — Fix the ICL parser: it corrupts, it does not merely fail

**Priority: highest. Until this lands, no LLM-classifier number is interpretable.**

`research_loop/llm_classifier.py:26`:
```python
r'Q?(\d+)\s*[:=]\s*([01](?:\.\d+)?|0?\.\d+)'
```
`Q?` is **optional**, so it matches any `<digits><:|=><number>` anywhere in the reply:
```
input : "Q0: f1=-0.53, f2=0.91, f3=0.20 -> 0.8"
output: {2: 0.91, 3: 0.2}      # feature values become probabilities for the WRONG questions
                               # Q0's real answer, 0.8, is discarded
```
Reasoning models (`gpt-oss-120b`) restate rows constantly. Unmatched indices fall back to `0.5`
(`:72-74`), which scores as class 0. **Milk `cold_acc 0.7578 / cold_auc 0.5291` is the exact
arithmetic signature of mass fallback on a 20%-positive target** — the headline Claim-A number may
be measuring this bug.

**Steps**
1. Require the `Q` prefix; anchor to line starts. Use the currently-unused `n` argument to drop
   out-of-range indices (`Q99` when 16 were asked).
2. Count parses. Add to the returned dict at `:82`: `parse_rate`, `n_fallback`, `n_asked`, and
   `raw_replies` (truncate each to ~400 chars). `exp_006` writes the dict verbatim into
   `metrics_<task>.json`, so **no driver change is needed** for these to land in the artifact.
3. Distinguish an API failure from a parse failure — the bare `except Exception: txt = ""` at
   `:68-71` currently conflates them. Record which occurred.

**Definition of Done**
- New unit test passes: `_parse_probs("Q0: f1=-0.53, f2=0.91 -> 0.8", 1) == {0: 0.8}`.
  (It currently returns `{2: 0.91}` — write the test first and watch it fail.)
- A re-run of any LLM cell writes a non-null `parse_rate`.
- Test baseline holds.

---

## P0.3 — Pin and version the feature bank (explains the 0.719 vs 0.578 contradiction)

`reconstruct_bank` (`research_loop/exp_006_classifiers_on_llm_feats.py:27`) reads **mutable**
artifacts, so the same code produced two different banks:

| Run | Tomato bank | Tomato ICL | Milk bank | Milk ICL |
|---|---|---|---|---|
| earlier pilot | **90** | acc 0.719 / auc 0.769 — **rank 1 of 9** | 87 | 0.766 / 0.574 |
| paper run | **476** | acc 0.578 / auc 0.587 — **last** | 89 | 0.758 / 0.529 |

Cause: `programs_from_ledger` returns the **union of every `describe()` in the ledger**, including
LLM over-emission (`parsed>n`) and unevaluated last-generation offspring (its own docstring at
`tomato_fl/discovery/ledger.py:196-201` warns of this) — 479 → 476 after filtering. The gated bank
was 90. Milk 87→89 because a later `exp_003` run overwrote `metrics.json`.

Why it flips the ICL result specifically: `llm_icl_cold:52` takes the **top-10 by train AUC** from
whatever bank it is handed. A 476-column union has far more chances to top-rank a spurious
high-train-AUC column that does not transfer. Classical heads move ~3pp (all columns +
regularization); the ICL head moves **14pp** because those 10 columns are its entire input.

**Steps**
1. Snapshot the exact program list (and a content hash) into every artifact that uses a bank.
2. Provide both banks explicitly as named variants — `bank=gated90` and `bank=union476` — rather
   than depending on whatever is on disk.
3. Note `evaluated_programs_from_records` (`ledger.py:211`) returns **0** on the current tomato
   ledger (all records are `kind="call"`/`run_meta`), so it cannot reproduce the 90 today. Recover
   the gated set from `exp_005_tomato_bandmath_llm/metrics.json` (`n_llm_features: 90`) or
   regenerate and record how.

**Definition of Done**
- Every bank-consuming artifact records bank name, size, and hash.
- Both banks reconstruct deterministically and reproducibly from committed inputs.

---

## P0.4 — Stop artifact clobbering (10 artifacts at risk)

Output tags are built from **model + data_mode only** — no seed, no variant. **R78 already
destroyed R76's artifact**: `00_eda/discovery_llm_gpt-oss-120b.json` on disk is R78's BST run (top
fitness 0.697), and R76's (top 0.808) exists only as prose in `RESULTS_LOG.md:467`. The multiseed
work in A1/B5 will destroy more.

**Steps**
1. Append `_s%d` (seed) and a variant token to the tag, plus an optional `--out`, at:
   `scripts/run_discovery_llm.py:79` · `scripts/run_repr_comparison.py:140` ·
   `scripts/run_hybrid_classification.py:105` · `scripts/run_bspline_integration.py:111`.
   The pattern already exists at `scripts/run_milk_discovery.py:176`.
2. Adopt `atomic_write` (`scripts/run_feature_source_ab.py:356`, imported from
   `run_showwork_eval`) — no discovery script uses it, so a crashed re-run truncates the prior
   artifact.
3. Record `seed` and `data_mode` **inside** the JSON (`run_discovery_llm.py:74-78` records neither),
   so a collided file can be identified after the fact.
4. `scripts/run_semantic_blinding.py:74-75` **`os.remove`s the ledger** before writing — guard it.

**At risk today:** `discovery_llm_gpt-oss-120b{,_curves}.json`, `repr_comparison_{nogate,curves}.json`,
`hybrid_classification{,_gpt-oss-120b}.json`, `bspline_integration.json`,
`gate_acceptance.json`, `survival_rate.json`, `marginal_transfer.json`,
`00_eda/discovery_cache/blind_*.jsonl`.

**Definition of Done**
- Two runs differing only in seed produce two files.
- A killed run leaves the prior artifact intact.
- Back up the at-risk artifacts to `00_eda/_prefix_backup/` before any re-run task begins.

---

# PHASE 1 — Claim B: the representation panel

Mostly 0-API and the highest-value work. `exp_020`'s harness already exists.

---

## B1 — Build the full representation panel

**The core deliverable. 0-API.**

Harness:
```bash
.venv/bin/python research_loop/exp_020_model_benchmark.py <task> <rep> all 5
```
All representations resolve through **one function**: `_base_set()` at `research_loop/sweep.py:142`.
Today it supports `raw`, `bspline`, `dsl_bank`, `smooth`, `gsmooth`, `known`, `wavelet`, plus `+`
concatenation. **Only 4 have ever been benchmarked.**

**Free arms — already implemented, never run:** `known` (the hand-built expert index bank) and
`wavelet`. Run these first; they cost nothing but a CPU cycle.

**New arms — lift existing in-repo code, do not write from scratch:**

| Rep | Lift from |
|---|---|
| `snv` | `research_loop/exp_011_tomato_preprocessing.py:42`, `exp_025_perfold_msc.py:26` |
| `msc` | `research_loop/exp_012_tomato_combo.py:44` (`msc_fit`/`msc_apply`) |
| `sg1`, `sg2` | `exp_011:63` — `savgol_filter(..., deriv=1|2, axis=1)` |
| `contrem` | `exp_012` view_builder continuum removal |
| `pca` | sklearn, per-fold |
| `pairwise_brute` | `tomato_fl/pairwise_features.py` — verified **exactly 1890** specs at `step=18` |

**LANDMINE — leakage.** MSC and PCA have fitted state. They must fit on **train rows only, per
fold**. `exp_025_perfold_msc.py` is the reference pattern; follow it. SNV and SG derivatives are
row-independent and safe. Getting this wrong silently breaks the project's core invariant.

**Grid:** {all reps} × {milk, tomato} × 23 heads × 5 seeds, both protocols (cold-LOTO + in-fed).

**Definition of Done**
- Every new rep is row-independent or fold-local, with a test mirroring the existing
  `RowIndependent` contract checks.
- Each new rep reproduces its published number where one exists (`bspline`, `raw`, `dsl_bank`
  against the `exp_020` artifacts) **before** any new rep is believed.
- Results committed as JSON with `n_features` populated per rep.

---

## B2 — Report the Pareto frontier (accuracy vs feature count)

The claim is parity *at lower dimensionality*, so dimensionality is an axis, not a footnote.
`n_features` is already in the artifact schema.

**Anchor datapoint (verified):** milk cold — LLM **0.6970 @ 89 features** vs `dsl_bank`
**0.6977 @ 576**. Statistically identical at 6.5× fewer features.

Produce **one** figure: accuracy/AUC vs feature count, both modalities, all reps, Pareto front
marked. This is the paper's Claim-B figure — budget it as such against the 5-page limit.

**Definition of Done** — figure generated from committed JSON, regenerable by one command.

---

## B3 — Dimensionality-matched control **(decisive — do not skip)**

89 features vs 10 is not apples-to-apples, and **your own paper already concedes this**:
`paper/sections/01_introduction.tex:38` says the milk edge "is dimensionality and an evaluation
artifact rather than representation." Settle it empirically or Claim B does not survive review.

**Steps**
1. **k-matched arm:** truncate every rep to the same k (top-k by **train-only** AUC), re-run.
2. **Budget-matched brute force:** `pairwise_brute` restricted to the same k. Brute force beat the
   LLM in R41/R43 and has **never** been entered into the discovery→classification comparison —
   its absence is the most likely reviewer objection.

**Integration seams** (~25–40 lines of new code):
- `scripts/run_hybrid_classification.py:93` — arms dict literal; `K = Mn.shape[1]` in scope.
  **Cleanest.**
- `scripts/run_repr_comparison.py:112` (in-fed) and `:124` (per cold fold) — immediately after
  `discover_programs`, where `K` is in scope. Match **per-fold**: the novel count varies (13 in one
  run, 5 in another).

**LANDMINE.** `rank_by_auc` (`tomato_fl/pairwise_features.py:157`) does `np.asarray(train_idx, int)`
— it wants an **integer index array**. The masks in scope are **boolean**; passing one silently
converts `True→1, False→0` and selects rows 0 and 1. Always pass `np.where(mask)[0]`.

**LANDMINE.** `select_consistent` needs `dual_train: Dict[str, (F_client, y_client)]` — construction
shape at `scripts/run_feature_source_ab.py:212`/`:235`.

**Document, don't fix:** `run_feature_source_ab.py:287` loads with `clip_saturation=True` while the
discovery scripts use `False`, so **R41/R43 numbers are not directly comparable to R74–R84**. State
this wherever both are cited.

**Definition of Done** — matched-k results for every rep, both modalities, 5 seeds; an explicit
statement of whether the milk advantage survives dimensionality matching.

---

## B4 — Frame the modality split as the finding

Do not average it away.

| | milk | tomato |
|---|---|---|
| LLM beats B-spline, cold | **13/23** | 9/23 |
| LLM beats B-spline, in-fed | **14/23** | **3/23** |

Mechanism is already on record (R44): LLM/literature features help when the bottleneck is *which
bands* (milk fat chemistry), not when it is concept inversion / curve shape (tomato). State Claim B
as conditional and name the condition.

**Definition of Done** — written up with the condition explicit; no unconditional "LLM features are
good" sentence survives anywhere.

---

## B5 — Multiseed the discovery→classification arc

R77, R79, R80, R81, R82, R83 are **all seed 0** — the entire live arc. R84 is the cautionary case:
a seed-0 win (0.880 > B-spline 0.862) became a 0.869 tie under multiseed, **with seed 1 below
baseline**.

**Seed is not reachable from the CLI** for `scripts/run_discovery_llm.py` (`__main__:122` never
passes it) or `scripts/run_repr_comparison.py` (`:163`) — adding the flag is new code. `seed` **is**
positional for `run_hybrid_classification.py` (arg 2), `regate_from_ledger.py` (arg 3),
`run_bspline_integration.py` (arg 2).

**Requires P0.4 first**, or these runs overwrite each other.

**Honesty note for the write-up:** the LLM is **not seeded** at the API level
(`tomato_fl/black_box_llm.py:114` sends no `seed` field) and discovery runs at `temperature=0.8`.
"Multi-seed" on an LLM arm means repeated sampling, not controlled RNG. Say so.

**Definition of Done** — ≥5 seeds with mean ± SD for every arm in R77/R79–R83; any claim that does
not survive multiseed is retracted in `RESULTS_LOG`.

---

## B6 — Consolidate interpretability as measured evidence

The reframed claim leans on interpretability, so measure it rather than assert it. Assemble one
table from: R35 (correct band citation **11/18**, zero nonsensical — misses are adjacent
co-varying bands or honest silence), R88 (machine-checked `band → chromophore` provenance),
R87 (`Program.complexity()` 3–7 vs 300 opaque weights), plus per-rep feature counts from B1/B2.

**Record the tension honestly:** R42 found the LLM's **explicit** feature ranking *anti-correlated*
with transfer (Spearman **−0.137** vs **+0.287** for logistic weights) while R48 found its
**revealed** preference (PRI) correct — forcing it off PRI cost 0.17 cold accuracy. These are
different capabilities. Do not blur them into "the LLM selects well."

---

## B7 — GRR: ablate or retract

R69's gate **convicts GRR as a rediscovery** — `category="family"`, structurally identical to
`rand_ratio_620_500` (a random ratio), a band-offset twin of the catalogued GI (`R550/R670`,
`tomato_fl/discovery/catalogue.py:20`), nested-CV AUC **0.7086** vs PRI **0.8199** (11th of 45).
**It has never been ablated** — no accuracy number is attributable to it anywhere.

GRR has no first-class object; it is built inline in four places (`scripts/run_gate_acceptance.py:72`,
`tests/test_novelty_gate.py:36,53`, `scripts/run_feature_source_ab.py:59` as `GreenRed` in
`MOCK_LLM_COMPOSITES`, and as `Ratio(573.0, 696.0)` in the grammar).

**Cheapest correct ablation:** add `--drop <names>` to `scripts/run_feature_source_ab.py`, mirroring
the existing `E_expert_ablate` arm (`:174-176`, a hardcoded `LLM_PROPOSED_IN_BANK` list). Run the
`L_llm_fair` arm with and without `GreenRed`. This inherits the full harness for free: per-fold
train-only re-selection, gate on/off, `--seeds 0 1 2 3 4`, cold-LOTO + per-tray + Tray1 breakout,
`effective_rank`, `atomic_write`, `--out`, `--resume`.

**LANDMINE.** Stage-4 BH-FDR runs across the **full candidate set** in one shot
(`tomato_fl/discovery/gate.py:209`), so adding or removing one candidate shifts every other
candidate's `bh_q` and can flip `promoted` — this is exactly R92's confirmed bug A. Do the ±
comparison on the **downstream feature matrix with the gate's candidate set held fixed.**

**Definition of Done** — either a measured GRR ablation delta, or the discovery claim retracted
everywhere (see C1). Do not carry it forward unqualified.

---

## B8 — Semantic-blinding ablation (built, never run live)

`scripts/run_semantic_blinding.py` — the one experiment that isolates **how much of the LLM's
contribution is domain knowledge vs scaffolding**. Ladder: `full` / `physics_blind` / `task_blind` /
`all_blind`. Measures the **pre-selection proposal distribution**: `n_parsed`, `grounding_rate`,
`rediscovery_rate`, `topup_fraction` (higher under blinding ⇒ the prompt was load-bearing).

```bash
PYTHONPATH=. .venv/bin/python scripts/run_semantic_blinding.py gpt-oss-120b 5
```
**~60 live calls** (4 cells × 5 seeds × 3).

**LANDMINE.** Preserve `require_grounded=False` and do **not** set `data_mode` — otherwise the
discriminability profile hands over the bands and swamps the physics-text effect. The harness
deliberately measures proposals, not survivors, because survivor metrics are floored at
grounding ≈ 1.0.

**LANDMINE.** `:74-75` deletes the ledger before writing (see P0.4).

---

## B9 — Recover milk cold transfer (one word)

`00_eda/milk_discovery_central_sdaap_fresh_s{0,1,2}.json` have `cold_mean_leave_one_week_out` all
`null` for every arm — the project's **headline metric**, never computed. Cause is a flag, not
missing code: the `central` token short-circuits the fold loop
(`scripts/run_milk_discovery.py:149-153`); the `else:` branch at `:154-166` is fully implemented.

```bash
PYTHONPATH=. .venv/bin/python scripts/run_milk_discovery.py gpt-oss-120b sdaap fresh 0
```
Drops `central` → writes `milk_discovery_sdaap_fresh_s0.json`, so it does **not** clobber the
existing artifacts. ~36 calls per seed. **Blocked on P0.1.**

Note: `discover_milk` (`:74-75`) applies **no novelty gate** and uses `top_k=12`, so
`avg_n_novel: 12.0` is a cap, not a measurement. Say so when reporting.

Also: this run has **no R-number**. Assign one (see C3).

---

# ⚠️ READ FIRST (2) — R100/R101: four of this program's own results overstated their evidence

An adversarial audit (31 agents, 27 candidate defects, 13 confirmed) found that **R93, R94, R95 and
R98 all claimed more than their data supports**. R100 records the audit; R101 re-analyses R93 and
R95 and **retracts both headlines**. Read those two rows before quoting anything produced by tasks
B3, B6, B7 or A3.

**The governing methodological rule, now established twice:**

> Cold-LOTO folds and the head are deterministic, so seeds contribute NO variance. The only
> uncertainty is **across folds**, and there are **4 tomato trays / 8 milk weeks**. A paired fold
> test needs roughly **|Δ| > 0.05 AUC** to reach p<0.05 at the observed fold SD (~0.035).
> **Every representation contrast in the B1/B3 panel is smaller than that.**
> Report representation comparisons paired-on-folds with a CI, or do not report them.

**This does NOT apply to the LLM-classifier tasks.** Those are paired per ROW (n=141 tomato, n=367
milk) and McNemar returns p=0.049 and p=2.0e-10 — real power. **A5 and A6 are worth running; it is
B3-style fold-level contrasts that are unresolvable at this n.** I over-generalized the power
caveat once; do not repeat it.

---

# ⚠️ READ FIRST — the A3 truncation finding changes Phase 2

**Every published LLM-as-classifier number in this repo was produced with `max_tokens=6000`, and
`gpt-oss-120b` needs ~13,551 completion tokens for a 16-question batch.** The model was cut off
mid-reasoning and returned **empty content**; the parser saw nothing; every row fell back to
`p=0.5`, which scores as class 0. On milk's 20%-positive target that manufactures acc ≈ 0.80 and
AUC ≈ 0.50 — **exactly the published 0.7578 / 0.5291**.

Measured, not inferred:

```
max_tokens=6000    finish_reason=length   completion=6000    content_len=0
max_tokens=16000   finish_reason=stop     completion=13551   content_len=149  (all 16 answers)
```

`REASONING_MAX_TOKENS = 20000` in `research_loop/llm_classifier.py` now carries the derivation.

**Scope of the damage — checked, do not over-generalize.** The DISCOVERY runs are **unaffected**:
`operator_stats` shows 98–100% LLM-authored with near-zero grammar fallback across every live
discovery artifact, because those prompts need only a few short program strings. **R93, R95 and
R97 stand.** The bug is specific to the classifier path, where the output is 16 answers requiring
long reasoning.

**Consequences for the tasks below:**
- **A5 is partly pre-answered.** *Both* 0.719 and 0.578 were produced at 6000 tokens, so both are
  candidate truncation artifacts and their difference may be nothing but how much text survived.
  Re-run both banks at the corrected budget before treating either as a measurement.
- **A6 becomes mandatory rather than optional.** The budget bug is exactly the failure the ladder
  would hit silently on any reasoning model. Check `parse_rate` per model, per run.
- **Any Claim-A sentence in the paper is currently unsupported** and must wait for the re-run.

---

# PHASE 2 — Claim A: the classifier result

---

## A1 — Multiseed the LLM classifier arm

`research_loop/exp_006_classifiers_on_llm_feats.py:70` calls `llm_icl_cold` **without a seed** →
always 0 — while the artifact advertises `"seeds": [0,1,2,3,4]`, which is true only of the classical
rows. Every knob (`n_per_fold`, `k_feats`, `k_shot`, `seed`) exists as a default at
`research_loop/llm_classifier.py:35` and is **never forwarded**.

Fix: pass them through at `:70`, wrap in the existing seed loop. The CLI cannot set seeds
(`:94-98` hardcodes `(0,1,2)`); the paper path is `research_loop/paper_runs.py:117-124`
(`SEEDS = (0,1,2,3,4)`).

**Definition of Done** — ≥5 seeds, mean ± SD, for every LLM row on both tasks.

---

## A2 — Fair-sample comparison (paired rows)

The LLM sees `n_per_fold=16` → **64 tomato rows (15% of folds) / 128 milk rows (10%)**, single seed,
1 call per fold. Classical rows are 5-seed means on **full folds**. The repo's own inventory says
verbatim: *"Not sample-comparable to the classical rows in the same table."*

**Preferred fix:** score the classical head **inside** `llm_icl_cold`'s fold loop — `Ftr, ytr, Fte,
yte, te_idx` are already in scope at `:50-61`. ~5 lines, gives strictly paired rows and enables
McNemar. `mcnemar(pred_ref, pred_alt, y, mask)` already exists in 8 experiments (e.g.
`research_loop/exp_016_tomato_concept_shift.py:97`).

**Avoid** adding a row-subset argument to `sweep.cold_loto` — five frozen callers (`exp_006`,
`exp_038`, `exp_042`, `exp_044`, `paper_runs`) depend on it and paper numbers would shift.

**Definition of Done** — a paired table on identical rows, with a McNemar p-value.

---

## A3 — Implement in-fed ICL (new code, both modalities)

`research_loop/llm_classifier.py:83` **hard-codes** `infed_acc: None, infed_auc: None`. There is no
in-fed LLM path anywhere in the repo — so **every verifiable LLM-classifier number is cold-LOTO
only**, and Claim A's "at either protocol" is currently unsupported by anything reproducible here.

Add `llm_icl_infed(...)` reusing the existing mask from `research_loop/sweep.py:231-240` verbatim
(per-client stratified 70/30). Batch test rows ~16–32 per call (milk ≈ 367 test rows → ~23 calls).
The prompt builder, parser, and metric block are all reusable — **only the fold loop is missing.**

**LANDMINE.** `max_tokens` is fixed at `6000 if "oss" in model.lower() else 1500`
(`llm_classifier.py:38`). Large batches will truncate the reply and silently drop answers to 0.5.
Batch conservatively and check `parse_rate` (P0.2).

---

## A4 — Retire the LUMIR-dependent numbers

R47 and R49 cite `LUMIR-repro/recreate_tomato_federated*.json`. That clone is **unlicensed and
absent** — the in-fed/cold ICL figures (0.727/0.571, 0.705/0.550) are **prose-only and
unverifiable**. A3 reimplements the protocol in-repo. Once A3 lands, drop the unverifiable figures
from the paper and annotate R47/R49 in `RESULTS_LOG` as unreproducible-here.

**Never** vendor or copy from `LUMIR-repro/`.

---

## A5 — Reconcile 0.719 vs 0.578

With P0.3 (pinned banks) and A1 (5 seeds), re-run **both** banks — `gated90` and `union476` — and
report the resolution explicitly.

**Frame it as a finding, not an embarrassment:** the ICL head's result is dominated by *which 10
columns top-rank by train AUC*, which is a representation-selection artifact. That **supports**
representation-boundedness. Do not bury the pilot run in which the LLM ranked 1st of 9 — address it.

**Definition of Done** — both banks reported at ≥5 seeds; a written reconciliation; a
`docs/09` ledger row.

---

## A6 — Generality ladder (scale/family invariance)

All classifier evidence is **one model**, `gpt-oss-120b`. NaviGator has **no frontier proprietary
model** (verified: 22 models, all open-weights), so the honest generality argument is invariance
across family and scale, not frontier coverage.

Ladder: `gpt-oss-20b` → `gemma-4-31b-it` → `llama-3.3-70b-instruct` → `nemotron-3-super-120b-a12b`,
alongside the existing `gpt-oss-120b`. Model swap already works — the id is sent verbatim:
```bash
PYTHONPATH=. .venv/bin/python research_loop/exp_006_classifiers_on_llm_feats.py tomato --llm-clf gemma-4-31b-it
```

**LANDMINE — this will silently produce garbage if ignored.** Every caller gates the token budget on
`"oss" in model.lower()` (`llm_classifier.py:38`, and the same predicate at `run_discovery_llm.py:121`,
`run_repr_comparison.py:102`, `run_hybrid_classification.py:82`, `run_bspline_integration.py:88`,
`run_semantic_blinding.py:114`, `run_milk_discovery.py:110`). A non-`oss` reasoning model gets
`max_tokens=1500`, returns empty `content`, which `black_box_llm.py:145` swallows to `""`, the parser
returns `{}`, and **every row becomes 0.5** — indistinguishable from "the model is bad at the task."
**Widen the predicate before running any new model id.** The only other tell is
`operator_stats.fallback` in the output JSON.

There is also **no `/models` preflight** on this path; an unknown id just retries 6× then raises.

**Interpretation:** flat ≈0.20 gap across families and scales ⇒ representation-bound, and Claim A
generalizes as far as open-weights models. A monotone climb with scale ⇒ capability-bound, and
Thesis B must be rewritten before submission. **Both outcomes are publishable — report whichever
occurs.**

**Scope honestly:** "open-weights LLMs up to ~120B," never "LLMs."

---

# PHASE 3 — Record-keeping and write-up

---

## C1 — Retract the GRR discovery claim in all 7 places

R69 convicts GRR as a rediscovery. Still asserted at:

| File | Line |
|---|---|
| `docs/00_ORIENTATION.md` | 98 |
| `docs/11_PIVOT_HYBRID_PIPELINE.md` | **52 and 28** (two separate claims) |
| `docs/04_SDAAP_LITERATURE.md` | 124 |
| `docs/09_FINDINGS_AND_DECISIONS.md` | 99 |
| `notes/tomato_llm_sdaap.md` | 660 |
| **`00_eda/RESULTS_LOG.md`** | **418 — R26's own Run Log row** |

R69 says it "confirms R26," but **R26 was never annotated**. Add a forward-pointer there; do not
rewrite the historical row's finding, append the correction (append-only doc).

Already consistent, no action: `notes/tomato_eval.md:376,402`, `notes/tomato_agent.md:366`,
`docs/12:362`, `docs/08_TESTS.md:177`.

---

## C2 — Reconcile the two claim tiers

`paper/sections/*.tex` has **already** retreated from Claim B — "only match, never beat"
(`00_abstract.tex:8`), "the LLM buys interpretability, not lift" (`05_conclusion.tex:10`), and the
milk edge "is dimensionality and an evaluation artifact" (`01_introduction.tex:38`). Meanwhile
`research_loop/LEADERBOARD.md:69` still says *"This is the paper's real LLM win."*

Bring the markdown down to the `.tex`'s position — this is a **downgrade**, intentionally.
Also fix `paper/OUTLINE.md:88`, which lists `exp_006` as "already ≥5 seeds" (false for the LLM row,
per A1), and `paper/OUTLINE.md:53`, which cites the 0.529/0.578 pair.

---

## C3 — Bridge the two experiment tracks

`paper/BUILD.md:10` names `research_loop/experiments/**/metrics.json` **"the ONLY source of
numbers"**, while `CLAUDE.md:77` says trust `00_eda/RESULTS_LOG.md` — and `00_eda`/`docs` contain
**zero** references to `research_loop`. The paper is built from a track the authoritative log has
never heard of.

Assign R-numbers and append §9 Run Log rows for every paper-bearing `research_loop` experiment plus
the unlogged milk run from B9.

**LANDMINE — ID collision.** `research_loop/PAPER_RUNS_MANIFEST.md:32` and `RESEARCH_LOG.md:421`
both label `exp_006` as "**R6**", but `00_eda` R6 is the Arnab in-fed reproduction. **Renumber; do
not adopt.**

**Run Log format** — `| # | what | config | key result | artifact |`, one physical line, bold
headline verdict + parenthetical implementation block, bold-numbered sub-claims, an `HONEST:`
caveat clause. Current max is **R92** (line 483) → next is **R93**. **Insert before line 485**,
which holds a trailing CANONICAL CONFIG note. (`R68` exists only as R68a/b/c in §17, not as a row.)

---

## C4 — Extend `docs/09` past R68

Both R-indexed structures stop there: the compact master table (last row R68c, line 143) and the
LIVE/STALE ledger (11 rows, ends line 241). **R69–R92 are missing — 24 entries.**

Add master-table rows for R69–R92 (harvest one-liners from the Run Log `key result` column).
Add ledger rows for, at minimum: **GRR "discovered a new transfer-safe index" → REFUTED (R69)**
(absent from the ledger entirely despite being asserted in 7 places), and Claim B's strong form.

Ledger format: `| claim | status | correct current statement |`, status as bolded ALL-CAPS +
convicting R-number, e.g. `**OVERTURNED (R27)**`.

---

## C5 — Stop citing files that do not exist

`paper/intro_methods_draft.md` and `paper/RESEARCH_PLAN.md` **do not exist**.
`docs/09:186-197` documents the latter in detail, with line numbers, as though it were present.
`Report 7-13.md` and `paper/DRAFT_conformal_hybrid_section.md` are likewise gone.

The "0.766 / 0.773" numbers themselves are **live and R48-sourced** — only the "recovers
hand-picked" interpretation was overturned (R27). Fix the citation, not the number.

---

# PROGRAM STATUS — 2026-07-28

**All 24 tasks executed.** R93–R108 logged. Run
`PYTHONPATH=. .venv/bin/python research_loop/final_gate.py` for live gate status;
`research_loop/make_claim_tables.py` regenerates both paper tables from committed artifacts.

**Gate: 6 of 7 points PASS. Point 3 fails and CANNOT be closed by spending** — the NaviGator key
is at `$125.40 / $25.00` and rejects calls (**R107**). Seven of nine seed-groups reached the
>=5-seed bar before the wall; `a3:milk` sits at 3/5 and `a6:nemotron` at 0/5.

**What the program actually established** (every headline below is the CORRECTED one — six earlier
versions were retracted by R100/R101/R104/R108):

- **Claim A** — the LLM trails a paired classical head on its own features by
  **−0.0602 ± 0.0710** pooled over 20 cells, **p=0.0012**, and that gap is **flat from 20B to
  120B** across four open-weights families (Spearman p=0.819). 4 of 20 cells are positive, so it
  is not uniformly worse. On milk it TIES by AUC (0.6730 vs 0.6708) while losing badly on
  accuracy — because the classical head is predicting the majority class.
  *Not supported:* "LLMs are bad classifiers". *Supported:* never better, and blind to imbalance.
- **Claim B** — LLM band-math features are on **neither** Pareto frontier (R104); no matched-k
  difference is significant at n=4/n=8 folds (R101); and their physical grounding is substantially
  **prompt-supplied**, dropping 0.650 → 0.303 under blinding (R105, p=0.0045).
  *Supported:* interpretable, mid-pack, modality-conditional — not a parsimony or accuracy win.

**The methodological finding, which cost the most to learn:** at n<=3 seeds this project's LLM
cells cannot separate a real effect from seed noise. R93, R95 and R103 each looked significant
under-powered and each dissolved at 5 seeds. Report paired-on-folds with a CI, or do not report.

---

# Final gate — before anything reaches the paper

1. `.venv/bin/python -m pytest -q` → **392 passed, 1 skipped**.
2. The 0.738 canary reproduces exactly.
3. **No LLM number** in the paper lacks a non-null `parse_rate` **and** ≥5 seeds.
4. **No number** in the paper traces to an artifact that cannot be regenerated from committed code.
5. Every new experiment has an R-number and a §9 Run Log row.
6. No claim in `research_loop/*.md` is stronger than its counterpart in `paper/sections/*.tex`.
7. Both claims are stated in the scoped form at the top of this file — no unconditional
   "LLMs are…" sentence survives; the correct scope is "open-weights LLMs up to ~120B, on two
   spectroscopy tasks."
8. Results fit **5 pages**. One figure + one table per claim.
