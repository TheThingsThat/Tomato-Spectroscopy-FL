# OUTLINE.md — paper structure, budget, float slate, and gaps (Step 1 checkpoint)

**Paper:** *Representation-matched LLM feature generation for federated VIS/NIR disease
classification: two agricultural spectroscopy tasks.* (working title; final title set last)

**Format decision.** No template `.tex` was provided in `Examples and instructions/` — only the Purdue-OWL
*IEEE General Format* guide and the project `research_paper_structural_blueprint.md`. I therefore use the
standard **`\documentclass[conference]{IEEEtran}`**, which implements every convention the OWL guide
specifies (24 pt centered title; 10 pt two-column body; small-caps centered primary headings; italic
title-case secondary headings; drop-cap via `\IEEEPARstart`; abstract + index terms first). Recorded in
`FORMATTING_NOTES.md`. Build engine = **tectonic** (self-contained; fetches `IEEEtran` on demand) — verified
compiling an IEEEtran doc to PDF on this machine.

**Page limit.** Hard ≤ 5 pages; target exactly 5. The OWL guide does not state whether references count →
per the assignment I **assume references count toward the 5 pages** and design to fit body + refs in 5.
(Assumption logged in `FORMATTING_NOTES.md`.)

**Blueprint conformance.** Section order, paragraph beats, and transition devices follow
`research_paper_structural_blueprint.md` (the project-specific guide, which wins on any conflict). Where the
blueprint's reference paper is a *single-framework federated* study and ours is a *comparative
representation* study, I keep the blueprint's **pacing and rhetorical moves** but adapt the two-pipeline
Methods/Results split to our two-protocol (cold-transfer / in-federation) × two-task design.

---

## 1. Section structure, page/column budget, and per-section claim

Two-column IEEEtran ≈ 10 columns over 5 pages. Budget in **columns** (col).

| # | Section | Budget | The claim this section makes |
|---|---|---|---|
| — | Title, Abstract (~200 w), Index Terms | 0.5 col | 6-beat abstract: problem → deficiency → proposal → comparison design → headline result → significance. |
| I | Introduction | 1.5 col | Federated VIS/NIR disease detection matters; per-client (cold) transfer is the hard, under-studied regime; LLMs can *propose domain features* but whether that helps is representation-dependent and untested across tasks with opposite signal structure. **This work bridges that gap.** |
| II | Materials and Methods | 2.5 col + Fig 1 | Two frozen tasks/protocols; an LLM (gpt-oss-120b) generates band-math / smooth-window features that a linear head classifies; 23-model roster; leave-one-client-out cold + in-federation evaluation; per-sample McNemar / nested-CV / bootstrap rigor. |
| III | Results | 3.0 col + Table I, Figs 2–4, Table II | (A) **Representation-match law** ⚠️ *needs restating after R93 — the milk "win" was DIMENSIONALITY (89 LLM features vs B-spline's 10); at matched k=10 bspline 0.7010 > llm 0.6903*: the identical LLM band-math pipeline *loses tomato and does not lead milk at matched budget*; LLM smooth ties tomato. (B) Cold transfer is a **linear-model regime**; deep/tree models collapse on tomato. (C) Tomato's cold ceiling is an **irreducible concept shift** (sign inversion across trays), confirmed by few-shot. (D) One **universal recipe** (SNV→B-spline+smooth→PLS-DA) matches the best classical on both tasks; none honestly beats both. |
| IV | Discussion | 1.5 col | Representation, not model class, is decisive; the LLM adds value only when it emits the task's native representation; the tomato ceiling is a federated-deployment cautionary tale; honest evaluation is essential (every test-tuned "beat" was refuted). |
| V | Conclusion and Future Work | 0.5 col | LLM feature generation helps when representation-matched; concept-shift bounds cross-client transfer; 2–3 concrete next steps. |
| — | References | ~1.0 col | ~22–26 entries (see reference plan). |

Total ≈ 10.5 col of demand vs 10 col supply → **tight**; controlled by trimming Methods prose (lean on Fig 1
+ Algorithm 1) and keeping Results paragraphs to one numeric contrast each (blueprint Results rhythm).

---

## 2. Float slate (6 floats = 4 figures + 2 tables; all backed by ≥5-seed data)

Numbered consecutively but separately per IEEE (Fig 1–4, Table I–II). One-sentence captions; interpretation in
body text.

| Float | What it shows | Backing data (experiment → file) | Seeds |
|---|---|---|---|
| **Fig 1** | **Pipeline architecture** — LLM feature generator on the critical path → standardized linear head → cold-transfer / in-fed evaluation. Schematic. | Methods (no numeric data) | n/a |
| **Table I** | **Main results** — both tasks × pipelines {best classical per representation, LLM band-math→SVM, LLM smooth→SVM, LLM-as-classifier, universal recipe}; cold + in-fed; mean±std; gap to that task's classical bar. | `paper/sweep_{milk,tomato}_5seed`; `exp_003` (milk LLM 10-seed 0.767±0.010); `exp_005` (tomato band-math 0.733±0.009); `exp_009` (tomato smooth 0.855±0.003, 10-seed); `exp_006` (LLM-ICL 0.529/0.578); `exp_027` (in-fed); universal 5-seed (**to run — see §3**) | 5–10 |
| **Fig 2** | **Representation-match crossover** — grouped bars: band-math vs smooth/B-spline representation, milk (cold AUC) and tomato (cold acc); the lines cross (band-math best for milk, worst-transfer for tomato). | `paper/sweep_*_5seed`; `exp_003`,`exp_005`,`exp_009` | 5–10 |
| **Fig 3** | **Model-family cold transfer** — per-family cold score, both tasks (bspline rep): linear/latent (SVM, LDA, Ridge, PLS-DA) vs kernel/tree/deep (RBF, RF, HGB, MLP, 1-D CNN). Deep/tree collapse on tomato. | `exp_020_model_benchmark/bench_{milk,tomato}_bspline.json` | 5 |
| **Fig 4** | **Concept-shift ceiling** — (a) per-tray sign of the strongest B-spline features (5/10 invert); (b) few-shot curve: adding k target labels lifts only the inverted trays. | `exp_016_concept_shift`; `exp_017_fewshot` | (a) deterministic; (b) 20 draws |
| **Table II** | **Universal-model ablation** — SNV × smooth (2×2) for both tasks, cold; plus in-fed universal-vs-classical. Shows +SNV helps both, +smooth is the milk/tomato Pareto lever. | `exp_029_ablation` (**to re-run 5-seed**); `exp_027_infed_compare` (5-seed) | 5 |

*Data-efficiency* (learning curve, `exp_033`) is reported **in text** (Discussion, federated relevance:
tomato plateaus by ~30 % of data, milk by ~50 %) rather than as a 7th float, to keep to 6 and because the
paper's central claim is representation-match, not sample size. It can swap in for Fig 3 if preferred.

*No cost–accuracy float:* only LLM **call counts** were logged (6 calls→89 milk feats; ~2–6 calls tomato;
8/4 calls for LLM-ICL), not tokens or latency. Per "do not create a float whose data does not exist,"
cost is mentioned qualitatively in Methods, not plotted.

---

## 3. Results the record does not yet contain at ≥5 seeds (must run before drafting numbers)

Everything below is **cheap, 0-API**, using existing harnesses. Tomato cold is deterministic
(`train_frac=1.0`, linear heads → std 0.0 in the 5-seed sweep); milk cold varies (~±0.01). Re-running yields
honest mean±std and satisfies the ≥5-seed rule.

1. **Universal-model cold transfer at 5 seeds** (milk AUC, tomato acc) with mean±std — today it is a point
   estimate (`exp_021/final_validation`: milk 0.788, tomato 0.868) plus a 2000× paired bootstrap CI
   (`exp_028`: milk tie vs band-math, tomato −2.5 pp). → add a 5-seed run for Table I / Table II.
2. **Universal ablation (SNV×smooth) at 5 seeds** — `exp_029` is single-run. → re-run for Table II.
3. **Learning curve at 5 seeds** — `exp_033` is single-run; only needed if the data-efficiency line is
   quoted with ±. (in-fed milk has subsample variance.)

**Not a seed gap but a genuine record gap:**
4. **Prior-lab-work citation [34]** (`literature_cited.md`) has *unverified* title/authors/venue
   ("[verify — complete title, authors, and venue]"). I will **not invent** bibliographic details; it will
   be cited as prior work on this dataset with a `% TODO:` and flagged in the final report and
   `REFERENCES_ADDED.md`. [35] is explicitly "not a public citation" → excluded.

Nothing else is a gap: the LLM headlines (`exp_003` 10-seed, `exp_005` 5-seed, `exp_009` 10-seed),
generator-vs-classifier (`exp_006` — ⚠️ **the LLM row was 5-seed only for the CLASSICAL rows; the LLM row was a single unseeded call, always seed 0, until A1**), all classical baselines (`paper/sweep_*` 5-seed), the 23-model
benchmark (`exp_020` 5-seed), and in-fed (`exp_027` 5-seed) are already ≥5 seeds.

---

## 4. Reference plan (triage of the 35-entry bank + additions)

**Keep from `literature_cited.md` → `refs_provided.bib`** (relevant, real, URL-verified): spectral
indices/feature-engineering [1]–[7],[11]; plant-disease spectroscopy [8]–[10]; federated learning [12]–[17]
(the "federated" framing); LLM prompting/agents [18]–[26] (LLM-in-the-loop grounding — few-shot, CoT,
LLM-as-optimizer, black-box prompt tuning); dataset-shift & conformal [27]–[30] (the concept-shift
framing — directly load-bearing); spectroscopy-LLM systems [31]–[33] (closest related work). Drop entries
not actually cited to avoid padding.

**Add → `refs_added.bib`** (methods used but not in the bank; will be verified before inclusion, real
DOIs/venues only): SNV scatter correction (Barnes, Dhanoa & Lister 1989); PLS-DA (Barker & Rayens 2003);
McNemar's test (McNemar 1947); scikit-learn (Pedregosa et al. 2011); possibly Savitzky–Golay (1964) if
derivative preprocessing is mentioned. Each logged in `REFERENCES_ADDED.md` with citation, DOI/URL, cite
location, and one-line justification.

**Assume references count toward the 5-page limit** → cap the cited set at ~22–26 to fit.

---

## 5. Editability scaffold (built in Step 2)

```
paper/
  main.tex            % preamble + \input only
  macros.tex          % \newcommand for every in-prose number (written by make_tables.py)
  sections/           % 01_introduction … 06_conclusion .tex (one claim each, independently editable)
  tables/             % table_main.tex, table_ablation.tex  (generated fragments, \input)
  figures/            % fig_pipeline.pdf, fig_repmatch.pdf, fig_modelsweep.pdf, fig_conceptshift.pdf (vector)
  scripts/            % make_tables.py (reads experiments/**/metrics.json → tables/ + macros.tex),
                      % make_figs.py (reads metrics.json → figures/*.pdf), run_universal_5seed.py (§3)
  refs_provided.bib refs_added.bib
  Makefile            % make figs+tables then tectonic compile  (one-command build)
  BUILD.md REFERENCES_ADDED.md FORMATTING_NOTES.md OUTLINE.md
```
No hardcoded numbers in prose (macros only); every float `\label`+`\ref`; provisional items marked `% TODO:`.
Re-running `scripts/` + `make` regenerates every number and the PDF.

---

## 6. Draft order (Step 2) and fit/verify (Step 3)
Body first (Methods → Results → Discussion), then Related Work into Introduction, then Abstract + title last.
Then: run the §3 5-seed jobs → `make_tables.py`/`make_figs.py` → compile → measure page count → cut to ≤5 →
verify every macro traces to a `metrics.json` and every `\cite` to a real entry.

**>>> STOP AND REPORT after this outline (per the assignment sequence). <<<**
