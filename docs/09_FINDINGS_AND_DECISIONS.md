# 09 — Findings & Decisions (research narrative)

**One-line:** The durable, append-only record of *what we have learned and decided* across ~68 experiments on two spectroscopy datasets — the research story a new agent must internalize before touching any code, so it does not re-run settled questions or repeat an overturned claim.

**Source files:** (all under the repo root, all Markdown — this subsystem is documents, not code)
- `00_eda/RESULTS_LOG.md` — the master living results log + append-only Run Log (R1–R68); the single durable record.
- `00_eda/PHASE0_FINDINGS.md` — data foundation + locked baselines (accuracy is saturated).
- `00_eda/DATA_FINDINGS.md` — raw-data characterization (dedup, NIR signal window, LOTO shift).
- `00_eda/PHASE2_FINDINGS.md` — semantic rule clustering + personalization (sharing vs personalizing).
- `00_eda/PHASE3_LIVE_FINDINGS.md` — first *live* NaviGator cold-transfer runs + multiseed error bars.
- ~~`paper/RESEARCH_PLAN.md`~~ — **FILE DELETED** (confirmed absent 2026-07-27). Its Thesis A/B framing survives in [`00_ORIENTATION.md`](00_ORIENTATION.md) §1 and in `paper/sections/*.tex`; the section below is a summary of a file that no longer exists.

**Read this when:**
- You are about to design a new experiment and need to know whether it is novel or a confirmatory trap.
- You need a number to cite in the paper, a baseline bar to beat, or the correct statement of the `Tray1` phenomenon.
- You see a claim in a paper draft or an old memory note and need to know whether it is LIVE, STALE, or REFUTED.
- You want the compact R-number index (this doc) instead of reading 1026 lines of `RESULTS_LOG.md`.

**Related guides:**
- [`docs/00_ORIENTATION.md`](00_ORIENTATION.md) — the mental model, glossary, and one-paragraph version of everything here.
- [`docs/01_DATA_AND_FEATURES.md`](01_DATA_AND_FEATURES.md) — the loaders, indices, B-spline basis, and feature banks these findings are computed over.
- [`docs/02_EVALUATION_AND_FEDERATION.md`](02_EVALUATION_AND_FEDERATION.md) — the two protocols (in-fed / cold-LOTO), `_core_matrix`, FedAvg/NN/ELM; the machinery that produced every number here.
- [`docs/03_RULES_ANCHORS_HYBRID.md`](03_RULES_ANCHORS_HYBRID.md) — the transfer gate (`anchors.consistent_features`), PSH, RuleFit, conformal, ALE — the mechanisms behind the shift-handling findings.
- [`docs/04_SDAAP_LITERATURE.md`](04_SDAAP_LITERATURE.md) — the literature-retrieval engine whose A/B verdict is R26/R27/R44.
- [`docs/05_AGENT_PACKAGE.md`](05_AGENT_PACKAGE.md) — contracts/sandbox/codegen/registry; the source of the R61–R67 negatives.
- [`docs/10_LANDMINES_AND_CONSTRAINTS.md`](10_LANDMINES_AND_CONSTRAINTS.md) — read-only data, throwaway drafts, and the operational rules.

---

## Purpose & role in the project

This subsystem is **the project's memory**. It carries no executable code; it carries the *conclusions* — which levers move the cross-client-shift wall and which are dead ends, what each baseline scores, and which historical claims have since been corrected. `RESULTS_LOG.md` is explicitly the **single living results document** ("when in doubt, append — don't overwrite", `00_eda/RESULTS_LOG.md:4-5`); the paper drafts under `paper/` are **throwaway** and will be rewritten, so durable findings must land here and in code, not in draft prose.

The whole program reduces to one honest thesis (was `paper/RESEARCH_PLAN.md:18-19, 32-42`; **that file has since been deleted** — the framing now lives in `docs/00_ORIENTATION.md` §1):

> **Federation is free; the shift is the wall.** Under honest leave-one-site-out evaluation the entire difficulty collapses onto **cross-site shift**, invariant to classifier, representation, capacity, and prediction head, and invisible to any label-free detector. The LLM's value is **not accuracy** — it is representation-bound and never out-predicts a trained classifier on the same features — but **interpretability-for-free** and **transfer-safe, literature-grounded feature selection**.

A new agent should internalize the three load-bearing facts before anything else:

1. **Accuracy is saturated.** In-distribution, a plain logistic on the raw spectrum already hits ~0.94 (`00_eda/PHASE0_FINDINGS.md:15-18`). No LLM, deep net, or fancier feature beats that ceiling. Contributions live in *shift handling*, *interpretability*, *transfer-safe selection*, and *rigor* — not accuracy.
2. **The wall is `Tray1`, and it is a *feature-subset* inversion — NOT a global label flip.** (See the box below. This is the single most-corrected statement in the project; get it wrong and you will design the wrong experiment.)
3. **The number to beat on cold transfer is 0.738** (FedAvg full-spectrum logistic, the fair federated bar). No interpretable-loop method has beaten it on the mean (`00_eda/RESULTS_LOG.md:32-38`).

### STATE THE `Tray1` PHENOMENON CORRECTLY (R60, causally proven — `00_eda/RESULTS_LOG.md:452`)

> `Tray1` **inverts on a feature *subset*** — the red-edge / chlorophyll family `{CTR2, NDRE, nir_plateau_norm, red_trough_depth}` — while **agreeing with every other tray** on the universal anchors `{PRI, ARI, nir_ratio_930_860}`.

**Do NOT write "P(y|x) is globally inverted on Tray1."** That model was *disproven* by an oracle label-flip probe (`scripts/run_flip_tray1.py`, R60): flipping *all* of Tray1's labels makes normal-tray transfer **worse** (Tray5 0.919→0.444, below chance), because it destroys the 3 genuinely-universal anchors to repair 4 tray-idiosyncratic inverters — the AUC-sign safe set swaps `{ARI, PRI, nir_ratio_930_860}` → `{CTR2, NDRE, nir_plateau_norm, red_trough_depth}` with **zero overlap** (`00_eda/RESULTS_LOG.md:452`). This partial, feature-localized disagreement is *exactly why* a transfer gate that keeps only cross-tray-consistent features is the right tool, and it is the first **causal** validation of that gate's design. Note that the older §6 framing in the same file still calls Tray1 "a CONCEPT shift (label inversion)" (`00_eda/RESULTS_LOG.md:232`); that phrasing is correct that it is *concept* (not covariate) shift but is **superseded on the "global label inversion" implication** by R60.

---

## Module-by-module

> Adaptation note: these are Markdown research documents, so "Key public API" is rendered as **Key contents / numbers an implementer will cite**. There is no importable surface.

### `00_eda/RESULTS_LOG.md`

- **What it does:** The master results log and the append-only chronological Run Log. Structured as numbered sections (§0 conventions, §1 tests, §2 flat aggregators, §3 regime layer, §4 anchors, §5 bugs, §6 key scientific findings, §7 open questions, §8 in-federation/Arnab protocol, §9 Run Log R1–R67, §10 prompt-opt track, §11–§16 verified detail tables, §17 codebase audit / R68). Every experiment gets an **R-number Run-Log row** (`what | config | key result | artifact`) plus, for the substantial ones, a detail table.
- **Key contents / numbers an implementer will cite:**
  - **Fixed baseline bars** (`:32-38`): FedAvg full-spectrum logistic cold-LOTO MEAN **0.738** (Tray1 0.292 / Tray3 0.919 / Tray4 0.912 / Tray5 0.828) = the fair federated bar; pooled logistic 0.816* (full spectrum) and pooled tree 0.693* (depth-3, **core feats** — not raw spectra, `RESULTS_LOG.md:35`) are *unrealizable ceilings* (marked `*`, they centrally pool data). **"The number to beat is 0.738."**
  - **Canonical metric = cold leave-one-tray-out (LOTO) transfer** over 4 dual-class folds {Tray1, Tray3, Tray4, Tray5}; Tray2 is healthy-only (its diseased file is the byte-identical duplicate) and is never a fold (`:15-28`).
  - **§6 per-tray single-feature AUC table** (`:235-244`) — the evidence for the inversion, feature by feature.
  - **The compact R-number master table** — see below; it is the fastest path into this file.
  - **Canonical config** (`:462-465`): the best *single* configuration is **R5** — regime-conditional, **no** novelty gate, label-free descriptor clustering + AUC anchors (`--regime-conditional`). The matrix-clustering variant (R9) was **reverted from the code** after it backfired.
- **Invariants / gotchas:** Append-only — never overwrite. The file is ~1026 lines and individual Run-Log rows are enormous (one row can be >200 lines of prose); read by line-range, not whole-file. §17 (R68a/b/c) contains *corrections to earlier numbers in this same file* — always cross-check a number against §17 before quoting it.
- **Depends on / used by:** Summarizes the JSON artifacts under `00_eda/` (`live_*.json`, `multiseed.json`, `bspline_compare.json`, `rulefit_*.json`, `conformal_full.json`, `drift_curves.json`, `flip_tray1.json`, `paper_baselines.json`, `unified_benchmark.json`, …) produced by the `scripts/run_*.py` runners. It is the source that `paper/RESEARCH_PLAN.md` and the (throwaway) `paper/` drafts draw on.

#### THE COMPACT R-NUMBER MASTER TABLE

One line per experiment. **LIVE** unless flagged. Grounded in `00_eda/RESULTS_LOG.md` §9 Run Log (`:393-459`) and §17 (`:984-1025`).

| R# | one-line result |
|---|---|
| R1 | flat live, pooled grounding: expel 0.720 best — **SUPERSEDED by R2** (pooled grounding was an optimistic leak). |
| R2 | flat live, *federated* grounding: expel 0.681; all four aggregators < 0.738. |
| R3 | flat multiseed 5×4: llm ≈ expel 0.63–0.65, tied within error → **"ExpeL is best" is NOT supported**; all < 0.738. |
| R4 | regime **gated**: levels to ~0.58–0.62, expel −0.10; the novelty gate **mis-fires** (flags normal trays, misses Tray1) — **harmful**. |
| R5 | regime **no-gate**: llm **0.703** (best interpretable cold-transfer to date); **CANONICAL config**. |
| R6 | in-fed (Arnab protocol), logistic: general 0.83–0.85 ≈ Arnab's course-project 0.85 (NOT Zhou 2025 — Arnab Debnath's ESI6617 reproduction is a distinct prior work, `RESULTS_LOG.md:309`); reproduces the T1↔T3 **opposed poles**. |
| R7 | in-fed, 4 LLM aggregators: 0.70–0.73 (< 0.83); only expel recovers Tray1, via the `PRI>0` rule. |
| R8 | cross-tray **rule matrix**: inversion made *legible* — llm's Tray1 rule scores 72% on Tray1, **0% on Tray3**. |
| R9 | matrix-clustered (labeled) regime: **BACKFIRED** (expel 0.30); labeled clustering isolates Tray1 fine but covariate router mis-routes normal trays into it → **reverted from code**. |
| R10 | in-fed +ReasoningBank: RB best LLM agg (0.78), best Tray1 (0.58) via failure-distilled `PRI` rule, beats FedAvg on Tray1. |
| R11 | in-fed +ExpeLBank: best MEAN (0.79) but via `CTR2` not `PRI` → Tray1 only 0.47 (ExpeL's count-curation overrode RB's corrective bias — a real tension). |
| R12 | prompt-opt matrix, seed-0: llm token·aggregator +0.075. **CODE GONE / UNVERIFIABLE (R68c).** |
| R13 | prompt-opt multiseed: seed-0 movers were **noise**; llm's real effect is variance-collapse (insurance, not a higher ceiling); FedAvg 0.836 unbeaten. **CODE GONE (R68c).** |
| R14 | few-shot vs Auto-CoT client prompting: neither beats baseline on mean; the CoT column was **confounded** (fixed in R15). |
| R15 | reasoning-first CoT: reasons its way to the consistent `PRI` in 4/6 aggregators; llm 0.799 beats its baseline; best inverted-Tray1. |
| R16 | client×aggregator prompting combos: **combining does not beat** the best single-sided result; `cot+aggcot` uniquely harmful. |
| R17 | **conformal layer**: coverage **COLLAPSES** on inverted cold-Tray1 (~0.29 vs ~0.90 normal) = a rigorous label-quantified inversion detector. |
| R18 | conformal rule base: **two opposite failure modes** — probabilistic base = confidently-wrong *detector*; rule base = honest *abstainer*. |
| R19 | conformal multiseed (3 seeds): every headline survives; logistic detector rock-solid (cold Tray1 cov 0.29±0.03). |
| R20 | **B-spline(10)** rep: clear in-fed win (~0.90 vs raw 0.836); recovers *in-fed* Tray1 0.55→0.81; **cold inversion persists** (0.49); reproduces the paper's n_basis=10 optimum. |
| R21 | **random-partition control**: FedAvg-raw **recovers +0.071** (its gap WAS tray structure); the 3 LLM rule methods do **not** recover (their gap is rule **expressiveness**, 0.17–0.21 below the dense ceiling even IID). |
| R22 | **dense ceiling** (NN+FedProx): ~0.93 exists **only without concept shift**; NN capacity **BACKFIRES** on cold Tray1 (MLP-raw Tray1 0.217 < one-shot FedAvg-logistic 0.29, anti-correlated — `RESULTS_LOG.md:413`); the wall is model-independent. |
| R23 | **Parameter-Space Hybrid (PSH)**: coefficient-sign detector flags Tray1 (0.575 vs ~0.03); in-fed recovers Tray1 0.48→0.82 (hybrid in-fed **mean 0.871** > dense/FedAvg-all 0.838 — 0.871 is the hybrid's score, not dense's, `RESULTS_LOG.md:414`); cold label-free ~chance, few-label k=10 → **0.785 (now STALE, see below)**. |
| R24 | **unified benchmark** (8 methods, one protocol): **partition dominates** (~0.90–0.93 random, drops on tray); realizable in-fed ~0.90; **LLM rules cap ~0.72**. |
| R25 | rule verification (coef-sign verifier): improves cold Tray1 0.356→0.492 at a transfer-safety cost (normal trays dip). |
| R26 | **SDAAP bootstrap**: surfaces + gate-validates **GRR** (*called a discovery at the time; **REDISCOVERY per R69** — see the ledger*); in-fed Tray1 0.708 (below hand-picked PRI anchor ~0.766); cold **collapses to 0.208** (gate admits inverters when Tray1 is held out). |
| R27 | **parse fix + multiseed A/B**: raises the static-PRI numbers and **FLIPS the SDAAP verdict** — **static-PRI beats SDAAP-gated** (in-fed 0.812 vs 0.676; cold 0.749 vs 0.520). R26's "SDAAP competitive" read did **not** survive. |
| R28 | Zhou random-partition of show_work: removing the inverted client **erases the cold cliff AND its variance** (~15× collapse); in-sample does not beat tray in-fed (rule gap = expressiveness, per R21). |
| R29 | **no-features placebo**: strip all features → LLM hallucinates a generic leaf → majority floor 0.58; confirms the ~0.81 accuracy is genuine spectral signal, not prompt-echo. |
| R30 | **feature-source A/B**: the LLM cites **0 of 12 raw B-spline coefficients** whenever named indices are present; `bspline`-only collapses to the floor; adding coeffs **hurts** cold; `indices`/PRI win. |
| R31 | **federated RuleFit**: pure-rule ceiling is genuinely **~0.85**; `rulefit_linear` (B-spline **LINEAR** terms + named rules) hits **0.917** and breaks 0.90; the LLM is a **~1-pt interpretable overlay, not the engine**. |
| R32 | milk difficulty gradient: Fat 0.96 ≫ Protein 0.77 > Lactose 0.70 ≫ Urea ~0.45 ≈ SCC ~0.6; capacity pays off only where signal exists → the mastitis ~0.65 ceiling is the **signal**, not the method. |
| R33 | milk mastitis show_work subset sweep: signal too thin to ground a rule; **fewer features help**. |
| R34 | `rulefit_linear` on milk: new best interpretable mastitis (F1 0.27) still at the ~0.68 AUC wall; Fat F1 0.88 proves the wall is the **data**. |
| R35 | milk composition interpretability: given a neutral menu the LLM cites the **physically-correct absorption band** 11/18, never an implausible one; reliability tracks the signal gradient. |
| R36 | milk cold-LOTO: `rulefit_linear` best F1 in both partitions; **cow harder than week** (covariate shift, no Tray1-style inversion). |
| R37 | validation-tuned threshold: R36's `rulefit_linear` "lead" was a **0.5-threshold calibration artifact**; properly thresholded the 4 probabilistic methods tie ~F1 0.37. |
| R38 | LLM composite indices → RuleFit: composites **match, not beat** the existing bases at 3 seeds; the transfer **gate is essential** (+0.078, 3× tighter variance); value = interpretability/parsimony. |
| R39 | disease-specific feature bank (bacterial spot): **ARI** (anthocyanin) is the strongest single feature AND non-inverting; promoting ARI+NDWI970 to CORE lifts cold Tray1 0.45→0.51. |
| R40 | rb_showwork + disease CORE: the LLM **ignores** the new disease features and drives on `PRI`; cold ≈ flat. |
| R41 | feature-source A/B (E1): complex features beat raw but via the scale-invariant **ratio form** (gain cancels), **not** LLM synthesis; **brute-force ≥ LLM** on 3/4 trays. |
| R42 | selection quality (E2): the LLM's data-free biology ranking is the **WORST** selector (Spearman −0.137, anti-correlates with transfer); logistic weights are best (+0.287). |
| R43 | fair rerun + adversarial verification (E1b): both confounds dissolve → the **LLM feature-synthesis/selection role is NOT justified on accuracy** (composites ≈ brute/random; ranking loses to regression). |
| R44 | SDAAP bank → rb_showwork on milk **Fat**: **FIRST accuracy WIN** for the literature loop (+0.066, all 3 seeds) — literature retrieval helps exactly when the bottleneck is **representation** (which bands), not concept inversion. |
| R45 | federate the LUMIR 28-feature rep: the centralized **97.7% is a random-partition artifact** → cross-tray ~0.83; the RBF-SVM inverts to **worst**; **federation ≈ free** (fedavg 0.834 ≈ pooled 0.841). |
| R46 | NVFlare federated RBF-SVM (support-vector aggregation): a good federated SVM, but still **loses to FedAvg-logistic** (0.777 < 0.834); Tray1 uncracked. |
| R47 | LUMIR both heads federated: **ICL weaker + more brittle** than classical under both protocols; cold-Tray3 ICL = 0.090 (confident **anti-correlation**), a failure classical models don't share. |
| R48 | rb_showwork+SDAAP mastitis + "drop-canonical" de-bias: de-biasing **BACKFIRES**; the LLM's bias toward `PRI` was **correct judgment, not laziness**. |
| R49 | enhanced-LUMIR 28-rep ICL: the centralized 52% was a **scaling artifact**; standardized ICL recovers to ~0.70 and the richer rep fixes the Tray3 catastrophe; richer rep helps classical, **wash** for ICL. |
| R50 | feature-ordering confound: rule citation is **merit-driven, position-invariant** (PRI cited even at the last menu slot); misses track *seed*, not position. |
| R51 | robustness stress test: **"LLMs degrade gracefully" REFUTED** — the simplest `fedavg_logistic` is the most graceful degrader; the rule/LLM arms fall hardest. (Random partition, no shift.) |
| R52 | few-shot recovery on inverted Tray1: a plain `local_logit` recovers (0.83 @k=5); **LLM ICL never recovers**; the **0.785 PSH anchor is STALE** → 0.687. |
| R53 | **ALE** inversion detector: a 3rd independent, coefficient-free confirmation; flags the red-edge family, leaves `PRI` safe. |
| R54 | conformal 3-seed table: prob base = confidently-wrong **detector** (cold Tray1 cov 0.289); rule bases = honest **abstainers** — but "holds coverage" still undershoots nominal 0.90. |
| R55 | induced covariate drift: the AUC-sign gate **never fires** (0/100 cells) = the **mirror** of Tray1; scale-invariant named indices **overtake** B-spline shape code under warp/tilt → "which shift, not how much." |
| R56 | degradation × cold-transfer: the wall is **degradation-invariant**; "degradation regularizes the wall" holds only weakly (where a model is confidently below chance). |
| R57 | contiguous band-dropout vs MCAR: structured region loss is **~3–4× more damaging**; the whole-spectrum shape code is most vulnerable. |
| R58 | feature-count sweep: more features help in-fed, but cold-Tray1 stays **below chance at every k** — no "less-is-more under shift" crossing. |
| R59 | transfer-gate robustness: robust to spectral noise (PRI never dropped) but **broken by band-loss** and few-data leakage. |
| R60 | **ORACLE label-flip**: Tray1 is a **feature-subset inversion, NOT a global label flip**; flipping backfires (destroys the anchors); first **causal** validation of the transfer gate. |
| R61 | contract oracle + row-independence audit: every real featurizer is row-independent (so `_core_matrix` is leakage-clean); a label-echo passes the old gates but the new `NoLabelLeak` catches it. |
| R62 | SpectralTask adapter: bit-identical reproduction of R45; **found that "cold-LOTO" meant two different protocols** (`train_frac` 1.0 tomato vs 0.8 milk). |
| R63 | merged the two band-math validators: a **five-fold** silent divergence documented + pinned (even `ratio` differed). |
| R64 | federated **ELM**: `fed == pooled` exact; enters the R45 table at **0.7549 (6th of 7)**, loses to a linear model — the literature's #1 recommendation (TLBO-ELM) now has a slot and is a **negative**. |
| R65 | drift properties: per-column feature-stability ranks **backwards** vs decision-boundary retention → "generate for invariance" is **not** a usable agent objective. |
| R66 | contract-verified codegen: the retroactive audit convicts exactly one function (`fisher_band_selection`) on `RowIndependent`, but the leak **costs ~0** here; the suite **cannot** tell a correct index from a plausible-wrong one → **safety net, not oracle**. |
| R67 | task-agnostic agent: one unchanged pipeline over **6 tasks / 2 modalities**; the accuracy spread is **chemistry** (pre-registered exactly); the LLM routes 5/5 but is 1/5 on physics (Urea wrong — it checks a band *exists*, not its *concentration*). |
| R68a | **CORRECTION**: the published PSH cold "transfer-safe rules" accuracy was **inflated by a tie-break bug** (`hybrid_ensemble.rule_proba`); corrected toward **~0.60**. |
| R68b | **CORRECTION**: `clip_saturation` (default `True`) is a small **row-dependent leak** in the load path (winsorizes over all rows pre-split); impact small, all numbers stand, but it violates row-independence. |
| R68c | **CORRECTION**: the prompt-opt experiment (R12/R13, §10) is backed by `tomato_fl/prompt_opt.py` + `run_promptopt_matrix.py` which **do not exist in the repo** → R12/R13 are **unverifiable**. |
| R69 | **5-stage novelty-verification gate** (0-API) — and it **convicts the project's own "discovery" GRR as a rediscovery** (`family`, a band-offset twin of the catalogued GI). The LLM proposes rediscoveries, not novelties. |
| R70 | `index_bridge` substring/mechanism lexicon replaced by canonical-form resolution; the TCARI→Tray1-inverter fan-out is gone. |
| R71 | Evolutionary (LLM-FE/FunSearch-style) discovery loop proposes structurally-rich transfer-safe composites, with winner's-curse optimism made explicit. |
| R72 | Cross-site **survival rate** of discovered novels *is* the shift wall: ~1.0 on normal trays, ~0.0 on inverted Tray1 — the failure is the KNOWN inversion. |
| R73 | **CORRECTION**: R72's "1.0/0.0" was seed-fragile and inflated (**effective rank ~2**, not ~22 independent signals) → honest 0.945 / 0.083 over 3 seeds; 3 real bugs fixed. |
| R74 | End-to-end hybrid pipeline on tomato: known-only cold **0.730** ≈ the FedAvg baseline **0.738**; adding evolved novels does not move it. |
| R75 | First genuine LLM-driven discovery run (llama-3.3-70b operator): 88% of proposals LLM-authored. |
| R76 | gpt-oss-120b operator: 100% LLM-authored, and the gate **catches rediscoveries in live LLM output**. ⚠️ artifact later overwritten by R78. |
| R77 | LLM-discovered features through the real classifier: hybrid cold **0.715** vs known **0.730** (Δ −0.015 — novels marginally HURT); novel-only 0.617. |
| R78 | Domain-specific prompting **steers** proposals (BST pathophysiology → water-soaking/necrosis bands). Qualitative shift, not an accuracy gain. |
| R79 | Head fixed, 3 representations: **B-spline 0.862 > raw 0.803 ≫ novel-LLM 0.604** (cold). LLM novels are the worst representation tested. |
| R80 | **CORRECTS R79's explanation**: disabling the gate changes nothing (0.618 vs 0.616) — the LLM arm is weak from representational NARROWNESS, not gate filtering. |
| R81 | Given a data-derived discriminability profile the LLM **re-derives KNOWN features** — its best proposal is literally PRI (`R531/R570`), flagged `named_numeric`. |
| R82 | Data-grounding does **not** help classification: grounded novel cold 0.590 vs non-grounded 0.618. |
| R83 | Class-mean-curve grounding gives the highest single-feature *fitness* (0.908) and the best novel classification (0.637) — still ≪ raw 0.803 / B-spline 0.862. **Fitness ≠ accuracy.** |
| R84 | B-spline ∪ novel hybrid does **not** robustly beat B-splines: 0.869 [0.855–0.880] vs 0.862 over 3 seeds — the seed-0 "win" was noise. |
| R85 | Discovery **run-ledger + 0-API re-gate**: a paid run becomes re-scorable for free. |
| R86 | Algebraic simplification before canonicalization: planted disguised ratios escaping as "novel" went **3/4 → 0/4**. |
| R87 | `Program.complexity()` surfaced next to every promoted feature (3–7 vs 300 opaque weights) — interpretability as a reported quantity. |
| R88 | Deterministic machine-checked physics provenance: every promoted feature ships a `{band → chromophore}` audit line. |
| R89 | Complementarity-aware transfer fitness: of 43 gate-passing novels, 17 carry positive marginal AUC but magnitudes are **+0.0002…+0.005** — a fair Thesis-B null. |
| R90 | Evidence-based avoid-list from SDAAP (gate-flagged inverters appended to the prompt; monotone, cannot introduce rediscoveries). |
| R91 | Semantic-blinding ablation harness **built and plumbing-validated 0-API**; the publishable multi-seed live run was never done. |
| R92 | **CORRECTION**: adversarial review of the 7 `docs/12` improvements found 2 MAJOR bugs, both in the #2 re-gate (BH-FDR ran over a larger candidate set, flipping promoted→rejected); both fixed. |
| R93 | ~~Dimensionality-matched control~~ **SUPERSEDED BY R100**: the +0.0107 gap is NOT significant (paired-t **p=0.415**, 5/8 folds) and REVERSES on cold accuracy and under an L1 selector; "never leads at any budget" is **false** (k=5 llm is 1st of 10). The real support is WITHIN the bank: llm@89−llm@10 = +0.0436, **p=0.030**. Also: cold-LOTO `std` is exactly 0 (deterministic folds+head) → "5 seeds" on cold is **one replicate**. |

### `00_eda/PHASE0_FINDINGS.md`

- **What it does:** Establishes the data foundation and the *locked* deterministic baselines that motivate the entire project. Reproducible via `python -m tomato_fl.baselines` + `00_eda/preprocess_probe.py`.
- **Key contents / numbers:**
  - Deduplicated dataset = **469 spectra** (252 diseased / 217 healthy), 300 bands, 380.3–1020.9 nm; federated partition = 4 dual-class trays {1,3,4,5} + healthy-only Tray2 (`:6-11`).
  - Baseline table (`:14-21`): logistic/raw = **IID 0.938 vs LOTO 0.847 vs LOTO-min Tray1 0.600**; every interpretable variant trails.
  - Decisive results (`:23-36`): **(1) accuracy is saturated and uninformative** (every tray is internally separable at 0.92–0.99); **(2) the real problem is cross-client boundary shift** (Tray1 held out = 0.60 despite being internally separable at 0.96); **(3) textbook VIS vegetation indices UNDERPERFORM** — the disease signal lives in the **NIR ~928–953 nm intensity shape**, not the classic VIS indices (build features NIR-ward); **(4) preprocessing barely moves LOTO** (Tray1 stays ~0.61 under SNV / derivatives — the shift is in the discriminative signal itself).
- **Invariants / gotchas:** The design implication is explicit — the headline experiment is *recover Tray1 (and LOTO mean)*, where a single global model gets 0.60. Never reintroduce the Tray2 duplicate; keep splits tray-grouped.
- **Depends on / used by:** Points to `tomato_fl/data_spectra.py` (leakage-safe loader), `tomato_fl/features.py` (feature engineering, extended NIR-ward), `tomato_fl/baselines.py` → `00_eda/baselines.json`. This doc is the "why NIR, why cold-LOTO" justification cited throughout `RESULTS_LOG.md` §6.

### `00_eda/DATA_FINDINGS.md`

- **What it does:** The raw-data characterization done *before* modeling (via `00_eda/characterize.py` → `eda_results.json`). All numbers are computed, not estimated.
- **Key contents / numbers:**
  - **Critical duplicate finding** (`:27-32`): `Tray2_day5_diseased.csv` is a **byte-for-byte identical copy** of `Tray1_day5_diseased.csv` (same MD5 `d890ec8c…`). Effective unique data = **469 spectra**, not 529. Any split putting Tray1_diseased in train and Tray2_diseased in test **leaks** → the loader must dedup.
  - Leave-one-tray-out (dedup) LOTO mean ~0.837, **Tray1 collapses to ~0.567** (`:47-59`).
  - Top-10 discriminative wavelengths all cluster in **NIR 928–953 nm**; healthy leaves are *brighter* there (AUC < 0.5) (`:61-76`).
  - Data quirks (`:91-98`): raw 16-bit intensities (2404–65535); **65535 = sensor saturation** (4 cells in one Tray3_diseased column); 0 NaNs/negatives; **class + tray come from the filename, never internal column names** (healthy files reuse misleading `tray7-11`; Tray2_diseased uses `tray1`).
- **Invariants / gotchas:** Fixed thresholds in a prompt won't transfer across trays (per-client illumination/normalization differ) — the origin of the "cannot bake a static rule set into a prompt" argument. Mild class imbalance (252/217 dedup).
- **Depends on / used by:** Directly informs the loader contract (`tomato_fl/data_spectra.py`) and the [`docs/01_DATA_AND_FEATURES.md`](01_DATA_AND_FEATURES.md) landmines. Overlaps PHASE0 but is the finer-grained data audit.

### `00_eda/PHASE2_FINDINGS.md`

- **What it does:** Documents the semantic rule-clustering aggregator (FedDTPT Alg 2 on rules) and the sharing-vs-personalization question. Reproducible via `scripts/phase2_aggregation.py`.
- **Key contents / numbers:**
  - Semantic clustering **works and is faithful**: over all 4 clients' 12 rules, DBSCAN finds **exactly one** cross-client cluster (the `CTR2`/`NDRE` stance shared by Tray3+Tray4) and correctly flags the other 8 as idiosyncratic (`:8-15`). The consensus is genuinely *thin*, not a bug.
  - **Protocol A (cross-client transfer)**: consensus-only rules transfer poorly (MEAN 0.573); union-of-rules better (0.640) but still trails raw logreg (0.792). **Tray1 is unrecoverable by ANY method (0.42–0.53), including raw full-spectrum** (`:17-30`).
  - **Protocol B (personalization)**: each client served by its own rules reaches **MEAN 0.857** (Tray1 0.46→0.77), but **personalized ≡ local-only — sharing adds nothing** because consensus is too thin to flip any prediction (`:32-46`).
- **Invariants / gotchas:** The honest conclusion (`:48-56`): on this heterogeneous data the non-IID problem is solved by **personalization, not rule sharing**. Raises the still-open provenance question — do all 5 trays carry the same disease/cultivar/conditions? (see Open questions).
- **Depends on / used by:** Modules `tomato_fl/rule_embedding.py` (feature-stance embedding), `tomato_fl/server_semantic.py`. This is the pre-live (mock/structural) precursor to the PHASE3 live runs.

### `00_eda/PHASE3_LIVE_FINDINGS.md`

- **What it does:** The first *live* NaviGator experiments — cold transfer to an unseen tray with real llama-3.1-8b clients + gpt-oss-120b aggregator — and the multiseed error bars that made the conclusions definitive.
- **Key contents / numbers:**
  - Four aggregators under cold-LOTO; the **privacy-corrected framing** (`:52-73`): the `tree`/`logistic` baselines *pool raw spectra* and are **unrealizable ceilings**; the fair bar is the **FedAvg full-spectrum logistic = 0.738**.
  - Fully-federated single-seed (`:74-93`): federating grounding/selection **lowered** the LLM aggregators ~4–10 pp (honest, stricter); expel 0.681 remains strongest, only method to lift Tray1 (0.37 vs the 0.23 floor).
  - **Multiseed (5 seeds), the definitive result** (`:97-137`): cluster 0.544±0.031 < hybrid 0.605±0.049 < **llm 0.631±0.045 ≈ expel 0.648±0.034** (tied) — **"ExpeL is best" is NOT supported**; **all four robustly trail FedAvg-logistic 0.738**; FedAvg wins 3/4 trays; the loop's only robust edge is inverted Tray1 (expel 0.37±0.05 via the consistent `PRI` rule).
- **Invariants / gotchas:** The takeaway (`:129-137`): the interpretable loop's defensible value is **interpretability + Tray1 robustness, not accuracy**; no method recovers Tray1 to a usable level cold. Single-seed LLM numbers are noisy (expel seed-0 swung 0.65↔0.68) — **error bars were necessary**; always multiseed a mover.
- **Depends on / used by:** Produced by `scripts/run_live_experiment.py` / `scripts/run_multiseed.py` → `00_eda/live_*.json`, `multiseed.json`. Establishes the aggregator ordering and the 0.738 bar reused everywhere later.

### `paper/RESEARCH_PLAN.md` — ⚠️ FILE DELETED

> **This file is gone** (confirmed absent 2026-07-27). Everything below is a *summary of a deleted document*, retained because it records decisions nothing else captures — but every `:NN-NN` line reference in it is now unresolvable, and no claim here can be verified against a source. Treat it as historical narrative, not as a citable document. The live prose is `paper/sections/*.tex`.

- **What it does:** The forward-looking planning document (written 2026-07-15, synthesizing R1–R49 + a five-agent assessment). Not results of record — those stay in `RESULTS_LOG.md` — but the **narrative spine** and the prioritized roadmap.
- **Key contents / numbers:**
  - **Thesis A** ("federation is free; the shift is the wall") and **Thesis B** (the LLM is representation-bound; its value is interpretability + transfer-safe selection) (`:32-52`). Scope decision: **one paper**, SDAAP demoted from "the paper" to "one lever we test" — because R27+R44 make it a conditional, negative-leaning result (`:53-66`).
  - **Six-act structure** mapping every existing R-number to a home (`:67-76`).
  - **The hidden ledger** (`:82-93`): four *finished but unlogged* experiments (robustness, few-shot, ALE, conformal) — since paid down as R51–R54.
  - **Two honest corrections stated up front** (`:95-140`): the "LLMs degrade gracefully" hypothesis is **FALSE** on the random partition (R51); the **0.785 few-label anchor is STALE** → 0.687 (R52), and the real few-shot learner is a plain `local_logit`, not the PSH router.
  - **The organizing principle for NEW work** (`:154-168`): only publish findings where the LLM head behaves *qualitatively differently* from the classical head — "which shift, not how much." Run the 0-API classical arm first to confirm a differential exists before spending NaviGator budget.
  - **Confirmatory traps to avoid** (`:306-312`): don't re-run random-partition retention, "everything degrades under LOTO," "more features help classical," or "the LLM is worse at accuracy."
- **Invariants / gotchas:** This is a **plan**, and several of its "novel" avenues have since been *run and largely came back null/negative* (D1 drift → R55; B1 degradation×cold → R56; B2 band-drop → R57; E1 feature-count → R58; E2 gate-under-degradation → R59). Check the R-table before treating a plan item as open. The `paper/` drafts it references are **throwaway** (`docs/10`, memory note "paper-drafts-throwaway").
- **Depends on / used by:** Appendix (`:329-339`) lists the reusable assets (`tomato_fl/degrade.py`, `drift.py`, `anchors.py`, `regime.py`, `conformal.py`, the `scripts/run_*` runners, and the `insight_prompt.py` rendering knobs `sigfigs`/`hide_values`/`attach_ranges`/`extra_meanings`/`restrict_whitelist`).

---

## Data structures & contracts

There are no code dataclasses in this subsystem — but there are **numeric contracts** an implementer must not contradict when reporting or comparing. Treat these as fixed:

- **Headline metric = cold leave-one-tray-out (LOTO) transfer**, MEAN over the 4 dual-class folds {Tray1, Tray3, Tray4, Tray5}. Within-tray accuracy / personalization *peek* at the held-out tray and are only an oracle upper bound (`00_eda/RESULTS_LOG.md:15-20`).
- **The two protocols** (memorize; confusing them invalidates a comparison): **in-fed** = per-client 70/30 split; **cold/LOTO** = whole client held out. **R62 landmine:** "cold-LOTO" historically meant *two* protocols — tomato trains on 100% of each other client (`train_frac=1.0`), milk carved a 20% val slice (`train_frac=0.8`); they differ by ~0.002–0.011. Always state which (`00_eda/RESULTS_LOG.md:454`, and note four draft docstrings mislabelled the 70/30 in-fed split as "80/20", corrected in R68b `:1017`).
- **The fair federated bar = 0.738** (FedAvg full-spectrum logistic cold-LOTO mean). Pooled baselines (logistic 0.816, tree 0.693) are *unrealizable ceilings* marked `*` — never compare an interpretable method to them as if they were fair (`00_eda/RESULTS_LOG.md:32-38`, `PHASE3_LIVE_FINDINGS.md:62-69`).
- **The universal transfer-safe anchors = {PRI, ARI, nir_ratio_930_860}** (agreed by AUC-sign gate R59, coef-sign detector R23, and ALE R53). The **inverting family on Tray1 = {CTR2, NDRE, nir_plateau_norm, red_trough_depth}** (red-edge / chlorophyll). *(Reconciliation caveat, mark as partly unverified across detectors: ALE additionally flags `nir_ratio_950_800` and `NDWI970` as inverted (`RESULTS_LOG.md:639`), whereas the older §6 single-feature-AUC table listed `nir_ratio_950_800` as consistent (`:243`); and the anchor set evolved — early runs used `{PRI, nir_ratio_930_860, WBI, nir_ratio_950_800}` (`:206-210`) before ARI was added to the bank in R39. The one anchor no detector ever disputes is **PRI**.)*
- **Default live config** (unless a row says otherwise): seed 0, `fed_mode=mean`, 16 examples/client, ≤4 rounds, llama-3.1-8b clients + gpt-oss-120b aggregator via NaviGator, concurrency 8 (`00_eda/RESULTS_LOG.md:22-23`).
- **Canonical config of record = R5** (regime-conditional, no novelty gate) (`:462-465`).

---

## How it connects to the rest of the system

This subsystem is the *read side* of a tight loop: **runner → JSON artifact → Run-Log row → this narrative**.

- **In:** Every `scripts/run_*.py` runner writes a JSON artifact to `00_eda/` and the author appends an R-number row to `RESULTS_LOG.md` §9 (the memory note "results-log-doc" makes this mandatory: "append every new experiment + a Run Log row"). The findings docs (PHASE0/2/3, DATA) are the earlier phase write-ups that the Run Log continues.
- **Out (to code):** The findings *are* the design rationale for the modules documented elsewhere — e.g. the transfer gate `anchors.consistent_features` exists because of the §6 inversion table + R60; `hybrid_coefficients.py`/`hybrid_ensemble.py` (PSH) because of R23; `conformal.py` because of R17–R19/R54; `drift.py` because of R55; `rulefit.py` because of R31; the whole `tomato_fl/agent/` package because of R61–R67. When you touch one of those modules, read its R-number row first.
- **Out (to docs):** `docs/00_ORIENTATION.md` is the one-paragraph digest of this doc; docs 01–08/10 are the module-level guides whose *why* lives here. The paper (`paper/`) draws from here, but its drafts are throwaway — route durable findings back into this log and into code, not into draft prose.
- **Boundary functions/artifacts to know:** `evaluation.fedavg_logistic_cold_transfer` (the 0.738 bar), `evaluation._core_matrix` / `agent/task.py:EvalProtocol.cold_loto(train_frac=...)` (the protocol definitions), `anchors.consistent_features` (the gate), `scripts/run_flip_tray1.py` (the R60 oracle probe).

---

## Gotchas & landmines specific to this subsystem

**LIVE vs STALE/OVERTURNED ledger — read before quoting any number:**

| R94 | **GRR ablation**: no DETECTABLE contribution (cold ex-Tray1 0.8543 → 0.8566). ⚠️ **R100:** powered only to exclude effects above ~**0.12 AUC** (per-tray SD 0.0492, n=3, p=0.944) — say "no detectable contribution", never "no contribution". |
| R95 | ~~**Novelty and usefulness are ANTI-correlated**~~ **RETRACTED BY R100** (Spearman p=0.071; 13/45 AUCs are sign artifacts; the "0.329" novel has |AUC−0.5|=0.171, ABOVE the novel-tier mean). Only this survives:: gate-promoted novels span AUC 0.329–0.674, all below the rediscovered GRR (0.709) and PRI (0.820); the best candidate in the whole set (0.847) is a `family` rediscovery. Reframes the Claim-B null: proposing known indices is the CORRECT behaviour. |
| R96 | **Track bridge**: `research_loop/` (43 experiments) is the paper's ONLY numeric source (`paper/BUILD.md:10`) yet was never referenced by this log. Registered with a crosswalk. ⚠️ Its local "R6" collides with this log's R6 — cite `exp_NNN`, never its R labels. |
| R97 | **R74 at 5 seeds, all preserved**: hybrid−known = **+0.0030 ± 0.0044** (no lift). Refines R93: seeds are pointless for FIXED-representation cold-LOTO but ESSENTIAL when features are generated stochastically (`novel_only` SD 0.0339 vs `known` 0.0000). |
| R98 | **⚠️ Claim A's published numbers measured a TRUNCATED response.** `max_tokens=6000` vs a measured need of ~13,551 → empty content → all rows p=0.5 → acc≈0.80/AUC≈0.50 on milk = the published 0.7578/0.5291. Corrected: tomato in-fed **0.7801** vs paired head **0.8440** (Δ−0.064), not a collapse. Discovery arc unaffected. |
| R99 | **Milk in-fed, clean:** by AUC (milk's primary) the LLM **TIES** the classical head (0.6730 vs 0.6708), both at the ~0.67 mastitis ceiling. The head's accuracy 'win' (0.812) is the 0.7984 majority baseline — R67 defect #3 in reverse. **"LLMs are bad classifiers" is not supported by either corrected cell.** |
| R100 | **Adversarial audit of R93–R99** (31 agents, 27 candidates, 13 confirmed): four of this session's own rows overstated their evidence. R93 headline p=0.415; R95 "anti-correlated" p=0.071 + AUC sign artifact; R94 ~50× power overstatement; R98's mechanism arithmetically impossible. Survivors: R97 clean, R98/R99 headline accuracies real (McNemar p=0.049 / 2e-10). |
| R101 | **Re-analysis of R93 + R95: both headlines RETRACTED.** No matched-k representation difference is significant on either task (milk k=10 p=0.416, k=5 p=0.443 with the LLM AHEAD; tomato p=0.183). Novelty tiers are indistinguishable once AUC is sign-corrected (novel 0.158 vs non-novel 0.180, p=0.494). **Replacement finding: the study is underpowered for representation comparisons — needs |Δ|>0.05 AUC at n=4/n=8 folds.** |
| R102 | **A5: the 0.719-vs-0.578 split is NOT bank size — it REVERSES.** union(476) 0.625 > persisted(40) 0.573, and the paired head moves with it. Neither reproduces 0.719. The stable quantity is the LLM−head gap, ~0.09–0.11 regardless of bank. |
| R103 | **A6 ladder:** the LLM-head deficit does NOT shrink with scale over 20B→120B across 4 open-weights families — ρ=−0.757, **p=0.049**, it WIDENS. Kills "a bigger model would fix it". 1 of 7 cells is positive (gemma-31B beat the head). Scope: open-weights ≤120B, no frontier model exists on NaviGator. |
| R104 | **B4 modality split:** real as a RANKING (LLM 5th/13 milk vs 8th/13 tomato) but **not a parsimony win** — the LLM bank is Pareto-dominated on BOTH tasks (milk: `smooth` 31 feats 0.7715 > llm 89 feats 0.7671; tomato: `bspline` 10 feats 0.8887). |
| R105 | **B8 blinding:** the LLM's physical grounding is largely PROMPT-SUPPLIED — blinding the context drops chromophore-band grounding 0.650 → 0.303, ordinal trend **ρ=−0.652, p=0.0045**. Bounds the interpretability claim: much of R35/R88's grounding is scaffolding, not model knowledge. Recovered 0-API from ledgers after the live run died (R85's guarantee, first real use). |
| R106 | **B9 milk cold transfer recovered:** LLM novel features are BEST in-fed (0.736) and THIRD cold (0.680, behind bspline 0.707 and the literature bank 0.689) — a −0.056 transfer fall vs B-spline's −0.004. Thesis A reproduced in the discovery arc. |
| R107 | **⚠️ The ~$25 budget cap is REAL and EXCEEDED** (`budget_exceeded: 125.40 / 25.0`). The 2026-07-27 retraction was wrong and is reverted. Every "proxy 400" this session was a budget rejection misread as flakiness. Gate 3 cannot be closed by spending. |
| R108 | **R103 corrected at 5 seeds/model:** the scaling trend VANISHES (ρ −0.055, p=0.819) but the pooled deficit is significant (**−0.0602 ± 0.0710, p=0.0012, n=20**). Stronger claim: the gap is FLAT across 20B–120B, not widening. 4/20 cells positive. |
| R109 | **Seed-risk audit:** R77, R79, R80, R82, R83 and R106 still rest on SINGLE-SEED LLM artifacts — the exact power at which R93/R95/R103 all dissolved. Flagged UNCONFIRMED-AT-POWER. R80 (Δ0.002) and R77 (Δ0.015) are below this data's ~0.06 fold-level resolution and must not be quoted; R79/R106 are directionally safe. Blocked by R107, not oversight. |
| R110 | **The LLM-feature figure chain is now produced, reproducible and logged.** 18 committed figures had no producer, no Run-Log row and a hidden RNG defect. `make_figbench.py` (7 banks × 23 heads × 5 seeds × 2 protocols = **1280 metric cells**) now regenerates **1280/1280 to 4 dp**, with a `--check` mode the gate runs. **The one substantive correction: `gptoss_tomato_disc_bst` cold-LOTO has 14 of 23 heads AT OR BELOW the 0.5867 majority baseline** — before the reference line existed all 14 read as positive results. Baselines: tomato cold **0.5867** (4 dual-class trays only; the all-5-tray 0.4694 is the WRONG fold set), tomato in-fed **0.5390**, milk **0.5** AUC chance (milk's majority ACCURACY 0.7984 must never go on an AUC axis). `logistic_l1` was order-dependent (liblinear seeds from numpy's GLOBAL RNG, which the torch heads rewrite mid-run); pinned in `exp_020_model_benchmark.bench_head`. **The fix moved nothing published:** all four top-10 tables byte-identical, best-LLM ranks unchanged (milk 9/293 and 6/293, tomato 44/407 and 128/407), 47 of 1400 ranked entries changed and the highest-ranked score move is **milk cold-LOTO rank 39** (`pairwise_brute + logistic_l1` 0.7334→0.7337). ⚠️ **Corrected 2026-07-28:** this read "rank 45", which is the TOMATO cold-LOTO figure and contradicted `RESULTS_LOG.md` §18; the first score-move per case is milk cold **39** · tomato cold **45** · tomato in-fed **59** · milk in-fed **91**. Gate point 4 rewritten from a vacuous `git ls-files` test into three tiers (TRACKED / JOINED / RE-RUN) that reports what it did **not** verify. Reads as a leaderboard, never a test: n_effective is 4 trays / 8 weeks (R101). ⚠️ **R111 supersedes the "max \|Δ\| = 0.0029" cost figure** — that was the RNG pin's cost between two artifacts that were both already stale. |
| R111 | **⚠️ The 24 committed classical `bench_*.json` were STALE under this library stack, undetectably so.** R110's RNG fix hand-spliced one `logistic_l1` row into each and re-executed nothing else — proof: all 22 other rows keep a **byte-identical wall-clock `sec`** in all 24 files. A genuine re-run here moves heads nobody re-ran: **8/23 heads on `bench_tomato_bspline`, 10/23 on `bench_milk_bspline`, worst `sgd_log` `infed_acc` 0.9248 → 0.9078 (\|Δ\| 0.0170)** — 6x the 0.0028 R110 books as the fix's whole cost. **Not the RNG pin:** the PRE-fix code reproduces the NEW values (milk/`bspline` `svm_linear` `infed_auc` committed 0.4760, pre-fix code 0.4776, post-fix 0.4776), and `svm_linear` is one of the 13 "deterministic" heads. **Root cause: the artifacts recorded NO environment** (keys were only `exp/task/rep/primary/n_features/seeds/rows/n_failed`), so a Windows-era cell and a macOS cell were indistinguishable on disk — migration debt, fixed by `env_stamp()`/`env_drift()` + `tests/test_bench_env_stamp.py`. **Published impact:** splicing 2 of 31 reps changes **155 of 1400** ranked entries; `gptoss_tomato_union + calibrated_svm` goes 128 → 129. **All four top-10 tables held — but only THREE are safe by construction** (`milk_loto_auc`, `milk_infed_auc`, `tomato_loto_acc` have 0/10 entries on a stochastic head); **`tomato_infed_acc` has 3/10** (`snv + passive_aggressive` rk3, `contrem + logistic_l1` rk7, `contrem + passive_aggressive` rk10) and held only empirically. Never say all four top-10 tables are exclusively deterministic. Full 24-artifact regeneration PENDING; 0.0170 is a lower bound. |
| claim | status | correct current statement |
|---|---|---|
| "P(y\|x) is globally inverted on Tray1" / "Tray1 is a global label inversion" | **REFUTED (R60)** | Tray1 inverts on a **feature subset** (red-edge/chlorophyll family) and agrees on {PRI, ARI, nir_ratio_930_860}. Flipping all labels backfires. |
| "LLMs degrade more gracefully than classical models under missingness/degradation" | **REFUTED (R51)** | The **opposite** holds on the random partition — `fedavg_logistic` is the most graceful; rule/LLM heads fall hardest. |
| few-label recovery of Tray1 = **0.785** (the PSH-router anchor, R23) | **STALE** | 0.785 (R23) → 0.724 (R24) → **0.687±0.159** (R52). The honest few-shot figure is a plain `local_logit` ~**0.83 @k=5**, not the PSH router. No rule-head few-label arm exists yet. |
| "ExpeL is the best aggregator" | **NOT SUPPORTED (R3/multiseed)** | `llm ≈ expel` tied within error; ordering `llm ≈ expel > hybrid > cluster`. ExpeL's only unique edge is inverted Tray1. |
| prompt-opt track (R12/R13, §10) "IMPLEMENTED + LIVE-EVALUATED" | **CODE GONE / UNVERIFIABLE (R68c)** | `tomato_fl/prompt_opt.py`, `RoundConfig.prompt_opt`, `scripts/run_promptopt_matrix.py` **do not exist in the repo** (confirmed: 0 matches for `prompt_opt` anywhere in `tomato_fl/`). Those numbers cannot be regenerated. |
| PSH cold "transfer-safe rules" general accuracy (pre-R68a) | **INFLATED (R68a)** | A `hybrid_ensemble.rule_proba` tie-break bug sent no-fire rows to class 0 instead of `default_cls`; corrected cold numbers drop toward **~0.60** (Tray4 0.814→0.637 etc.). |
| SDAAP "competitive in-fed / recovers hand-picked" (R26 single-seed; formerly cited to `intro_methods_draft.md` H1 "0.766 vs 0.773" — **that file no longer exists**; the numbers themselves are live and R48-sourced) | **OVERTURNED (R27)** | With the parse bug fixed + multiseed, **static-PRI beats SDAAP-gated** on tomato (in-fed 0.812 vs 0.676; cold 0.749 vs 0.520). SDAAP wins only on **milk fat** (R44, +0.066). Reframe as a conditional, not a leading result. |
| matrix-clustered regime (R9) numbers | **superseded; code reverted** | Backfired (expel 0.30); the JSON/results remain for the record but the code path was removed. |
| novelty gate (regime "gated", R4) | **removed; strictly harmful** | Concept shift can't be detected label-free, so the gate mis-fires; plain nearest-regime routing (R5) is the better design. |
| a paper-draft §6 conformal sentence (logistic 0.48/0.05/0.67, reasoningbank 0.85/0.79/0.24) — the source names it only as "§6's conformal sentence / the draft", the specific draft filename is *(unverified)* | **STALE (R54 reconcile, `RESULTS_LOG.md:673`)** | Those are R24-protocol numbers on a different split; standardize on `conformal_full.json` (logistic coverage/abstain/sel-acc 0.289/0.022/0.291). |
| `Report 7-13.md` few-label 0.785 (**file no longer exists**) | **STALE** | Same as the 0.785 row above; the report is a dated snapshot, not corrected in place. |
| **GRR "discovered a new transfer-safe index"** (R26; asserted in 7 live docs incl. `docs/00` and R26's own Run-Log row) | **REFUTED (R69)** | R69's gate classifies GRR (`R573/R696`) as `family` — trivially enumerable, categorised identically to a randomly generated ratio, and a band-offset twin of the already-catalogued **GI (`R550/R670`)**. Nested-CV AUC **0.709** vs PRI **0.820** (11th of 45). Never ablated, so no accuracy is attributable to it. All 7 sites corrected 2026-07-27. |
| **"LLMs are good feature generators"** in its strong form (`research_loop/LEADERBOARD.md:69` "the paper's real LLM win") | **NOT SUPPORTED on accuracy** | R43 (5 seeds, pre-registered, adversarially reviewed) is titled "the confound-free **Claim B** verdict" and concludes the synthesis/selection role "is NOT justified on accuracy": L_llm 0.665 ≈ random 0.644 < brute-force 0.679 < expert 0.713. R77 (hybrid 0.715 < known 0.730), R79 (novel 0.604 ≪ bspline 0.862), R89 (+0.0002…+0.005) agree. `paper/sections/*.tex` has already retreated ("only match, never beat"; "buys interpretability, not lift") — the markdown has not. Defensible claim: **parity at lower dimensionality + interpretability**, modality-dependent. |
| R77 / R80 / R82 / R83 single-seed headlines | **UNCONFIRMED AT POWER (R109)** | All seed-0 only. R80's Δ is 0.002 and R77's 0.015, both far below the ~0.06 fold-level resolution this data supports (R101). Three comparably-powered headlines (R93, R95, R103) dissolved when properly tested. Do not quote as findings until multiseeded; blocked by the budget cap (R107). |
| R103 "the LLM deficit widens with scale (ρ=−0.757, p=0.049)" | **ARTIFACT OF LOW SEEDS (R108)** | At 7 clean cells the trend looked significant; at 20 it is ρ=−0.055, p=0.819. The replacement claim is stronger: flat across scale, pooled deficit −0.0602 ± 0.0710, p=0.0012. |
| R93 "the milk advantage is dimensionality; bspline beats the LLM at matched k" | **NOT SIGNIFICANT (R100)** | Paired per-fold: +0.0107, SEM 0.0124, 5/8 folds, p=0.415. Reverses on cold accuracy and under an L1 selector. "Never leads at any budget" is disproved by its own artifact (k=5 llm 1st of 10). What IS supported: within the bank, llm@89−llm@10 = +0.0436, p=0.030. |
| R95 "novelty and usefulness are anti-correlated" | **RETRACTED (R100)** | Spearman(tier, AUC) +0.272 p=0.071; novel vs non-novel |AUC−0.5| p=0.494. 13/45 candidates have AUC<0.5 — a SIGN convention, not weakness. Survives only as: the four promoted novels all fall below PRI (0.820) and GRR (0.709). |
| the 2026-07-27 claim that the ~$25 cap does not exist | **REVERSED (R107)** | The API returns `budget_exceeded: Current cost 125.40, Max budget 25.0`. The cap is real and exceeded; the retraction propagated to ~19 sites has been reverted. |
| **all published LLM-as-classifier numbers** (milk 0.529/0.7578, tomato 0.578, and the exp_006 table) | **UNRELIABLE — CONTAMINATED (R98, scoped by R100)** | Produced at `max_tokens=6000` against a measured need of ~13,551, so responses were truncated and rows fell back to p=0.5. ⚠️ **R100 retracts the stronger claim:** TOTAL truncation would give AUC exactly 0.5000 and tomato acc 0.4531, but the published figures are 0.5291 and 0.5781 — so partial truncation and/or the pre-P0.2 parser explains them, not total truncation. The numbers remain unreliable; the mechanism is not fully identified. Corrected tomato in-fed: LLM 0.7801 vs paired head 0.8440. **Regenerate before quoting any Claim-A number.** |
| R47 / R49 ICL figures (in-fed 0.727/0.705, cold 0.571/0.550) | **UNREPRODUCIBLE HERE (A4)** | Both cite artifacts under `LUMIR-repro/`, the UNLICENSED sibling clone, which is absent on this machine. Prose-only; seed counts unstated. **Consequence:** every reproducible LLM-as-classifier number in the repo is cold-LOTO only — there is no checkable in-fed ICL result (A3 closes this). Do not vendor the clone to fix it. |
| the milk "13/23 heads" LLM win over B-splines (`exp_038` vs `exp_020`, 5 seeds) | **CONFOUNDED BY DIMENSIONALITY (R93)** | The LLM bank had **89 features vs B-spline's 10**. At a matched budget of k=10 the ordering REVERSES: bspline 0.7010 > llm_bandmath 0.6903. The LLM bank needs k=40 to merely match B-spline's 10-feature score, i.e. it is Pareto-dominated at low dimensionality. Quote the 13/23 figure only alongside the matched-k result. |
| survival rate "1.0 normal / 0.0 Tray1" with ~22 independent novel signals (R72) | **INFLATED (R73)** | Seed-fragile; honest figures are **0.945 / 0.083** over 3 seeds, and the ~22 programs have **effective rank ≈ 2**. The qualitative split is robust; the exact numbers were a seed-0 artifact. |
| R79's explanation that novel-only loses *because the gate excludes good indices* | **REFUTED (R80)** | Gate on vs off is indistinguishable (0.618 vs 0.616). The cause is representational narrowness, not filtering. |
| R76 "the gate caught 2 live rediscoveries" | **UNREPRODUCIBLE (artifact overwritten)** | R78 wrote to the same path (`00_eda/discovery_llm_gpt-oss-120b.json`); the file on disk is R78's run. Claim survives only as prose. Output paths are seed/variant-tagged as of P0.4. |

**Other landmines:**
- **`clip_saturation` (default `True`) is a small row-dependent leak** in `data_spectra.load_dataset` — it winsorizes each band's top 0.5% over *all* rows before the split (R68b, `:1004-1010`). Impact is measured-small (every tomato number stands), but it sits upstream of where the contract suite checks row-independence.
- **Single-seed LLM results are noisy.** Multiple "movers" evaporated under multiseed (R13 prompt-opt, R11↔R7 expel PRI↔NDRE swing, R3 vs R2 expel). Always multiseed a mover before believing it. **The old "keep LLM seeds ≤2–3" rule is RETIRED** — it existed only to protect a ~$25 budget cap that turns out not to exist (corrected 2026-07-27). Seed counts are now bounded by wall-clock and rate limits, not dollars, so use MORE seeds on anything you intend to publish. Any finding whose evidence is 2–3 seeds is a candidate for re-running deeper.
- **The paper drafts are throwaway** and carry stale headline numbers by design (`RESULTS_LOG.md:676-681`). Do not "fix" draft prose; route findings into this log + code.
- **§17 corrections live inside `RESULTS_LOG.md`.** A number in an early section may already be corrected 900 lines later. Grep §17 (R68) before quoting a PSH-cold or prompt-opt figure.

---

## Open questions / TODO / dead-code observed

- **Provenance of the trays (PHASE2, `:53-56`):** do all 5 trays carry the same disease / cultivar / growth conditions, or is Tray1's disagreement a disease↔tray batch confound? Needs experiment metadata; unresolved. R60 leaves a related open thread: **Tray3 jumps to 0.96 under the label flip**, suggesting Tray3 may be *better* discriminated by the CTR2/red-edge family than by PRI (would corroborate R47's cold-Tray3 ICL anti-correlation and R56's Tray3 regularization benefit) — hypothesized, not yet probed (`RESULTS_LOG.md:452`).
- **No interpretable-rule few-label arm (R52 gap):** the deployment "so what" (few labels recover the inverted tray) currently rests on the *linear* head only; the `rb_showwork` **rule-refit** few-label experiment does not exist. Either add it or state plainly that few labels recover the linear head, not the interpretable one (`RESEARCH_PLAN.md:137-139`, `RESULTS_LOG.md:634`).
- **Dead / unwired code called out in the log:**
  - `conformal.py::federated_calibrate` — coded and unit-tested but **never invoked** in the pipeline (the run pools the calibration fold via `calibrate`) (`RESULTS_LOG.md:673, 681`).
  - The agent-package **codegen allowlist is a "decision on record, not an enforced gate"** — nothing calls `is_allowed`/`allowed` outside tests and `codegen.py` does not import `registry` (R67, `:975`; corroborated by memory note "agent-package").
  - `tomato_fl/agent/spec.py` was port-locked in R63 but left with **zero callers outside tests** until R67 adopted it in `run_agent.py`; the legacy `index_bridge`/`milk_features` paths were deliberately **not** shimmed (a 1e-12 shift could flip a threshold) — the five-fold divergence is documented + pinned, not unified (`:455`).
  - `TomatoBSplineDomain`/`Custom28Domain.compute_features(...)` are identity passthroughs that **ignore their `X` argument** (return the full matrix) — not a leak, but a trap for any caller passing a subset (R61, `:453`).
- **Prompt-opt code restoration (R68c):** if the prompt-optimization thread is ever revived, the code must be rebuilt from scratch; R12/R13 should be treated as unverifiable until then, or the rows explicitly marked as such.
- **RESEARCH_PLAN forward items still genuinely open** (most of the plan's "novel" avenues were run and came back null — R55–R59): the ones with residual life are **A2 conformal×few-shot fusion** (abstain while label-free, then few-label-recover as a function of k — never run jointly) and **A3 validate-or-scope-out `federated_calibrate`** (`RESEARCH_PLAN.md:190-197`).
