# Report — 7/13 (2026-07-13)

**Project:** Federated, black-box (inference-only LLM), interpretable **rule-synthesis** classifier for spectroscopy — tomato VIS/NIR (bacterial spot / *Xanthomonas perforans*) and milk NIR (mastitis + composition).
**Repo:** https://github.com/TheThingsThat/Tomato-Spectroscopy-FL · results detail in `00_eda/RESULTS_LOG.md` (R1–R43).

This report has two parts: **(I)** a synthesis of all project findings so far with a model-capability ranking, and **(II)** a multi-agent research synthesis on whether LLMs are feasible in spectroscopy classification and how this work adapts.

---

## Part I — Whole-project synthesis & model capability ranking

### Thesis

> Accuracy was never the problem. Cross-client distribution shift is — and specifically **concept** shift. The interpretable and LLM methods earn their keep through robustness, auditability, and honest abstention, not accuracy. The LLM specifically is a **~1-point overlay**, confirmed from five independent angles.

### Two datasets, two faces of one problem

- **Tomato = concept shift.** In-distribution accuracy saturates (~0.93). The object of study is a single anomaly: **Tray1 is an inverted regime** — the class→feature direction flips (red-edge/chlorophyll indices point the wrong way). Trained on the other trays, every model fails on held-out Tray1. This is a genuine P(y│x) change, not covariate drift.
- **Milk = signal ceiling + covariate shift.** Mastitis-from-NIR caps at **~0.65–0.68 AUC for every method** — the signal, not the method. The composition gradient proves it: same pipeline, **Fat 0.96 ≫ Protein 0.77 > Lactose 0.70 ≫ Urea 0.45 ≈ SCC 0.57**. The milk cow-partition is *covariate* shift (gentle AUC 0.66→0.63) with **no** Tray1-style inversion — which is what makes the tomato inversion special.

### Findings that survived multi-seed noise

1. **Partition structure dominates everything.** Every method scores ~0.90–0.93 on a *random* partition and drops on the *tray* partition (R21/R24/R28). The predecessor paper's 0.87–0.93 held-out was a random-partitioning artifact that hid Tray1. Remove the inverted client and the cold-transfer cliff *and its variance* vanish (~15× variance collapse, R28) — Tray1 is the entire hard-transfer problem.
2. **The inversion is model- and representation-independent — capacity backfires.** NN+FedProx is best on random data (0.93) and **worst** on cold Tray1 (**0.22 < logistic 0.62**) — more capacity overfits the training-tray map and inverts harder (R22). B-spline representation recovers Tray1 *in-fed* but the cold inversion persists (R20).
3. **The shift is detectable at the server — but only if you've seen it.** Per-client logistic *coefficient signs* flag Tray1 with no labels (PSH, R23); conformal *coverage collapse* is a rigorous label-quantified detector (0.29 vs 0.90, R17–R19). But when Tray1 is *held out*, the inversion is **undetectable label-free**. Only a few labels (k=10) recover it (Tray1 → 0.785, R23).
4. **`rulefit_linear` is the accuracy workhorse; the LLM is not the engine.** The >0.90 signal is *linear in the B-spline curve-shape coefficients* — `rulefit_linear` (B-spline linear + named rule overlay) hits **0.917** generalization; pure if-then rules cap **~0.85**; discretizing a linear signal destroys it (R31). The LLM cites **0/12** raw B-spline coefficients when named indices are present (R30) — it needs physically-named features.
5. **Interpretable value = Tray1-robustness + honest abstention, not accuracy.** The LLM aggregators beat the decision-tree baseline but trail full-spectrum FedAvg-logistic (multiseed: cluster 0.544 < hybrid 0.605 < llm 0.631 ≈ expel 0.648, **all < 0.738**). Their *only* robust edge is inverted Tray1, via the cross-tray-consistent PRI rule (expel 0.37 vs FedAvg 0.29). Under conformal, rule bases *abstain* honestly on Tray1 while dense models are *confidently wrong* (R18).

### This session (R40–R43): the LLM's feature role, settled

- **R40** — Given a menu that *included* the disease-specific `ARI`/`NDWI970`, `rb_showwork` cited **zero** of them across 3 seeds; it reused `PRI`/`NDRE`/`CTR2`. Its Tray1 "recovery" was `PRI` doing its usual job. Cold 0.748±0.035.
- **R41 / E1** — Learner held fixed, only the feature matrix swapped: **complex ratios beat raw** — but *random* ratios also beat raw, so the win is the scale-invariant ratio *form*, not LLM synthesis. The LLM's chosen composites sit **at the random-ratio floor** and are **matched-or-beaten by brute-force enumeration** on 3/4 trays. New module `tomato_fl/pairwise_features.py` = the brute-force control the project never had.
- **R42 / E2** — Asked to *rank* the 30 features from biology alone, the live LLM put `NDVI`/`NDRE` first and buried every disease-specific feature (`ARI`, `NDWI970`, `CRI`…) in the **last 7 of 30**; its ranking correlates with true cross-tray transfer at **−0.14**, worse than plain regression weights (**+0.29**).
- **R43 / E1b** — An adversarial verification panel flagged two confounds (a strict compiler stripped the LLM's `ARI`/`TCARI`/`WBI` proposals out of `L_llm` and into `E_expert`; the cold-mean folds in Tray1 where all arms are sub-0.5). The fair rerun (faithful compilation of the LLM's own forms, per-fold self-selection, and an expert-bank ablation) **dissolved both confounds** — `L_llm_fair` ≈ `L_llm` (0.669 vs 0.665) and `E_expert_ablate` ≈ `E_expert` (0.718 vs 0.713). The null is now clean and funnel-free.

**Honest nuance:** the LLM's *ideas* have value (its RAG surfaced `ARI`/`WBI`), but the **LLM-in-the-loop pipeline** (propose → compile → select) does not beat cheap classical construction, and **no feature source touches the Tray1 inversion.**

### Model capability ranking

The single most important result of the project is that **there is no one ranking — capability is axis-dependent.** Ratings 1 (weak) – 5 (strong), synthesizing all logged runs (R1–R43).

| Method | In-dist acc | Cold transfer | Shift-robust | Interpret | 0-API / cost |
|---|:--:|:--:|:--:|:--:|:--:|
| **Classical** | | | | | |
| `rulefit_linear` | 5 | 4 | 3 | 5 | 5 |
| FedAvg full-spectrum logistic | 4 | 5 | 2 | 2 | 5 |
| NN + FedProx | 5 | 4 | 1 | 1 | 4 |
| PSH hybrid (param-space) | 4 | 3 | 5 | 4 | 4 |
| `rulefit_treeonly` | 4 | 4 | 3 | 5 | 5 |
| Brute-force ratios | 4 | 3 | 2 | 3 | 5 |
| **LLM-in-the-loop** | | | | | |
| reasoningbank | 3 | 3 | 4 | 5 | 2 |
| ExpeL | 3 | 3 | 4 | 5 | 1 |
| llm (Mixture-of-Agents) | 3 | 3 | 2 | 5 | 2 |
| show_work (static-PRI) | 4 | 3 | 3 | 5 | 2 |
| hybrid / cluster | 2 | 2 | 1 | 4 | 2 |
| LLM feature proposer | 3 | 2 | 1 | 4 | 2 |

**Per-axis winners:**

| Axis | Winner(s) | The number | Loser to avoid |
|---|---|---|---|
| In-distribution accuracy | NN+FedProx ≈ dense B-spline | ~0.93 (random) | LLM rules cap ~0.72–0.81 |
| Realizable cold transfer (mean) | FedAvg full-spectrum logistic | 0.738–0.82 | cluster/hybrid 0.54–0.61 |
| Best interpretable accuracy | `rulefit_linear` | 0.917 gen / mastitis-best F1 | pure LLM rules ~0.85 |
| Concept-shift (Tray1) robustness | PSH hybrid (detect+recover) | in-fed 0.48→0.82; few-label 0.785 | NN+FedProx (0.22, worst) |
| Honest uncertainty | conformal + rule bases (abstain) | coverage 0.29 flags it | dense (confidently wrong) |
| Interpretability × cost | `rulefit_treeonly` / `rulefit_linear` | 0-API, named rules | ExpeL (9× LLM cost) |

**Tier list** (for the project's goal — realizable, federated, interpretable cross-tray transfer):

- **S — `rulefit_linear`**: 0.92 in-dist, ~0.83 gen, named-rule interpretable, 0-API. The workhorse.
- **A — FedAvg full-spectrum logistic** (best realizable cold accuracy, opaque) · **PSH hybrid** (owns concept-shift) · **NN+FedProx** (owns in-distribution, liability under shift).
- **B — `rulefit_treeonly`** · **brute-force ratios** (cheap, matches LLM composites) · **reasoningbank / ExpeL** (best LLM aggregators; edge is Tray1 via PRI, at high cost).
- **C — llm (MoA) / show_work-PRI** (interpretable, ~0.63–0.75, LLM is overlay).
- **D — hybrid / cluster / LLM-feature-proposer** (don't beat the cheap baselines).

### The wall that remains

Every method, LLM or classical, leaves **cold held-out Tray1 below chance** — the concept inversion is undetectable label-free once the tray is unseen, and no feature engineering, capacity, or LLM reasoning changes that. The only levers that work: *seeing a few labels* from the new regime (PSH k=10 → 0.785) or *detecting-and-abstaining* (conformal).

---

## Part II — Can LLMs be feasible in spectroscopy classification?

*Synthesis of three parallel web-research passes (traditional-model limits · LLMs in spectroscopy · gap-filling mechanisms) integrated with the project findings above.*

### Verdict (role-split)

As the **classifier** — ingesting a spectrum, outputting a label — **no, and this is settled in the literature, not just our project.** There's a structural barrier (LLMs can't natively read continuous numeric spectra) on top of the match-but-never-beat pattern. As a **thin reasoning/knowledge/orchestration layer over *derived* features**, LLMs are feasible and modestly useful — and the field is independently converging on the architecture we built. The real opportunity is not accuracy; it's the field's documented blind spot — **concept shift** — which our Tray1 work attacks.

### What traditional models fail at — and whether an LLM fills the gap

| Traditional-model limitation (evidence) | Can an LLM / knowledge layer fill it? |
|---|---|
| **Cross-instrument/batch/season transfer** — #1 industrial problem. ~20× RMSE blow-ups cross-instrument; 21–24-pt val→test collapses (Sineesh & Kamsali 2025); >50% seasonal loss. DS/PDS are fragile patches (Workman 2018, *Appl. Spectrosc.*). | **Partly — via pretraining, not the LLM.** Self-supervised domain transformers (DreaMS, *Nat. Biotechnol.* 2025) and in-context tabular FMs (TabPFN-NIR) help transfer/few-shot — yet TabPFN only *ties* plain Ridge. The LLM *knowledge* component is not the driver. |
| **CONCEPT shift** (P(y│x) flips) — the field's toolkit silently *assumes covariate shift* and "rarely even names" concept shift. **Under-studied.** | **The genuine opening.** A layer that detects direction-flips and reasons about mechanism is under-explored — exactly what our Tray1 work is. |
| **In-domain ≠ out-of-domain** (the "better" in-domain model often generalizes worse — Mishra & Passos 2022, *TrAC*; preprocessing chosen on test = leakage). A *credibility* crisis. | **No — but classical shift-detection does.** Conformal / applicability-domain layers (Norinder 2014, *JCIM*; soil-spectral conformal 2025) flag OOD; the LLM can *triage/narrate*, not detect. |
| **Preprocessing brittleness** — ~16-pt R² swings from one scatter-correction choice; preprocessing can *hurt* (Mishra & Woltering 2021, *Talanta*). | **Promising, unproven.** LLM+RAG method-selection (LUMIR, *Anal. Chim. Acta* 2025) picks pipelines by literature majority-vote — no evidence it beats Bayesian AutoML. |
| **Data hunger** (CNNs need ~500 samples; below that PLS wins — Walsh 2023). | **Real in low-label regimes** (FM priors, few-shot) — but *matches*, doesn't beat, a properly-trained specialized model. |
| **Interpretability = regulatory gate** (food/pharma/agri won't deploy black boxes). | **Careful — LLM explanations are *plausible, not faithful*** (Turpin, NeurIPS 2023: true decision driver verbalized <20%). *Grounded rules dodge this* (below). |

### The honest ceiling: why "LLM-as-classifier" is off the table

1. **The tokenization/numeric barrier is structural.** BPE tokenizers shred continuous absorbance vectors; no general LLM ingests a raw 1,000–3,000-point spectrum as numbers. Every working system converts to image/tokens/tabular/**derived scalars** — which is what our feature/rule pipeline does.
2. **VLMs pointed at spectra are weak** — ~56% structure elucidation, ~6% generation, hallucinated band assignments (–OH for a textbook C=O band; SpectrumWorld, arXiv 2508.01188). NMR near-worst (GPT-4 3/19).
3. **The famous LLM-chemistry agents never read spectra** — ChemCrow (*Nat. Mach. Intell.* 2024), Coscientist (*Nature* 2023) orchestrate tools; numeric work stays with non-LLM code. And **match-but-not-beat is a law**: CAAFE feature engineering (0.798→0.822, "like RF instead of logistic"), the ideation→execution gap where LLM novelty *evaporates* (Si & Hashimoto, arXiv 2506.20803), TabPFN≈Ridge. Our "~1-point overlay, not the engine" is the same finding the field keeps rediscovering.

### Where LLMs *are* feasible — the field is converging on our design

**LUMIR** (*Anal. Chim. Acta* 2025) says raw spectra "defeat both chemometrics and LLMs," so it uses the LLM to **RAG over papers → select validated features/preprocessing → feed low-dim features to conventional models** — our SDAAP bootstrap, arrived at independently. Evidence-ranked feasible roles:

1. **Shift detection + human-in-the-loop** (strongest, deployable) — load-bearing part is *classical* (conformal / coefficient-sign); the LLM narrates.
2. **Low-data priors / cold-start** — real in truly small-n regimes.
3. **Literature-grounded method/feature selection (RAG)** — grounds well; "discovers *superior* features" is unsupported (our E1/E2 confirm).
4. **Orchestration + drafting** — measurable time savings within narrow scope, *not* a faithful audit trail.

### How our work adapts

**Directly reusable — our code already targets the field's gaps**
- **Concept-shift detection is our differentiator.** PSH coefficient-sign-inversion detector (R23), conformal coverage-collapse (R17–19), and the cross-tray-consistency gate (`anchors.consistent_features`) address the blind spot flagged as *thin* in spectroscopy. Reframe as **"concept-shift-aware calibration transfer"** — the publishable contribution, because the field only handles covariate shift.
- **`rulefit_linear` is interpretability *without* the faithfulness trap.** The literature's damning finding is that LLM explanations aren't faithful (<20%). Our rules are **grounded on data before they're kept** — data-faithful, not LLM-narration. A genuine edge over "ask the LLM to explain," and a direct answer to the regulatory gate.
- **`DataDomain` interface** (tomato→milk in ~70 lines) is the substrate to plug in NIR/Raman/IR datasets and test the field's methods head-to-head.
- **`attach_ranges`** — our fix for LLM threshold-calibration on unseen scales — a reusable primitive for any LLM-rules-over-features pipeline.
- **Our methodology *is* a contribution.** Multiseed + adversarial verification + the brute-force control + leakage-clean cold-LOTO answers the field's #2 crisis (in-domain metrics don't predict OOD / unfair baselines / preprocessing leakage).

**Indirectly — the pivots that make it "work"**
- **Reposition the LLM from engine to overlay** — three validated roles: SDAAP-style literature→feature/method selection (=LUMIR), the grounded-rule interpretability layer, and a shift-triage + human-in-loop narrator. Stop chasing the LLM as classifier.
- **Adopt a domain foundation-model backbone for covariate shift.** The clearest transfer lever is self-supervised NIR/Raman pretraining (PEAMATL-style; DreaMS for MS) or in-context tabular FMs (TabPFN). Concrete upgrade: a pretrained NIR transformer for the *normal* trays' covariate shift, keeping our concept-shift detector + interpretable overlay for Tray1.
- **Lean into the federated angle** — underexplored. Calibration-transfer methods assume you can *pool* standardization samples; we don't. **Federated, concept-shift-aware calibration transfer** with only rules/scalars crossing the wire is a novel combination.

### Bottom line

LLMs are feasible in spectroscopy **as a thin, auditable overlay — not as the classifier — and the field has independently validated that shape.** Value = interpretability, low-data priors, literature-grounded orchestration, shift-awareness, with classical statistics (conformal, domain adaptation, regularized linear/rule models) load-bearing. Our project is a faithful microcosm of that verdict — *and* it has a real edge on the field's biggest unaddressed problem, **concept shift**, which almost no spectroscopy work even names. That gap, plus the federated framing and grounded-rule interpretability, is where "our work made to actually work" should point.

### Selected sources

Peer-reviewed anchors: Workman 2018 (*Appl. Spectrosc.*, calibration-transfer review); Mishra & Passos 2022 (*TrAC*, "Deep learning for NIR: hypes and benefits"); Mishra & Woltering 2021 (*Talanta*, preprocessing can hurt); Walsh et al. 2023 (*J. Near Infrared Spectrosc.*, CNN-vs-PLS ~500-sample crossover); DreaMS 2025 (*Nat. Biotechnol.*, MS foundation model); ChemCrow 2024 (*Nat. Mach. Intell.*); Coscientist 2023 (*Nature*); ChemBench / Mirza et al. 2025 (*Nat. Chem.*); MaCBench 2025 (*Nat. Comput. Sci.*); Turpin et al. 2023 (NeurIPS, CoT not faithful); Norinder et al. 2014 (*JCIM*, conformal applicability domain); CAAFE / Hollmann et al. 2023.
Recent preprints (verify before citing): TabPFN-for-NIR (arXiv 2605.21544); LUMIR (arXiv 2507.21471 / *Anal. Chim. Acta* 2025); SpectrumWorld / SpectrumLab (arXiv 2508.01188); Si & Hashimoto "Ideation-Execution Gap" (arXiv 2506.20803); Sineesh & Kamsali 2025 (arXiv 2601.16107).
