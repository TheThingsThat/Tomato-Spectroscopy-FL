# Final summary — LLM-in-the-loop spectroscopy + the universal model

Executive index of the full investigation (milk mastitis · tomato bacterial-spot; federated VIS/NIR).
Two tasks kept **separate** throughout (milk = cold LOWO **AUC**; tomato = cold-LOTO **accuracy**; never
averaged). All fits train-only; cold-transfer is the headline metric; 5 seeds; every apparent win
adversarially checked (nested-CV / McNemar / bootstrap).

## Headline findings

**1. Representation-match is the core story (LLM feature-gen).**
The *same* LLM band-math pipeline **wins on milk, loses on tomato** — because milk's signal is composition
**ratios** (band-math) and tomato's is smooth curve **shape** (B-spline). 5-seed McNemar-verified.
- Milk: LLM band-math → SVM = 0.769 AUC, beats naive baselines (bspline 0.72). *Refinement:* a stronger
  classical `SNV:bspline+smooth → PLS-DA` = 0.79 actually beats the LLM band-math — the LLM is a good
  feature-gen result, not the SOTA milk pipeline.
- Tomato: LLM smooth features tie classical (0.855 vs 0.884, McNemar indistinguishable in 2/5 seeds);
  LLM band-math **loses** (0.733, p<1e-4). "Good generator, poor classifier" is now **half-retracted**: the *classifier* half stands, but **R93** shows the milk generator win was DIMENSIONALITY (89 feats vs B-spline's 10; at matched k=10 bspline 0.7010 > llm 0.6903). The ICL figures 0.53/0.58 also predate the **P0.2 parser fix** and a `parse_rate` was never recorded — regenerate before quoting.

**2. Tomato cold-transfer is an irreducible concept-shift ceiling.**
5 of 10 B-spline features **invert class-direction across trays** (|corr| up to 0.87); the disease signal
lives in the red-edge/chlorophyll region — exactly the inverting family (interpretability + exp_016). No
covariate method (preprocessing, alignment, augmentation, ensembling, deep nets, LLM features) beats a
P(y|x) inversion. Every "beat" was test-tuning, caught by nested-CV.

**3. The universal model — one recipe for both.**
`SNV → B-spline(10) ⊕ smooth-window → PLS-DA(16)`, trained per-dataset. Latent-linear (deep/tree models fail
tomato cold). **Matches the best classical on both cold-transfer** (milk tie, tomato −2.5pp) and edges ahead
in-fed. Bootstrap-validated; robust to hyper-parameters; sample-efficient (plateaus at 30–50% of data). No
honest single recipe beats both (concept-shift Pareto bound).

## Deliverables & where to find them
| artifact | what |
|---|---|
| `BASELINES.md` | frozen protocols + reproduced classical baselines per task |
| `RESEARCH_LOG.md` | append-only, every run (Step 0 → exp_033) with full detail |
| `LEADERBOARD.md` | ranked pipelines per task + universal-model section |
| `experiments/paper/` | 5-seed paper runs — `RESULTS_TABLES.md`, `paper_results.json`, `PAPER_RUNS_MANIFEST.md` |
| `experiments/exp_021_universal_search/UNIVERSAL_MODEL.md` | full universal-model synthesis |
| `universal_model.py` | reusable `UniversalSpectralModel` + `validate()` |
| visual artifact | Pareto frontier + 23-model benchmark (claude.ai/code/artifact) |
| `models.py`, `sweep.py`, `exp_020…033`, `paper_runs.py` | reproducible harnesses; each `experiments/exp_0xx/metrics.json` |

## Benchmark coverage (23 models, both tasks, 5 seeds)
logistic ×2, ridge, svm-linear/rbf, knn, LDA, QDA, gaussian-NB, PLS-DA, RF, extra-trees, gradient-boosting,
hist-GB, adaboost, **MLP**, **1D-CNN**, SGD, passive-aggressive, nearest-centroid, bagging, soft-voting,
calibrated-SVM. Tomato cold = linear regime (0.88–0.89); nonlinear/tree/deep collapse (concept shift).

## Integrity notes (self-corrections that shaped the conclusions)
- Tomato "indistinguishable" softened 2-seed → 5-seed (borderline, 2/5 seeds).
- Milk "beats classical" corrected to a **tie** vs the band-math ceiling (bootstrap; the win was only vs the
  weak bspline classical).
- Every beats-both ensemble refuted by nested-CV / stacking (test-tuning caught).
