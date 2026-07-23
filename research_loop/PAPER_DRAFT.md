# LLM-in-the-loop feature generation for federated VIS/NIR disease classification: a representation-match study

*Working draft — consolidates this session's findings. Two disease-detection tasks kept separate throughout;
milk = leave-one-week-out **AUC**, tomato = leave-one-tray-out **accuracy**; never averaged. All feature
generation and preprocessing fit on training folds only; cold-transfer (leave-one-client-out) is the headline
metric; results are 5–10 seeds; every apparent improvement is adversarially checked (nested-CV, per-sample
McNemar, paired bootstrap).*

## Abstract
We study whether a large language model (LLM) used as a domain-expert **feature generator** improves federated
spectroscopic disease detection on two tasks with opposite signal structure: milk mastitis (LW-NIR
transmittance, signal = composition ratios) and tomato bacterial spot (VIS/NIR reflectance, signal = smooth
curve shape). We find a clean **representation-match law**: the *same* LLM band-math pipeline wins on milk and
loses on tomato, because each task's discriminative structure differs. We then show tomato cold-transfer is
capped by an irreducible **concept shift** — the strongest features invert their class-direction across trays
— which no covariate-level method (preprocessing, alignment, augmentation, ensembling, deep nets, LLM
features) can beat, confirmed ~10 ways. Finally we search for a single "universal" model and find one
latent-linear recipe (SNV → B-spline+smooth → PLS-DA) that matches the best classical baseline on both tasks;
no honest single recipe beats both.

## 1. Data and frozen protocols
| | Milk mastitis | Tomato bacterial spot |
|---|---|---|
| Modality | LW-NIR transmittance, 960–1690 nm, 256 bands | VIS/NIR reflectance, 380–1021 nm, 300 bands |
| n / client | 1224 / collection week (8) | 469 / tray (5) |
| Label / balance | SCC>200, ~20% pos | diseased, ~54% |
| Primary metric | cold leave-one-week-out **AUC** | cold leave-one-tray-out **accuracy** |
| Secondary | in-federation per-client 70/30 | in-federation per-tray 70/30 |

Frozen: milk cold train_frac 0.8, tomato dual-class trays {1,3,4,5} train_frac 1.0. Leakage discipline: only
row-independent featurizers, fit-on-train preprocessing.

## 2. Methods
**Classical baselines** — 23 models benchmarked (linear, latent, kernel, tree, boosting, naive-Bayes,
instance, ensemble, and deep MLP/1D-CNN) over representations {raw, B-spline, known indices, band-math (DSL),
smooth-window}. **LLM feature generation** — gpt-oss-120b prompted (physics + task, data-independent) to emit
band-math programs (ratios/curvatures/continuum-depths) or Gaussian smoothing windows; features computed once
and classified by a linear head. **LLM as classifier** — bounded few-shot in-context arm. **Universal-model
search** — 9 rounds over latent-linear models × representations × preprocessing × components, plus fusion
ensembles, stacking, and deep+augmentation. **Statistics** — per-sample McNemar (real power) as primary; paired
bootstrap CIs; nested-CV to catch test-tuning.

## 3. Results

### 3.1 The representation-match law (LLM feature generation)
The identical LLM band-math → linear-SVM pipeline **wins on milk and loses on tomato** (5 seeds):
| task | LLM band-math | best classical | verdict |
|---|---|---|---|
| milk (AUC) | **0.767 ± 0.010** (10-seed) | bspline 0.719 · band-math ceiling 0.769 | beats bspline; = ceiling |
| tomato (acc) | 0.733 ± 0.009 | bspline+SVM 0.889 | **loses**, McNemar p<1e-4 all seeds |

Milk's mastitis signal is subtle composition/scatter **ratios** (protein N-H ~1020, fat C-H ~1210 nm), which
band-math captures; tomato's disease signal is smooth **shape** (red-edge/chlorophyll), which band-math
destroys. Conversely the LLM's Gaussian-**smooth** features tie classical on tomato (0.855 ± 0.003, 10-seed;
McNemar-indistinguishable 7/10 seeds) but do not help milk beyond band-math. The **LLM is a strong feature
generator but a poor classifier**: on its own features, a linear head scores 0.755/0.745 while the LLM's
in-context classifier collapses to 0.53/0.58.

### 3.2 Tomato cold-transfer is an irreducible concept-shift ceiling
Per-tray class-correlation of the B-spline features shows **5 of 10 invert sign across trays** (|corr| up to
0.87; e.g. a feature that is +0.79 correlated with disease on Tray1 is −0.87 on Tray3). The disease signal
lives in the red-edge/chlorophyll region — exactly the inverting family. Selecting only sign-stable features
craters accuracy (0.63): the signal *is* in the inverting features. Consequently **no covariate-level method
beats the ceiling** — preprocessing (SNV/MSC/EMSC/derivative), per-batch alignment, augmentation,
stable-selection, L1-sparsity, fixed and learned ensembles, stacking, CORAL, deep nets, and LLM features all
tie-or-lose; every apparent "beat" was test-set tuning, refuted by nested-CV. This is information-theoretic:
predicting an unseen domain whose P(y|x) is inverted is impossible without target labels.

### 3.3 A universal model for both tasks
Latent-linear models dominate; deep/tree models collapse on tomato cold. The best single recipe is
**SNV → [B-spline(10) ⊕ smooth-window] → PLS-DA(16)**, trained per-dataset:
| protocol | milk (AUC) | tomato (acc) |
|---|---|---|
| cold-transfer | 0.788 pf / 0.767 pooled — **tie** vs band-math (bootstrap +0.004, n.s.) | 0.868 — −2.5pp (concept-shift bound) |
| in-federation | 0.753 vs 0.746 (ahead, n.s.) | 0.932 vs 0.929 (ahead, n.s.) |

Ablation: SNV helps both (+0.01–0.02); the smooth features are the Pareto lever (milk +0.039 / tomato
−0.026). The recipe is robust to hyper-parameters (±0.012) and sample-efficient (plateaus at 30–50% of data).
A score-fusion ensemble appears to beat both on the test folds, but nested-CV and stacking show its weight is
not honestly selectable — **no single recipe honestly beats both**; the Pareto frontier is the concept-shift
law, not a search failure.

## 4. Discussion
The results argue that **representation, not model class, is decisive** in federated spectroscopy: an LLM adds
value precisely when it proposes the task's native representation (ratios for milk) and is neutral-to-harmful
when it proposes the wrong one (ratios for tomato). For cross-client transfer, linear/latent models on smooth,
scatter-corrected features generalize; nonlinear and deep models overfit client-specific structure. The
tomato ceiling is a cautionary tale for federated deployment: when the disease signal co-locates with the
inter-site nuisance that inverts, transfer is fundamentally limited and honest evaluation (nested-CV,
per-sample tests) is essential to avoid reporting test-tuned mirages.

## 5. Limitations
Milk is a near-null ~0.77-AUC regime (no direct NIR somatic-cell band); tomato has only 4 dual-class trays,
limiting inner-CV power. The "universal" recipe matches but does not beat classical; its milk edge over
band-math holds only at low train fractions. LLM feature generation matches, not exceeds, an exhaustive
enumeration of its own grammar — its value is efficiency and interpretability, not raw ceiling.

## 6. Conclusion
An LLM feature generator helps when it emits the task's native representation, and the choice of
representation — governed by where the disease signal lives relative to the inter-client nuisance — dominates
the choice of model. One latent-linear recipe (SNV → B-spline+smooth → PLS-DA) is near-optimal for both
tasks; beating classical on both simultaneously is blocked by an irreducible concept-shift ceiling on tomato.

*Artifacts: RESEARCH_LOG.md (Step 0 → exp_035), LEADERBOARD.md, experiments/paper/RESULTS_TABLES.md,
UNIVERSAL_MODEL.md, universal_model.py, FINAL_SUMMARY.md, and the visual report.*
