# LEADERBOARD.md — ranked pipelines per task

> Separate table **per task** (never averaged). Primary: milk = cold AUC, tomato = cold-LOTO accuracy.
> Bar = **statistically indistinguishable** from that task's best classical baseline. Updated through the
> **5-seed paper runs** (experiments/paper/; exp_003/005/006/009 + classical sweeps).
> LLM-critical = an LLM performs feature-generation or classification (not glue).

## Task B — Tomato disease · primary = cold-LOTO **accuracy** (5-seed paper runs)

| rank | pipeline | LLM-critical? | cold-LOTO acc | in-fed acc | note |
|---|---|---|---|---|---|
| 1 | **B-spline(10) → SVM-linear** | no | **0.889 ± 0.00** | 0.929 | best classical (5-seed sweep; raised from 0.862/logistic) |
| 2 | B-spline → PLS-DA | no | 0.878 | 0.917 | |
| 3 | B-spline → logistic | no | 0.862 | 0.915 | |
| **3b** | **LLM Gaussian-window smooth feats → SVM** (exp_009) | **YES (feat-gen)** | **0.855 ± 0.004** (5 seeds) | ~0.91 | **ties-to-slightly-trails** — McNemar indist **2/5** seeds, classical better 3/5 (p=0.015–0.072) |
| 4 | LLM boxcar-window smooth(62) → PLS-DA | **yes (feat-gen)** | **0.837 / 0.826*** | 0.91 | exp_004 — boxcar too coarse (refuted) |
| 5 | smooth window-means (uniform) → PLS-DA | (emittable) | 0.845 | 0.915 | uniform ≥ LLM windows |
| 6 | raw(300) → PLS-DA | no | 0.853 | 0.908 | |
| 7 | DSL band-math bank(486) → logistic-L1 | (enum feat-gen) | 0.748 | 0.902 | grammar ceiling; −14pp |
| 8 | **LLM band-math bank → SVM** (exp_005) | **yes (feat-gen)** | **0.733 ± 0.009** (5 seeds) | — | milk-winning approach — **loses on tomato**, McNemar p<1e-4 all 5 seeds |
| — | B-spline **+** DSL band-math | hybrid | 0.79 | 0.915 | LLM feats **HURT** (−9.5pp), anti-additive |

*exp_004 boxcar pooled-cold acc 0.826, McNemar p=5e-4 → refuted. **Tomato status (5-seed paper run): LLM
ties-to-slightly-trails classical.** LLM-generated **Gaussian-window smooth features → SVM = 0.855 ± 0.004**
(5 seeds), **2.9pp below** classical B-spline 0.889 — per-sample McNemar indistinguishable in only **2/5**
seeds, classical significantly better in 3/5 (p=0.015–0.072). (The 2-seed pilot's clean "indistinguishable"
was an optimistic draw; 5 seeds corrected it.) LLM window placement ≈ uniform Gaussian tiling (the smooth
*representation* is the source; LLM = literal generator). Band-math (0.733) and LLM-as-classifier (0.578)
routes remain far below — representation mismatch. **The honest tomato story: the LLM is representation-bound;
it can approximate but not match classical B-spline, capped by the concept-shift ceiling (below).**

### Tomato status (STRICT BEAT bar — beat classical on BOTH cold-LOTO AND in-fed): **NOT ACHIEVABLE HONESTLY**

Bars (consistent protocol): classical B-spline(10)+SVM = **cold 0.8887**, **in-fed 0.9369–0.9404** (10 seeds).

| lever (exp) | cold | in-fed | honest verdict |
|---|---|---|---|
| SNV / MSC scatter-corr (exp_011) | 0.890–0.892 | 0.912–0.917 | cold↑ **within noise** (McNemar p=0.8–1.0), in-fed↓ — not a beat |
| partial-SNV α≈0.5, **test-tuned** (exp_013) | ~~0.898~~ | ~~0.922~~ | **leakage** — α picked on test folds; invalid |
| partial-SNV α, **nested-CV honest** (exp_014) | 0.8877 | 0.9397 | **TIE** — McNemar p=1.00 (5 vs 6 samples) |
| per-tray alignment (exp_015) | 0.829 | 0.882 | fails — removes class offset with nuisance |
| stable-feature selection (exp_016) | 0.634 | 0.737 | fails — disease signal lives in the inverting feats |

**Why it's a hard ceiling (exp_016, proven):** 5 of the 10 B-spline features **invert their class-direction
across trays** and they carry the strongest signal (|corr| up to 0.87; e.g. f5 = +0.79 Tray1 vs −0.87/−0.74
Tray3/4). This is **concept shift** (P(y|x) inverts), irreducible under leave-one-tray-out without target
labels (the protocol forbids them). Classical 0.889 is already the optimal keep-strong-features-vs-avoid-
inversion compromise. **No covariate-level method — features, preprocessing, alignment, augmentation,
ensembling, or LLM-generated features — can beat a P(y|x) inversion.** in-fed (within-tray, no concept
shift) is tied/beatable ~0.94; **cold-LOTO is the wall.** Every apparent beat was a test-tuning artifact
caught by nested-CV/McNemar. Honest best = **tie on both**, not a beat.

## Task A — Milk mastitis · primary = cold leave-one-week-out **AUC** (exp_001 0-API + exp_003 live)

| rank | pipeline | LLM-critical? | cold AUC (5 seeds) | note |
|---|---|---|---|---|
| 1 | DSL band-math bank → SVM (enumerated) | no (band-math grammar) | 0.769–0.797 | brute-force band-math ceiling |
| 2 | **LLM-generated band-math bank(~87) → LinearSVC** | **YES (feat-gen)** | **0.769 ± 0.010** [0.754, 0.781] | **exp_003, 5 seeds — WINS vs standard classical** ✅ |
| 3 | smooth window-means → SVM | (emittable) | 0.746 | |
| 4 | **B-spline(10) → logistic/PLS-DA** | no | 0.719–0.720 | established smooth classical baseline |
| 5 | known milk NIR (15) → logistic | (SDAAP/LLM) | 0.688 | |
| 6 | raw(256) → SVM | no | 0.687 | |

**Milk status (5-seed paper run): WIN.** The LLM-generated band-math bank = **0.769 ± 0.010** (all 5 seeds
> 0.75) **beats the standard smooth/raw/lit classical baselines** (B-spline 0.719, +5pp; raw 0.687; known
0.688) by discovering that **composition-ratio band-math** is milk's right representation, with ~87 targeted
features. It **matches (not exceeds)** an exhaustive enumeration of the same band-math grammar (0.769–0.797)
— the LLM's value is finding the winning representation directly/interpretably, not out-performing brute
force.

> ⚠️ **DOWNGRADED — do not quote "the paper's real LLM win".** Three things overturn the strong reading:
> (1) **R93 (dimensionality-matched control):** this comparison gave the LLM bank **89 features and
> B-spline 10**. At a matched budget of k=10 the ordering REVERSES — bspline **0.7010** vs llm_bandmath
> **0.6903** — and the LLM bank leads at *no* matched budget (at k=80 `sg1` 0.7341 and `contrem` 0.7255
> both beat it). It needs k=40 merely to match B-spline's 10-feature score, i.e. it is **Pareto-dominated
> at low dimensionality**, which is exactly where a parsimony claim must win.
> (2) `FINAL_SUMMARY.md` already notes a stronger classical pipeline (`SNV:bspline+smooth → PLS-DA`,
> **0.79**) beats this 0.769.
> (3) `paper/sections/01_introduction.tex:38` had already conceded the milk edge "is dimensionality and
> an evaluation artifact rather than representation"; R93 supplies the number.
>
> **What survives:** the LLM bank beats *brute-force enumeration* and *raw* at every matched budget on
> both tasks (R93), and its features are physically interpretable. That is a narrower, defensible claim —
> parity-with-interpretability, not an accuracy win.

**Combined:** milk = genuine LLM win (band-math beats smooth); tomato = representation-bound (LLM
ties-to-slightly-trails, concept-shift ceiling). The **representation-match symmetry** — same LLM band-math
pipeline wins on milk, loses on tomato — is the paper's core contribution.

---

## Model benchmark + UNIVERSAL model (2026-07-20, 5 seeds) — see experiments/exp_020, exp_021, UNIVERSAL_MODEL.md

**17-model roster benchmarked** (logistic×2, ridge, svm×2, knn, lda, qda, gaussian_nb, plsda, rf, extra_trees,
gradient_boosting, hgb, adaboost, **MLP**, **1D-CNN**), both tasks, cold + in-fed. Tomato cold is a LINEAR
regime (svm/lda/ridge/plsda 0.88–0.89); every nonlinear/tree/**deep** model collapses cold (mlp 0.76, cnn 0.67)
— concept shift. Milk cold ~0.72 bspline / 0.77 band-math; deep competitive but not best.

**Universal singular model** = `SNV → bspline(10)⊕smooth → PLS-DA(16)`, per-dataset, same recipe.
Bootstrap-corrected (exp_028, 2000× paired) honest verdict:
| task | universal cold | best classical | bootstrap diff [95% CI] | verdict |
|---|---|---|---|---|
| milk (AUC) | 0.788 pf / 0.767 pooled | 0.769 band-math | +0.004 [−0.018, +0.027] | **TIE** (beats weak bspline 0.72) |
| tomato (acc) | 0.868 pf / 0.859 pooled | 0.889 bspline+svm | −0.025 [−0.056, +0.005] | −2.5pp (borderline) |
| milk in-fed | 0.753 | 0.746 | — | ahead (n.s.) |
| tomato in-fed | 0.932 | 0.929 | — | ahead (n.s.) |

**Honest verdict:** ONE latent-linear recipe **matches the best classical on both cold-transfer** (milk tie,
tomato −2.5pp) and edges ahead in-fed — the best "works on both" result, NOT a clean beats-both.
Ablation (exp_029): +SNV helps both (+0.01–0.02); +smooth = milk +0.039 / tomato −0.026 (the Pareto lever).
`SNV:bspline→PLS-DA` beats tomato (0.893) but drops milk (0.748); a score-fusion ensemble beats BOTH on test
folds but nested-CV (exp_023) + stacking (exp_024) show the fusion weight isn't honestly selectable →
**no honest single recipe beats both** (concept-shift bound). Interpretability (exp_030): tomato's signal
lives in the red-edge/chlorophyll — exactly the inverting family. Deep/tree models are not universal
(fail tomato cold). LLM-critical variant (exp_031) matches milk, −3pp tomato. Deliverables:
`experiments/exp_021_universal_search/UNIVERSAL_MODEL.md`, `universal_model.py`, artifact.
