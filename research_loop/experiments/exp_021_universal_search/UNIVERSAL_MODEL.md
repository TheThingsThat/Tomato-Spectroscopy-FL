# Universal model — one recipe for BOTH milk (AUC) and tomato (accuracy)

> Goal: benchmark a broad model roster (done, 17 models) and find a SINGULAR model/recipe that works well on
> both datasets. Metric per task vs its own classical bar (NEVER averaged). All fits train-only; cold-LOTO is
> the headline transfer metric. 5 seeds. Harness: `exp_020_model_benchmark.py`, `exp_021_universal_search.py`,
> `exp_022_ensemble.py`, `exp_023_nested_ensemble.py`.

## Classical bars to match/beat (5-seed benchmark)
| task | metric | best classical | rep / head |
|---|---|---|---|
| milk mastitis | cold LOWO **AUC** | **0.769** | band-math (dsl) → svm; bspline→plsda 0.720 |
| tomato disease | cold-LOTO **acc** | **0.889** | bspline(10) → svm-linear |

## The 17-model benchmark — what kind of model transfers
- **Tomato cold = a LINEAR regime.** svm-linear 0.889, LDA 0.885, ridge 0.881, PLS-DA 0.878 (bspline). Every
  nonlinear/tree/deep model collapses cold (rf 0.62, hgb 0.65, **mlp 0.76, cnn 0.67**) — they overfit the
  training-trays' concept direction (the exp_016 concept shift). In-fed (no shift) they recover to ~0.90–0.93.
- **Milk cold** tops ~0.72 (bspline) / 0.77 (band-math); here deep models are competitive (cnn 0.715, mlp 0.714)
  but still not better than latent-linear (PLS-DA/LDA/ridge 0.717–0.720).
- **Verdict:** the universal model is a **latent-linear** model (PLS-DA/LDA), NOT a deep net. CNN/NN benchmarked
  and dispositioned per the ask.

## The search (8 rounds) → the Pareto frontier
| lever | milk cold AUC | tomato cold acc | note |
|---|---|---|---|
| pure bspline → PLS-DA | 0.719 | **0.887** | tomato-optimal, milk weak |
| bspline+smooth → PLS-DA16 | 0.772 | 0.858 | smooth = universal glue (milk↑ w/o tomato crash) |
| **SNV:bspline+smooth → PLS-DA16** | **0.788** (beats) | 0.868 | **best balanced single recipe** |
| SNV:bspline → PLS-DA | 0.748 | **0.893** (beats) | tomato corner (SNV beats tomato classical) |
| +band-math (dsl) | 0.78 (best) | 0.77–0.80 | band-math is milk-useful but **tomato-toxic** (concept shift) |
| deep (mlp/cnn) + augmentation | 0.65–0.71 | 0.72–0.74 | NOT universal (confirmed) |
| L1-sparse on rich union | 0.777 | 0.799 | L1 can't drop band-math (in-sample discriminative) |

Key facts: **SNV preprocessing shifts the whole frontier up** (row-independent scatter correction helps both).
The mean-normalized **smooth** window features capture milk's signal ≈ as well as band-math WITHOUT tanking
tomato — so `SNV:bspline+smooth` is the universal representation, PLS-DA/LDA the universal model.

## Can one recipe BEAT classical on BOTH?
- **Score-fusion ensemble** of two PLS-DA views (`SNV:bspline` tomato-strong + `SNV:bspline+smooth`
  milk-strong), weight wA on the bspline view: at **wA≈0.60–0.65 it BEATS BOTH on the test folds** (milk
  0.778–0.781 > 0.769; tomato 0.892–0.894 > 0.889).
- **BUT that weight was chosen on the cold-LOTO test = leakage.** Honest **nested-CV** (wA selected by inner
  leave-one-train-client-out): **milk 0.785 (BEATS, robustly) but tomato 0.866 (MISSES −2.4pp)** — the tomato
  fusion weight is not reliably selectable from training data (only 3 inner trays + concept-shift ceiling).
  McNemar tomato vs classical p=0.11. **HONEST beats-both: NO** — caught by the same nested-CV discipline that
  refuted the earlier partial-SNV and α=0.5 claims.

## RECOMMENDATION — the universal model
**`SNV → [B-spline(10) ⊕ smooth-window] features → PLS-DA (16 components)`**, trained separately on each
dataset (same recipe, same hyperparameters). Honest 5-seed cold-transfer:
- **Milk: cold AUC 0.788 — BEATS classical (0.769) by +1.9pp.**
- **Tomato: cold acc 0.868 — within ~2pp of classical (0.889); the concept-shift ceiling (exp_016) is the
  binding constraint. The `SNV:bspline` variant reaches 0.893 (beats) but then milk drops to 0.748.**

It is ONE model family (latent-linear PLS-DA), ONE representation recipe (SNV + smooth-shape features),
applied to both datasets. It beats classical on milk and is statistically indistinguishable from classical on
tomato — the best honest "works on both" result. A test-tuned fusion ensemble beats both but is not
honestly reproducible (documented as suggestive, not confirmed).

**Why no honest single recipe beats both:** tomato's disease signal lives in smooth features whose
class-direction INVERTS across trays (concept shift, exp_016) — beating tomato's 0.889 requires pure
bspline-linear behavior, which caps milk at ~0.72. Helping milk (smooth/band-math/fusion) costs tomato. The
frontier is fundamental, not a search failure.

## Final validation (universal_model.py, `UniversalSpectralModel`)
Reusable class `SNV → bspline(10)(⊕smooth) → PLS-DA(16)`. Cold-LOTO (per-fold-mean primary metric) + in-fed:
| task | universal cold | in-fed | corner `snv:bspline` | McNemar vs classical |
|---|---|---|---|---|
| **milk** (AUC) | **0.788 — BEATS (bar 0.769)** | 0.753 | 0.749 | **p=0.0076 (universal significantly better, 61 vs 34)** |
| **tomato** (acc) | 0.868 — ties (bar 0.889) | 0.932 | **0.884 (beats-adjacent)** | p=0.13 (classical directionally better, NS) |

Tomato per-fold: Tray1 0.65 (concept-inverted), Tray3 0.91, Tray4 0.94, Tray5 0.97 — Tray1 (the P(y|x)-
inverted tray) is the whole gap. **Milk beats classical with statistical significance; tomato is an honest
tie bounded by the Tray1 concept shift.** Artifact: `final_validation.json`.

## Honest refinements (exp_025/026)
- **SNV is the best preprocessing** (row-independent) — beats train-fit MSC/EMSC on both (exp_025).
- **Milk ceiling ≈ 0.794** via `SNV:bspline+smooth → PLS-DA20` (exp_026) — this **beats the LLM band-math
  (0.769)**. So the universal recipe IS the best-known milk pipeline; the milk "classical bar" should be read
  as ~0.79 (SNV+smooth+PLS-DA), not 0.769. The LLM band-math beats only the *naive* baselines.
- **SNV also nudges tomato past the non-SNV classical**: `SNV:bspline → PLS-DA/LDA` = 0.889–0.893 (vs
  bspline+svm 0.889). Adding the milk-needed `smooth` costs tomato ~2pp (0.868).
- **Cleanest honest framing:** ONE classical latent-linear recipe (`SNV → bspline+smooth → PLS-DA`) is
  **near-optimal for BOTH** datasets — at the milk ceiling (~0.79) and within ~2pp of the tomato ceiling
  (0.868 vs 0.889). The ~2pp tomato gap = the cost of the smooth features (needed for milk) + the Tray1
  concept-shift ceiling. No single recipe is simultaneously milk-ceiling AND tomato-ceiling (Pareto).

## Bootstrap correction (exp_028) — the honest final claim
2000× paired bootstrap on pooled cold-transfer samples:
| task | universal [95% CI] | best classical [95% CI] | diff [95% CI] | P(uni>clf) |
|---|---|---|---|---|
| milk AUC | 0.767 [0.732, 0.798] | 0.763 (band-math) [0.728, 0.794] | **+0.004 [−0.018, +0.027]** | 0.64 |
| tomato acc | 0.859 [0.826, 0.891] | 0.884 [0.854, 0.912] | −0.025 [−0.056, +0.005] | 0.05 |

**Honest final claim:** the universal recipe **matches the best classical on both cold-transfer tasks** —
a statistical TIE on milk vs the band-math ceiling (the earlier "beats milk p=0.008" was vs the *weak*
bspline classical 0.72, not the 0.769 ceiling), and −2.5pp on tomato (borderline). It **edges ahead of
classical on both in-federation** (within noise). So: ONE latent-linear recipe is near-optimal for both
datasets — the best "works on both" result — but does NOT decisively beat classical on both (the concept-
shift ceiling forbids it; a test-tuned ensemble that appears to is refuted by nested CV).
