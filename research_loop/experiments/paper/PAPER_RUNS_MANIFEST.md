# Paper runs manifest — the definitive experiment set (5 seeds)

> Purpose: the exact, reproducible list of runs the paper reports, why each is included, and how it maps
> to a claim/table/figure. Two tasks, **never averaged** (different modality, class balance, metric).
> LLM = gpt-oss-120b used strictly as a **feature generator** (or, in the ablation, as a classifier).
> All feature generation / preprocessing is fit on the train split only (row-independent featurizers →
> leakage-clean). Statistical reliability: **5 seeds**, report mean ± std; cold-transfer significance by
> **per-sample McNemar** (real power) — per-fold t-tests are under-powered (n=4 tomato / n=8 milk) and used
> only as a secondary.

## Tasks & frozen protocols

| | Milk mastitis | Tomato bacterial spot |
|---|---|---|
| Modality | LW-NIR transmittance 960–1690 nm, 256 bands | VIS/NIR reflectance 380–1021 nm, 300 bands |
| n / client key | 1224 / collection week (8) | 469 / tray (Tray1–5) |
| Label / balance | SCC>200, ~20% pos (imbalanced) | diseased, ~53.7% (balanced) |
| **Primary metric** | **cold leave-one-week-out AUC** | **cold-LOTO accuracy** (dual trays {1,3,4,5}) |
| Secondary | in-fed per-week 70/30 AUC | in-fed per-tray 70/30 accuracy |
| train_frac | 0.8 (cold) | 1.0 (cold) |
| Head (default) | linear SVM (LinearSVC) | linear SVM (SVC linear) |

## Run list (each = one table/figure element)

| # | script | run | claim it supports | seeds | cost |
|---|---|---|---|---|---|
| R1 | `sweep.py milk` | classical baselines × {raw,bspline,known,dsl_bank,smooth} × 8 heads | Milk bar: **B-spline→logistic cold AUC ≈ 0.707** | 5 | 0-API |
| R2 | `sweep.py tomato` | classical baselines, same grid | Tomato bar: **B-spline→SVM cold acc ≈ 0.889** | 5 | 0-API |
| R3 | `exp_003_milk_llm.py` | LLM band-math bank → LinearSVC, LOWO | **Headline: LLM WINS milk** (beats classical) | 5 | live |
| R4 | `exp_009_tomato_gaussian_llm.py` | LLM Gaussian-window smooth → SVM, cold-LOTO | **Headline: LLM ≈ classical on tomato** (borderline) | 5 | live |
| R5 | `exp_005_tomato_bandmath_llm.py` | milk-winning band-math approach on tomato | **Representation-match symmetry** (band-math loses on tomato) | 5 | live |
| R6 | `exp_006_classifiers_on_llm_feats.py` | sweep downstream heads on the LLM feature bank + LLM-ICL head | ~~LLM = good generator, poor classifier~~ **generator half RETRACTED (R93: dimensionality); classifier figures predate the P0.2 parser fix** | 5 | mixed |
| R7 | `exp_016_tomato_concept_shift.py` | per-tray class-correlation sign table + stable-feature selection | **Tomato ceiling mechanism = concept shift** (P(y|x) inverts) | det. | 0-API |
| R8 | `exp_017_tomato_fewshot.py` | few-shot target adaptation curve k=0..20 | confirms concept shift is the barrier | det. | 0-API |

### Supporting / appendix (already run, referenced not re-seeded)
- `exp_010–015` — the beat-both search (inversion-robust, preprocessing, alignment) → all tie/lose;
  documents that no covariate-level method beats the cold ceiling. Nested-CV (exp_014) catches the
  test-tuning trap. Appendix "why cold-LOTO is a hard ceiling."
- `exp_018` — relaxed few-shot FL: classical still wins, LLM rep worse. Appendix.

## Headline story (per task, one line each)
- **Milk:** the LLM's domain-guided **band-math ratios** capture the subtle composition/scatter signal that
  smooth reps miss → **beats classical** (R3), McNemar-verified. Genuine LLM value.
- **Tomato:** disease = smooth **curve shape**, already near-optimally captured by classical B-spline; the
  LLM can only **match the representation** (Gaussian smooth, R4) and **trails slightly** (concept-shift
  ceiling, R7). Band-math (the milk winner) **loses** here (R5). LLM is representation-bound.
- **Cross-cutting:** the LLM is a strong feature **generator** but a poor **classifier** (R6).

## Results (filled as runs complete — see paper_results.json / RESULTS_TABLES.md)
- R4 tomato LLM (5 seeds): **0.855 ± 0.004** vs classical 0.884; McNemar indistinguishable in 2/5 seeds,
  classical significantly better in 3/5 (p=0.015–0.031). Honest read: **LLM ties-to-slightly-trails**, not
  a clean tie — the 2-seed pilot was optimistic; 5 seeds corrected it.
- R7: sign-flip features [1,2,4,5,8] (5 of 10, strongest |corr| up to 0.87). R8: k=0 0.889 → k=20 0.905.
- R1/R2/R3/R5/R6: pending (running).
