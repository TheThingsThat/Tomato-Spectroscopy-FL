# Paper results — 5-seed consolidated (mean ± std)

> milk primary = leave-one-week-out cold **AUC**; tomato primary = cold-LOTO **accuracy**. Never averaged across tasks. LLM = gpt-oss-120b feature generator.


## Milk mastitis (cold AUC)

| pipeline | LLM-critical | cold AUC | note |
|---|---|---|---|
| bspline → plsda | no | 0.720 | classical |
| dsl_bank → svm_linear | no | 0.769 | classical |
| smooth → svm_linear | no | 0.746 | classical |
| raw → svm_linear | no | 0.687 | classical |
| known → logistic_l2 | no | 0.688 | classical |
| **LLM band-math → SVM** | **yes** | **0.769 ± 0.010** | **beats standard reps** (bspline 0.720, +5pp); matches band-math enum (0.769) |

## Tomato disease (cold-LOTO accuracy)

| pipeline | LLM-critical | cold acc | note |
|---|---|---|---|
| bspline → svm_linear | no | 0.889 | classical |
| raw → plsda | no | 0.853 | classical |
| smooth → plsda | no | 0.845 | classical |
| dsl_bank → logistic_l1 | no | 0.748 | classical |
| known → svm_linear | no | 0.735 | classical |
| **LLM Gaussian smooth → SVM** | **yes** | **0.855 ± 0.003** | **ties-to-slightly-trails** (−2.9pp; McNemar indist 2/5 seeds) |
| LLM band-math → SVM | yes | 0.733 ± 0.009 | milk approach **loses** on tomato |

## LLM as feature-generator vs classifier (ablation, on the LLM feature bank)

| task | best classical head on LLM feats | LLM-as-classifier (few-shot ICL) | verdict |
|---|---|---|---|
| milk (cold_auc) | svm_linear = 0.755 | 0.529 | **generator ≫ classifier** |
| tomato (cold_acc) | logistic_l1 = 0.745 | 0.578 | **generator ≫ classifier** |

**Honest caveats:** (milk) the LLM band-math *matches* an exhaustive enumeration of the band-math grammar (0.769–0.797) rather than beating it — its value is finding the right representation directly with ~87 features; it beats the standard smooth/raw/lit baselines by ~5pp. (tomato) the 5-seed LLM-smooth result is borderline — 2.9pp below classical, McNemar indistinguishable in only 2/5 seeds — i.e. ties-to-slightly-trails, consistent with the concept-shift ceiling (exp_016). Milk primary=AUC, tomato primary=accuracy; never averaged.
