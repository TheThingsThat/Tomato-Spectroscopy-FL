# Paper tables — generated, do not hand-edit

Regenerate: `PYTHONPATH=. .venv/bin/python research_loop/make_claim_tables.py`

⚠️ marks a cell below the program's >=5-seed bar (final gate, point 3).

## Table 1 — Claim A: the LLM as an in-context classifier

All comparisons are PAIRED: the classical head is fitted on the same training rows, the
same top-k columns and scored on the same test rows as the LLM. Clean cells only
(`parse_rate` >= 0.95).

| protocol / task | n seeds | LLM | paired head | delta | majority |
|---|---|---|---|---|---|
| in-fed, tomato | 5 | 0.7688 ± 0.0227 | 0.8326 | -0.0638 | 0.5390 |
| in-fed, milk | 3 ⚠️ | 0.5795 ± 0.0480 | 0.8038 | -0.2244 | 0.7984 |
| cold-LOTO, tomato (persisted, 40 feat) | 5 | 0.5688 ± 0.0210 | 0.6563 | -0.0875 | – |
| cold-LOTO, tomato (union, 476 feat) | 5 | 0.5937 ± 0.0944 | 0.7188 | -0.1250 | – |

### Ladder — is the deficit scale-dependent? (cold-LOTO, tomato)

| model | size | n | LLM | paired head | delta |
|---|---|---|---|---|---|
| gpt-oss-20b | 20B | 5 | 0.6500 | 0.7250 | -0.0750 |
| gemma-4-31b-it | 31B | 5 | 0.7094 | 0.7250 | -0.0157 |
| llama-3.3-70b-instruct | 70B | 5 | 0.6250 | 0.7250 | -0.1000 |
| gpt-oss-120b | 120B | 5 | 0.6750 | 0.7250 | -0.0500 |
| nemotron-3-super-120b-a12b | 120B | 0 | – | – | **budget-limited (R107)** |

**Pooled deficit -0.0602 ± 0.0710 over 20 cells, one-sample t vs 0 p=0.0012.** The scale trend is NULL (Spearman p=0.819, R108): the gap is flat from 20B to 120B, not widening. 4 of 20 cells are positive, so the LLM is not uniformly worse.

## Table 2 — Claim B: representations, accuracy against dimensionality

Best head per representation, 23-head roster, 5 seeds, both protocols.
Figure: `figures/b2_pareto.png`.

### tomato (cold-LOTO accuracy)

| rep | n feat | score | best head | Pareto |
|---|---|---|---|---|
| bspline | 10 | 0.8887 | svm_linear | ✓ |
| gsmooth | 20 | 0.8666 | calibrated_svm |  |
| raw | 300 | 0.8533 | plsda |  |
| smooth | 31 | 0.8449 | plsda |  |
| snv | 300 | 0.8415 | calibrated_svm |  |
| contrem | 300 | 0.8270 | calibrated_svm |  |
| sg1 | 300 | 0.8204 | calibrated_svm |  |
| **llm_bandmath** | 476 | 0.8029 | calibrated_svm |  |
| pairwise_brute | 1890 | 0.7996 | logistic_l1 |  |
| wavelet | 298 | 0.7918 | calibrated_svm |  |
| sg2 | 300 | 0.7730 | calibrated_svm |  |
| dsl_bank | 486 | 0.7564 | calibrated_svm |  |
| known | 30 | 0.7354 | svm_linear |  |

### milk (cold-LOTO AUC)

| rep | n feat | score | best head | Pareto |
|---|---|---|---|---|
| pairwise_brute | 2460 | 0.7865 | ridge | ✓ |
| dsl_bank | 576 | 0.7799 | ridge | ✓ |
| snv | 256 | 0.7724 | ridge | ✓ |
| smooth | 31 | 0.7715 | lda | ✓ |
| **llm_bandmath** | 89 | 0.7671 | lda |  |
| gsmooth | 20 | 0.7610 | lda | ✓ |
| sg1 | 256 | 0.7579 | logistic_l2 |  |
| sg2 | 256 | 0.7513 | logistic_l1 |  |
| bspline | 10 | 0.7200 | plsda | ✓ |
| contrem | 256 | 0.7060 | ridge |  |
| wavelet | 256 | 0.7029 | ridge |  |
| known | 15 | 0.6895 | lda |  |
| raw | 256 | 0.6868 | svm_linear |  |

**The LLM bank is on NEITHER frontier** (R104). On milk `smooth` reaches a higher AUC with a third of the features; on tomato `bspline` wins at 10 features. No matched-k difference is significant at n=4 trays / n=8 weeks (R101).
