# BASELINES.md — frozen protocols + reproduced baselines (Step 0)

> Produced for the autonomous research loop (`spectroscopy_agent_loop_prompt.md`). Every number below
> was **reproduced 0-API this session** and matches the project's `00_eda/RESULTS_LOG.md`. Two tasks,
> treated **separately** throughout (different modality, class structure, size, spectral range, metric).
> Success threshold (md `<SET_THRESHOLD>` left blank) → using the md default: **≤ 2 percentage points of
> that task's best classical baseline, or statistically indistinguishable**. Awaiting user confirmation.

---

## Task A — Milk mastitis (SCC > 200)

| field | value |
|---|---|
| Data | `C:\Users\ziyou.tian\Desktop\Milk Near Infared Data\data_table.csv` (READ-ONLY) |
| Modality | milk **NIR transmittance**, LW-NIR **960–1690 nm**, 256 bands (InGaAs) |
| n / clients | **1224** spectra; client key = collection **week** (`SET`, 8 weeks) |
| Task / labels | binary **mastitis = SCC > 200** vs healthy |
| Class balance | **~20% positive** (imbalanced → metric is AUC, not accuracy) |
| **Primary metric** | **ROC-AUC** |
| Secondary | per-week AUC, confusion @ operating point, cost |
| **Frozen protocol** | **leave-one-WEEK-out** (cold, `train_frac=0.8` per R62 milk convention) + **in-fed** per-week stratified 70/30; head = standardized **balanced L2 logistic** |
| Known caveat | NIR has **no direct somatic-cell band** → documented **~0.65–0.71 AUC ceiling** for everyone |

**Best classical baseline (reproduced, `scripts/run_milk_mastitis.py`):**

| representation | in-fed AUC | cold (leave-one-week-out) AUC |
|---|---|---|
| **B-spline(10)** | **0.711** | **0.707** ← best |
| raw (256 bands) | 0.693 | 0.671 |
| known milk NIR (15 lit features) | 0.684 | 0.690 |

**Current LLM-feature-generator result (this session, multi-seed):** novel-LLM in-fed **0.668 ± ~0.045**
(3 seeds, range [0.629–0.707]); SDAAP-retrieved known features ~0.65–0.68. **All arms sit inside the
~0.70 ceiling; differences are within seed/split noise** (even fixed raw/bspline swing ±0.03–0.04 across
seeds). Provenance: R85–R92 milk thread + `00_eda/milk_discovery_central*.json`.

---

## Task B — Tomato leaf disease (Bacterial Spot / Xanthomonas perforans)

| field | value |
|---|---|
| Data | `C:\Users\ziyou.tian\Desktop\Tomato Data 2024` (READ-ONLY CSVs) |
| Modality | tomato-seedling **VIS/NIR reflectance**, **380–1021 nm**, 300 bands |
| n / clients | **469** spectra; client key = **tray** (`Tray1..Tray5`) |
| Task / labels | binary **diseased vs healthy** |
| Class balance | **~53.7% diseased** (balanced → metric is accuracy) |
| **Primary metric** | **accuracy** |
| Secondary | per-tray accuracy, confusion (TP/FP/TN/FN), in-fed accuracy, cost |
| **Frozen protocol** | **cold-LOTO** over the **dual-class trays {Tray1, Tray3, Tray4, Tray5}** (leave-one-tray-out, train on the other trays incl. single-class Tray2, `train_frac=1.0`, pooled-train StandardScaler+Logistic head — the R79 protocol) + **in-fed** per-tray 70/30 |
| Known landmine | **cold-Tray1 near chance is EXPECTED** (feature-subset concept inversion, R60) — do NOT "fix" it |

**Best classical baseline (reproduced this session; matches R79/R45):**

| representation | in-fed (70/30) acc | cold-LOTO acc (dual mean) | per-tray cold [T1 / T3 / T4 / T5] |
|---|---|---|---|
| **B-spline(10)** | 0.936 | **0.862** ← best | 0.792 / 0.757 / 0.961 / 0.939 |
| raw (300 bands) | 0.908 | 0.803 | 0.567 / 0.865 / 0.922 / 0.859 |
| known-30 indices | 0.851 | 0.730 | 0.392 / 0.766 / 0.922 / 0.838 |

*(`baselines.py`, over all 5 trays incl. single-class Tray2: logistic_raw IID 0.938 / LOTO 0.847; RF 0.619;
PCA-95 logistic 0.813. Realizable **federated** FedAvg-logistic cold ≈ 0.834, R45 — the pooled head above
is a ceiling.)*

**Current LLM-feature-generator result (this session, multi-seed):** novel-LLM cold-LOTO **~0.60–0.64**
(R79 0.604, R80 0.616); hybrid (known ∪ novel) ≈ known-only ~0.73 (R74/R77); B-spline ∪ novel = 0.869
**tied** with B-spline within noise (R84). **The LLM-generated features are the *worst* representation for
accuracy** — Thesis B (representation-bound), established across R45–R84.

---

## Frozen-protocol notes (do not change mid-loop)
- **Never average across tasks.** Milk = AUC; tomato = accuracy. Report separately, always vs the per-task
  classical baseline.
- **cold-LOTO is the headline** (it exposes the cross-client shift = "the wall"); in-fed is the optimistic
  secondary. Tomato cold-LOTO = dual trays only (`train_frac=1.0`); milk cold = leave-one-week-out
  (`train_frac=0.8`). Stating `train_frac` is mandatory (R62).
- **Leakage discipline:** all feature-gen/preprocessing fit on train split only; `_core_matrix` featurizes
  then splits — safe only because featurizers are row-independent (RowIndependent gate).
- **Statistical reliability:** report mean ± std/range over ≥3 seeds (milk especially — its arms swing
  ±0.04). Single-split numbers are not decision-grade (lesson: R79→R80, R84, and this session's milk reruns).

## Best-classical target per task (the bar to clear, ≤2pp or statistically indistinguishable)
- **Milk mastitis:** cold AUC **0.707** (in-fed 0.711). Target ≈ ≥ 0.687 cold / ≥ 0.691 in-fed.
- **Tomato:** cold-LOTO acc **0.862** (in-fed 0.936). Target ≈ ≥ 0.842 cold / ≥ 0.916 in-fed.
