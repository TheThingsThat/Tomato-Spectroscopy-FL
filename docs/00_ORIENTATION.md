# 00 — Orientation: what this project is

**One-line:** A federated, **black-box-LLM feature-discovery** system for VIS/NIR spectroscopy — the LLM proposes *interpretable* discrete rules / spectral indices, and classical models do the actual classifying; the scientific story is about **cross-client distribution shift**, not raw accuracy.

**Read this first.** It gives a new agent the mental model, vocabulary, datasets, protocols, and the one-paragraph version of every hard-won finding. Then route into the detailed guides via [`CLAUDE.md`](../CLAUDE.md) or [`README.md`](README.md).

---

## 1. The problem and the framing

We classify tomato leaves (**diseased vs healthy**) and milk quality/mastitis from **reflectance/transmittance spectra**. The twist that makes this a research project rather than a Kaggle task:

- **Accuracy is already saturated.** Simple classical models on good features hit ~0.90+ *when train and test come from the same distribution*. Adding LLMs, deep nets, or fancier features does **not** move the ceiling. (Established in Phase 0 — see [`09_FINDINGS_AND_DECISIONS.md`](09_FINDINGS_AND_DECISIONS.md).)
- **The real wall is cross-client shift.** Each tomato **tray** (and each milk collection week or cow) is a federated **client** with a different distribution. Train on trays 2–5, test on tray 1, and accuracy collapses toward chance. This "cold" transfer gap is the protagonist of the whole project.

The narrative spine (originally from `paper/RESEARCH_PLAN.md`, **a file that has since been deleted** — this section is now the canonical statement of it):

- **Thesis A — "federation is free; the shift is the wall."** Federated aggregation reproduces pooled performance almost exactly; what actually limits us is distribution shift across clients. The head (logistic / rules / LLM) is secondary to the shift.
- **Thesis B — the LLM is representation-bound.** On these spectra the LLM is a *representation-not-reasoner*: its in-context classification collapses well below classical baselines. Its genuine value is **interpretability for free** (it emits human-readable rules) and **transfer-safe feature selection** (it can name *which* index is stable across sites), not predictive lift.

A new agent should internalize: **do not expect a novel feature or a cleverer LLM prompt to beat the accuracy ceiling.** Contributions live in *shift handling*, *interpretability*, *transfer-safe selection*, and *methodological rigor* (novelty verification, leakage-clean protocols).

---

## 2. The data

Two modalities, six tasks. All loaders are leakage-safe (see [`01_DATA_AND_FEATURES.md`](01_DATA_AND_FEATURES.md)).

| Modality | Task(s) | Client key | Grid (approx) | Notes |
|---|---|---|---|---|
| **Tomato VIS/NIR** | diseased vs healthy | `Tray1`..`Tray5` | ~380–1021 nm | ~469 spectra; raw 16-bit intensities (2404..65535), 65535 = sensor saturation. `Tray1` is the concept-shift client. |
| **Milk NIR** | Fat / Protein / Lactose / Urea / SCC (mastitis = SCC-thresholded, not a separate target) | week (`SET`, 8) or cow (`Cow_ID`, 41) | ~960–1690 nm (transmittance) | ~1224 spectra × 256 bands; NIR barely sees SCC → ~0.65 AUC ceiling on mastitis. |

**Data lives in a separate, read-only folder:** `/Users/timtian/Desktop/Projects/Data` — **READ the CSVs, never write there.** Both modalities now share that one folder (tomato `Tray*_day5_*.csv` + `Milk Composition Data Table.csv`); on the original Windows box they were two separate folders, which is why tomato globs must be `Tray*.csv`. Never hardcode a path — import `TOMATO_DATA_DIR` / `MILK_CSV` from [`tomato_fl/paths.py`](../tomato_fl/paths.py). All *code and docs* live in this repo. See [`10_LANDMINES_AND_CONSTRAINTS.md`](10_LANDMINES_AND_CONSTRAINTS.md).

**Data landmines you must know before touching the loader** (details in doc 01 / doc 10):
- `Tray2_day5_diseased.csv` is a **byte-identical duplicate** of `Tray1_day5_diseased.csv` — dropped by MD5 hash so it never leaks across a split. Never disable dedup.
- CSVs are **transposed** (one wavelength per row; sample columns). Class + tray come from the **filename**, not the internal column names (healthy files reuse misleading `tray7-11` names).
- Splits are **tray-grouped**: a tray is never split across train/test.

---

## 3. The two evaluation protocols (memorize these)

Almost every result is reported under one of two protocols. Confusing them invalidates comparisons.

- **in-fed** (in-federation): each client's own data is split (typically **70/30**, `test_size=0.3`). The model sees a sample of every client, including the shifted one. This is the optimistic, "everyone participated" number. **Caveat:** the split fraction is protocol-dependent — `EvalProtocol.in_fed` / `compare_baselines` use 0.3, but the show-work path (`agent/task.py`) uses 0.2 and `phase2_aggregation` Protocol B uses 0.4. Confirm which before wiring a new experiment (see [`02_EVALUATION_AND_FEDERATION.md`](02_EVALUATION_AND_FEDERATION.md)).
- **cold / LOTO** (leave-one-tray-out): hold an entire client out, train on the rest, test on the held-out client. This exposes the shift. **cold-`Tray1` near chance is EXPECTED**, not a bug — see §4.

**R62 landmine:** "cold-LOTO" historically meant **two different protocols** — tomato trained on *100%* of each other client (`train_frac=1.0`), milk carved a *20% val slice* (`train_frac=0.8`). They differ by ~0.002–0.011 AUC. The agent package's `EvalProtocol.cold_loto(train_frac=...)` now makes this explicit; always state which. (See [`02_EVALUATION_AND_FEDERATION.md`](02_EVALUATION_AND_FEDERATION.md).)

---

## 4. The `Tray1` phenomenon — state it correctly

`Tray1` is the famous shifted client. **The correct statement (R60, causally proven):**

> `Tray1` **inverts on a feature *subset*** — the red-edge / chlorophyll family (e.g. CTR2, NDRE, RENDVI). It **agrees** with every other tray on the universal anchors (PRI, ARI, `nir_ratio_930_860`).

**Do NOT say "P(y|x) is globally inverted on Tray1."** That model was *disproven*: an oracle label-flip experiment (`scripts/run_flip_tray1.py`, R60) showed that flipping all of Tray1's labels makes normal-tray transfer *worse* (destroys 3 universal anchors to repair 4 idiosyncratic inverters). The shift is a **partial, feature-localized** disagreement, which is exactly why a **transfer gate** that keeps only cross-tray-consistent features works.

---

## 5. The core machinery (the "engines")

Two subsystems are central to the current research pivot (LLM feature extraction from literature + novel feature proposal). A new agent implementing the hybrid pipeline will spend most time here:

- **SDAAP literature-retrieval engine** — [`04_SDAAP_LITERATURE.md`](04_SDAAP_LITERATURE.md). Reproduces the *method* (not the released weights) of SDAAP (arXiv 2408.11557): a vendored 4461-paper labeled corpus + TF-IDF retrieval + a two-LLM QA pipeline, run through our black-box NaviGator client, to surface **literature detection methods/indices**; a bridge computes them from the raw spectra; a **transfer gate** keeps only cross-tray-safe ones. This is the "**retrieved features**" half of the pivot.
- **Agent package (contracts + sandbox + codegen + registry)** — [`05_AGENT_PACKAGE.md`](05_AGENT_PACKAGE.md). A clean-room, contract-verified code-generation stack: an LLM writes a candidate featurizer, a **sandbox** jails it (AST allow-list + subprocess timeout on both validation *and* execution), and a **contracts oracle** gates it (`RowIndependent`, `NoLabelLeak`, …). This is the "**novel features**" half of the pivot.

Supporting subsystems:
- **Data & features** ([doc 01](01_DATA_AND_FEATURES.md)) — loaders, VIS/NIR indices, B-spline basis, pairwise features, milk features, domain wrappers.
- **Evaluation & federation** ([doc 02](02_EVALUATION_AND_FEDERATION.md)) — `_core_matrix`, the two protocols, federated ELM / NN / FedAvg / FedProx, classical baselines.
- **Rules, anchors & hybrid** ([doc 03](03_RULES_ANCHORS_HYBRID.md)) — discrete rule prompts, the anchor transfer gate, RuleFit, the Parameter-Space Hybrid inversion detector + routed ensemble, conformal prediction, ALE.
- **LLM & prompting** ([doc 06](06_LLM_PROMPTING_INSIGHT.md)) — the NaviGator black-box client, the deterministic mock, insight / reasoningbank / show-work prompting, CoT & few-shot builders.
- **Scripts** ([doc 07](07_SCRIPTS_AND_EXPERIMENTS.md)) and **tests** ([doc 08](08_TESTS.md)).

---

## 6. Glossary (project dialect)

| Term | Meaning |
|---|---|
| **client / tray** | one federated data holder. Tomato: `Tray1..5`. Milk: collection week (`SET`) or cow (`Cow_ID`). |
| **in-fed** | in-federation protocol: per-client 70/30 split (`test_size=0.3`). |
| **cold / LOTO** | leave-one-tray-out: whole client held out. Exposes shift. |
| **shift / the wall** | cross-client distribution change that cold-LOTO reveals; the project's central obstacle. |
| **anchor** | a feature (or CoT worked-example) that is stable/consistent across clients. |
| **transfer gate** | `anchors.consistent_features` — keeps only features whose per-client AUC sign is unanimous (cross-tray-safe). |
| **PSH** | Parameter-Space Hybrid: shares logistic *coefficients*, detects sign-inverted clients, routes to a personal model. |
| **RowIndependent** | the invariant that a featurizer's output for row *i* depends only on `X[i]`; makes `_core_matrix` leakage-clean. |
| **ELM** | Extreme Learning Machine: frozen random hidden layer + ridge readout; federates exactly via Gram-sum. |
| **RuleFit** | L1-sparse linear model over rule activations (+ optionally B-spline linear terms). |
| **show_work** | LLM prompting mode where the model emits CALCULATION/LABEL/RULES per feature. |
| **reasoningbank / ExpeL** | memory-of-past-reasoning prompting scaffolds. |
| **SDAAP** | the literature-QA system (arXiv 2408.11557) whose *method* we reproduce for literature feature retrieval. |
| **NaviGator** | UF's OpenAI-compatible LLM gateway (`api.ai.it.ufl.edu/v1`); gpt-oss-120b + llama-3.1-8b. **No dollar budget cap** — the "hard ~$25/key cap" this doc set used to assert was false (user-corrected 2026-07-27); TPM/RPM rate limits are separate and may still apply. | ⚠️ **REVERTED 2026-07-28 — the cap is REAL.** The API returns `budget_exceeded: Current cost 125.40, Max budget 25.0`. The 2026-07-27 retraction below was wrong; see CLAUDE.md constraint 2 and R107.
| **GRR, PRI, ARI, NDVI, RENDVI, CTR2, NDRE, WBI** | named spectral indices. **GRR** was once credited as a *discovery* of the SDAAP pipeline; **R69's novelty gate convicted it as a REDISCOVERY** — it is `R573/R696`, structurally a band-offset twin of the already-catalogued Greenness Index (GI, `R550/R670`), classified `family` (identically to a randomly generated ratio), nested-CV AUC 0.709 vs PRI's 0.820, and never ablated. **PRI/ARI/nir_ratio_930_860** are the universal anchors. |
| **Zhou 2025** | the prior lab paper on the same dataset; their held-out 0.87–0.93 = our *normal* trays (their random partition hid the Tray1 gap). |

---

## 7. How to work here (pointer)

Hard constraints (budget, read-only data, unlicensed LUMIR clone, no monitor crons, throwaway drafts) and the full landmine list are in [`10_LANDMINES_AND_CONSTRAINTS.md`](10_LANDMINES_AND_CONSTRAINTS.md). The single living results document is `00_eda/RESULTS_LOG.md` — **append every experiment there** (R-number + a Run Log row). Read [`CLAUDE.md`](../CLAUDE.md) for the working rules and the doc map.
