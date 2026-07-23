# CLAUDE.md — Tomato Data FL (project router)

> **This file is the entry point.** It routes to the detailed guides in [`docs/`](docs/) and states the
> non-negotiable rules. If you are a fresh agent, read [`docs/00_ORIENTATION.md`](docs/00_ORIENTATION.md) first,
> then the guide for your task from the map below. The single living results doc is
> [`00_eda/RESULTS_LOG.md`](00_eda/RESULTS_LOG.md).

## What this project is (30 seconds)

A **federated, black-box-LLM feature-discovery** system for VIS/NIR spectroscopy. We classify **tomato**
leaves (diseased vs healthy) across 5 trays (= federated clients) and **milk** NIR quality/mastitis. The LLM's
job is to propose **interpretable** discrete rules / spectral indices; **classical models do the classifying**.
Accuracy is already saturated in-distribution — the research is about **cross-client distribution shift** ("the
wall"), interpretability, and transfer-safe feature selection. See [`docs/00_ORIENTATION.md`](docs/00_ORIENTATION.md)
for the full framing (Thesis A: "federation is free, the shift is the wall"; Thesis B: the LLM is
representation-bound).

**Current research direction:** a hybrid pipeline combining **literature-retrieved features (SDAAP)** with
**LLM-proposed novel features** — see [`docs/11_PIVOT_HYBRID_PIPELINE.md`](docs/11_PIVOT_HYBRID_PIPELINE.md).

## Documentation map

| Guide | Covers |
|---|---|
| [`docs/00_ORIENTATION.md`](docs/00_ORIENTATION.md) | **Start here.** Problem framing, datasets, protocols, the Tray1 phenomenon, glossary. |
| [`docs/01_DATA_AND_FEATURES.md`](docs/01_DATA_AND_FEATURES.md) | Loaders, the leakage-safe protocol, VIS/NIR indices, B-spline / pairwise / milk features, domain wrappers. |
| [`docs/02_EVALUATION_AND_FEDERATION.md`](docs/02_EVALUATION_AND_FEDERATION.md) | `_core_matrix`, in-fed vs cold-LOTO protocols, federated ELM / NN / FedAvg / FedProx, baselines. |
| [`docs/03_RULES_ANCHORS_HYBRID.md`](docs/03_RULES_ANCHORS_HYBRID.md) | Discrete rules, the anchor transfer gate, RuleFit, the Parameter-Space Hybrid, conformal, ALE. |
| [`docs/04_SDAAP_LITERATURE.md`](docs/04_SDAAP_LITERATURE.md) | **Literature-retrieval engine** (pivot-central): corpus, TF-IDF retrieval, 2-LLM QA, index bridge, transfer gate. |
| [`docs/05_AGENT_PACKAGE.md`](docs/05_AGENT_PACKAGE.md) | **Novel-feature engine** (pivot-central): contracts oracle, sandbox jail, codegen, registry, federated ELM. |
| [`docs/06_LLM_PROMPTING_INSIGHT.md`](docs/06_LLM_PROMPTING_INSIGHT.md) | NaviGator black-box client, the mock, insight / reasoningbank / show-work prompting, CoT & few-shot. |
| [`docs/07_SCRIPTS_AND_EXPERIMENTS.md`](docs/07_SCRIPTS_AND_EXPERIMENTS.md) | Every `scripts/*.py`: purpose, how to run, output artifact, 0-API vs LLM. |
| [`docs/08_TESTS.md`](docs/08_TESTS.md) | Test inventory, load-bearing regressions, how to run the suite. |
| [`docs/09_FINDINGS_AND_DECISIONS.md`](docs/09_FINDINGS_AND_DECISIONS.md) | The research narrative: R-numbered results, ceilings, what's LIVE vs STALE/overturned. |
| [`docs/10_LANDMINES_AND_CONSTRAINTS.md`](docs/10_LANDMINES_AND_CONSTRAINTS.md) | The non-negotiables + data landmines. **Read before any code change.** |
| [`docs/11_PIVOT_HYBRID_PIPELINE.md`](docs/11_PIVOT_HYBRID_PIPELINE.md) | The current pivot: reusable components, open decisions, unverified literature claims. |

## Hard constraints (full detail in [`docs/10`](docs/10_LANDMINES_AND_CONSTRAINTS.md))

1. **Data is read-only.** `C:\Users\ziyou.tian\Desktop\Tomato Data 2024` is DATA-ONLY — **READ the CSVs, never
   write/edit/delete there.** All code and docs live in `Tomato Data FL`. (Milk data:
   `C:\Users\ziyou.tian\Desktop\Milk Near Infared Data`.)
2. **NaviGator LLM has a HARD ~$25 per-key budget cap** (separate from TPM/RPM); gpt-oss reasoning burns it fast.
   **Default to the deterministic mock** for development; spend real API only on bounded, intended final runs.
3. **`LUMIR-repro/` (a sibling Desktop folder) is an UNLICENSED clone** — never commit it into this repo,
   redistribute it, or copy its code (`sandbox.py`/`codegen.py` here are clean-room from behavior).
4. **`00_eda/RESULTS_LOG.md` is the single living results doc** — append every experiment (an R-number section +
   a Run Log row). Persist actual prompts/demos and TP/FP/TN/FN confusion metrics in run output.
5. **The leakage invariant:** `_core_matrix` featurizes all of X then splits — safe **only** because featurizers
   are row-independent. Any new featurizer must pass the `RowIndependent` gate ([`docs/05`](docs/05_AGENT_PACKAGE.md)).
6. **cold-LOTO `Tray1` near chance is EXPECTED** (feature-subset inversion, not global) — don't "fix" it.
7. **No recurring monitor crons** (the user checks runs by hand). **Paper drafts are throwaway** — route durable
   findings into `RESULTS_LOG` + code, not draft prose.

## Working conventions

- **Python:** the working interpreter is under `.venv-nvflare/` (Python 3.9). `openai` (for NaviGator) may or may
  not be installed in a given venv — check before assuming LLM arms can run; 0-API experiments always work.
- **Tests:** `pytest` from the repo root; ~333 collected / ~325 green at the last logged run ([`docs/08`](docs/08_TESTS.md)).
  Most tests are 0-API (real tomato domain) or use the deterministic mock.
- **Repo layout:** package code in `tomato_fl/` (+ `tomato_fl/agent/`, `tomato_fl/sdaap/`); experiment drivers in
  `scripts/`; results/EDA/findings in `00_eda/`; paper material in `paper/` (throwaway prose); tests in `tests/`.
- **When in doubt about a number,** trust `00_eda/RESULTS_LOG.md` over any doc or memory; mark unconfirmed claims
  `(unverified)`.

> Provenance note: the `docs/` guides were generated by reading the codebase with adversarial verification
> (each guide drafted by one agent, then corrected by an independent agent re-reading the actual code). They
> reflect the code as of 2026-07-17. If code and a guide disagree, the code wins — and fix the guide.
