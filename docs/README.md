# Tomato Data FL — documentation index

These guides let a new agent implement further work without the original conversation's context. The router
with hard constraints is [`../CLAUDE.md`](../CLAUDE.md); start reading at [`00_ORIENTATION.md`](00_ORIENTATION.md).

## All guides

- [`00_ORIENTATION.md`](00_ORIENTATION.md) — problem framing, datasets, protocols, the Tray1 phenomenon, glossary. **Start here.**
- [`01_DATA_AND_FEATURES.md`](01_DATA_AND_FEATURES.md) — loaders, leakage-safe protocol, feature families, domain wrappers.
- [`02_EVALUATION_AND_FEDERATION.md`](02_EVALUATION_AND_FEDERATION.md) — `_core_matrix`, in-fed vs cold-LOTO, federated ELM/NN/FedAvg/FedProx, baselines.
- [`03_RULES_ANCHORS_HYBRID.md`](03_RULES_ANCHORS_HYBRID.md) — rules, the anchor transfer gate, RuleFit, Parameter-Space Hybrid, conformal, ALE.
- [`04_SDAAP_LITERATURE.md`](04_SDAAP_LITERATURE.md) — literature-retrieval engine (corpus, retrieval, RAG, index bridge, bootstrap).
- [`05_AGENT_PACKAGE.md`](05_AGENT_PACKAGE.md) — novel-feature engine (contracts oracle, sandbox, codegen, registry, ELM predictors).
- [`06_LLM_PROMPTING_INSIGHT.md`](06_LLM_PROMPTING_INSIGHT.md) — NaviGator client, mock, insight/reasoningbank/show-work, CoT & few-shot.
- [`07_SCRIPTS_AND_EXPERIMENTS.md`](07_SCRIPTS_AND_EXPERIMENTS.md) — every `scripts/*.py`: purpose, how to run, output.
- [`08_TESTS.md`](08_TESTS.md) — test inventory + how to run the suite.
- [`09_FINDINGS_AND_DECISIONS.md`](09_FINDINGS_AND_DECISIONS.md) — the research narrative; LIVE vs STALE results.
- [`10_LANDMINES_AND_CONSTRAINTS.md`](10_LANDMINES_AND_CONSTRAINTS.md) — non-negotiables + data landmines. **Read before editing.**
- [`11_PIVOT_HYBRID_PIPELINE.md`](11_PIVOT_HYBRID_PIPELINE.md) — the current hybrid literature+novel pipeline direction.

## Reading order by task

- **Just onboarding:** 00 → 10 → 09.
- **Implementing the hybrid literature+novel pivot:** 11 → 04 → 05 → 03 → 02.
- **Adding a new feature / featurizer:** 01 → 05 (RowIndependent gate) → 02 (`_core_matrix`).
- **Adding an experiment / reproducing a result:** 07 → 09 → 02 → 08.
- **Touching the LLM path (mind the budget):** 06 → 10 (budget cap) → 04 or 03.
- **Working on shift / transfer / uncertainty:** 03 → 02 → 09.
