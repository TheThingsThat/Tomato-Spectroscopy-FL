# 11 — The pivot: hybrid literature-retrieved + novel feature pipeline

**One-line:** The current research direction — a **unified pipeline that combines literature-retrieved spectral features (via SDAAP) with LLM-proposed *novel* features**, validated federated, with a novelty-verification gate.

**Status: DESIGN NOT YET LOCKED.** This doc maps the goal onto reusable components and lists the **open decisions** a new agent must get answered before building. It is the on-ramp, not a spec. Two source inputs seed it: the user's brief and `Research.md` (a literature landscape). **`Research.md`'s claims are NOT yet verified — treat them as hypotheses (see §6).**

**Related guides:** [`04_SDAAP_LITERATURE.md`](04_SDAAP_LITERATURE.md) (literature half), [`05_AGENT_PACKAGE.md`](05_AGENT_PACKAGE.md) (novel half), [`03_RULES_ANCHORS_HYBRID.md`](03_RULES_ANCHORS_HYBRID.md) (transfer gate / selection), [`02_EVALUATION_AND_FEDERATION.md`](02_EVALUATION_AND_FEDERATION.md) (validation), [`09_FINDINGS_AND_DECISIONS.md`](09_FINDINGS_AND_DECISIONS.md) (what's already known).

---

## 1. The goal, precisely

Build one pipeline that:
1. **Retrieves** candidate spectral features/indices from the literature (chemometric transforms, vegetation/water indices, disease-detection methods).
2. **Proposes novel** features/indices the literature does not contain (LLM-authored transformations over the raw spectrum).
3. Runs **both kinds through one unified validation + selection path** against the downstream classifier.
4. Does so **federated / multi-site**, using cross-client replication as a robustness filter.
5. **Verifies novelty** — distinguishes a genuinely new, robust feature from (a) a rediscovery of a known index under new notation and (b) a spurious hit from searching a big space on small n.

The user's stated starting idea: **use SDAAP for the literature-extraction stage** — *but explicitly flagged "check this idea."* See §3.

---

## 2. What already exists (reuse, do not rebuild)

| Pipeline stage | Existing component | Guide | Reuse note |
|---|---|---|---|
| Literature retrieval → candidate indices | **SDAAP subsystem** (`tomato_fl/sdaap/`): corpus + TF-IDF retrieval + 2-LLM QA + `index_bridge` + `bootstrap` | [04](04_SDAAP_LITERATURE.md) | Already surfaces literature indices and *computes* them from raw spectra. ⚠️ Its one claimed *discovery* (GRR) was later convicted as a rediscovery by R69 — treat retrieval as surfacing **known** indices, not novel ones. |
| Novel feature generation | **Agent package** (`tomato_fl/agent/`): `codegen` (LLM writes a featurizer) + `sandbox` (jail) + `contracts` (oracle) | [05](05_AGENT_PACKAGE.md) | LLM-authored featurizers, contract-gated. The FunSearch/LLM-FE "propose→execute→validate" loop skeleton is here. |
| Executable validity + leakage safety | **`contracts.RowIndependent` / `NoLabelLeak` gates + `sandbox`** | [05](05_AGENT_PACKAGE.md) | This is the "code-executable evaluator" that guards against hallucinated features. |
| Downstream evaluation | **`evaluation._core_matrix` + `federated_eval` + `predictors` (ELM) + baselines** | [02](02_EVALUATION_AND_FEDERATION.md) | Featurize-all-then-split (leakage-clean *iff* RowIndependent holds). |
| Cross-site consistency / transfer safety | **`anchors.consistent_features` transfer gate** + PSH inversion detector | [03](03_RULES_ANCHORS_HYBRID.md) | This is our **cross-site replication filter** — the "does it survive on ≥k clients" test, already built. |
| Selection over a feature union | **`rulefit` (L1 over rule activations)**, **feature-source A/B harness** | [03](03_RULES_ANCHORS_HYBRID.md), [07](07_SCRIPTS_AND_EXPERIMENTS.md) | L1 sparsity is the natural way to select from retrieved∪novel candidates. |
| Uncertainty / abstention | **`conformal`** | [03](03_RULES_ANCHORS_HYBRID.md) | Wraps any proba head with coverage guarantees. |
| Federated aggregation | **`federated_eval` (Gram-sum ELM exact), FedAvg/FedProx** | [02](02_EVALUATION_AND_FEDERATION.md) | Aggregate *feature-score statistics*, not just weights. |

**Implication:** most of the "unified pipeline" is **wiring existing parts + adding a novelty-verification gate**, not greenfield. The `Research.md` Section 4 architecture ("LLM-FE meets LUMIR meets FunSearch, federated, with a novelty gate") is ~70% already present in this repo.

## 2b. What is genuinely NEW (must be built)

- **A known-index catalogue + canonicalization / rediscovery screen.** Nothing here yet normalizes an evolved expression to canonical algebraic form and tests symbolic/numerical equivalence (or >~0.95 correlation) against catalogued indices (NDVI, PRI, water bands, red-edge, …). This is the **"novel vs rediscovered"** half of the novelty gate.
- **Multiple-testing / permutation-FDR control.** We do transfer-gating (consistency), but not permutation tests + Benjamini-Hochberg FDR across the *full* candidate set. Small n + big search space = p-hacking engine; this defense is missing.
- **The unified generate→retrieve→merge→select loop itself.** SDAAP and the agent package currently run as *separate* experiments; nothing merges retrieved∪novel into one candidate pool and selects jointly.
- **`CODEGEN_ALLOWLIST` is designed but UNWIRED** — nothing calls `is_allowed` outside tests and `codegen.py` doesn't import `registry`. Wiring the novel-feature generator into an enforced allow-list is a natural first task ([05](05_AGENT_PACKAGE.md)).

---

## 3. "Use SDAAP for literature extraction" — the check the user asked for

**Verdict: yes as the *retrieval front-end*, with eyes open about how its *gate* was (mis)used.**

- ✅ **SDAAP is the right tool to SURFACE literature indices.** It already: vendors a 4461-paper labeled corpus, reproduces TF-IDF retrieval, runs a 2-LLM QA pipeline through our black-box NaviGator client, and *computes* the returned indices from raw spectra via `index_bridge`. ⚠️ It was long credited with discovering **GRR** — but **R69's gate convicted GRR as a rediscovery** (a band-offset twin of the catalogued GI), so this is NOT evidence of novelty. What it does show is that retrieval surfaces computable indices outside the hand-built set (the hand-built set was 23 at R26, now 30 — see [`01_DATA_AND_FEATURES.md`](01_DATA_AND_FEATURES.md)). That is exactly "literature feature extraction."
- ⚠️ **Do NOT reuse SDAAP's hard *gate-as-subset* design.** R27 (parse-bug fix + 3-seed A/B) **flipped the earlier verdict**: once the show_work parser was corrected, the **static hand-picked PRI anchor beat SDAAP-gated CoT** on both protocols (e.g. cold: static 0.749 vs SDAAP 0.520). Root cause: the transfer gate **over-restricts** to 2–3 NIR-ratio anchors that hold in-fed Tray1 but separate the 3 *normal* trays poorly — and 3 of 4 trays are normal, so restricting to gated survivors net-loses. The proposed fix on record is **SOFT-anchoring** (show all features; CoT-anchor only on survivors) instead of hard subset restriction.
- ⚠️ **The technique→index bridge is a heuristic lexicon** ([04](04_SDAAP_LITERATURE.md)) — it can mis-map or reject compound formulas (it rejected TCARI). Fine for retrieval, but its coverage is a known limitation.
- ⚠️ **Cold-LOTO honesty:** the gate only sees the clients you hold, so holding Tray1 out means it *cannot* know CTR2/NDVI invert there and admits them → cold-Tray1 collapses. This is the fundamental label-free-cold wall, not a fixable SDAAP bug.

**Recommendation for the pivot:** keep SDAAP as the **literature-retrieval + index-computation** stage; **decouple it from selection**. Merge its computed indices with the agent package's novel features into a single candidate pool, and let a **soft, L1/transfer-gated selector** (not a hard SDAAP subset) do the choosing. Then the novelty gate (§2b) adjudicates which survivors are *new*.

---

## 4. A candidate unified architecture (for discussion, not locked)

```
                ┌─────────────────────────── central server ───────────────────────────┐
  literature →  │  SDAAP RAG (corpus→TF-IDF→2-LLM QA)  →  index_bridge  →  computed      │
                │                                                          literature    │
                │                                                          indices  ┐    │
  physics/KG →  │  seed priors (chromophore bands, known-index catalogue)           │    │
                │                                                                    ▼    │
                │  agent.codegen (LLM writes featurizer) → sandbox jail → contracts  MERGE │
                │                                          (RowIndependent/NoLabelLeak) │   │
                │                                                          novel feats ┘   │
                └───────────────────────────────┬───────────────────────────────────────┘
                                                 │  broadcast candidate feature PROGRAMS
                          ┌──────────────────────┼──────────────────────┐
                          ▼                      ▼                      ▼
                     client Tray_i          client Tray_j          client Tray_k
        compute feature locally, evaluate in nested CV, return SCORES + STATS only
                          └──────────────────────┬──────────────────────┘
                                                 ▼  aggregated perf + cross-client consistency
                          ┌─────────────── NOVELTY-VERIFICATION GATE ───────────────┐
                          │ 1 executable validity   (sandbox/contracts — EXISTS)    │
                          │ 2 physical/KG grounded   (NEW: chromophore-band check)  │
                          │ 3 non-rediscovery        (NEW: canonicalize + corr≥.95) │
                          │ 4 statistical robustness (NEW: permutation + BH-FDR)    │
                          │ 5 cross-site replication (transfer gate — EXISTS)       │
                          └──────────────────────────┬───────────────────────────── ┘
                                                      ▼  promoted → catalogue (feeds step 2/3 next round)
```

Stages 1 and 5 exist; 2–4 are the new contribution. The evolutionary loop (LLM-FE/FunSearch style) is optional sugar on top of the codegen loop.

---

## 5. The honesty caveat that shapes the whole contribution

**Read this before promising an accuracy win.** The project's own established findings ([09](09_FINDINGS_AND_DECISIONS.md)) constrain what this pivot can claim:

- **Accuracy is saturated** and the **LLM is representation-bound** (its ICL collapses below classical; it cites 0/12 raw B-spline coeffs; RuleFit's pure-rule ceiling is ~0.85 and only B-spline *linear* terms break 0.90). So a *novel index that beats known indices on accuracy* is a long shot — known indices (PRI, water bands) already saturate in-distribution.
- **`Research.md` says the same thing** in its "thresholds that change the strategy": *if known operators already saturate accuracy, the marginal value of novel-feature discovery is low — pivot to the federated/verification contribution.* We are likely in that regime.
- **Therefore the defensible contribution is almost certainly the METHOD, not a new index:** (i) the **spectral novelty-verification harness** (does it actually separate planted known indices from genuine novels?), (ii) the **federated feature-discovery protocol**, and (iii) the **empirical survival-rate finding** — what fraction of centrally-"discovered" features survive cross-site replication (a low rate is itself a publishable result about spurious-feature prevalence). This aligns cleanly with **Thesis A/B**.

A new agent should design the pipeline so that a *null result on accuracy is still a paper*. The first milestone should **de-risk the novelty gate centrally** (plant known indices, confirm the gate flags them as rediscoveries while passing a synthetic novel) before any federated build.

---

## 6. `Research.md` claims that are load-bearing and STILL UNVERIFIED

The user said explicitly: *do not take the file for granted.* These claims, if wrong, change the plan — verify before relying on them (a `deep-research`/web pass is the tool):

1. **The 4-way gap** ("no system combines novel-spectral-feature + literature/KG grounding + evolutionary/RL loop + federation, as of mid-2026"). This is the novelty pitch; it must be re-checked against closed-access chemometrics journals (Anal. Chim. Acta, Chemom. Intell. Lab. Syst., Spectrochim. Acta).
2. **LUMIR retrieves-not-invents** (arXiv 2507.21471) — underpins "the gap is real for spectroscopy." (We have a private LUMIR-repro clone that partly corroborates this, but that clone is **unlicensed — do not touch or cite its code**; verify from the paper.)
3. **LLM-FE is evolutionary program search** (arXiv 2503.14434) — proposed fork base for the novel-feature generator.
4. **KRAFT's KG/Description-Logic discriminator** (arXiv 2406.00544) — proposed transferable component for the groundedness check.
5. **Some cited arXiv IDs look implausible** (2603.x, 2606.x, 2607.x are future-dated). The file itself flags these; treat any unverifiable citation as suspect.

---

## 7. Open decisions the new agent must get from the user (do not assume)

1. **Scope of the loop:** full evolutionary/FunSearch search over feature programs, or a bounded single-pass "generate a batch of novels + retrieve a batch of literature indices → select jointly"? (The latter is far cheaper on the NaviGator budget.)
2. **Primary claim:** accuracy improvement vs. the novelty-verification harness vs. the federated protocol vs. the survival-rate finding? (§5 argues for the method; confirm.)
3. **Novelty gate build order:** which of the 5 gate stages to build first, and the acceptance test for "the gate works" (planted-known vs synthetic-novel separation precision).
4. **Selection mechanism** over retrieved∪novel: soft-anchor CoT, RuleFit L1, or transfer-gate-then-L1?
5. **Budget posture: ~RESOLVED.** This was open only because of an assumed hard ~$25/key cap, which does not exist (corrected 2026-07-27, see [10](10_LANDMINES_AND_CONSTRAINTS.md) §2). Live LLM generation is not dollar-constrained; develop on the mock for determinism, then run live arms as deeply as wall-clock and rate limits allow.
6. **Datasets in scope:** tomato only, or tomato + milk (task-agnostic, per the agent package)?

Resolve these, then write a locked plan. Everything above is the map; the user picks the route.
