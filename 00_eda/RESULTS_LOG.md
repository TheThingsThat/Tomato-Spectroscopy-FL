# Tomato FL — Master Results Log

**Living document.** Every experiment/run we do is recorded here. Newest substantive
results are added under the matching section; the **Run Log** (§8) is the append-only
chronological index. When in doubt, append — don't overwrite.

Project: federated, black-box (inference-only LLM), interpretable **rule-synthesis**
classifier for tomato VIS/NIR leaf spectroscopy (healthy vs diseased).
Repo: https://github.com/TheThingsThat/Tomato-Spectroscopy-FL

---

## 0. Conventions (read first)

- **Headline metric — COLD leave-one-tray-out (LOTO) transfer.** Derive the insight set
  from the OTHER trays, apply it **cold** to a held-out tray. No peeking, no
  personalization. 4 dual-class folds: **Tray1, Tray3, Tray4, Tray5** (Tray2 is
  healthy-only → used only as a descriptor reference, never a fold). MEAN = mean of the 4.
- **Within-tray accuracy / personalization are NOT the metric** — personalization peeks
  at the held-out tray's labels, so it is only an *oracle upper bound*.
- **Default live config unless noted:** seed 0, `fed_mode=mean`, 16 examples/client,
  ≤4 rounds, **llama-3.1-8b-instruct** clients + **gpt-oss-120b** aggregator via UF
  NaviGator, concurrency 8.
- **Privacy line:** only rules + scalar scores (+ the ~44-number regime descriptor) cross
  the wire. Baselines that **pool raw spectra** are *unrealizable ceilings* (marked `*`),
  not fair competitors.
- **Tray1 is an inverted regime** — its class→feature direction is flipped vs the other
  trays (see §6, the per-tray AUC table). It is the standing stress test.

### Fixed bars (deterministic — computed once)

| baseline | Tray1 | Tray3 | Tray4 | Tray5 | **MEAN** | realizable? |
|---|---|---|---|---|---|---|
| **FedAvg full-spectrum logistic** | 0.292 | 0.919 | 0.912 | 0.828 | **0.738** | ✅ fair federated bar |
| pooled tree (depth-3, core feats) | 0.350 | 0.730 | 0.853 | 0.838 | 0.693 | ❌ pooling ceiling |
| pooled logistic (full spectrum) | 0.600 | 0.874 | 0.912 | 0.879 | 0.816 | ❌ pooling ceiling |

**The number to beat is 0.738.** No interpretable-loop method has beaten it on the mean.

---

## 1. Automated test suite (pytest, mock / zero-API)

| date | tests | status | note |
|---|---|---|---|
| (prior project) | 16 | pass | FedDTPT reimpl carryover |
| insight-loop build | 18 | pass | aggregators, grounding, loop |
| + `tests/test_regime.py` | 28 | pass | regime descriptor, anchors, cold-apply |
| + `parse_explanation` fix | 28 | pass | regression test for trailing `WHY:` |
| − novelty-gate removal | **26** | **pass** | dropped 2 gate tests, kept nearest-regime |

All tests are mock (no network), deterministic, and assert **zero aggregator API calls**.
`expel_core.py` has a byte-identical-behavior guard test (verbatim Apache-2.0 ExpeL port).

---

## 2. Flat aggregators (no regime layer) — the core comparison

Four server-side aggregators, all under the same cold-LOTO protocol:
`cluster` (no-LLM stance clusters) · `hybrid` (cluster→LLM-synthesize) · `llm`
(Mixture-of-Agents) · `expel` (faithful ExpeL add/agree/edit/remove operators).

### 2a. Single-seed, fully federated (seed 0) — the committed baseline

`00_eda/live_<agg>.json`. This is the apples-to-apples baseline the regime arm is compared against.

| aggregator | Tray1 | Tray3 | Tray4 | Tray5 | **MEAN** | agg calls |
|---|---|---|---|---|---|---|
| cluster | 0.233 | 0.604 | 0.637 | 0.606 | 0.520 | 0 |
| hybrid | 0.233 | 0.604 | 0.637 | 0.677 | 0.538 | 21 |
| llm | 0.233 | 0.685 | 0.794 | 0.677 | 0.597 | 16 |
| **expel** | **0.367** | 0.775 | 0.755 | 0.828 | **0.681** | 163 |
| *FedAvg-logistic* | *0.292* | *0.919* | *0.912* | *0.828* | *0.738* | — |

### 2b. Multi-seed (5 seeds × 4 aggregators) — **definitive error bars**

`00_eda/multiseed.json`. Each seed re-randomizes sampling, val splits, ExpeL shuffles, and
picks up fresh LLM non-determinism. 15,360 client + 914 aggregator live calls.

| aggregator | **MEAN ± SD** | Tray1 | Tray3 | Tray4 | Tray5 |
|---|---|---|---|---|---|
| cluster | 0.544 ± 0.031 | 0.33 ± 0.13 | 0.604 | 0.637 | 0.606 |
| hybrid | 0.605 ± 0.049 | 0.233 | 0.84 ± 0.12 | 0.673 ± 0.07 | 0.673 ± 0.05 |
| llm | 0.631 ± 0.045 | 0.233 | 0.823 ± 0.07 | 0.798 ± 0.05 | 0.669 ± 0.12 |
| expel | 0.648 ± 0.034 | 0.365 ± 0.05 | 0.703 ± 0.06 | 0.826 ± 0.07 | 0.699 ± 0.12 |

**Conclusions that survive the noise:**
1. **`llm ≈ expel` (tied within error)** — "ExpeL is best" is *not* supported. Ordering: `llm ≈ expel > hybrid > cluster`.
2. **All four robustly trail FedAvg-logistic (0.738)** — even expel mean+2SD (~0.72) < 0.738.
3. FedAvg decisively wins 3/4 trays; the loop's **only robust edge is inverted Tray1** (expel 0.365 vs FedAvg 0.292; others 0.233), via the cross-tray-consistent PRI rule.

### 2c. Historical: pooled-grounding single-seed (superseded by §2a)

Before grounding/selection were federated (mild optimistic leak). Kept for the record:
cluster 0.520 · hybrid 0.605 · llm 0.700 · **expel 0.720** (Tray1: expel 0.400, others 0.233).
Federating grounding **lowered** the LLM aggregators ~4–10 pp (stricter = honest).

### 2d. Representative synthesized insight sets (interpretability deliverable)

- **llm**, held-out Tray3 (0.95 pooled): `CTR2 <= 0.633 -> healthy`
- **expel**, held-out Tray5: `PRI > 0 -> healthy` ; `NDRE <= 0 -> diseased` ; `CTR2 <= 0.7 -> healthy` ; `WBI <= 3.5 -> diseased`
- **expel**, held-out Tray1: `CTR2 <= 0.7 -> healthy` ; `PRI <= -0.01 -> diseased`

All tiny (K=1–4), auditable, physiologically sensible thresholds.

---

## 3. Regime-conditional layer

Per-tray regimes from a **label-free** descriptor (median/MAD + feature-correlation,
~44 numbers); cold tray routed to its **nearest** regime; **auto-detected anchors**
(unanimous cross-tray AUC-sign agreement) added to every branch.

### 3a. Single-seed, WITH novelty gate ("gated") — seed 0

`00_eda/live_<agg>_regime_gated.json`. The gate flagged a tray "novel" → anchors-only.

| aggregator | Tray1 | Tray3 | Tray4 | Tray5 | **MEAN** | Δ vs flat (§2a) |
|---|---|---|---|---|---|---|
| cluster | 0.483 | 0.604 | 0.637 | 0.606 | 0.583 | **+0.063** |
| hybrid | 0.500 | 0.604 | 0.637 | 0.606 | 0.587 | **+0.049** |
| llm | 0.483 | 0.604 | 0.774 | 0.606 | 0.617 | **+0.020** |
| **expel** | 0.500 | 0.604 | 0.627 | 0.606 | 0.584 | **−0.097** |

**Gate telemetry (identical across all 4 aggregators — descriptor is label-free & deterministic):**

| held-out | matched | distance | flagged novel? | → applied |
|---|---|---|---|---|
| Tray1 *(inverted)* | R2 | 4.875 | **No** | branch + 6 anchors |
| Tray3 *(normal)* | R2 | 7.023 | **Yes** | anchors-only (4) |
| Tray4 *(normal)* | R0 | 4.71 | No | branch + 2 anchors |
| Tray5 *(normal)* | R3 | 5.647 | **Yes** | anchors-only (2) |

**Findings:** (1) The gate **mis-fires** — flags the *normal* Tray3/Tray5, **misses** the
inverted Tray1 (its *closest* match). This is the concept-vs-covariate limitation (§6) made
live. (2) Regime-conditioning is a **leveling effect** → everything collapses toward a common
anchor-dominated ~0.58–0.62; weak aggregators rise, **the strong expel falls (−0.10)**, its
good Tray3/Tray5 branches discarded by the mis-firing gate. (3) Tray1 lifts for *every*
aggregator (0.23→~0.49; expel 0.37→0.50) — anti-confidently-wrong, but via **anchor-ensemble
dilution**, not regime detection.

### 3b. Single-seed, NO novelty gate — seed 0  ✅

`00_eda/live_<agg>_regime.json`. Gate removed: cold tray always = nearest regime's branch + anchors.

| aggregator | Tray1 | Tray3 | Tray4 | Tray5 | **MEAN** | Δ vs flat | Δ vs gated |
|---|---|---|---|---|---|---|---|
| cluster | 0.483 | 0.694 | 0.637 | 0.606 | 0.605 | +0.085 | +0.022 |
| hybrid | 0.500 | 0.676 | 0.637 | 0.606 | 0.605 | +0.067 | +0.018 |
| **llm** | 0.483 | 0.694 | 0.775 | **0.859** | **0.703** | **+0.106** | +0.086 |
| expel | 0.500 | 0.694 | 0.647 | 0.848 | 0.672 | −0.009 | +0.088 |
| *FedAvg-logistic* | *0.292* | *0.919* | *0.912* | *0.828* | *0.738* | — | — |

**Findings — removing the gate is a clear win:**
1. **Recovered expel** (gated 0.584 → **0.672**, ≈ flat 0.681) — the mis-firing gate *was*
   the damage; nearest-regime routing restores its strong trays (Tray5 0.606→0.848).
2. **Lifted `llm` to 0.703 — the best interpretable cold-transfer to date** (flat 0.597,
   +0.106). It keeps Tray1's robustness (0.233→0.483 via anchors) **and** gains on the
   normal trays (Tray5 0.677→0.859, Tray4 0.794→0.775≈, Tray3 0.685→0.694). `llm` 0.703 now
   sits just **0.035 under the FedAvg bar (0.738)** — the closest any interpretable method has come.
3. **Every aggregator now keeps the Tray1 lift** (0.23/0.37 → ~0.48–0.50) without the
   strong-tray penalty the gate caused.
4. **Caveat — single seed, high-variance trays.** `llm`/`expel` Tray5 (0.859/0.848) is a
   strong draw; multiseed Tray5 SD was ±0.12. Needs a multi-seed regime run to confirm
   0.703 is real signal vs an optimistic draw. (See §7.)

Net: **the novelty gate was strictly harmful** (concept-shift can't be detected label-free,
§6); plain nearest-regime routing + anchors is the better design.

### 3c. Matrix-clustered regime (LABELED clustering) — seed 0, cold LOTO

`--regime-cluster matrix` (`tomato_fl/regime_matrix.py`): cluster training trays by the
labeled cross-tray transfer matrix + matrix anchors, instead of the label-free descriptor.
Idea: use the *supervised* detector (which CAN see the inversion) to isolate Tray1 in training.

| aggregator | Tray1 | Tray3 | Tray4 | Tray5 | **MEAN** | vs flat | vs R5 (descriptor) |
|---|---|---|---|---|---|---|---|
| cluster | 0.408 | 0.649 | 0.637 | 0.535 | 0.557 | +0.04 | −0.05 |
| hybrid | 0.408 | 0.649 | 0.637 | 0.535 | 0.557 | +0.02 | −0.05 |
| llm | 0.417 | **0.324** | **0.333** | 0.828 | 0.476 | −0.12 | −0.23 |
| **expel** | 0.400 | **0.171** | **0.098** | 0.535 | **0.301** | **−0.38** | **−0.37** |

**Verdict: it backfired — worse than flat AND the descriptor regime, catastrophically for expel.**
And the *why* is the key result:
1. **The labeled clustering WORKED** — on the Tray3 and Tray4 folds it correctly isolated Tray1 into its own regime (`R0={Tray1}`, `R1={consensus}`). The supervised detector does exactly what #1 promised.
2. **But cold ROUTING is the wall.** The held-out tray is unlabeled, so it's routed by the covariate descriptor — which **mis-routed the normal Tray3/Tray4 INTO the Tray1 regime** (`matched=R0`), handing them Tray1's *inverted* rules (`CTR2>0.7→healthy`) → **0.10–0.17, confidently wrong**. Concept shift is invisible to the covariate router (§6), so it can't tell a normal tray from the inverted regime.
3. **Concentrating Tray1's rules made mis-routing CATASTROPHIC.** Flat dilutes Tray1's inverted rules across the global set (→ ~0.6); the matrix regime distils them into a pure inverted branch, so a single mis-route collapses to sub-chance. cluster/hybrid escaped the worst only because they often emit empty branches (→ anchors/default ≈ 0.55); expel/llm emit sharp rules that invert hard when mis-routed.

**Conclusion:** the bottleneck was never *detecting* the inverted regime (the matrix does it fine) — it's *routing an unlabeled tray to the right regime*, which is unsolvable label-free. Making the regimes "cleaner" only sharpens the downside. This is the empirical case for option #2: **a few labels from the new tray** to route it (or skip regime routing for cold and lean on flat + consistent-feature anchors). Detection ≠ deployment.

### 3d. Mock plumbing check (zero-API, weak stub client — NOT a result)

Mock uses a deterministic feature-threshold stub, so absolute numbers are meaningless; it
exists to prove the loop runs end-to-end with **zero API calls** and is deterministic. The
regime ablation block in `scripts/run_insight_loop_mock.py` confirms branch/anchor routing
and telemetry render correctly.

---

## 4. Auto-detected anchors (cross-tray-invariant features)

A feature is an **anchor** iff its single-feature AUC-sign agrees across training trays.
**Default = UNANIMOUS** agreement — the only setting that excludes an inverter at n=3–4
trays/fold ("all-but-one" tolerates exactly the one inverting tray and admits it).

- Inverter **in** training (e.g. Tray3 held out, train `{Tray1,4,5}`): anchors =
  `{PRI, nir_ratio_930_860, WBI, nir_ratio_950_800}` — CTR2/NDRE/nir_plateau/red_trough
  correctly **dropped**.
- Inverter **held out** (Tray1 held out, train `{Tray3,4,5}` all-normal): anchors include
  CTR2 etc. — the inversion isn't visible, so anchors can't protect Tray1.

Anchor rules are single-threshold, in the agreed direction, threshold = **median** of
per-tray class-median-midpoints (a scalar → privacy-safe), each grounded federated-style.

---

## 5. Bugs found & fixed (chronological)

| # | bug | fix |
|---|---|---|
| 1 | `gpt-oss-120b` returned `content=None` (reasoning model) → `.strip()` crash | tolerate `None` content; raise `aggregator_max_tokens` to 1024 |
| 2 | `rules_from_tree` returned 0 rules (used class proportions as support) | use `tree_.n_node_samples` for support |
| 3 | grounding's 0.65 precision floor rejected a useful lift-1.33 rule | switch to **lift-margin** criterion (`precision − base_rate ≥ min_lift`) |
| 4 | `parse_explanation` crashed `list index out of range` when a client reply ended with `WHY:` and no text | guard empty `splitlines()` → `""`; surfaced by extra regime live calls; regression test added |

---

## 6. Key scientific findings

1. **Accuracy is saturated; the real problem is cross-tray (non-IID) transfer.** Within-tray
   ~0.84; Tray1 held-out ~0.57–0.60 even for strong baselines.
2. **Tray1 is a CONCEPT shift (label inversion), not a covariate shift.** Per-tray
   single-feature AUC (diseased = positive; <0.5 ⇒ feature lower in diseased):

   | feature | Tray1 | Tray3 | Tray4 | Tray5 | verdict |
   |---|---|---|---|---|---|
   | **PRI** | 0.22 | 0.25 | 0.17 | 0.08 | consistent ✅ |
   | **CTR2** | **0.17** | 0.98 | 0.94 | 0.85 | **inverts on Tray1** ❌ |
   | **nir_ratio_930_860** | 0.25 | 0.21 | 0.18 | 0.21 | consistent ✅ |
   | NDRE | **0.61** | 0.06 | 0.10 | 0.29 | **inverts on Tray1** ❌ |
   | nir_plateau_norm | **0.74** | 0.06 | 0.08 | 0.19 | **inverts on Tray1** ❌ |
   | WBI | 0.20 | 0.46 | 0.31 | 0.24 | consistent ✅ |
   | nir_ratio_950_800 | 0.16 | 0.45 | 0.29 | 0.27 | consistent ✅ |
   | red_trough_depth | **0.81** | 0.05 | 0.14 | 0.24 | **inverts on Tray1** ❌ |

3. **A label-free descriptor sees P(x), not P(y|x)** → it **cannot** identify the inverted
   tray. Live proof: the novelty gate flagged normal Tray3 (d=7.02) & Tray5 (d=5.65) as
   novel but rated inverted Tray1 (d=4.88) the *least* novel.
4. **Defensible value of the interpretable loop = interpretability (a few named rules vs 300
   opaque weights) + Tray1 robustness**, NOT raw accuracy — it trails FedAvg-logistic (0.738).
5. **Tray1 is unfixable cold** — a concept-inverted regime has no labeled analog in training;
   no method synthesizes its correct rules without Tray1 labels.
6. **INDEPENDENT CORROBORATION (prior course project, Arnab Debnath, ESI6617).** Same raw
   data, but a *different* representation — cubic **B-spline coefficients** (knots=10) +
   ridge logistic, FedAvg/FedProx/SCAFFOLD. Their cross-client transfer matrix (model_i →
   client_j) shows models trained on clients 3/4/5 scoring **4% / 16% / 33% on Client 1** —
   far below chance = systematically **inverted** predictions, and Client1's model scores
   **21%** on Client3. This is our Tray1 inversion, reproduced in a domain-agnostic feature
   space → the inversion is a **representation-invariant property of the data**, not an
   artifact of our hand-engineered indices. Caveats: their protocol is **in-federation**
   (Client1 *is* in training → FedAvg gets it to 70%, vs our cold 0.29) and their data
   bookkeeping differs (5×120 "equally distributed"; may not have dropped the byte-identical
   Tray2 duplicate; Client↔Tray mapping unconfirmed). Also: FedProx ≈ FedAvg for them too;
   only **SCAFFOLD** (drift correction) helped the inverted client (70→75); naive
   fine-tuning **hurt** it (95→91). Deck: `Federated Learning.pptx` (slides 9–17).

---

## 7. Open questions / next candidate experiments

- Finish §3b (no-gate, all 4 aggregators); does removing the gate recover **expel** toward 0.681?
- Multi-seed the best regime variant (error bars on the deltas) — only if single-seed warrants.
- Is Tray1 a different disease/stage or a disease↔tray batch confound? (needs experiment metadata).

---

## 8. In-federation protocol (Arnab reproduction — NO cold tray)

Replicating the prior course project's evaluation (every client trains; test each client's
OWN held-out split — **not** leave-one-tray-out) on our data + our features (B-splines
deferred). `scripts/run_arnab_protocol.py`, ridge logistic, mean over 10 stratified splits.
Clients = 4 dual-class trays (Tray2 healthy-only excluded; Arnab's 5th ≈ the byte-identical
Tray2 dup). Per-tray n: **Tray1 120 (balanced 0.50)**, Tray3 111, Tray4 102, Tray5 99 —
sizes match his "~120/client."

### Cross-tray transfer matrix (model_row → tray_col, test acc %) — reproduces his slide 10

```
 CORE INDICES (8-dim)            FULL SPECTRUM (300 bands)
          T1   T3   T4   T5                T1   T3   T4   T5
 M(T1)    86   20   46   73      M(T1)     92   11   46   68
 M(T3)    38   97   87   60      M(T3)     11   99   66   42
 M(T4)    48   94   93   84      M(T4)     19   96   97   73
 M(T5)    59   91   92   87      M(T5)     53   92   95   86
```
Both reproduce his structure: **Tray1 ↔ Tray3 are OPPOSED POLES** (mutual 11–38% = sub-chance
= inverted predictions), while Tray3/4/5 transfer well among themselves (66–96%). His deck:
C1↔C3 mutual 21/4. Same phenomenon. Full spectrum shows it starkest (T1↔T3 = **11/11**).

### FedAvg in-federation (his slide 13): test acc / F1

| features | Tray1 | Tray3 | Tray4 | Tray5 | **GENERAL** |
|---|---|---|---|---|---|
| core indices (8) | 61 / 68 | 91 / 93 | 92 / 94 | 87 / 88 | **83 / 86** |
| full spectrum | 51 / 61 | 96 / 97 | 95 / 96 | 84 / 86 | **81 / 85** |
| *Arnab (B-spline)* | *70 / 75* | *91 / 89* | *90 / 88* | *85 / 72* | *85 / 83* |

### Findings
1. **We reproduce his result under his protocol** — general ~0.83–0.85 acc / 0.85–0.86 F1 ≈ his 0.85 / 0.83; Tray1 ≈ his Client1 is the weak client in both.
2. **Inversion now confirmed in THREE representations** (his B-spline coeffs + our 8 indices + our full spectrum) ⇒ it is a **representation-invariant property of the data**.
3. **Refinement: Tray1 and Tray3 are the OPPOSED POLES** (not "Tray1 vs all"). Tray4/Tray5 are intermediate, leaning to the Tray3 pole — matching the CTR2 AUC extremes (Tray1 0.17 ↔ Tray3 0.98).
4. **The protocol explains the 0.738-vs-0.85 gap:** in-federation lifts Tray1 from cold **0.29 → ~0.55** (it's now in training); normal trays ~unchanged. The entire cold/in-fed gap is Tray1.
5. **FedAvg = irreconcilable compromise.** Tray1 and Tray3 demand OPPOSITE decision boundaries, so one averaged model can't serve both → it sits on the Tray3/4/5 consensus and leaves Tray1 at ~0.55. This is *why* a single global model fails the inverted pole, and why regime-conditioning / personalization is the right tool (Arnab's naive fine-tuning HURT Client1 95→91; principled per-regime is the fix).

### Our four LLM aggregators under the same in-federation protocol (LIVE, seed 0)

`scripts/run_arnab_protocol_aggregators.py` — all 4 dual trays federate; ONE global insight
set from their train splits; tested on each tray's held-out split. acc / F1:

| aggregator | Tray1 | Tray3 | Tray4 | Tray5 | **GENERAL** | converged rule(s) |
|---|---|---|---|---|---|---|
| cluster | 39/42 | 100/100 | 84/87 | 57/48 | **70 / 69** | `CTR2≤0.7→healthy` ; `nir_ratio_930_860≤0.21→diseased` |
| hybrid | 39/42 | 100/100 | 84/87 | 57/48 | **70 / 69** | (same as cluster) |
| llm | 47/64 | 79/86 | 81/87 | 73/81 | **70 / 79** | `CTR2≤0.573→healthy` |
| **expel** | **58/57** | 82/86 | 71/79 | 80/84 | **73 / 77** | **`PRI>0→healthy`** |
| *FedAvg-logistic (ref)* | *61/68* | *91/93* | *92/94* | *87/88* | *83 / 86* | — |

**Findings:**
1. **The interpretability tax persists in-federation.** All aggregators land GENERAL 0.70–0.73 — ~10–13 pp under FedAvg-logistic (0.83). The easier protocol does *not* close the gap a few hard rules give up vs a full logistic.
2. **expel is the only aggregator to RECOVER Tray1 (0.58 ≈ logistic's 0.61), and the rules show exactly why:** it converged to **`PRI>0→healthy`** — the cross-tray-CONSISTENT feature — while cluster/hybrid/llm picked **CTR2**, the feature that *inverts* on Tray1, leaving it stuck at 0.39–0.47. This is the COLD finding (expel's lone edge = the PRI rule) reproduced under the in-federation protocol.
3. **A single hard rule is rigidly wrong on the inverted pole:** a CTR2 threshold can't serve both Tray1 and Tray3; only the consistent-feature (PRI) rule survives both. expel's richer search (45 sequential operator calls) is what finds it — cluster/hybrid/llm don't.

### SIX aggregators + FedAvg (LIVE, seed 0) — ReasoningBank (5th) + ExpeLBank hybrid (6th)

`scripts/run_arnab_protocol_aggregators.py`, same seed-0 split. **reasoningbank**
(`tomato_fl/reasoningbank_core.py`, ported from google-research/reasoning-bank, arXiv:2509.25140)
distills grounded rules SEPARATELY from CORRECT and INCORRECT records (success + **failure**).
**expelbank** = ExpeL's contrastive pairing + count-based ADD/AGREE/EDIT/REMOVE store, with
ReasoningBank's corrective-feature reasoning prepended to the prompts. acc / F1:

| aggregator | Tray1 | Tray3 | Tray4 | Tray5 | **GENERAL** | converged rules |
|---|---|---|---|---|---|---|
| cluster | 39/42 | 100/100 | 84/87 | 57/48 | 70/69 | `CTR2≤0.7→H` ; `nir_ratio≤0.21→D` |
| hybrid | 56/67 | 88/91 | 84/88 | 80/82 | 77/82 | `CTR2≤0.7→H` ; `nir_ratio≤0.25→D` |
| llm | 50/67 | 79/86 | 77/85 | 73/81 | 70/80 | `CTR2≤0.57→H` ; `nir_ratio≤0.22→D` |
| expel | 42/40 | 100/100 | 77/81 | 67/64 | 71/71 | `NDRE>0→H` ; `CTR2>0.75→D` |
| **reasoningbank** | **58/55** | 88/90 | 84/88 | 83/86 | 78/80 | **`PRI>-0.01→H`** ; `NDRE≤0→D` |
| **expelbank** (hybrid) | 47/58 | 100/100 | **90/93** | 77/77 | **79/82** | `CTR2≤0.7→H` ; `NDRE≤0.005→D` |
| *FedAvg-logistic* | *50/59* | *97/98* | *94/95* | *93/95* | *83/87* | — |

**Findings:**
1. **reasoningbank** (0.78) and **expelbank** (0.79) are the two best LLM aggregators; both narrow the gap to FedAvg (0.83) to ~4–5 pp — the closest any interpretable aggregator has come in-federation.
2. **Failure-distillation works for Tray1 — reasoningbank converged to `PRI>-0.01→healthy`** (the cross-tray-CONSISTENT feature) by learning from misclassified leaves → **best Tray1 (0.58), beating FedAvg (0.50)**. CTR2/NDRE-pickers (cluster/llm/expel) stay 0.39–0.50.
3. **The hybrid optimized the MEAN, not Tray1 — and the rules show the tension.** expelbank posts the **highest GENERAL (0.79/0.82)** and the best Tray4 (0.90), but it converged to **CTR2**, not PRI → Tray1 only 0.47. ExpeL's **count-based curation rewards the majority-correct feature** (CTR2 is right on 3/4 trays → most weight), which **overrode ReasoningBank's corrective bias toward PRI**. So the two ideas are *in tension on the inverted tray*: ExpeL's consensus dynamic pulls to the majority feature, ReasoningBank's corrective distillation pulls to the consistent feature. The hybrid traded reasoningbank's Tray1 robustness for mean accuracy.
4. **Single-seed non-determinism is loud** (caveat). vs the backed-up R7 run: hybrid 70→77, expel swung `PRI`(R7, Tray1 0.58)→`NDRE`(0.42). The CTR2-vs-PRI choice swings between seeds; the *mean* ordering (expelbank ≈ reasoningbank > hybrid > expel ≈ llm ≈ cluster, all < FedAvg) is the stable signal. **Multi-seed needed** to confirm whether the hybrid reliably tops the mean and whether reasoningbank reliably tops Tray1.

### Cross-tray RULE matrix (his slide-10 analog, rule version — LIVE, seed 0)

`scripts/run_cross_tray_matrix.py`. Each tray's LOCAL insight set (single-client loop on its
train split) applied to every tray's test split (acc %). Diagonal = in-distribution.

```
 tree-oracle (no-LLM ref)        llm aggregator               expel aggregator
        T1  T3  T4  T5                  T1  T3  T4  T5                T1  T3  T4  T5
 T1     75  15  48  63           T1     72   0  26  43         T1     75  53  61  70
 T3     28  97  61  50           T3     33 100  87  53         T3     33 100  87  53
 T4     47  94  94  83           T4     50  97  84  87         T4     44 100  87  67
 T5     67  79  77  83           T5     39  97  81  77         T5     50  62  64  60
```

**The headline cell — inversion made legible.** `llm`'s Tray1 rule is
**`red_trough_depth ≤ 0.68 → healthy`**: **72% on Tray1, 0% on Tray3.** A rule right at home is
*perfectly wrong* on the opposite pole, because `red_trough_depth`'s class-direction flips
(AUC 0.81 on Tray1 vs 0.05 on Tray3, §6). You can read the rule and see the inversion.

**Why expel is robust, at the rule level.** expel's Tray1 rule is
**`nir_ratio_950_800 > 0.15 → healthy`** → **75% on Tray1 AND 53–70% elsewhere** (no collapse),
because `nir_ratio_950_800` is *consistent*. **Same tray, opposite transfer behavior, decided
purely by feature choice** — a consistent feature (PRI, nir_ratio_*) transfers; an inverting one
(CTR2, red_trough_depth, NDRE) collapses on the opposite pole.

**Universal cell:** every aggregator's Tray3 rule (`CTR2 ≤ 0.7 → healthy`) scores **33% on
Tray1** — the CTR2 inversion, reproduced in every matrix (tree, logistic 11/11, llm, expel).
Caveats: single split; single-tray 8B loops are noisy (some empty rule sets → default-class
rows ≈ 0.5). All 4 aggregator matrices in `00_eda/cross_tray_matrix.json`.

---

## 9. Run Log (append-only chronological index)

| # | what | config | key result | artifact |
|---|---|---|---|---|
| R1 | flat live, 4 agg, pooled grounding | seed0 | expel 0.720 (best) | (superseded) |
| R2 | flat live, 4 agg, **federated** grounding | seed0 | expel 0.681; all < 0.738 | `live_<agg>.json` |
| R3 | flat **multi-seed** (5×4) | seeds0-4 | llm≈expel 0.63–0.65; <0.738 | `multiseed.json` |
| R4 | regime **gated**, 4 agg | seed0 | levels to ~0.58–0.62; expel **−0.10** | `live_<agg>_regime_gated.json` |
| R5 | regime **no-gate**, 4 agg | seed0 | **llm 0.703** (best); expel recovered 0.672 | `live_<agg>_regime.json` |
| R6 | **in-federation** (Arnab protocol), logistic | 10 splits | general 0.83–0.85 ≈ his 0.85; reproduces inversion (T1↔T3 poles) | `scripts/run_arnab_protocol.py` |
| R7 | **in-federation**, our 4 LLM aggregators | seed0 | general 0.70–0.73 (<0.83); expel recovers Tray1 via PRI rule | `00_eda/arnab_aggregators.json` |
| R8 | **cross-tray RULE matrix**, 4 agg + tree | seed0 | inversion legible at rule level: llm Tray1 rule 72→0 on Tray3; expel's consistent-feature rule transfers | `00_eda/cross_tray_matrix.json` |
| R9 | **matrix-clustered regime** (labeled), 4 agg | seed0 | BACKFIRED: expel 0.30, llm 0.48 (< flat). Clustering isolates Tray1 fine, but descriptor mis-routes normal trays INTO it → inverted | `live_<agg>_regime_matrix.json` |
| R10 | **in-federation, 5 agg + FedAvg** (adds ReasoningBank) | seed0 | **reasoningbank best LLM agg (0.78), best Tray1 (0.58) via failure-distilled PRI rule**, beats FedAvg on Tray1 | `arnab_aggregators.json` |
| R11 | **in-federation, +ExpeLBank hybrid** (6th) | seed0 | expelbank best MEAN (0.79) but via CTR2 not PRI → Tray1 0.47; ExpeL's count-curation overrode RB's corrective bias (tension) | `arnab_aggregators.json` |
| R12 | **prompt-opt MATRIX, in-fed** (6 agg × valid targets × opro/token; 20 cells + 6 baselines + FedAvg) | seed0 | aggregator-dependent: **llm token·aggregator 0.702→0.776 (+0.075)** best lever; reasoningbank −0.096, expel −0.02/−0.06 (memory aggregators regress); hybrid inert; "both" dominated by agg-only for llm; none > FedAvg 0.835 | `promptopt_matrix.json` |
| R13 | **prompt-opt MOVERS multiseed** (llm agg-target + reasoningbank client; 3 seeds) | seeds0-2 | R12 seed-0 effects were largely NOISE: llm token·agg **+0.046±0.057** (was +0.075); reasoningbank **−0.02±0.04** (was −0.10 — regression-to-mean off a lucky 0.823 baseline draw; same-seed-0 redraw was +0.027). **Robust finding: llm synth-opt COLLAPSES variance (SD 0.059→0.005), rescuing the failure seed (0.591→0.716)** — insurance, not a higher ceiling. FedAvg 0.836±0.005 unbeaten | `promptopt_movers.json` |
| R14 | **few-shot vs Auto-CoT client prompting, in-fed** (6 agg + FedAvg; few-shot=label-only balanced K=4, CoT=auto-cot vendored, client tokens 128/384) | seed0 | Neither beats baseline on MEAN: **baseline 0.726 > few-shot 0.699 > CoT 0.675**. In-context demos HURT the weak 8B CLIENT (`client_llm_acc` compressed to ~0.55 from 0.38–0.77; cluster/hybrid few-shot + rb CoT collapsed to no-rules→0.591). **CoT column CONFOUNDED — the "think step by step" cue sat AFTER the strict LABEL contract so the 8B emitted NO reasoning (empty REASONING:); superseded by R15.** Few-shot column stands | `arnab_multiseed_fewshot.json`, `arnab_multiseed_cot_confounded.json` |
| R15 | **reasoning-first CoT re-run** (corrects R14 CoT; `build_insight_prompt(cot=True)` emits REASONING before LABEL; client tokens 512; demos now SAVED per cell) | seed0 | Real CoT MEAN **0.697** (was 0.675) ≈ few-shot 0.699 < baseline 0.726 — still no mean win. Distinctive + robust-looking: **reasoning-first CoT reasons its way to the cross-tray-CONSISTENT `PRI` feature in 4/6 aggregators** (llm/expel/reasoningbank/expelbank lead-rule = PRI) → **best inverted-Tray1 (reasoningbank 0.64, expel 0.58 > FedAvg 0.50)**, recovers llm Tray1 0.33→0.61, and **llm 0.799 (+0.023) beats its baseline**. cluster/hybrid still collapse to no-rules (hybrid client-acc rose to 0.75 but rules didn't ground). Single-seed. PENDING: multiseed CoT llm/expel/reasoningbank to confirm PRI-convergence + Tray1 lift | `arnab_multiseed_cot.json` (demos incl.) |
| R16 | **client x aggregator prompting COMBOS** (added `agg_cot`/`agg_fewshot` for hybrid/llm synthesis prompt; derived-consensus few-shot; 4 combos: fs+aggfs, cot+aggcot, fs+aggcot, cot+aggfs), in-fed | seed0, hybrid+llm only | **Combining does NOT beat the best single-sided result** (client-CoT-alone llm=0.799, R15). hybrid collapses to 0.591/no-rules under EVERY non-baseline condition (6/6) — total write-off, aggregator-side prompting doesn't rescue it. For llm: 3/4 combos ≈ reduce to plain client-fewshot (0.684, CTR2 rule) — **agg-side prompt barely matters once client output is fixed**. **cot+aggcot is uniquely harmful** (llm collapses to 0.591/no-rules, worse than either alone) — stacking two reasoning layers over-complicates outputs past the grounding gate. PRI (the Tray1-robust feature) appears in NONE of the 4 combos, only in client-CoT-alone. Verdict: don't pursue combo-stacking; client-side CoT on llm (R15, 0.799) remains the standout | `arnab_multiseed_{fewshot_aggfewshot,cot_aggcot,fewshot_aggcot,cot_aggfewshot}.json` |
| R17 | **CONFORMAL prediction layer** (NEW `tomato_fl/conformal.py` + `scripts/run_conformal.py`; split-conformal → abstention + coverage-collapse concept-shift detector; both bases) | logistic base, 3 seeds, cold-LOTO, α=0.1 | **H1 CONFIRMED (the standout result): conformal coverage COLLAPSES on the concept-inverted held-out Tray1 (~0.29 = 0.24/0.32/0.31 across seeds) vs ~0.90 on normal trays 3/4/5** — a rigorous, label-quantified detector of the inversion the label-free covariate router provably couldn't achieve (finally engages the §6 wall). **H2: k=5 labels from Tray1 already flag it** (coverage ~0.24). **H3: selective acc > hard acc** on normal trays (Tray4 0.91 vs 0.83). Rule/LLM base pending live run. Machinery: 49 tests incl. `test_coverage_collapses_on_inversion`; `RuleSet.predict_scores` (byte-stable), Mondrian, federated-calibrate (approx). PENDING: live rule-base run + multiseed | `conformal_multiseed.json` |
| R18 | **conformal RULE base + in-fed** (llm/reasoningbank/expel/expelbank rule bases + FedAvg-logistic ref; COLD & IN-FED; single seed) | seed0, α=0.1 | **Two OPPOSITE failure modes on inverted Tray1, both made legible by conformal.** (1) **logistic COLLAPSES coverage** — cold Tray1 0.24 vs 0.91 normal, abstain 0.00 = confidently wrong → the SHARP DETECTOR. (2) **the interpretable RULE base ABSTAINS instead** — cold Tray1 coverage held 0.60–0.90 via abstain 0.47–0.86, hard-acc craters 0.21–0.47 = honest "don't know" → the SAFER DEPLOYMENT behavior. In-fed (Tray1 seen): logistic 0.81 (abstain 0.69); reasoningbank 0.78 / expel 0.69 show a real coverage gap vs ~0.92 normal; llm/expelbank fully abstain (coarse vote-margins → degenerate). Cold rules confirm R15/R17: reasoningbank/expelbank pick CONSISTENT PRI, llm/expel pick inverting CTR2/red_trough. Detection = logistic; honest abstention = rule base | `conformal_full.json` |
| R20 | **B-SPLINE functional representation** (NEW `tomato_fl/bspline_features.py` + `TomatoBSplineDomain` + `scripts/run_bspline.py`; lab-standard rep from [[prior-lab-paper-zhou2025]]; cubic B-spline(n_basis) coeffs, spectrum_norm∈{mean,none}; FedAvg-logistic/pooled/tree on raw vs 23-idx vs core-8 vs B-spline; COLD det + IN-FED 3-seed) | n=3 in-fed, α n/a | **B-spline(10) is a clear IN-FED win, a marginal COLD win, and confirms the lab's grid-searched optimum.** (1) **IN-FED unambiguous: B-spline(10) FedAvg ~0.90 (mean 0.897 / none 0.900) vs raw 0.836** — normal trays ~0.93 now match the paper's held-out 0.87–0.93; gap to lab paper CLOSED. (2) **IN-FED Tray1 genuinely RECOVERED 0.546→0.806±0.04 (mean), stable 3 seeds** — when Tray1 is SEEN, the functional coeffs give enough regime-distinguishing curve-shape to fit both inverted-Tray1 and normal-Tray3 at once (raw can't). (3) **COLD held-out Tray1 inversion PERSISTS** — B-spline(10,mean) cold Tray1 0.492 vs 0.882 normal (~0.39 gap), representation-invariant as predicted; but it softens raw's 0.292 (confidently-wrong) to ~chance. (4) **COLD mean is a MARGINAL win**: B-spline(10,mean) 0.784 ≈ core8 0.775 > raw 0.735 (+0.01 over core8, within noise; the `none` variant drops to 0.755 < core8) — mean-norm matters for cold. (5) **n_basis=13 DEGRADES** (in-fed 0.90→0.83, Tray1 recollapses; lower recon err 0.095 yet worse acc) → independently reproduces the paper's grid-searched n_basis=10 optimum via a different pipeline. Adversarial review (7 agents): math/leakage/domain CLEAN (per-sample coeffs, no train/test leak, canonical FedAvg byte-identical); confirmed 2 comparability notes (cold raw anchor 0.735 not 0.738 = Tray2-in-standardization convention; in-fed 0.836 = Arnab protocol not run_conformal's 0.80) — docstrings corrected. 6 new tests, all 55 pass, `TomatoSpectraDomain` byte-unchanged | `bspline_compare.json` |
| R21 | **RANDOM-PARTITION control** (NEW `RandomPartitionDomain` + `scripts/run_random_partition.py`; matched TRAY vs RANDOM (4 class-stratified clients, Zhou et al. homogeneous split), in-fed; top-3 LLM [llm·CoT/expelbank/reasoningbank] + FedAvg raw & B-spline ref) | n=3, matched | **Prediction WRONG for the rule methods — and the result is sharper for it. Clean structure-vs-expressiveness decomposition.** (1) **DENSE model recovers as hypothesized: FedAvg-raw tray 0.836→random 0.907 (+0.071)** — the tray structure WAS its drag; B-spline already near ceiling (0.897→0.912). (2) **The 3 LLM RULE methods do NOT recover — flat-to-negative** (llm·CoT +0.014, expelbank −0.035, reasoningbank −0.035). Their gap to FedAvg is **NOT** tray structure but **rule EXPRESSIVENESS**: they sit 0.17–0.21 below the dense IID ceiling (0.907) even under random partitioning. (3) **REFRAME: the Tray1 catastrophe is a DENSE/raw-model phenomenon.** Tray-arm Tray1 drag: FedAvg-raw 0.546 vs 0.933 normal (−0.39) but the rule methods are ~Tray1-robust already (llm·CoT 0.731≈0.723; expelbank 0.713 vs 0.772; reasoningbank 0.685 vs 0.751) — they key on scale-invariant PRI-type features so the inversion barely dents them; nothing to recover. (4) **Random-mixing SLIGHTLY HURTS rule synthesis** (opposite of the dense model): coherent per-client (tray) data lets the client LLM synthesize clean rules; shuffling inverted samples into every client muddies each local signal. Caveat n=3; the −0.035 drops are within SD, but the FedAvg-recovers-(+0.071)/rules-don't contrast is unambiguous. Tray arm reproduces logged in-fed (llm·CoT s1=0.801≈R15 0.799). FedAvg arm is API-free; monitor shows time-weighted % | `random_partition_control.json` |
| R22 | **DENSE CEILING: NN + FedProx/FedOpt** (NEW `tomato_fl/federated_nn.py` iterative weight-based FL trainer — torch Logistic + paper MLP [2 hidden + LayerNorm + dropout + softmax/CE]; FedAvg/FedProx/FedOpt/FedAdam; `scripts/run_paper_baselines.py`; model×strategy×{raw,B-spline10}×{tray,random}×{cold,in-fed}×3 seeds = 192 cells; 7 tests, 64 green) | n=3, all 4 protocols×partitions | **Dense ceiling exists (~0.93) but only survives the ABSENCE of concept shift; capacity BACKFIRES against it. Adversarially verified (claims confirmed per-seed).** (1) **Paper REPRODUCED:** MLP+B-spline(10) RANDOM = 0.926 in-fed / 0.937 cold (best anywhere) ≈ Zhou et al. ~0.93; FedProx≈FedAvg≈FedOpt>FedAdam (their ranking). (2) **HEADLINE — NN capacity does NOT rescue the inverted Tray1, it makes it WORSE:** on cold-LOTO TRAY, MLP is the worst model — raw Tray1 craters to **0.217** (< one-shot logistic 0.29; anti-correlated), bspline Tray1 0.572; general 0.663(raw)/0.813(bspline) < logistic 0.818/0.853. Holds every seed. The concept-shift wall is model-INDEPENDENT; more capacity overfits the training-tray map and inverts harder on the held-out tray. Fancier aggregation also hurts under shift (mlp/bspline/tray/cold: FedAvg 0.813 > FedOpt 0.778 > FedAdam 0.746). (3) **Iterative FedAvg >> our OLD one-shot (re-anchors the logistic ceiling):** iterative logistic tray in-fed 0.919 (vs one-shot 0.836), cold tray 0.818raw/0.853bspline (vs 0.738); in-fed tray≈random (Δ~0). CAVEAT: partly a feature story — one-shot B-spline already hit ~0.897 in-fed (R20); iteration closes the raw-vs-bspline in-fed gap (both ~0.92). (4) **B-spline(10) is the NN's key regularizer on hard transfer** (mlp cold tray 0.663→0.813; Tray1 0.217→0.572). Verdict: NN is the ceiling ONLY on IID/random; interpretable-tier logistic is MORE robust to real cross-tray shift | `paper_baselines.json` |
| R23 | **PARAMETER-SPACE HYBRID (PSH)** (NEW `tomato_fl/hybrid_coefficients.py` + `hybrid_ensemble.py` + `scripts/run_hybrid.py`; clients share LOGISTIC COEFFICIENTS → coefficient-sign inversion detector + LLM coef-analysis → routed ensemble [consensus-excl-inverted / per-client personalization / transfer-safe rules] + conformal; tray & random, in-fed & cold-LOTO, 3 seeds; 6 tests, 70 green) | n=3 + LLM ablation | **The hybrid wins in-fed by RECOVERING Tray1 from parameters, and is honestly safe cold. Core mechanism VALIDATED: the concept inversion is detectable from per-client logistic coefficients alone.** (1) **Detector:** magnitude-weighted coefficient-sign disagreement flags Tray1 (score 0.575 vs ~0.03 others; correctly IDs the flipped features CTR2/red_trough_depth) — no labels, no raw data; this is the label-free-AT-THE-SERVER detection the covariate descriptor (§6) provably couldn't do. (2) **IN-FED (tray): hybrid 0.871 > FedAvg-all 0.838 > consensus 0.785 > rules 0.732**, and it RECOVERS **Tray1 0.481→0.824** by routing Tray1's own points to Tray1's own (inverted) local model. IN-FED (random): correctly NULL — no inverter flagged → hybrid = dense = 0.824. (3) **COLD held-Tray1: label-free stays ~chance (safe-rules 0.508 / dense 0.542)** — the undetectable-inversion limit HOLDS (held out, you've never seen an inverter, so can't exclude CTR2); **few-label (k=10) RECOVERS Tray1 to 0.785** (local logistic's coefficient signs reveal the inversion → routes local, 3/3 seeds). Normal cold trays: dense ~0.92. (4) **LLM ablation (honest):** the aggregator LLM reading the coefficient table also flags Tray1 (detection agreement **3/3 seeds**), but its transfer-safe feature list over-includes the inverting CTR2 — so LLM = detection + interpretable narrative, deterministic AUC-sign = more reliable feature selection. (5) **Fully interpretable:** detector names the flipped features, transfer-safe rules are discrete if-then (PRI/nir_ratio), coefficients readable, every prediction's route traceable | `hybrid_psh.json`, `hybrid_psh_llm.json` |
| R24 | **UNIFIED BENCHMARK** (NEW `scripts/run_unified_benchmark.py`; ALL 8 methods under ONE fixed protocol — 80/20 folds + carved conformal cal, identical for every method; 2×2 grid = {tray,random}×{train-on-all,hold-out} = our in-fed/cold-LOTO + Zhou in-sample/generalization; NN+FedProx & iterative/one-shot FedAvg-logistic & pooled-central [dense, B-spline10] + reasoningbank/CoT/expelbank [LLM rules, core] + PSH hybrid; all conformal-wrapped) | n=3, 96 cells | **The single apples-to-apples table. Partition dominates everything; the prior paper's ~0.93 is an in-distribution number.** GENERAL ACC (tray infed / tray cold / random insample / random gen): nn_fedprox 0.885/0.811/**0.927/0.932**; logistic_fedavg 0.901/0.816/0.910/0.919; pooled-central(illegal) 0.914/0.865/0.903/0.932; **psh 0.902**/0.695/0.816/0.643; LLM rules ~0.72/0.62/0.71/0.72 (reasoningbank/CoT/expelbank). (1) **Every method scores ~0.90–0.93 on RANDOM (reproducing Zhou) and drops on TRAY** — quantifies exactly how much homogeneous partitioning inflated the prior numbers. (2) **In-fed Tray1 recovery: logistic & PSH tie at 0.861** (best realizable) > nn 0.792 > LLM rules 0.47–0.64. (3) **Cold Tray1 wall: all realizable mediocre** (logistic 0.658 best, nn 0.522, psh 0.506, LLM 0.29–0.38; pooled 0.772 illegal) — but **PSH few-label k=10 recovers to 0.724**. (4) **LLM rule aggregators cap ~0.72** under the fair protocol (expressiveness, confirms R21). (5) **Conformal two-failure-mode story reproduced:** on cold held-Tray1 the prob base (logistic/nn) COLLAPSES coverage (0.48 vs 0.88 normal, abstain 0.05 = confidently-wrong DETECTOR); the safe base (psh/reasoningbank) HOLDS coverage via heavy abstention (0.79–0.97 = safe abstainer). Note: PSH on core indices (interpretable) vs dense on B-spline — its random/cold weakness is partly representation. Fixed the R23 fold confound (all methods now train on the same 80% fit) | `unified_benchmark.json` |
| R25 | **RULE VERIFICATION** (NEW `tomato_fl/rule_verification.py` + `scripts/run_rule_verification.py`; generator→verifier: reasoningbank PROPOSES rules, per-client logistic COEFFICIENTS verify transfer-safety [sign-consistency + direction] → dual gate; COLD uses transfer_safe only, IN-FED uses accuracy+consistent; 5 tests, 78 green) | n=3, live | **The user's idea works — coefficient-verification improves cold transfer to the inverted tray, at the expected transfer-safety cost.** COLD held-Tray1 **0.356→0.492** (+0.14, dropping inverting rules); but normal-tray/general dips (in-fed 0.766→0.711, cold 0.672→0.644) because the inverting-but-accurate rules helped the majority. Per-rule verdict report (SAFE/INFED/REJECT) is the interpretable output — CTR2/NDRE→infed_only, PRI/nir_ratio→transfer_safe, direction-wrong→rejected. HONEST LIMIT: in strict cold-LOTO the verifier can't catch Tray1's OWN inverters (CTR2 looks consistent among the seen normal trays) — the undetectable-cold limit again; verification helps most when the inverter is in training (in-fed) or dropped rules are broadly bad. ALSO R25: added SHOW-YOUR-WORK client prompt (`show_work`: feature formulas + a worked CTR2 calc + a CALCULATION-block contract) to lift LLM-aggregator client reasoning; baseline byte-unchanged | `rule_verification.json` |
| R19 | **conformal MULTISEED validation** (R17+R18 across 3 seeds; llm/reasoningbank/expel/expelbank rule bases + FedAvg-logistic; COLD & IN-FED; α=0.1) | seeds 0-2, n=3 | **Every headline survives the noise.** **H1 (logistic detector) rock-solid: cold Tray1 coverage 0.29±0.03 vs 0.90±0.06 / 0.93±0.01 / 0.88±0.03 on trays 3/4/5** — a 0.60-wide collapse, tight SD, unmistakable. **H2 confirmed: k=5 Tray1 labels flag it every seed** (logistic 0.24±0.02 vs 0.81–0.92 normal; rule bases 0.68–0.80 vs ~1.00 normal). **The two-failure-mode split is stable**: logistic barely abstains on cold Tray1 (0.02±0.03 = confidently wrong → detector), while rule bases abstain heavily (0.58–0.69 → honest "don't know", the safe deployment). **PRI-vs-inverter rule split reproduces**: reasoningbank/expelbank cold-Tray1 rules pick CONSISTENT PRI (best selective-acc 0.41–0.44 among rule bases), llm/expel pick inverting CTR2/red_trough. In-fed: llm/expelbank rule bases fully degenerate (abstain 1.00±0.00, coarse vote-margins); reasoningbank/expel keep a real Tray1 coverage gap (0.92/0.87 vs 0.97–0.98). **FedAvg-logistic is the detector; rule base is the safe abstainer — both validated at n=3.** | `conformal_full.json` |
| R26 | **SDAAP CENTRAL-SERVER BOOTSTRAP** (NEW `tomato_fl/sdaap/` [corpus·retrieval·rag·index_bridge·bootstrap] + `domain.SDAAPDomain` + `insight_prompt.worked_example`/`extra_meanings` + `RoundConfig.sdaap_bootstrap`; `scripts/{fetch_sdaap,run_sdaap_bootstrap}.py`, `run_showwork_eval --methods sdaap`; vendors the REAL 4461-paper SDAAP DB, reproduces their TF-IDF retrieval, runs LLM1[llama-3.1-8b]/LLM2[gpt-oss-120b] via NaviGator — their LoRA weights are UNRELEASED; user decisions: NaviGator LLMs / COMPUTE new indices from raw spectra / GATE via cross-tray consistency; 25 new tests→103 green; adversarial-review Workflow found+fixed 12 bugs) | seed0, live | **The literature bootstrap runs end-to-end AND reproduces the cold wall through a new lens.** gpt-oss recommends NDVI/RENDVI/BGR/GRR/mRSR/TCARI → bridge maps NDVI→existing, COMPUTES RENDVI/BGR/GRR/mRSR as new indices from raw spectra (own wavelengths), rejects TCARI's compound formula→chlorophyll family, drops SWIR. **(1) IN-FED (Tray1 SEEN): gate excludes the inverters → survivors [nir_ratio_930_860, nir_ratio_950_800, WBI]; recovers Tray1 0.708 (general 0.626)** — real but BELOW the hand-picked-PRI anchor (~0.766): the literature-chosen basis is weaker. **(2) COLD (Tray1 HELD OUT): the gate — seeing only normal trays 3/4/5 — CANNOT know CTR2/NDVI/NDRE/RENDVI invert on the unseen Tray1, so it ADMITS them (survivor set balloons to 10 incl. the inverters) → cold-Tray1 COLLAPSES to 0.208 (mean 0.525)** — cleanly reproduces the undetectable-label-free-cold wall (R25/§6) through the SDAAP lens; normal held trays fine (0.57–0.68). **(3) New literature index GRR (R573/R696, NOT in our 23) is computed + passes the gate on 3/4 cold folds** — compute-new-indices + gate genuinely discovers & validates a fresh transfer-safe index. HONEST: reproduces their METHOD with weaker LLMs (not their fine-tuned weights); gpt-oss needed 4096 tok (1024 silently fell back to mock — provenance now records `synthesis_fallback`); technique→index bridge is a heuristic lexicon | `sdaap_rag.json`, `sdaap_bootstrap.json`, `showwork_sdaap.json` |
| R27 | **PARSE FIX + MULTISEED A/B** (fixed `insight_prompt.parse_classification` → MAJORITY vote over all `LABEL:` lines, and `parse_explanation` → union of ALL `RULES:` blocks; the show_work client emits one `CALCULATION/LABEL/RULES` block PER feature, so the old "last-block wins" silently discarded most anchor votes AND all-but-last rule. + `RoundConfig.capture_prompts` prompt/response sidecar; NEW `scripts/run_ab_multiseed.py`; 3 new parse tests, 106 green; fix verified on the exact failed responses: Tray3-diseased flips WRONG→OK) | 3 seeds, live | **The parse fix substantially RAISED the hand-picked-PRI (static) numbers and FLIPPED the SDAAP A/B verdict.** vs the old buggy single-seed static: llm_showwork in-fed 0.707→**0.812±0.027**, cold 0.575→**0.749±0.077**; rb_showwork in-fed 0.582→**0.786±0.033**, cold 0.631→**0.692±0.066** (last-anchor-wins was throwing away the PRI vote). **A/B — static-PRI vs SDAAP-gated CoT, BOTH with the fixed parser: static WINS both protocols on both methods** — llm in-fed 0.812 vs sdaap 0.676 / cold 0.749 vs 0.520; rb in-fed 0.786 vs 0.663 / cold 0.692 vs 0.525. **Why SDAAP loses: the transfer gate OVER-RESTRICTS** — it keeps only 2–3 cross-tray-consistent NIR-ratio anchors that hold in-fed Tray1 (sdaap T1 0.65–0.67 ≈ static T1 0.68–0.69) but separate the NORMAL trays poorly (sdaap Tray4 0.61–0.68 vs static Tray4 0.92–0.94), dragging general acc down; the richer 8-feature static basis lets the client discriminate the 3 normal trays AND anchor on PRI. Cold-Tray1: static ~0.55 (high var 0.74/0.68/0.23, even partially recovers) vs sdaap collapse ~0.26 (gate admits inverters when Tray1 held out). **Lesson: hard-restricting clients to gated survivors trades away normal-tray accuracy and NET LOSES (3/4 trays are normal); the fix to try is SOFT-anchoring — show all features, CoT-anchor on survivors.** R26's single-seed read (SDAAP competitive in-fed) did NOT survive the fix + multiseed | `sdaap_ab_multiseed.json` |
| R28 | **ZHOU RANDOM-PARTITION of static-PRI show_work** (`scripts/run_zhou_showwork.py`; `RandomPartitionDomain` + `eval_method`; static-PRI llm_showwork/rb_showwork, 3 seeds, Zhou's two protocols on the homogeneous partition — in-sample [random 80/20 = our in-fed] + generalization [leave-one-random-client-out = our cold-LOTO]) | 3 seeds, live | **Removing the concept-inverted client (random partition) ERASES the cold-transfer cliff AND its seed variance — isolating Tray1 as the ENTIRE source of the hard-transfer problem.** RANDOM: llm in-sample 0.764±0.013 / generalization 0.807±0.005; rb in-sample 0.788±0.021 / generalization 0.793±0.004. vs TRAY (R27, same methods): llm in-fed 0.812±0.027 / cold 0.749±**0.077**; rb in-fed 0.786±0.033 / cold 0.692±**0.066**. (1) **Generalization JUMPS and variance COLLAPSES ~15×** on random (llm cold 0.749±0.077 → gen 0.807±0.005; rb 0.692±0.066 → 0.793±0.004): no inverted held-out client, so held-out-client transfer is uniformly easy + stable — the tray-cold difficulty AND its seed spread were ENTIRELY the Tray1 inversion. (2) **In-sample does NOT beat tray in-fed** (llm 0.764 < 0.812; rb 0.788 ≈ 0.786) — random-mixing slightly hurts rule synthesis (coherent per-client data helps the client form clean rules), reproducing R21: the rule methods' gap is EXPRESSIVENESS not tray structure (unlike dense FedAvg, which recovered +0.071 on random). (3) On random both protocols sit ~0.76–0.81, tight — the best rule method (show_work + fixed parser + PRI anchor) clears the earlier ~0.72 LLM-rule cap (R24) but stays below Zhou's dense ~0.93. | `zhou_showwork.json` |
| R29 | **NO-FEATURES PLACEBO** (`RoundConfig.mask_features` + `run_showwork_eval --methods llm_nofeat`; the client prompt keeps the reasoning/CALCULATION/LABEL/RULES contract but strips ALL feature info — no leaf values, no feature menu, no worked example; 3 seeds; flag defaults OFF, 106 tests green, all R27/R28 methods byte-identical) | 3 seeds, live | **Placebo confirms the features are load-bearing and the LLM is NOT gaming the prompt.** Given no features the client HALLUCINATES a generic leaf ("Chlorophyll content=0.8", "Leaf color=green", "lesions=2", "Leaf size=10cm" — all invented, none in our 23-feature bank) and always answers "healthy"; its rules cite non-existent features → ALL rejected by the hallucination whitelist → empty ruleset → majority-class default. Result IDENTICAL across seeds: **in-fed 0.582 / cold 0.587, Tray1 0.500, 0 rules** — vs WITH features (R27) 0.812 / 0.749. Stripping features drops the method −0.23 to the majority floor: the ~0.81 accuracy is GENUINE spectral signal, not prompt-echo, and the whitelist degrades garbage-in gracefully to the trivial baseline. A validity check, not a viable method. | `nofeat_s{0,1,2}.json`, `nofeat_s0.json.prompts.json` |
| R30 | **MODULAR FEATURE-SOURCE A/B** (NEW `domain.FeatureSourceDomain` {indices|bspline|both}; `bspline_features.bspline_coef_meanings`/`bspline_peak_wavelengths` [anchor each abstract coeff to the nm its basis peaks at]; `RoundConfig.restrict_whitelist` + server-side `_restrict_candidates` subset gate; `scripts/run_featsrc_multiseed.py` + `run_showwork_eval --feat-src`; **user decision: the "12 B-spline points" = RAW lstsq coefficients** `bspline_c0..c11`, n_basis=12, NOT sampled reflectance; full matrix always 23 indices ⧺ 12 coeffs, only the SHOWN subset changes; 7 new tests → **113 green**; adversarial-review Workflow [12 agents] found+fixed **2 bugs** + 1 consistency) | 3 seeds, live (18 cells) | **DECISIVE NEGATIVE: the LLM-RULE path CANNOT exploit raw B-spline coefficients — the dense model's B-spline win does NOT transfer, and `indices` (static-PRI) stays best.** **llm_showwork:** `indices` in-fed **0.793±0.029** (T1 0.681) / cold **0.771±0.042** (T1 0.639); `bspline` in-fed 0.582±0.000 / cold 0.587±0.000 — **0 rules EVERY seed → majority-class floor** (given only abstract coeffs the LLM produced nothing groundable; the seed-invariant floor is the default classifier, not a mock fallback — rb varies, so calls were live); `both` in-fed **0.793±0.029 — byte-identical to `indices`, same `PRI>-0.005` rule, ZERO coeff rules cited across all seeds** (rule counts [1,2,2]=[1,2,2]) → the LLM IGNORES the 12 coeffs whenever named indices are present; cold 0.746±0.048 (T1 **0.508**) < indices → adding coeffs HURTS cold (Tray1 0.639→0.508). **rb_showwork:** `indices` 0.786±0.033 / cold 0.751±0.037 (T1 0.581); `bspline` in-fed 0.634±0.041 (T1 0.306) / cold 0.562±0.035 (rb coaxed ONE coeff rule `bspline_c2<=-0.15` on 2/3 seeds, but it's WRONG on Tray1); `both` in-fed 0.805±0.033 (marginal +0.02 over indices via perturbed index-rule selection, still **0 coeff rules**) but cold **0.684±0.022** (T1 0.383) ≪ indices 0.751 (T1 0.581). **The ONLY coeff-citing rules in the whole grid are rb|bspline (2/3 seeds); every arm with indices available cites ZERO of the 12 coeffs.** Confirms [[tomato-fl-r21-decomposition]]: B-spline lifts the DENSE linear model ([[todo-bspline-features]] R20 in-fed Tray1 0.55→0.81, coeffs used as linear features) but is inert-to-harmful for the LLM-rule path — the LLM needs physically-NAMED features to form discrete thresholds; abstract functional weights it either drops (`both`) or can't rule on (`bspline`). PRI remains the only usable handle. **Review-fixed** en route: a server-side `_restrict_candidates` subset gate (aggregator had whitelisted synth rules against the full 35-name list → unshown-feature leak) + the `--feat-src`/`sdaap` guard | `featsrc_ab_multiseed.json`, `featsrc_run.log` |
| R31 | **FEDERATED RULEFIT** (NEW `tomato_fl/rulefit.py` + `scripts/run_rulefit.py`; LLM/tree proposes named rules then a sparse federated **L1 over rule ACTIVATIONS** [RuleFit] learns weights, reusing PSH `consensus_coefficients` + `conformal`; confusion+conformal per cell; 9 new tests, **123 green**) | random partition, 3 seeds, 0-API arms | **Breaks the LLM-rule ~0.81 ceiling, but the win is REPRESENTATION-LINEARITY, not the LLM.** (1) **The RuleFit HEAD works:** federated L1 over rule activations closes the expressiveness gap to the SAME-feature ceiling. `rulefit_treeonly` (index rules, NO LLM) in-sample **0.795±0.013** / generalization **0.832±0.003**, matching dense-core 0.816/0.849 and beating the LLM-vote baseline ([[tomato-fl-featsrc-ab]] R28 0.764/0.807) on generalization. (2) **On named indices even DENSE caps ~0.85** (all-23 no better: dense 0.806/0.847). The ~0.93 signal is LINEAR in the B-spline curve-shape coeffs: dense-bspline **0.910/0.926** (reproduces [[tomato-fl-r22-dense-ceiling]]), but bspline RULES cap **0.809/0.819** since discretizing a linear signal destroys it. (3) **Classical RuleFit (B-spline LINEAR terms + interpretable named RULES) BREAKS 90: `rulefit_linear` generalization 0.917±0.005, in-sample 0.889±0.021 (0.931 with 80/20 train)** — sparse functional-linear + a weighted named-rule overlay (`readout()`), still interpretable. **HONEST:** accuracy is the linear B-spline core (~0.91 alone); named rules add ~+0.01, and those rules are index stumps a tree makes as well as the LLM, so the LLM is a ~1-pt interpretable overlay, not the engine. **VERDICT: the pure LLM-rule ceiling is genuinely ~0.85 (the >0.90 signal is a linear/functional structure rules cannot hold); >0.90 needs the B-spline linear representation, not a better LLM.** | `rulefit_random.json`, `rulefit_random_bspline.json`, `rulefit_random_all23.json` |
| R32 | **MILK COMPOSITION DIFFICULTY GRADIENT** (generalization track — [[tomato-fl-milk-generalization]]; NEW `scripts/run_milk_gradient.py` + `MilkNIRDomain(target=…, target_thresh=…)` configurable compound target, mastitis default byte-unchanged; federated fedavg_logistic/rulefit/nn_fedprox over B-spline(10); binary MEDIAN split of each milk compound + SCC>200 mastitis anchor; in-fed 3-seed + cross-week LOTO; confusion per cell) | SET weeks, n=1224, 8 clients, 0-API | **Our own federated stack recovers the textbook NIR-predictability ordering — proving the mastitis ~0.65 ceiling is the SIGNAL, not the method.** Cross-week AUC: **Fat 0.958 (nn 0.986) ≫ Protein 0.774 > Lactose 0.699 ≫ Urea 0.45–0.50 ≈ SCC 0.57–0.68**. (1) **Capacity pays off ONLY where signal exists:** nn lifts Fat to 0.986 but Urea in-fed 0.599 → cross-week 0.505 (fits in-fold noise) — the mastitis lesson generalized: capacity can't manufacture absent signal. (2) **rulefit ≈ logistic except on SCC** (0.68 vs 0.62) — tree rules scrape marginal SCC signal a linear readout misses. (3) **The mastitis recall floor is partly IMBALANCE, not just signal:** SCC-median (balanced) recall ~0.6 vs SCC>200 (20% pos) recall ~0 at the SAME AUC ~0.68. (4) **Urea inverts cross-week (<chance 0.45)** = genuine no-NIR-signal + calibration drift. Reframes the milk arc: mastitis is the noise-floor ANCHOR of a gradient whose top end (fat) our pipeline nails — the failure and the success are one experiment. PENDING (Layer 2): show_work interpretability per compound (does the LLM cite the physically-correct band? fat→CH 1210 / protein→NH 1500 / lactose→OH 1060), needs label-vocabulary generalization off `healthy/diseased`. | `milk_gradient.json`, `milk_gradient.log` |
| R33 | **MILK MASTITIS show_work SUBSET SWEEP** ([[tomato-fl-milk-generalization]]; `run_milk_showwork.py` rb_showwork/llm_showwork × {core4,core8,core12,all15} named-feature menus × 3 seeds; attach_ranges ON; SET-week clients, cross-week LOTO) | 24 cells, live | **The mastitis signal is too thin for a groundable rule regardless of menu size — and FEWER features help.** Cross-week recall (mastitis 20% pos; acc~0.80 = all-healthy floor): **llm_showwork floors to recall 0 on ALL four subsets** (plain aggregator never grounds a rule); **rb_showwork grounds only marginal rules on the SMALL menus** (core4 rec 0.015 **prec 0.58**; core8 rec 0.012 prec 0.28) and MORE features monotonically HURT (core12 rec 0.0; all15 rec 0.001 prec 0.07). Best = rb·core4 (fewest, mastitis-focused bands → cleanest tiny rule). Ties R32: SCC AUC ~0.6 leaves no room for a discrete threshold; attach_ranges makes thresholds in-scale but can't create signal. | `milk_showwork_sweep.json`, `.prompts.json` |
| R34 | **rulefit_linear ON MILK** ([[tomato-fl-milk-generalization]]; NEW `scripts/run_milk_rulefit_linear.py` = the tomato R31 headline config — [standardized B-spline LINEAR terms ⧺ tree+grid rules over the 15 NAMED milk bands] → federated L1 — ported to milk via `run_rulefit.make_predictor` verbatim; scored on AUC+F1 since acc=0.80 floor; 3 seeds, in-fed + cross-week; readout = weighted named rules) | mastitis + Fat, 0-API | **rulefit_linear is the NEW best interpretable mastitis classifier (cross F1 0.266) — still at the ~0.68 AUC wall — and the Fat sanity check proves the method unlocks signal when it exists.** MASTITIS (SCC>200, 20% pos): rulefit_linear cross **AUC 0.673 / F1 0.266 / rec 0.187 / prec 0.467** — nearly DOUBLES the plain milk `rulefit`'s F1 (0.159, opaque B-spline rules) purely by switching to NAMED-band rules (R30/R31: the rule path needs physical features); rulefit_treeonly (named-rules-only) F1 0.257; **both DENSE models collapse to F1 ~0.04** (rec ~0.02 = all-healthy floor, like the NN) → the rule activations buy the recall on the imbalanced thin signal, the B-spline linear backbone only adds ranking (AUC 0.635→0.673). FAT sanity (balanced 50%): rulefit_linear cross **AUC 0.956 / F1 0.883** = matches dense_bspline (0.959/0.887) → rides the linear backbone to the fat ceiling. **Same method: fat F1 0.88 vs mastitis F1 0.27 ⇒ the mastitis wall is the DATA.** Asymmetry: named rules ADD recall when the linear model collapses (imbalanced mastitis 0.04→0.27) but are interpretability-only overlay when the linear backbone is strong (balanced fat, dense 0.887 ≈ rulefit_linear 0.883) — mirrors tomato R31 "rules ≈ 1-pt overlay". Readout is SEMANTIC (anchors on mastitis_water_1440, fat/protein/water bands), unlike plain rulefit's opaque bspline_cN rules. | `milk_rulefit_linear.json`, `milk_rulefit_linear_fat.json` |
| R35 | **MILK COMPOSITION INTERPRETABILITY (Layer 2 of R32)** (NEW `scripts/run_milk_gradient_showwork.py` + client-side label-vocabulary generalization: `insight_prompt.build_insight_prompt/parse_classification/parse_explanation` gained `labels=(cls0,cls1)` + `domain.client_labels()` hook, default healthy/diseased → tomato byte-identical [123 tests green]; composition uses natural low_x/high_x so the 8B reasons about the COMPOUND not "disease"; neutral placeholder worked example; attach_ranges medians reworded to the labels) | rb_showwork+llm_showwork × Fat/Prot/Lact × 3 seeds, live | **Handed a NEUTRAL 8-band menu with no hint, the federated show_work LLM cites the physically-correct absorption band the MAJORITY of the time, never an implausible one, and reliability tracks the signal gradient.** Correct-band rate: **Protein 6/6 (both aggregators always cite a protein N-H band) · Fat 4/6 · Lactose 1/6 → 11/18 overall.** (1) **Zero nonsensical citations:** all 7 misses are either an ADJACENT compositionally-correlated band (Fat→protein_nh_1500, co-varies) or NO citation (Lactose floors to 0 rules) — honest failure (emits no rule, not a wrong one). (2) **Lactose (weakest, gradient AUC 0.73) is where grounding breaks** — mostly floors to acc ~0.51 (chance); the real-but-diffuse signal won't discretize into a groundable threshold rule (R31/R33 lesson again); when rb DOES fire on lactose (1/3) it's the correct O-H 1060. (3) **rb ≳ llm on band precision** (rb protein_nh_1500 ×3 clean, grounds lactose 1/3; llm co-cites fat with protein, floors lactose 0/3). (4) In-fed accuracy reproduces the R32 gradient in the show_work path: fat 0.82 > protein 0.69 > lactose 0.52. The interpretable rules are physically grounded, not just accurate — the demonstration the mastitis floor never permitted. | `milk_gradient_showwork.json`, `.prompts.json` |
| R36 | **MILK MASTITIS COLD-LOTO — 5 methods × 2 partitions** (NEW `scripts/run_milk_cold_loto.py`; leave-one-client-out = train-others / predict-held / pool; fedavg_logistic + centralized_logistic [pooled, non-fed] + nn_fedprox over B-spline(10), rulefit_linear [B-spline lin + named rules], rb_showwork·core4 [LLM]; by-week SET=8 & by-cow Cow_ID=5; 3 seeds classical / 1 seed rb; AUC+F1+recall+precision) | mastitis, both partitions, live | **RuleFit-linear is the F1 leader under cold-LOTO in BOTH partitions; cow-generalization is harder than week; centralized > FedAvg modestly; the ~0.65 AUC wall is partition-invariant.** WEEK F1: RuleFit-linear **0.266** (rec 0.19/prec 0.47) > centralized 0.118 > nn 0.074 > fedavg 0.035 > rb 0.008; AUC nn 0.693 ≳ centralized 0.683 ≳ rulefit 0.673 > fedavg 0.660. COW F1: RuleFit-linear **0.190** > nn 0.153 > centralized 0.085 > rb 0.068 > fedavg 0.022; AUC ~0.62-0.64 all. (1) **RuleFit-linear robustly best F1** (interpretable, catches most cases both partitions). (2) **COW HARDER than WEEK** — every method's AUC drops ~0.66→0.63 (cross-cow COVARIATE shift; weeks homogeneous [all cows each week], individual cows aren't) = milk analogue of tomato's tray partition, but covariate NOT concept shift (modest degradation, NO catastrophic Tray1-style inversion). (3) **Centralized (pooled) > FedAvg (one-shot avg)** modestly, larger on F1 (operating point) than AUC (ranking) = small federation penalty. (4) **AUC↔F1 reorder persists** (nn top week AUC 0.693 but RuleFit 3.6× its F1). (5) **rb_showwork (LLM) weakest on F1 cold** — grounds ~1 marginal rule (protein_nh_1500>1.55) that barely fires cold (week F1 0.008); better on cow (prec 0.53); single-seed noisy; the discrete rule doesn't transfer to unseen clients. Signal ceiling ~0.62-0.69 AUC holds cold on both partitions. | `milk_cold_loto_SET.json`, `milk_cold_loto_Cow_ID.json` |
| R37 | **VALIDATION-TUNED DECISION THRESHOLD** (fix from the rulefit_linear error analysis: the default argmax@0.5 is miscalibrated for 20%-prevalence mastitis → most true positives fall below 0.5 → recall floor. `run_milk_cold_loto.py --tune-threshold`: per cold-LOTO fold, pick the F1-max threshold on a VALIDATION slice = the held-back 20% of each TRAINING client [`_sss(...)[1]`, never used to fit], apply to the held-out client; runtime asserts fit/val/test index sets mutually disjoint) | mastitis, week partition, seed 0 | **The AUC↔F1 divergence across R36 was a CALIBRATION ARTIFACT — properly thresholded, the 4 probabilistic methods CONVERGE (F1≈0.35-0.39) and the F1 ranking tracks AUC; rulefit_linear's apparent lead evaporates.** @0.5 → tuned F1: **nn_fedprox 0.000→0.392 (+0.39, biggest — was all-healthy, AUC 0.69 ranks, thr~0.21 unlocks rec 0.62)**, fedavg 0.023→0.348 (+0.33), centralized 0.101→0.383 (+0.28), **rulefit_linear 0.303→0.371 (+0.07, SMALLEST — already least-conservative, little free recall)**. All tuned thresholds ~0.21-0.26 (confirms 0.5 badly miscalibrated for the imbalance). (1) **HONEST CORRECTION to R36:** "rulefit_linear is the best mastitis method" was a 0.5-threshold artifact — it self-calibrated to a better operating point, NOT better discrimination; calibrate the others and all 4 TIE ~F1 0.37, tracking shared AUC ~0.66-0.69. (2) Tuning cashes in EXISTING ranking (recall↑ at precision↓ ~0.29-0.33), creates NO new discrimination — converges to F1~0.39 not higher because the ~0.68 AUC signal ceiling still binds. (3) LEAKAGE-CLEAN: threshold selected on training-client validation only, asserted disjoint from test. CAVEAT single seed (pattern robust, exact numbers noisy). Applies to all probabilistic methods (not rb_showwork = hard rules). **COW partition replicates:** same collapse-rescue (fedavg +0.316, centralized +0.282), converge tuned F1 0.31-0.37 (slightly below week's 0.35-0.39 = cow is the harder partition); leader FLIPS (nn tops week 0.392, rulefit tops cow 0.372, spread ~0.06 = within-noise tie); **nn is partition-UNSTABLE** (fully collapses @0.5 on week [F1 0], doesn't on cow [F1 0.251, tuned thr~0.39≈default]) while **rulefit_linear is the most CONSISTENT** (decent both operating points both partitions, never catastrophically collapses) — a fairer read of its earlier "lead": most reliably-calibrated + interpretable, not best discriminator. | `milk_cold_loto_tuned_SET.json`, `milk_cold_loto_tuned_Cow_ID.json` |
| R38 | **LLM-PROPOSED COMPOSITE INDICES → RuleFit** (NEW `tomato_fl/milk_index_proposer.py` — gpt-oss proposes ratio/ND/continuum-depth composites from literature + show_work OBSERVATION → the dormant `milk_features.from_bank` → new columns; `MilkNIRDomain.extra_specs` hook; `scripts/run_milk_index_rulefit.py`; `run_rulefit.py` gained `--domain {sdaap,tomato}` factory + per-fold cross-tray TRANSFER GATE [`anchors.consistent_features`, train-trays only, leakage-clean]; `tests/test_milk_index_rulefit.py` 6 tests → **129 green**. Thesis: "the LLM picks the composite AXES a decision tree can't synthesize [`Ra/Rb`, `(Ra-Rb)/(Ra+Rb)`, 3-band continuum-depth]; RuleFit fits the THRESHOLDS the LLM calibrates poorly.") | 3 datasets, 3-seed LIVE, 0-API RuleFit | **The division of labor WORKS as a method (interpretable + parsimonious + competitive) but at 3 seeds the single-seed "wins" regress to TIES — LLM composites MATCH the existing bases, they do not beat them; value = interpretability/parsimony/gate-robustness, NOT accuracy.** (A) MILK COMPOSITION cross-week rulefit_linear AUC (3-seed mean): composite(8) ≈ bank(15) ≈ bspline(10) within ~0.01-0.02 (Fat 0.958/0.956/0.959 tie; Prot 0.755/0.766/0.775 composite slightly BEHIND; **Lact 0.688/0.675/0.700 — composite's edge over the BANK survives** [where the bank was weakest] but < bspline). Half the features, interpretable. (B) TOMATO Tray1 cold-LOTO rulefit_linear (mean±SD): SDAAP composites+GATE **0.740±0.013 ≈ base 0.744±0.011** (indistinguishable; ungated 0.662±0.037 → **gate is ESSENTIAL, +0.078 AND tightens variance 3×**); gated composites BEST on normal trays (Tray3/4/5 0.80/0.94/0.92) but LOSE inverted Tray1 (0.31 vs base 0.45) — don't crack the undetectable-when-held-out inversion ([[tomato-fl-r23-hybrid]]). (C) MILK MASTITIS: AUC composite 0.669 ≈ bank 0.673 ≈ bspline 0.660 = ~0.68 ceiling HOLDS; F1@tuned composite 0.379 ≈ bank 0.392. Live LLM proposed sensible target-specific composites each run (ratio_fat1210_water1450, protein_water_ratio_1020_1450, lact_ratio_water970, nd_water1440_water970); RuleFit set every threshold. Reuses R37 validation-tuned F1; leakage-clean. **Bugs found+fixed during the 3-seed run:** `load_or_propose(force=True)` was WIPING other targets' cached composites, and `--skip-preflight` silently fell back to MOCK composites — fixed (force preserves cache; missing-llm now raises); single-seed composition numbers were on live composites but the FIRST 3-seed pass silently used mock (redone live). | `milk_index_rulefit_{Fat,Prot,Lact,SCC}.json`, `rulefit_sdaap{,_gated}.json`, `rulefit_tomato.json`, `milk_index_rag.json` |
| R39 | **DISEASE-SPECIFIC FEATURE BANK (bacterial spot / *Xanthomonas perforans*)** (literature research → 7 scale-invariant indices added to `tomato_fl/features.py` targeting the disease biology ORTHOGONAL to our greenness/red-edge cluster: pheophytin-browning NPQI/NPCI, carotenoid SIPI/CRI, anthocyanin ARI, water-soaking NDWI970, pigment-ratio PSSRb; sources Nature Sci Rep 2024 [PMC11557939, *X. perforans* VIS-NIR+VIs] + Frontiers Plant Sci 2023; bank 23→30; ARI+NDWI970 promoted to CORE; 2 hardcoded-count test fixes → 129 green) | tomato, 3-seed | **Targeting the disease's REAL biology with TRANSFER-SAFE features improved the concept-inverted Tray1 that generic greenness indices couldn't.** (1) SCALE-INV confirmed (all 7; spec vs 2·spec identical; 380-1021nm, no SWIR). (2) DIVERSIFICATION modest — tomato bank already effective-rank 5.17→5.23 (NOT as redundant as the milk composites; the real tomato problem was INVERSION not redundancy). (3) INFORMATIVE: **ARI (anthocyanin) single-feature AUC 0.779 = STRONGEST of all 30**; PSSRb 0.731, NDWI970 0.698 clear the CORE bar. (4) **TRANSFER PAYOFF: 4/7 new features do NOT invert on Tray1 (ARI, NDWI970, SIPI, NPCI) vs 0/8 of the red-edge cluster (all flip)** — ARI strongest AND non-inverting; NDWI970 (water-soaking) non-inverting. (5) END-TO-END: promoting ARI+NDWI970 into CORE lifts rulefit_linear cold-LOTO **Tray1 0.453→0.506 (+0.053)**; CORE-10+gate best mean **0.766 (+0.022 over old CORE-8 0.744)**. HONEST: 3 new features (NPQI/PSSRb/CRI) DO invert (not all disease biology transfers; PSSRb has high in-fed AUC but flips → kept out of CORE); Tray1 gain modest (~+0.05). The anthocyanin defense-response + water-soaking axes are the transfer-robust disease signal the greenness cluster lacked. | `tomato_fl/features.py`, `rulefit_tomato{,_gated}.json` |
| R40 | **rb_showwork + DISEASE-SPECIFIC CORE (bacterial spot)** (the R39 features live: static arm = CORE-10 menu incl `ARI`/`NDWI970` shown to the show_work client; `run_ab_multiseed.py` rb_showwork, in-fed + cold-LOTO) | tomato, 3 seeds, live | **The LLM IGNORED the disease features — cold ≈ flat, driven by PRI not the new axes.** Cold mean **0.748±0.035** (T1 bimodal **0.639±0.181** = 0.767/0.383/0.767), in-fed 0.777±0.042. **Zero disease-feature citations across all 3 seeds** — grounded consensus rules cite only `PRI`/`NDRE`/`CTR2` although ARI/NDWI970 were in the menu. Tray1 recovers when the rule is PRI/CTR2-only (0.767) and COLLAPSES when `NDRE` (a known Tray1 inverter) is added (seed 1, 0.383). Modestly above prior CORE-8 rb (~0.692) but within seed noise and attributable to PRI, not the disease features. Caveat: readout = in-fed consensus; `capture_prompts` off, so proposed-vs-gate-rejected is indistinguishable. First hint that better features don't change the LLM's choices (→ E1/E2). | `rb_showwork_diseasefeats.json` |
| R41 | **FEATURE-SOURCE A/B — does the LLM's CHOICE of complex features beat classical construction? (E1)** (NEW `tomato_fl/pairwise_features.py` = the missing BRUTE-FORCE ratio/ND enumerator [~1890 candidates] + AUC/consistent selectors + effective-rank probe; `scripts/run_feature_source_ab.py`; fixed learner [rulefit_treeonly + dense_logistic], swap ONLY the K=6 feature matrix across a prior-ladder A0_raw[bspline]/Rn_random/Br_brute/L_llm[synthesized]/E_expert[30-bank per-fold]; gate off+on; per-fold re-selection train-trays-only; AUC + tuned-F1; 7 new tests → 136 green) | tomato, 5 seeds, 0-API | **Claim A holds but NOT via the LLM; Claim B rejected on the funnel-immune core.** Cold-LOTO AUC (dense): A0_raw 0.626 < Rn_random 0.644 < L_llm 0.665 < Br_brute 0.679 < E_expert 0.713 — every complex arm beats raw, BUT random ratios also beat raw ⇒ the win is the scale-invariant ratio FORM (gain cancels), not LLM synthesis; concentrated on Tray3, absent on easy trays. **L_llm ≈ Rn_random** (beats random on only 2/4 trays) and **Br_brute ≥ L_llm on 3/4 trays both learners** (best on inverted Tray1, 0.269 vs 0.143) — biology-guided choice of 2-band ratios does not beat dumb enumeration. Transfer gate near-inert cold (g0≈g1: can't see Tray1's held-out inversion). NO arm cracks Tray1 (all cold AUC <0.5). | `feature_source_ab.json` |
| R42 | **SELECTION QUALITY — does the LLM SELECT transferable features better than classical importance? (E2)** (NEW `scripts/run_selection_quality.py`; three selectors RANK the 30 named features WITHOUT the held-out tray, scored by Spearman vs held-tray transfer [train_dir·(AUC_held−0.5)] + precision@8 non-inverting; LLM = one DATA-FREE gpt-oss-120b biology ranking) | tomato, 4 folds, live | **The LLM's biology ranking is the WORST selector — it anti-/zero-correlates with transfer.** LLM Spearman **−0.137** / prec@8 0.562 vs reg (logistic weights) **+0.287**/0.875, train_auc +0.257/0.688. The live LLM ranked `NDVI`/`NDRE` first and buried EVERY disease-specific feature (`ARI`/`NDWI970`/`CRI`/`SIPI`/`NPCI`/`NPQI`/`PSSRb`) in the last 7 of 30 — mirrors R40. On the Tray1 fold LLM −0.31, train_auc −0.452 (data-selectors also invert), only reg stays positive (+0.126) and surfaces the true anchors (`nir_ratio_930_860`, `PRI`). Off-Tray1 the LLM is ~0-correlated (not negative) but still below classical. Non-circular + leakage-clean (LLM data-free; ground truth = held tray no selector sees). | `selection_quality.json` |
| R43 | **FAIR RERUN + ADVERSARIAL VERIFICATION — the confound-free Claim B verdict (E1b)** (a Workflow panel [3 independent reviewers + synthesis] flagged 2 confounds in R41: the strict `index_bridge` compiler stripped the LLM's ARI/TCARI/WBI proposals out of L_llm into E_expert [partly circular], and cold-mean folds in Tray1 where all arms are sub-0.5. Fair rerun adds `faithful_llm_compile` [safe arithmetic eval of ARI/reciprocal/3-band forms], `L_llm_fair` [full ~11-composite bank, self-selects 6/fold like E_expert], `E_expert_ablate` [30-bank − ARI/CRI/WBI/NDWI970], off-Tray1 reporting) | tomato, 5 seeds, 0-API | **Both confounds DISSOLVE → the null is clean and funnel-free.** `L_llm_fair` ≈ `L_llm` (dense cold 0.669 vs 0.665; ex-T1 0.839 vs 0.840) — faithful compilation + per-fold selection did NOT rescue the LLM. `E_expert_ablate` ≈ `E_expert` (0.718 vs 0.713; ex-T1 0.895 vs 0.891) — removing the LLM's disease ideas didn't hurt the bank. Off-Tray1 ranking (dense): E_expert 0.89 > L_llm 0.84 ≈ Br_brute/random 0.82 > A0_raw 0.76; all arms stay inverted on Tray1. **VERDICT (role-split): the LLM feature-synthesis/selection ROLE is NOT justified on accuracy** — its composites match brute-force/random, its ranking loses to regression weights — **though its IDEAS have modest value (they sit in the bank) and NO feature source touches the Tray1 wall.** Power caveat: true replication unit is the tray (n=4); marginal arm-gaps are within noise, so the verdict rests on paired per-tray/sign patterns. | `feature_source_ab_fair.json` |
| R44 | **SDAAP LITERATURE BANK → rb_showwork (replace the hand-curated core-8)** (closes the loop: the SDAAP retrieval→synthesis engine now generates the NAMED feature bank the show_work LLM reasons over, not just RuleFit columns. `milk_index_proposer.retrieve_milk_context` [TF-IDF over the 37 milk-NIR SDAAP papers] + a `RETRIEVED LITERATURE:` prompt block + single-band support [`allow_bands`, band-aware validator `need={band:1,ratio:2,nd:2,continuum:3}`] + per-target `00_eda/milk_sdaap_bank.json` cache; `run_milk_showwork.py` gained `--feature-source {core,sdaap} --target {Fat,Prot,Lact,SCC}`; the sdaap path feeds discovered specs via `MilkNIRDomain(extra_specs=)` + `named_subset`, per-fold transfer gate unchanged; label-aware worked-example [`bootstrap.build_worked_example(labels=)` + `round_loop` threads `client_labels()`] so composition reads low_fat/high_fat not diseased. Retargeting the engine was a PROMPT swap [user was right], NOT tomato-locked. Live A/B, Fat label, 3 seeds, attach_ranges, cross-week LOTO) | milk composition (Fat), 3 seeds, live | **FIRST accuracy WIN for the literature-synthesis loop in this arc: the discovered 7-feature Fat bank BEATS the hand-curated core-8 on cross-week generalization, consistently across all 3 seeds, with FEWER features.** Cross-week LOTO (federated leave-one-week-out, mean±over seeds): **SDAAP 0.837 acc / rec 0.889 / prec 0.796 (7 feat) > core-8 0.771 / rec 0.871 / prec 0.739 (8 feat)** — +0.066 acc, +0.057 precision; every seed favors SDAAP (s0 0.845/0.711, s1 0.835/0.783, s2 0.830/0.818). In-fed ~tie (sdaap 0.818 ≈ core-8 0.809). gpt-oss-120b live-proposed a physically-correct bank over 10 retrieved milk papers [top hit *"Analysis of Protein and Fat in Milk…GBRT"*]: two fat C–H overtone bands (1150, 1210 nm) + fat/protein, fat/water, protein/water ratios + nd_fat_1150_1210 + nd_lactose_1060_1300 (validator correctly dropped 1 malformed continuum). The captured client prompt is properly retargeted ("CLASSIFY as low_fat OR high_fat", cite ONLY the 7 features); label parsers (`parse_explanation`/`parse_classification`) are label-parameterized so `-> high_fat` rules parse to class 1 (0.84 acc is dispositive vs an inversion's ~0.16); only the canonical `Rule.text()` display verbalizer still renders "diseased/healthy" (cosmetic). **WHY this wins where tomato R38/R41/R43 tied:** milk fat has clean C–H chemistry the retrieval nails, and core-8 is a GENERAL/mastitis-leaning hand bank (3 of 8 are mastitis_* NDs) — a Fat-targeted literature bank concentrates on fat absorptions the hand bank spent capacity elsewhere. HONEST caveats: (1) core-8 was designed for SCC/mastitis, so part of the win is target-focus, not pure "literature > human"; (2) single dataset/target (Prot/Lact/SCC secondary, not yet run); (3) both arms use attach_ranges + the same per-fold gate, so the delta is the feature BANK. Contrast with tomato: there the problem was concept INVERSION (representation-invariant), here it's REPRESENTATION (fat chemistry) — literature retrieval helps exactly when the bottleneck is knowing which bands to look at. | `milk_showwork_fat_core.json`, `milk_showwork_fat_sdaap.json`, `milk_sdaap_bank.json` |
| R45 | **FEDERATE THE LUMIR "ALL-ENGINES" 28-FEATURE REP** (the LUMIR full pipeline — menu-ext + synthesized + self-coded engines concatenated — gave a CENTRALIZED RBF-SVM **97.7%** on tomato, best classical of any config, but on LUMIR's easy random split. Reconstructed that exact 28-D vector NATIVELY in tomato_fl [`domain.Custom28Domain`: 26/28 cols reuse `features.compute_feature_matrix`+`bspline_features`, only MTVI1 & Red_Edge_Index=R800/R680 ported; duplicate COLUMNS preserved, duplicate NAMES suffixed `#k` so `_core_matrix` stays 1:1; `load()` returns the 28-matrix AS X, TomatoBSplineDomain identity pattern] and ran it through the FEDERATED cross-tray harness [`scripts/run_allengines_fed.py`: fedavg_logistic / nn_fedprox / rulefit_linear via the dataset-agnostic `run_milk.fit_*`, + pooled centralized_logistic & centralized_svc_rbf ceilings; leave-one-tray-out over Tray1/3/4/5, per-tray + MEAN acc + pooled AUC, + a centralized random-split RBF-SVM reference]. SVM-specific federation [FedAvg LinearSVC / per-client RFF] deferred — nn_fedprox is the realizable nonlinear federated stand-in) | tomato bacterial spot, 3 seeds, 0-API | **The 97.7% was a random-partition ARTIFACT: under federated cross-tray it collapses to ~0.75-0.83, the model that won centrally (RBF-SVM) becomes the WORST, and Tray1 concept-inversion is uncracked by the rich representation. Federation itself is nearly FREE — the entire loss is the tray partition.** Centralized RBF-SVM **0.966** random-split (reproduces LUMIR 0.977 on identical `F28`) → cross-tray LOTO MEAN acc: **centralized_logistic 0.841 ≥ fedavg_logistic 0.834 (BEST realizable federated) > nn_fedprox 0.799 > rulefit_linear 0.776 > centralized_svc_rbf 0.747 (WORST)**. (1) **Federation ≈ free:** fedavg_logistic 0.834 ≈ pooled ceiling 0.841 (−0.007) — the ~0.13-0.22 drop from the 0.966 random split is the TRAY STRUCTURE, not the privacy constraint (reconfirms R21/R24: partition dominates). (2) **The RBF-SVM inverts rank:** best centrally (0.966), worst cross-tray (0.747) — kernel nonlinearity overfits tray-specific structure and fails to transfer (esp. Tray3 0.63); linear fedavg-logistic beats it by +0.09 (reconfirms R22: NN/nonlinear capacity backfires under shift). (3) **Tray1 ~chance for EVERY method** (0.52-0.63) while Tray3/4/5 are strong (0.63-0.97): the 28-D all-engines rep does NOT crack the concept inversion — representation-invariant, as R38/R41/R43 predicted. (4) Linear > nonlinear under transfer across the board (fedavg-logistic > nn_fedprox > svc-rbf). **Takeaway: the promising centralized SVM does not federate into a win; on the honest federated cross-tray protocol a plain FedAvg-logistic on the rich rep is the best realizable model (~0.83), and Tray1 remains the wall.** | `allengines_fed.json`, `tomato_fl/domain.py` (Custom28Domain), `scripts/run_allengines_fed.py` |
| R46 | **NVIDIA FLARE federated RBF-SVM (support-vector aggregation) on the 28-D rep** (closes R45's deferred SVM-specific federation using NVFlare's canonical method. Tried the REAL framework first: `pip install nvflare` 2.7.2 in an isolated venv; `SVMFedAvgRecipe`+`SimEnv` Recipe API IMPORTS and builds the 3-tray-client job on Windows AFTER shimming two POSIX-only pieces [`resource` module, `os.setsid`/`preexec_fn` via a site-packages `resource.py`+`sitecustomize.py`], and reaches client-process spawn — but NVFlare's Linux-first simulator builds an UNQUOTED `sys.executable -m ...` command + `shlex.split`s it, so the space in "Tomato Data FL" mangles the path → WinError 2 [grpc cell-networking + killpg teardown would follow]. Per user, replicated NVFlare's EXACT `SVMAssembler` algorithm natively as `fedsvm_svagg` in `run_allengines_fed.py`: each tray-client fits a local `SVC(rbf)` → its support vectors; server UNIONS all clients' support vectors → fits ONE global `SVC(rbf)`; cross-tray LOTO, C=10/gamma=scale matching R45's centralized_svc_rbf. Full real-framework scaffolding kept in `nvflare_svm/` [prep_data/client/job/collect, runnable on Linux/WSL]) | tomato bacterial spot, 3 seeds, 0-API | **Properly federating the kernel SVM (NVFlare's real method) CONFIRMS R45: the RBF-SVM's centralized 97.7% dominance does NOT survive tray transfer, and a plain federated logistic still beats it.** `fedsvm_svagg` cross-tray MEAN acc **0.777** (Tray1 0.542, T3/4/5 0.748/0.971/0.849, **pooled AUC 0.864 = HIGHEST of any method**). (1) **SV-aggregation ≥ pooling:** it slightly BEATS the centralized RBF-SVM cross-tray (0.777 > 0.747, +0.030) and tops AUC — unioning per-tray support vectors gives a marginally better/more-diverse boundary than one pooled fit, so it's a legitimately good federated RBF-SVM, not a degraded one. (2) **Still LOSES to FedAvg-logistic** (0.777 < 0.834, −0.057) — even the *best possible* federated kernel SVM underperforms a simple linear federated model here; the RBF nonlinearity doesn't help under shift (reconfirms R22/R45). (3) **Tray1 ~chance (0.542)** — concept inversion uncracked by the federated SVM too (representation-invariant). HONEST privacy note: NVFlare's method shares support vectors = raw boundary samples, a WEAKER guarantee than R45's weight-averaging (which never shares rows). **Final answer to "how to federate the SVM": NVFlare's SV-aggregation works and is a good RBF-SVM, but the kernel's centralized win still doesn't translate to federated cross-tray — the bottleneck is tray/concept shift, not the classifier.** | `allengines_fed_nvflaresvm.json`, `scripts/run_allengines_fed.py` (fedsvm_svagg), `nvflare_svm/` |
| R47 | **LUMIR (classical + ICL) under BOTH federated protocols** (LUMIR was only ever run CENTRALIZED/random-split; here its NATIVE SNV→PCA-5 rep + BOTH heads run under our tray-aware protocols. NEW `LUMIR-repro/recreate_tomato_federated.py`: per-fold leakage-clean PCA [fit on TRAINING rows only]; in-fed = per-tray 80/20 [all trays seen]; cold-LOTO = leave-one-tray-out; classical = SVM-rbf/KNN/RF, ICL = gpt-oss-120b disease-aware chunked few-shot drawn ONLY from the training-pool trays [the federated analogue of ICL]; resumable, 66 gpt-oss calls) | tomato bacterial spot, PCA-5, live | **ICL is a WEAKER and MORE-BRITTLE predictor than classical under BOTH protocols, and on one tray it fails CATASTROPHICALLY in a way classical does not.** 2×2 MEAN acc: classical SVM **in-fed 0.841 / cold-LOTO 0.663**; ICL **in-fed 0.727 / cold-LOTO 0.571**. (1) **In-fed reproduces centralized LUMIR** (SVM 0.84≈~85, ICL 0.73≈67.8) — sanity: both "seen-tray." (2) **ICL < classical at BOTH protocols** (in-fed −0.11, cold −0.09) — representation-bound, LLM extracts less from PCA-5 than a trained SVM (reconfirms [[lumir-repro]] 3-dataset arc). (3) **ICL drops FASTER under transfer** (0.73→0.57 vs classical 0.84→0.66). (4) **NEW ICL-specific failure: Tray3 cold ICL = 0.090** — not chance, systematic ANTI-correlation (gpt-oss confidently predicts the opposite label for 91% of Tray3), while classical sits at chance ~0.49 there; few-shot-from-other-trays actively MISLEADS the LLM into confident wrong answers, a brittleness classical models don't share. (5) **Tray1 collapses for EVERY head** (classical 0.38-0.53, ICL 0.575 = all ~chance) — concept inversion is representation- AND head-invariant; Tray4/5 transfer fine for both. **Takeaway: LUMIR's flattering centralized ICL (67.8) was a seen-tray artifact; under honest federated transfer the LLM head is dominated by classical ML and can invert catastrophically.** Note: PCA-5 classical cold-LOTO (0.66) < the all-engines 28-rep federated classical (0.83, R45) — the richer rep transfers better. | `LUMIR-repro/recreate_tomato_federated.{py,json}` |
| R48 | **rb_showwork + SDAAP — mastitis + the "drop-canonical" de-biasing test** (two rb_showwork·SDAAP runs. (a) MILK MASTITIS: `run_milk_showwork.py --feature-source sdaap --target SCC`, cross-week LOTO, 3 seeds — gpt-oss synthesized a physically-sensible 8-feat mastitis bank [water/aquaphotomics `bound_free_water_normdiff_1472_1412`, `mastitis_water_band`, protein/fat ratios]. (b) TOMATO DE-BIAS: NEW `SDAAPDomain(novel_only=True)` + `run_ab_multiseed --novel-only` — drop the canonical/pre-existing indices the retrieval surfaced, show rb_showwork ONLY the genuinely-new synthesized ones; A/B vs full-SDAAP + static-PRI, in-fed + cold-LOTO) | milk mastitis + tomato bactspot, 3 seeds, live | **(a) SDAAP features do NOT rescue mastitis — recall 0.023 cold (catches ~2% of cases; grounds NO stable rule, collapses to all-healthy floor 0.80). Same wall as core rb_showwork (R36 F1 0.008); the mastitis NIR signal [~0.65 AUC] + thin corpus [~4 papers] can't ground a transferable rule; the interpretable head is WORST because a hard IF-THEN needs a real threshold to exist. (b) "Drop canonical" DE-BIASING BACKFIRES — forcing rb_showwork off PRI onto the novel features made it WORSE at every level.** Tomato A/B (in-fed / cold / cold-Tray1): static-PRI **0.773 / 0.713 / 0.575** > full-SDAAP 0.766 / 0.672 / 0.386 > novel-only **0.652 / 0.541 / 0.200**. The de-bias worked MECHANICALLY (with PRI gone it grounded `IF mrNDVI > 0.55 THEN healthy` — cited the novel feature), but hurt because: (1) PRI is genuinely the best transfer-safe feature here; (2) the 3 "novel" indices were canonical GREENNESS variants (`mrNDVI`=NDVI@680, `mrSRI`=SR@680) that INVERT on the concept-shifted Tray1 (cold-Tray1 0.20, worst of any arm); (3) `novel_only` ALSO dropped `ARI` (the strong transfer-safe disease feature, R39) since it's a pre-existing named feature — so the filter kept the WORST features and discarded the BEST. **The LLM's bias toward PRI was CORRECT judgment, not laziness** — steering it onto worse "novel" features cost ~0.17 cold acc. De-biasing only helps if the alternatives are genuinely better+transfer-safe, which the band-math DSL structurally can't produce (it makes NDVI-variants; TCARI/complex indices are dropped → those need self-coding). Reconfirms R38/R41/R43 (LLM feature choice ≈ best available; forcing worse hurts). | `milk_showwork_scc_sdaap.json`, `sdaap_bactspot_novelonly.json`, `domain.py` (SDAAPDomain novel_only) |
| R49 | **ENHANCED-LUMIR (28-rep) BOTH heads FEDERATED — the last empty cell** (fills the one config never run: enhanced-LUMIR [self-extending menu + synth + self-coding = 28-feat all-engines rep, via `Custom28Domain`] with its ICL head, federated. NEW `LUMIR-repro/recreate_tomato_federated_allengines.py` = the R47 runner but on the standardized 28-rep instead of SNV→PCA-5; classical SVM/KNN/RF + gpt-oss ICL under in-fed [per-tray 80/20] + cold-LOTO; per-fold StandardScaler leakage-clean, balanced few-shot from training pool, 66 gpt-oss calls) | tomato bactspot, 28-rep, live | **TWO overturned predictions. (1) ICL did NOT drown on 28-D — the centralized 52% was a SCALING artifact, not dimensionality: standardized, ICL recovers to in-fed 0.705 / cold 0.550, matching base-LUMIR PCA-5's ICL (0.727/0.571). (2) The richer rep FIXED the Tray3 ICL catastrophe (PCA-5 cold-Tray3 ICL was 0.090 confident-anti-correlation → 28-rep 0.487, just chance) — enhanced ICL is marginally lower on mean but MORE STABLE (no catastrophic tray).** Full 2×2 (in-fed / cold-LOTO): classical SVM **0.909 / 0.747**, KNN 0.902/0.672, RF 0.905/0.694; **ICL 0.705 / 0.550**. Enhanced vs base PCA-5: classical SVM in-fed +0.068 / cold +0.084 (richer rep clearly helps trained models, reconfirms R45); ICL a WASH (−0.02 both). Invariants hold: (a) richer features help classical, neutral for ICL — more representation = strictly good for trained models, useless for the LLM; (b) ICL still << classical at both protocols (in-fed 0.705<0.909, cold 0.550<0.747), representation-bound; (c) Tray1 collapses for EVERY head (0.36-0.53), concept-inversion representation- AND head-invariant. Completes the enhanced-LUMIR federated matrix: classical was R45/R46, ICL is this. | `LUMIR-repro/recreate_tomato_federated_allengines.{py,json}` |

---
**CANONICAL CONFIG (current code):** the best single configuration = **R5 — regime-conditional,
NO novelty gate, descriptor (label-free per-tray) clustering + AUC anchors** (`--regime-conditional`,
no extra flags). The matrix-clustering experiment (R9) was reverted out of the code after it
backfired; its results + JSONs remain here for the record.

## 10. Parallel prompt-optimization track (IMPLEMENTED + LIVE-EVALUATED — R12)

`tomato_fl/prompt_opt.py` + `RoundConfig.prompt_opt`. Co-evolves the **prompt(s)** with the insight
set against the same `fed_accuracy` reward. Two pluggable proposers (both functional here — torch +
transformers are installed): **OPRO** (the aggregator LLM rewrites a prompt from its (prompt,accuracy)
history; inference-only) and **FedDTPT token-level** (RoBERTa fill-mask, one-word edits; ported from
the prior project). Three target modes: **client** (the `STATIC_INSTRUCTION`), **aggregator** (hybrid/llm
synth template), **both**. 39 tests pass; mock = 0 API, deterministic.

**LIVE MATRIX RESULT (R12 — in-fed, seed 0; `promptopt_matrix.json`, `scripts/run_promptopt_matrix.py`,
detached via Scheduled Task `TomatoPromptOptMatrix`).** 20 prompt-opt cells + 6 baselines + FedAvg (0.835).
general_acc, Δ vs each aggregator's own no-prompt-opt baseline:

| agg | baseline | best prompt-opt | Δ | winner |
|---|---|---|---|---|
| cluster | 0.699 | 0.700 | +0.002 | token·client (noise) |
| hybrid | 0.769 | 0.769 | +0.000 | INERT — flat on all 6 cells |
| **llm** | 0.702 | **0.776** | **+0.075** | **token·aggregator** |
| expel | 0.729 | 0.710 | −0.019 | all cells regress |
| reasoningbank | **0.823** | 0.726 | **−0.096** | all cells regress hard |
| expelbank | 0.760 | 0.776 | +0.016 | opro·client |

Findings: (1) **prompt-opt helps or hurts entirely by aggregator** — clear win for `llm` (synthesis-prompt
opt), clear regression for the stateful **memory** aggregators (reasoningbank/expel), whose accumulated
state a drifting instruction destabilizes; `hybrid` is inert (its cluster-then-merge default synth is at a
local optimum). (2) **Best lever = optimizing the llm SYNTHESIS prompt with the RoBERTa token proposer**
(token 0.776 ≫ opro 0.713) — validates the aggregator-target hypothesis for llm. (3) **"both" is dominated
for llm**: aggregator-only 0.776 vs both 0.713 — the client-instruction opt (tuned on a proxy feedback-slice
reward) overrode the good synth prompt AND cost ~2.5× the client calls (608–672 vs 256); aggregator-only was
cheaper *and* better. (4) **No prompt-opt cell beats the best no-prompt-opt baseline** (reasoningbank 0.823)
or FedAvg (0.835) — prompt-opt reshuffles within an aggregator, doesn't lift the ceiling. **Seed-0 only**:
big movers (llm +0.075, rb −0.096) exceed prior per-agg SD (~0.02–0.05); small ones are within noise →
multiseed the movers to confirm. Impl note: parallelized `_eval_instruction_accuracy` (was serial) → whole
matrix ran in ~55 min; 40 tests pass (adds concurrency-equivalence + token smoke).

**MULTISEED CORRECTION (R13 — `promptopt_movers.json`, 3 seeds).** The two R12 movers were re-run across
seeds 0-2; both seed-0 headlines were inflated by LLM stochasticity (a lesson in single-seed LLM results):

| config | mean ± SD | Δ vs same-seed baseline | R12 (seed 0) |
|---|---|---|---|
| FedAvg-logistic | 0.836 ± 0.005 | — | 0.835 |
| llm baseline | 0.672 ± 0.059 | — | 0.702 |
| llm · token · aggregator | 0.718 ± 0.005 | **+0.046 ± 0.057** | +0.075 |
| llm · opro · aggregator | 0.702 ± 0.019 | +0.029 ± 0.042 | — |
| reasoningbank baseline | 0.738 ± 0.029 | — | 0.823 |
| rb · token · client | 0.717 ± 0.039 | −0.021 ± 0.043 | −0.096 |
| rb · opro · client | 0.726 ± 0.011 | −0.013 ± 0.028 | — |

(1) **reasoningbank "regression" evaporates** → −0.01/−0.02 (neutral, within noise). R12's −0.10 was
regression-to-mean off a lucky 0.823 baseline draw; the same-seed-0 redraw gave baseline 0.702 and prompt-opt
**+0.027**. (2) **llm win shrinks (+0.075→+0.046) and is not significant at n=3 (SD > mean), but its REAL value
is variance collapse**: baseline swings 0.591–0.725 (SD 0.059), token·agg is 0.713–0.725 (SD 0.005) — the whole
gain is rescuing the failure seed (0.591→0.716); flat on good seeds. Prompt-opt = insurance vs bad draws, not a
higher ceiling. (3) **token (RoBERTa) ≥ OPRO** (higher + more stable). (4) **FedAvg 0.836±0.005 untouched** —
higher and ~10× more stable than any LLM aggregator.

**Per-aggregator feasibility (the requested assessment):**
- **hybrid, llm** — full: client + aggregator targets (synth prompt is a template). Implemented. ✅
- **reasoningbank** — **client ✅** (stateless distillation, no state to corrupt). Aggregator target
  (optimizing `RB_SUCCESS_SI/RB_FAIL_SI`) is feasible but format-constrained → deferred.
- **expel** — **client ✅ but auto-frozen after round 1** (it's stateful — a drifting instruction
  corrupts the accumulated rule list). Aggregator target **N/A** (operator prompts are in the
  byte-identical `expel_core.py`).
- **expelbank** — **client ✅ (auto-frozen)**. Aggregator target = optimize its editable
  `_EXPELBANK_*_PREAMBLE` → feasible, deferred.

Run: `run_live_experiment.py --aggregator hybrid --prompt-opt [--prompt-opt-proposer opro|token]
[--prompt-opt-targets both|client|aggregator]`. Cost: +`candidates×examples×clients` client calls
(client target) and +`candidates×agg_calls` (aggregator target) per opt round.

*Last updated: R28 — ZHOU RANDOM-PARTITION of the static-PRI show_work methods (`run_zhou_showwork.py`;
llm_showwork/rb_showwork, 3 seeds, in-sample [random 80/20] + generalization [leave-one-random-client-out]).
**Removing the concept-inverted client erases the cold-transfer cliff AND its variance**: RANDOM llm
in-sample 0.764±0.013 / generalization 0.807±0.005, rb 0.788±0.021 / 0.793±0.004 — vs TRAY (R27) llm cold
0.749±0.077, rb cold 0.692±0.066. Generalization jumps + variance collapses ~15× (no inverted held-out
client); in-sample does NOT beat tray in-fed (random-mixing slightly hurts rule synthesis, per R21 — the
rule methods' gap is expressiveness, not tray structure). Best rule method now ~0.76–0.81 on random, above
the old ~0.72 LLM cap but below Zhou's dense ~0.93. Prior update: R27 — PARSE FIX + MULTISEED A/B. Fixed the show_work parsers (`parse_classification` →
majority vote over every `LABEL:` line; `parse_explanation` → union of every `RULES:` block) because the
weak client emits one CALCULATION/LABEL/RULES block PER feature and the old "last-block wins" silently
discarded most anchor votes/rules — verified on the exact failed responses (Tray3-diseased flips WRONG→OK).
**This substantially RAISED the hand-picked-PRI numbers and FLIPPED the SDAAP A/B verdict** (3 seeds, both
parsers fixed): static-PRI llm in-fed 0.707→0.812±0.027 / cold 0.575→0.749±0.077; rb in-fed 0.582→0.786 /
cold 0.631→0.692. **Static-PRI now clearly BEATS SDAAP-gated CoT on both protocols** (llm cold 0.749 vs
0.520; rb cold 0.692 vs 0.525). Root cause: the transfer gate OVER-RESTRICTS to 2–3 NIR-ratio anchors that
hold Tray1 but separate the normal trays poorly (sdaap Tray4 ~0.65 vs static ~0.93) — 3/4 trays are normal,
so restricting clients to gated survivors net loses. Next: SOFT-anchor (show all features, CoT-anchor on
survivors) instead of hard-restricting. Also added `RoundConfig.capture_prompts` (prompt/response sidecar)
+ `scripts/run_ab_multiseed.py`; 106 tests green. Prior update: R26 — SDAAP CENTRAL-SERVER BOOTSTRAP: a one-time literature RAG (their real 4461-paper DB +
reproduced TF-IDF retrieval, LLM1/LLM2 run via NaviGator since their LoRA weights are unreleased) →
COMPUTE recommended indices from raw spectra → cross-tray transfer GATE → per-index CoT anchors to clients
(`tomato_fl/sdaap/*`, `domain.SDAAPDomain`, `RoundConfig.sdaap_bootstrap`). **Live: gpt-oss recommends 6
literature indices → the bridge computes the new ones (GRR/RENDVI/BGR/mRSR) from raw spectra, and the gate
keeps only cross-tray-consistent ones. IN-FED (Tray1 seen) the gate excludes the inverters and recovers
Tray1 0.708 / general 0.626 (below the hand-picked-PRI anchor ~0.766 — the literature basis is weaker);
COLD (Tray1 held out) the gate — seeing only normal trays — can't detect CTR2/NDVI's Tray1 inversion so it
ADMITS them → cold-Tray1 COLLAPSES to 0.208, cleanly reproducing the fundamental undetectable-label-free-cold
wall through the literature lens. The new index GRR (R573/R696) is computed + gate-validated on 3/4 cold
folds.** Reproduces their METHOD not their weights; gpt-oss needs 4096 tok (1024 silently mock-fell-back →
provenance records it). 25 SDAAP tests → 103 green; an adversarial-review Workflow (4 dims × verify) found +
fixed 12 real bugs (template misclassification, alias false-positives, new-index shadowing a base feature,
`_extract_json` first-brace-only, in-string braces, OOR ±1nm slack, ...). Prior update: R24 — the UNIFIED BENCHMARK: all 8 methods under ONE fixed protocol (80/20 + conformal cal),
the 2×2 of {tray,random}×{train-on-all,hold-out} = our in-fed/cold + Zhou in-sample/generalization, 3 seeds.
**Partition dominates: every method ~0.90–0.93 on random (reproducing Zhou ~0.93) and drops on tray —
quantifying how much homogeneous partitioning inflated the prior paper.** Realizable accuracy: dense (logistic
0.901 infed) ≈ PSH (0.902); in-fed Tray1 recovery logistic=PSH=0.861 > NN 0.792; cold Tray1 stays hard (best
realizable logistic 0.658; PSH few-label 0.724); LLM rules cap ~0.72. Conformal two-failure-mode story
reproduced (prob=detector collapses coverage; safe=abstainer holds it). This is the paper's headline table.
PENDING: finalize the conformal/hybrid write-up (§6 unified table now fillable). Prior update: R23 — built the PARAMETER-SPACE HYBRID (PSH): clients share logistic COEFFICIENTS; a
coefficient-sign detector (validated: flags Tray1 at 0.575 vs ~0.03, IDs CTR2/red_trough as the flips) +
LLM coef-analysis route a hybrid ensemble (consensus / per-client personalization / transfer-safe rules) +
conformal. **In-fed it RECOVERS Tray1 0.48→0.82 and beats every dense baseline (0.871); cold is honestly safe
(label-free ~chance = the undetectable limit, but few-label k=10 recovers Tray1 to 0.785).** LLM detection
agrees 3/3 seeds but over-includes inverting features → deterministic detector is the reliable one. Fully
interpretable (named flips, discrete transfer-safe rules, traceable routing). 6 tests, 70 green.
PENDING: conformal §11 write-up; limitations/related-work section. Prior update: R22 — built the dense CEILING arm (iterative NN + FedProx/FedOpt trainer `tomato_fl/federated_nn.py`;
192-cell sweep; adversarially verified). **The dense ceiling (~0.93, MLP+B-spline random) exists ONLY without
concept shift: on cold transfer to the inverted Tray1 the NN is the WORST model (Tray1 0.22 raw / 0.57 bspline
< logistic 0.62/0.74) — capacity overfits and backfires; the shift wall is model-independent.** Also: iterative
FedAvg re-anchors the logistic ceiling above our old one-shot (tray in-fed 0.919 vs 0.836), partly a feature
story (one-shot bspline was already ~0.90). B-spline regularizes the NN; fancier aggregation hurts under shift.
PENDING: conformal §11 write-up; limitations/related-work section (prior paper's homogeneous-partition weakness);
B-spline into the LLM rule loop. Prior update: R21 — random-partition control decomposes the interpretable-vs-FedAvg gap. **FedAvg-raw
recovers +0.071 to 0.907 under random clients (its gap WAS the tray structure); the 3 LLM rule methods do
NOT recover (flat-to-negative) — their gap is rule EXPRESSIVENESS (0.17–0.21 below the dense ceiling even
IID).** Reframe: the Tray1 catastrophe is a dense/raw-model phenomenon — the scale-invariant rule methods
are already ~Tray1-robust (Tray1≈normal), so they had nothing to recover; random-mixing even slightly hurts
rule synthesis (coherent per-client data helps). PENDING: write up conformal §11 + a decomposition figure;
B-spline into the LLM rule loop; MemoPilot assessment doc.*

*Prior update: R20 — adopted the lab-standard B-spline functional representation (`bspline_features.py` +
`TomatoBSplineDomain` + `run_bspline.py`; 6 tests, all 55 pass; adversarially reviewed CLEAN, no leakage).
**B-spline(10) is a clear IN-FED win (FedAvg ~0.90 vs raw 0.836; normal trays ~0.93 now match Zhou et al.'s
held-out — gap closed) and RECOVERS in-fed Tray1 0.55→0.81±0.04** (functional coeffs encode the regime shape a
single averaged model needs). **COLD held-out Tray1 inversion PERSISTS (0.49 vs 0.88, representation-invariant)**;
cold mean is only a marginal win over core8. n_basis=13 degrades → independently reproduces the paper's
grid-searched n_basis=10 optimum. PENDING: random-partition control (prove difficulty is the tray structure);
write up conformal §11 chapter; B-spline into the LLM rule loop (opaque-coeff rules); MemoPilot assessment doc.*
