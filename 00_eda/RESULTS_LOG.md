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
| R26 | **SDAAP CENTRAL-SERVER BOOTSTRAP** (NEW `tomato_fl/sdaap/` [corpus·retrieval·rag·index_bridge·bootstrap] + `domain.SDAAPDomain` + `insight_prompt.worked_example`/`extra_meanings` + `RoundConfig.sdaap_bootstrap`; `scripts/{fetch_sdaap,run_sdaap_bootstrap}.py`, `run_showwork_eval --methods sdaap`; vendors the REAL 4461-paper SDAAP DB, reproduces their TF-IDF retrieval, runs LLM1[llama-3.1-8b]/LLM2[gpt-oss-120b] via NaviGator — their LoRA weights are UNRELEASED; user decisions: NaviGator LLMs / COMPUTE new indices from raw spectra / GATE via cross-tray consistency; 25 new tests→103 green; adversarial-review Workflow found+fixed 12 bugs) | seed0, live | **The literature bootstrap runs end-to-end AND reproduces the cold wall through a new lens.** gpt-oss recommends NDVI/RENDVI/BGR/GRR/mRSR/TCARI → bridge maps NDVI→existing, COMPUTES RENDVI/BGR/GRR/mRSR as new indices from raw spectra (own wavelengths), rejects TCARI's compound formula→chlorophyll family, drops SWIR. **(1) IN-FED (Tray1 SEEN): gate excludes the inverters → survivors [nir_ratio_930_860, nir_ratio_950_800, WBI]; recovers Tray1 0.708 (general 0.626)** — real but BELOW the hand-picked-PRI anchor (~0.766): the literature-chosen basis is weaker. **(2) COLD (Tray1 HELD OUT): the gate — seeing only normal trays 3/4/5 — CANNOT know CTR2/NDVI/NDRE/RENDVI invert on the unseen Tray1, so it ADMITS them (survivor set balloons to 10 incl. the inverters) → cold-Tray1 COLLAPSES to 0.208 (mean 0.525)** — cleanly reproduces the undetectable-label-free-cold wall (R25/§6) through the SDAAP lens; normal held trays fine (0.57–0.68). **(3) New literature index GRR (R573/R696, NOT in our 23) is computed + passes the gate on 3/4 cold folds** — compute-new-indices + gate genuinely discovers & validates a fresh transfer-safe index. ⚠️ **RETRACTED BY R69 (2026-07-27):** the *novelty* half of this claim is FALSE. R69's 5-stage gate classifies GRR as `family` — trivially enumerable, categorised identically to a randomly generated ratio, and a band-offset twin of the already-catalogued Greenness Index (GI = R550/R670). Nested-CV AUC 0.709 vs PRI 0.820 (11th of 45), and it has never been ablated, so no accuracy is attributable to it. R69 states it "confirms R26" but never annotated this row; that is fixed here. The *gate-passing* fact stands; the *discovery* does not. HONEST: reproduces their METHOD with weaker LLMs (not their fine-tuned weights); gpt-oss needed 4096 tok (1024 silently fell back to mock — provenance now records `synthesis_fallback`); technique→index bridge is a heuristic lexicon | `sdaap_rag.json`, `sdaap_bootstrap.json`, `showwork_sdaap.json` |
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
| R50 | **FEATURE-ORDERING CONFOUND — is rb_showwork's rule citation position-driven or merit-driven?** (settles the R40 confound: does the LLM cite a feature because it's GOOD or because it's FIRST in the menu? The whole SDAAP menu — the "cite ONLY these" line, the meanings block, and the per-leaf values — renders in `feature_subset()` order [`insight_prompt.py`], so permuting the candidate list moves the pivot's prompt position. NEW `--feature-order {pri-first,pri-last,random} --order-seed` + `_permute()` in `run_ab_multiseed.py` [records the exact `sdaap_menu_order` + `pri_index` in config for audit]; NEW 0-API `scripts/analyze_feature_order.py` [parses `infed.rules`, longest-name-first regex, citation-stability + accuracy tables]. Pivot = PRI [the feature normally cited on the full 14-feat menu]; 3 controlled orders × 3 seeds on the FULL bactspot menu; `sdaap_rag_bactspot.json`) | tomato bactspot, full SDAAP menu (14 feat), 3 seeds, live | **Citation is MERIT-DRIVEN / position-invariant — the misses track SEED, not menu position.** PRI cited in **6/9 cells, INCLUDING at position 14/14 (last)** in pri-last (seeds 0,1). The 3 non-PRI cells are **all seed 2**, across ALL three orders (pri-first, pri-last, random alike) — so seeds 0–1 cite PRI in **6/6** regardless of order, and seed 2 misses in **3/3** regardless of order. If position drove citation, pri-last would miss MORE than pri-first; it misses identically (only on seed 2) → decisive evidence against an anchoring/first-slot artifact. When a 2nd feature is co-cited it is `nir_ratio_930_860` — another R42 transfer-safe anchor, not a random menu neighbor. Accuracy order-effect is within seed noise (between-order cold SD **0.038 = within-order seed SD 0.038**; in-fed between-order SD **0.011**; per-order cold means pri-first 0.724 / random 0.656 / pri-last 0.635, n=3 trays×3 seeds underpowered). NOTE: `analyze_feature_order.py`'s blunt auto-verdict prints "position may matter" merely because 6≠9 — the disaggregated seed-aligned pattern SUPERSEDES that heuristic. Confirms the R40 hint (PRI cited at position 10 on the full menu) and reinforces R48's "the LLM's PRI preference is CORRECT judgment, not laziness/bias." | `sdaap_order_prifirst.json`, `sdaap_order_prilast.json`, `sdaap_order_random.json`, `scripts/analyze_feature_order.py`, `run_ab_multiseed.py` (--feature-order) |
| R51 | **Data-robustness stress test — hypothesis REFUTED: the interpretable/LLM arms degrade WORST, the simplest federated logistic is the most graceful** (`fedavg_logistic`, `nn_fedprox`, `rulefit_linear`, `rulefit_sdaap`, `rb_showwork` swept over 4 train-only degradation axes on a no-shift RANDOM partition; `scripts/run_robustness.py`, `tomato_fl/degrade.py`) | tomato random-partition (no concept shift), 4 clients, degrade TRAIN rows only → score a fixed CLEAN test, retention = acc(L3)/acc(clean), 5 seeds (rb_showwork 3), live-LLM rb arm + 0-API classical, `mock=false`, 299 cells (65/classical method, rb_showwork 39) | **Robustness ordering is the OPPOSITE of "the LLM degrades gracefully": the simplest model retains most — fedavg_logistic few_data 0.929, missing 0.934, label 0.983 — while the rule/LLM arms fall hardest: rulefit_sdaap worst on few_data 0.798, rb_showwork worst on missing 0.787, rulefit_linear few_data 0.814.** nn_fedprox edges fedavg only on few_data (0.957 vs 0.929) but collapses on label (0.851) and missing (0.890); noise saturated for every classical arm (fedavg 1.01, nn 1.00, rulefit_linear 1.01, sdaap 1.00 → clean random-split acc already sits on the noise-robust plateau). Honest caveats: rb_showwork's ratios (few_data 0.856 / missing 0.787 / label 0.856) are ARTIFACTS — its clean baseline is itself collapsed to constant-classifier pins (per-seed clean 0.778/0.528/0.813, mean 0.706; values glued to 0.5278 predict-all-diseased & 0.7569), so numerator≈denominator≈chance. And this is all WITHIN-distribution graceful-degradation on the random partition — none of it crosses the cold-LOTO concept-shift wall (Tray1 P(y\|x) inversion still sends every method to ~chance under transfer), so degradation-robustness and cross-tray transfer are orthogonal axes. | `robustness_curves.json`, `run_robustness.py` |
| R52 | **Few-shot-label recovery curve on the concept-inverted tray — on held-out inverted Tray1 a plain local logistic is the real few-shot learner (k=2-5); the LLM ICL cannot use counter-labels even with an explicit override instruction; the 0.785 PSH anchor is STALE** (re-verified `00_eda/fewshot_curve.json` directly; 4 arms {`global`,`local_logit`,`psh_router`,`llm_icl`} x k in {0,2,5,10,20}; `scripts/run_fewshot_curve.py`; corrected stale anchors in `Report 7-13.md` + docstring/print) | tomato, cold-LOTO held-out Tray1 (concept-inverted), 5 seeds classical / 3 seeds `gpt-oss-120b` ICL, live+0-API | **`local_logit` fit on k target labels RECOVERS: 0.567 (k=0) -> 0.754+/-0.048 (k=2) -> 0.826+/-0.035 (k=5) -> 0.827+/-0.060 (k=10) -> 0.862+/-0.050 (k=20); `psh_router` is FRAGILE (0.687+/-0.159 @k=10, per-seed [0.891,0.564,0.554,0.873,0.554] — the inversion gate flips seed-to-seed); `llm_icl` NEVER recovers despite an explicit "TRUST THE EXAMPLES over indices" instruction (0.48-0.57 across all k, collapsing to 0.500+/-0.000 all-healthy @k=20, recall 0.0/spec 1.0); `global` stays label-free ~chance (0.562-0.572).** Honest few-shot figure = `local_logit` ~0.83@k=5, NOT the PSH-router 0.785 (R23): the 0.785 anchor is STALE (0.785 R23 -> 0.724 R24 -> psh 0.687 R52). Third confirmation the LLM is representation-bound — even correct counter-labels in-context can't override its vegetation-index prior. CAVEAT: NO `rb_showwork`/rule-head arm exists in this thread, so interpretable-rule few-label recovery is UNTESTED. | `fewshot_curve.json`, `run_fewshot_curve.py` |
| R53 | **ALE is the cleanest coefficient-free inversion detector — a 3rd independent confirmation of the Tray1 concept-shift that also merit-confirms PRI as transfer-safe** (per-tray logistic + per-tray/global RuleFit ALE, correlation-robust slope-sign flip test; `tomato_fl/ale.py`, `scripts/run_ale.py`) | tomato core-10 indices, 4 dual-class trays, natural per-tray partition, 0-API | **ALE(logit) flags exactly {CTR2, nir_ratio_950_800, red_trough_depth, NDWI970} as slope-sign-inverted on Tray1 vs the other trays; PRI slope stays consistent → NOT flagged (transfer-safe, merit-confirmed).** Corroborates the coef-sign detector (Tray1 0.544 vs normal 0.005/0.061/0.072, ~8–118× lower; both name Tray1 as the sole inverted client and both leave PRI safe) — ALE∩coef = {CTR2, nir_ratio_950_800, NDWI970}, ALE additionally adds red_trough_depth → union agreement 3/4 = 0.75; agrees with the AUC-sign view. **RuleFit-ALE arm largely degenerate** — 25/40 per-tray step curves exactly flat, incl. CTR2=0 & NDWI970=0 on Tray1 — so the logistic arm carries the finding. Caveat: coef `tray1_flips` in the artifact are {CTR2, nir_ratio_950_800, NDWI970} (red_trough_depth is an ALE-only add), and AUC numerics aren't persisted in the JSON. | `00_eda/ale_curves.json`, `scripts/run_ale.py` |
| R54 | **Conformal 3-seed table rebuilt from `conformal_full.json` — two failure modes: prob base = confidently-wrong DETECTOR, rule bases = honest ABSTAINERS, but "holds coverage" still undershoots nominal** (recomputed cold-LOTO cov/abstain/sel-acc per tray×base; `conformal.py`, `run_conformal.py`) | tomato bacterial-spot, cold-LOTO, α=0.1 Mondrian per-class, 3 seeds (s0/s1/s2), 0-API re-analysis of stored run | **prob (fedavg-logistic) COLLAPSES cold-Tray1 coverage to 0.289±0.034 while barely abstaining 0.022 (sel-acc 0.291) = confidently wrong; rule bases HOLD higher coverage by abstaining 0.575–0.689 → llm 0.697 / reasoningbank 0.711 / expel 0.767 / expelbank 0.814 — but RELATIVE: all still UNDERSHOOT nominal 0.90, and accepted-point sel-acc on Tray1 stays low 0.19–0.44 (they decline, not out-predict). Normal trays prob cov ~0.90 (Tray3 0.898 / Tray4 0.931 / Tray5 0.882); rule-base normal cov ≈1.0 is inflated by near-total abstention (accept 0.04–0.28). RECONCILE: draft §2 already cites these; §6's conformal line (logistic 0.48/0.05/0.67, reasoningbank 0.85/0.79/0.24) is stale R24-protocol (diff split, PSH/NN not in artifact) → standardize on `conformal_full.json`. `federated_calibrate` unit-tested-only, never run.** | `conformal_full.json`, `conformal.py` |
| R55 | **Induced covariate-drift foil — the MIRROR of Tray1: under cross-instrument drift the transfer gate stays SAFE (0 flips) and scale-invariant NAMED indices OVERTAKE the richer B-spline shape code** (NEW `tomato_fl/drift.py` [gain/tilt/baseline/warp/combined applied to TEST rows only, P(y\|x) intact] + `scripts/run_drift.py` [per-rep federated logistic, clean-train→drifted-test retention for Fc=scale-invariant indices / Cbs=mean-norm B-spline(10) shape / Fsc=SDAAP composites, + AUC-sign gate flip-count] + `tests/test_drift.py` 12 tests green) | tomato random-partition, drift on TEST rows only, 5 modes × 4 severity levels × 5 seeds, 0-API | **Two results completing the concept-vs-covariate dichotomy. (1) The transfer-safety AUC-sign gate NEVER fires under covariate drift — 0/100 cells, every mode/level — the exact MIRROR of Tray1 concept shift where it flips CTR2/NDRE/nir_plateau/red_trough. So the gate correctly ADMITS covariate/instrument drift as safe and REJECTS concept inversion. (2) The representation ranking FLIPS between in- and cross-instrument: on the native instrument the richer B-spline shape code wins (clean base acc Cbs 0.900 > Fc 0.831 > Fsc 0.818, reconfirms R45/R49), but under realistic combined drift the scale-invariant indices OVERTAKE it — combined-L3 absolute acc Fc 0.815 > Cbs 0.711 > Fsc 0.681; warp-L3 Fc 0.779 > Cbs 0.669 > Fsc 0.535 (retention Fc 0.94 vs Cbs 0.74 vs Fsc 0.65).** Decomposition: `gain` is a CONTROL (mean-norm absorbs a global multiplicative factor → all reps 1.0); the separation is driven by WAVELENGTH WARP (narrow-band ratios shift together so a miscalibration nearly cancels) + spectral tilt, NOT additive baseline (Cbs robust there, ret 1.0). **First result where the LLM's canonical narrow-band-index preference is PROTECTIVE, not merely interpretable** — its physics bias pays off exactly against the shift (covariate/instrument) that is recoverable, and is useless against the one (concept inversion, R45–R49) that isn't ("which shift, not how much"). CAVEATS: single dataset, SYNTHETIC drift (not a real 2nd instrument); retention is per-rep-relative but the ABSOLUTE crossover confirms the win; the index advantage is warp/tilt-specific. | `drift_curves.json`, `tomato_fl/drift.py`, `scripts/run_drift.py`, `tests/test_drift.py` |
| R56 | **Degradation × COLD-TRANSFER grid — the wall is confirmed again, but "degradation regularizes the wall" holds ONLY where a method is confidently below chance** (NEW `scripts/run_degrade_loto.py` reusing `run_robustness` degrade_cell/run_method with a tray-LOTO ctx: train all-but-one tray, test the ENTIRE held tray, degrade TRAIN only; 4 classical methods × 4 axes × 3 levels × 4 held trays × 3 seeds) | tomato tray-LOTO, degrade train rows, 0-API | **Clean cold-transfer reconfirms the concept-inversion wall: held Tray1 sits at chance-or-below for every method (fedavg 0.492, nn 0.497, rulefit_linear 0.45, rulefit_sdaap 0.333) vs normal trays 0.72–0.96. The predicted "degrading the fit HELPS on the inverted tray" (retention >1) is WEAK and appears only where the clean model is confidently BELOW chance: rulefit_sdaap (Tray1 clean 0.333, most-inverted because SDAAP admits inverting features) is the only method with Tray1 retention >1, and only under label noise (1.13); the others sit AT chance on Tray1 so degradation just adds noise (retention <1, e.g. missing 0.34–0.53).** An accidental-regularizer effect appears instead on the HARD-NORMAL Tray3 (missing retention fedavg 1.10 / rulefit_linear 1.08; noise 1.02–1.04) — degradation improves transfer where a model OVERFITS a hard non-inverted tray, not on the wall. Net: the wall is degradation-invariant (Tray1 stays broken under every stressor); "the wall flips the sign of robustness" is only marginally true; missing-band degradation compounds the wall worst. Honest, negative-leaning refinement of the B1 hypothesis. | `degrade_loto.json`, `scripts/run_degrade_loto.py` |
| R57 | **Structured contiguous band-dropout is ~3–4× more damaging than MCAR at matched missingness — the R51 "missing" result badly understated real sensor-failure risk** (NEW `degrade.mask_contiguous_bands` [blank ONE contiguous band region = dead detector segment, impute per-band mean] + `band_drop` axis in `run_robustness.py`; MCAR "missing" vs contiguous "band_drop" at MATCHED fractions, 4 classical methods, random partition, 5 seeds; `tests/test_degrade.py` +1) | tomato random-partition, degrade train rows, 0-API | **At matched 60% missingness, cell-level MCAR retention is 0.88–0.93 (mean-imputation shrugs it off) but ONE contiguous 60% region collapses retention to 0.62–0.68 (absolute acc ~0.56–0.62, near chance) — a ~0.25 retention gap.** Per-method L3 band_drop: fedavg 0.619 (WORST — it uses the mean-norm B-spline SHAPE code, which a contiguous region destroys), nn 0.684, rulefit_linear 0.685, rulefit_sdaap 0.684; vs MCAR L3 fedavg 0.933 (BEST). The ranking INVERTS between the two missingness types — the whole-spectrum-shape representations are most vulnerable to structured region loss (cf. R55 drift, where wavelength warp also hits the shape code hardest). Realistic sensor/detector failure is structured, so the existing MCAR robustness (R51) is optimistic. | `robustness_banddrop.json`, `tomato_fl/degrade.py`, `scripts/run_robustness.py` |
| R58 | **Feature-count sweep — "more features help" in-fed, but the concept-inverted tray is FEATURE-COUNT-INVARIANT (no "less is more under shift" crossing)** (NEW `scripts/run_featcount.py`: rank the 30-index bank by train \|AUC-0.5\|, take top-k, fit federated logistic, sweep k∈{1,2,4,8,16}, in-fed random-partition vs cold-LOTO) | tomato, in-fed 5 seeds + cold-LOTO, 0-API | **In-fed accuracy is ~monotone in k (0.767 @k1 → 0.829 @k16, more features help — reconfirms R45/R49); on COLD transfer the NORMAL trays also improve with k (cold mean 0.664 → 0.753; Tray3 0.94 / Tray4 0.90 @k16), but held-out Tray1 stays BELOW CHANCE at every k (0.258 / 0.217 / 0.192 / 0.192 / 0.375) — the speculative "fewer features = less overfit to the wall = better cold-Tray1" crossing is REFUTED (k=16 is if anything marginally least-bad).** Feature count is one more axis the concept inversion is invariant to (cf. representation R45–R49, capacity R22): no number of well-chosen features recovers the inverted tray label-free. Honest null for the crossing hypothesis. | `featcount.json`, `scripts/run_featcount.py` |
| R59 | **Transfer-safety GATE robustness — the AUC-sign anchor gate is robust to spectral noise but broken by band-loss and few-data leakage** (NEW `scripts/run_gate_robustness.py`: degrade all dual trays, recompute core indices, recompute `anchors.consistent_features`, compare to the clean anchor set; noise/label/band_drop/few_data × 4 levels × 5 seeds) | tomato, all-tray gate, 0-API | **Clean gate anchors = {ARI, PRI, nir_ratio_930_860} (matches R23/R39; excludes the 7 inverters incl. CTR2/NDRE/nir_plateau/red_trough). Under degradation the gate is ROBUST to spectral noise (anchors 3.0→2.6, PRI kept 100% at every level), MODERATE to label noise (3.0→1.8, PRI→80% at 30% flip), but VULNERABLE two ways: (a) structured band-dropout DEVASTATES it (3.0→0.2 anchors, PRI kept only 20% at 60% dropout — blanking the anchor's own bands kills it), and (b) few-data drops few anchors but ADMITS ~2 spurious "safe" features (leakage — small samples blur the AUC-sign margin).** So the gate is trustworthy where the signal is intact and fails when the sensor physically loses the anchor bands or n gets tiny — a reliability bound on the project's key selection mechanism (consistent with R57: structured band-loss is the sharpest threat). | `gate_robustness.json`, `scripts/run_gate_robustness.py` |
| R60 | **ORACLE LABEL-FLIP PROBE — Tray1 is NOT a global label inversion, it is a FEATURE-SUBSET inversion; flipping its labels BACKFIRES by destroying the anchors** (NEW `scripts/run_flip_tray1.py`: flip Tray1's labels EVERYWHERE (train+test), rerun fedavg_logistic / nn_fedprox / rulefit_linear / rulefit_sdaap under cold-LOTO + in-fed, baseline vs flipped, 3 seeds; + a 0-API mechanism check running `anchors.consistent_features` on baseline vs flipped labels. ORACLE experiment — flipping needs label knowledge that is unavailable label-free, so it is a mechanism probe / upper bound, NOT a method) | tomato, cold-LOTO + in-fed, 3 seeds, 0-API | **The flip makes everything WORSE, which DISPROVES the "pure/global concept inversion" model of Tray1.** (1) HARNESS VALIDATED: held-out-Tray1 flipped == exactly 1−base for all 4 methods (0.492→0.508, 0.497→0.503, 0.450→0.550, 0.333→0.667) — arithmetic, as predicted, since Tray1 is not in training. (2) **REAL SIGNAL — cold transfer to the NORMAL trays COLLAPSES**: fedavg 0.882→0.685, nn 0.907→0.748, rulefit_linear 0.865→0.643, rulefit_sdaap 0.816→0.721; in-fed also drops (fedavg 0.893→0.814, nn 0.913→0.850, rulefit_linear 0.835→0.776; only rulefit_sdaap ~flat 0.817→0.832). Per-held-tray: **Tray3 JUMPS (0.766→0.964 fedavg, all methods 0.95-0.96) while Tray4 (0.961→0.647) and Tray5 (0.919→0.444, BELOW chance) collapse.** (3) **MECHANISM PROVEN, exact swap**: the AUC-sign gate's safe set goes {ARI, PRI, nir_ratio_930_860} → {CTR2, NDRE, nir_plateau_norm, red_trough_depth} — **zero overlap**; the flip LOSES exactly the 3 anchors and GAINS exactly the 4 known inverters. Per-tray sign table shows Tray1 **AGREES with every other tray on PRI(−1)/ARI(+1)/nir_ratio_930_860(−1)** and disagrees only on the red-edge/chlorophyll family. **So flipping the LABELS inverts ALL ten coefficients — destroying 3 genuinely-universal anchors to repair 4 tray-idiosyncratic inverters — and cross-tray transfer dies with the anchors.** CORRECTED FRAMING: not "Tray1's P(y\|x) is inverted" (global, predicts the flip should fix it — it does not) but **"Tray1 inverts on the feature SUBSET {CTR2, NDRE, nir_plateau_norm, red_trough_depth} while staying consistent on {PRI, ARI, nir_ratio_930_860}"** — consistent with R53(ALE)/R59(gate) per-feature results, and the FIRST CAUSAL confirmation (destroy the anchors → transfer collapses), which independently validates the transfer-gate's design. OPEN: Tray3's jump to 0.96 suggests it is better discriminated by the CTR2/red-edge family than by PRI (would corroborate R47 cold-Tray3 ICL 0.090 anti-correlation + R56 Tray3 regularization benefit 1.10) — hypothesis, not yet probed. LLM arms (rb_showwork+SDAAP live, enhanced-LUMIR ICL) NOT RUN — no interpreter with `openai` present. | `flip_tray1.json`, `scripts/run_flip_tray1.py` |
| R61 | **CONTRACT ORACLE + retroactive row-independence audit — the invariant the whole harness silently rests on is CONFIRMED (no live leak), and the two gates that certify a label-echo are now closed** (NEW `tomato_fl/agent/contracts.py`: Gate protocol [MonotoneAxis, Shape, Finite, NoInputMutation, Deterministic, ColumnwiseNonDegenerate, RowIndependent, NoLabelLeak, BatchInvariantPrediction] vs Property protocol [DriftInvariance, Reference] — **Gates block, Properties score and NEVER block**; `ProbeData.from_arrays` uses stratified REAL rows + modality-appropriate pathological rows, not the clone's `rng.rand()*100+1` "reflectance-like" synthetic; `SuiteResult.repair_prompt` emits previous-source + named contract + expected-vs-observed numbers + a reproducing slice. NEW `tests/test_contracts.py` 26 tests; suite 158→**184 green**) | tomato 469×300 + milk 1224×256, 0-API | **(1) THE AUDIT PASSES — every real featurizer is row-independent, so `_core_matrix`/`build_ctx` featurizing ALL of X before splitting is leakage-clean, as silently assumed. Worst relative deviation over sampled+pathological rows: `features.compute_feature_matrix` **0.0** (exact — a literal per-row loop), `bspline_matrix` mean/none/l2/snv **9.1e-14 / 1.0e-13 / 4.6e-14 / 8.2e-15**, `milk_features.compute_milk_feature_matrix` **2.2e-16**. A genuinely row-DEPENDENT fn (band-wise standardisation) deviates at ~1e-1 ⇒ a ~12-order gap between float noise and a real violation; defaults rtol 1e-8 / atol 1e-9 sit in the middle (atol raised from 1e-10 to clear raw-coefficient B-splines' 3.6e-11 absolute).** (2) **HEADLINE — `def compute(X,y,wl): return y.reshape(-1,1)` passes EVERY existing gate** (ptp=1 non-degenerate ✓, finite ✓, deterministic ✓) **and the transfer gate certifies it at AUC 1.0 unanimous → `registered`; `NoLabelLeak` now catches it** (median |AUC−0.5| vs a RANDOM label permutation = 1.0 ≫ 0.45 margin — no honest function of X can track shuffled labels). An honest Fisher-band-selector passes. (3) `ColumnwiseNonDegenerate` rejects `[varying|constant]`, which the clone's `ptp(F,0).max()<=0` admits (it only fires when EVERY column is constant). (4) `BatchInvariantPrediction` catches transductive leakage — `fit_predict(Xtr,ytr,Xte)` blocks y_test but NOT X_test. (5) INCIDENTAL: `TomatoBSplineDomain`/`Custom28Domain.compute_features(X[[0]], meta)` return the FULL (469,k) matrix — identity passthroughs that **ignore their X argument**; not a leak (featurization happens in `__init__` via the row-independent fns above) but a latent trap for any caller passing a subset. | `tomato_fl/agent/contracts.py`, `tests/test_contracts.py` |
| R62 | **SpectralTask adapter reproduces R45 EXACTLY — and finds that "cold-LOTO" means TWO DIFFERENT THINGS across our two datasets** (NEW `tomato_fl/agent/task.py`: `SpectralTask` [= DataDomain minus compute_features; featurization is what the agent GENERATES so it must not live in the data object] + `from_domain` adapter + `Fold`/`EvalProtocol` fold generator lifted from `run_allengines_fed.cold_loto` + `run_robustness.build_ctx._sss` + `FeatureBank`/`DomainBank` + `core_matrix` [the agent-side twin of `evaluation._core_matrix`, same 7-tuple so `_proba`/`cold_loto`/`run_method` consume it unchanged]. NEW `tests/test_task.py` 18 tests; suite 184→**202 green**. Zero changes to `domain.py`/`evaluation.py`/any runner) | tomato + milk, 0-API | **(1) ADAPTER IS BIT-IDENTICAL on 4/4 domains** (TomatoSpectra, Custom28, TomatoBSpline, MilkNIR×{bspline,named}) — the full (F, names, subset, Fc, y, groups, ci) 7-tuple, same array through the same code path. **(2) R45 REPRODUCED EXACTLY through the SpectralTask path, all 6 methods to 4 dp**: fedavg_logistic 0.8336, nn_fedprox 0.7989, rulefit_linear 0.7755, fedsvm_svagg 0.7771, centralized_logistic 0.8409, centralized_svc_rbf 0.7467, random-split RBF-SVM 0.9655 — and every per-tray cell matches (T1 0.575/0.558/0.525/0.542/0.625/0.517). `EvalProtocol.cold_loto` folds match the runner's own (held, others, test_idx) on all 4 trays. **(3) THE FINDING — the two runners DISAGREE on the definition of cold-LOTO, and nothing documented it:** `run_allengines_fed.cold_loto` (tomato; R45/R46) trains on the **WHOLE** of every other client, while `run_milk_cold_loto.cold_classical` (milk; R36/R37) carves a 20% validation slice out of **every training client and trains on 80%** — and carves it **even when `tune=False`** (`tr = splits[c][0]` is unconditional), so the model genuinely sees 25% less data. Driving milk at train_frac=1.0 inflates cold AUC by **+0.002..+0.011**; at train_frac=0.8 **R36 reproduces EXACTLY for 3/4 methods** (fedavg 0.6596=0.6596, centralized 0.6830=0.6830, nn_fedprox 0.6925=0.6925; rulefit +0.0040 = the repro script calling `RM.fit_rulefit` directly rather than the milk runner's `_proba_fn`, not the adapter). **⇒ R45 and R36 are NOT the same protocol; the paper's protocol section must say so.** `EvalProtocol.cold_loto(train_frac=)` now makes it an explicit parameter instead of a constant accidentally baked into two runners. **(4) The task-agnostic claim is real today:** all 5 milk targets construct cleanly through one code path (Fat pos_frac 0.497 / Prot 0.487 / Lact 0.489 / Urea 0.435 / SCC 0.203, 8 week-clients each, labels auto-derived low_*/high_* vs healthy/mastitis) + tomato = **6 tasks over 2 modalities**. (5) INCIDENTAL: `Custom28Domain`/`TomatoBSplineDomain` are `is_spectral=False` — X is a 28-/10-col FEATURE matrix while `wavelengths` is the 300-band grid, so "canonicalizing" the axis would silently reorder feature columns; the task object now refuses to touch the axis unless X's columns really are bands. | `tomato_fl/agent/task.py`, `tests/test_task.py` |
| R63 | **Merged the two divergent band-math validators behind port-locks — and the divergence is FIVE-fold, not four; even `ratio` was a different function in each** (NEW `tomato_fl/agent/spec.py`: `SpectralIndexSpec` [canonical `bands_nm=(center,lo,hi)` so `bands_nm[0]` is the subject band for EVERY kind — one rule, no per-kind memory] + `SpectralValidator` [one evaluator, range DERIVED from the grid, `filter()` returns a `dropped` list instead of printing]. NEW `tests/test_spec.py` **24 port-locks**, every one pinning the new evaluator to an ORIGINAL at **rtol 1e-12** on that original's own grid. Suite 202→**226 green**) | tomato 380–1021 nm + milk 960–1690 nm, 0-API | **THE DIVERGENCE (all five axes measured, none previously documented): (1) band extraction — `features._R` = NEAREST SINGLE PIXEL vs `milk_features._band` = MEAN over ±6 nm; (2) continuum band order — `(lo,center,hi)` vs `(center,lo,hi)`; (3) continuum form — `1 − rf/cont` (ratio, dimensionless, scale-invariant) vs `b0 − cont` (difference, absorbance units); (4) modality — raw X vs `absorbance(T)` applied INTERNALLY; (5) NEW, missed by the design review — `EPS = 1e-9` (features) vs `1e-6` (milk_features).** So `ratio` differed on TWO axes at once (pixel-vs-window AND eps). **WHY IT MATTERS:** a silent mis-merge does not just return a wrong number — the value flows into `bootstrap.gate_and_template`, whose **AUC-SIGN sets the rule direction**, into `build_worked_example`, which renders that direction **INTO THE PUBLISHED LLM PROMPT**. Neither dataset ever exercises the other's path, so nothing would have caught a sign flip. **PORT-LOCKS ALL PASS at rtol 1e-12**, including the two decisive end-to-end cases: the **REAL shipped SDAAP bank** (`finalize_candidates`→`compute_new_columns`, the R26/R48 feature path) and the **REAL milk `MILK_FEATURES` bank** (`compute_milk_feature_matrix`). Also locked: nearest-pixel ≠ ±6 nm window (they are genuinely different functions); eps choice is material at small denominators; milk's window→nearest fallback. **A spec in tomato's `(lo,center,hi)` order now RAISES** (`lo < center < hi` — the guard milk had and tomato lacked) instead of silently mis-computing. Unified: `allow_bands: bool` → `"band" in kinds`; `normalized_difference`/`norm_diff`/`nd` aliased; one `ARITY` table replaces `_KIND_NEED` + `_n_operands`; range derived from the grid (index_bridge already did — its "380-1021 nm hard constraint" docstring is STALE; milk hardcoded it as a default arg in two signatures). **SCOPE DECISION (deliberate deviation from the plan): the legacy paths were NOT shimmed.** The plan called for `index_bridge`/`milk_features` to become thin shims, but rtol-1e-12 equivalence is not bit-identity — a 1e-12 shift could flip a rule's threshold comparison — and swapping the path R26–R48 depend on buys ZERO new capability today. `spec.py` is the AGENT's evaluator for NEW banks; the legacy paths stay byte-stable; the five-fold divergence is now **documented and pinned by tests** rather than silently divergent. | `tomato_fl/agent/spec.py`, `tests/test_spec.py` |
| R64 | **Opened a predictor slot and entered a federated ELM in the R45 table — the exactness contract holds on every real fold; the accuracy is the pre-registered LOSS** (NEW `tomato_fl/agent/predictors.py`: `fit_elm` [2 rounds — summed moments, then Gram sum — `beta = solve(sum_c H_c'H_c + lam*I, sum_c H_c'Y_c)`], `exactness_error`, `federates_exactly`, `elm_fit_predict`. NEW `tests/test_predictors.py` **16 tests**. Motivated by R26: the RAG's #1 retrieved paper for tomato recommends **TLBO-ELM** and the registry discarded it with *"No matching family"* — there was no predictor slot to route it to) | 28-rep, cold-LOTO, identical protocol to R45, 3 seeds, L=200 requested / clamped, lam=1e-2, 0-API | **(1) `fed_elm == pooled_elm` on all 4 real cold folds** (rel err 1.9e-11 – 9.6e-11 at cond ~4e4). **(2) ELM enters R45 at 0.7549 — 6th of 7, −0.079 vs fedavg_logistic 0.834; Tray1 0.544 (chance).** All three pre-registrations confirmed. **(3) The plan's own physics was wrong on BOTH halves** — "pinv fails at L≳200, ridge fixes it": pinv does *not* fail there, and ridge does *not* rescue rank deficiency (at L>n, lam=1e-9 it was **five orders WORSE** than pinv). The real failure mode is `L >= n_train`, and the fix is a **clamp** (`L = min(L, max(8, n_train//2))`), not a solver swap. **(4) The exactness METRIC was wrong** — elementwise `allclose(rtol=1e-9, atol=1e-12)` demands 1e-12 absolute on coefficients that are themselves ~1e-4, so it failed on **real** data (5.46e-11) while passing synthetic; the contract is relative to the solution ∞-norm. **(5) `max|d| ≈ cond×1e-17` fits synthetic gaussians but under-predicts the real 28-rep by 134× — a guide, not a law** | §14; `tomato_fl/agent/predictors.py` |
| R65 | **The drift Property reproduces R55 — but only as *retention*; the natural per-column formulation is not merely weaker, it ranks BACKWARDS, which kills "generate for invariance" as an objective** (`tomato_fl/agent/contracts.py`: `DriftInvariance` split into **`FeatureDriftStability`** [per-column marginal stability of feature VALUES] + **`DriftRetention`** [R55's own protocol: fit clean, score drifted]. Both are **Properties — they score and never block**, per R55. `DriftRetention` carries `MIN_N=120` and returns NaN + an explanation below it) | tomato full data (n=1296) for retention, m=40 probe for stability; modes gain/tilt/warp/combined @ L3; 0-API | **`DriftRetention` on full data reproduces R55 exactly** — warp: Fc **0.9849** > Fsc 0.7016 > Cbs **0.5990** (R55 ordering ✓); gain control = **1.0000** for every mean-normalised rep ✓. **`FeatureDriftStability` does NOT reproduce R55 at ANY n, and the failure is structural, not a tuning issue** — under warp it scores Cbs **0.9836 > Fc 0.9707**, the *opposite* ordering; tried two denominators (dF/ptp 0.1074 vs 0.0801; dF/sep 1.374 vs 1.336) and neither separates. **Retention depends on multivariate decision geometry; a per-column marginal statistic structurally cannot see it.** Consequence: an agent cannot be given "maximise feature stability" as a generation objective — the only honest signal costs a full fit. **Also measured: at probe scale (m=40 → 20 test rows) accuracy quantises to 0.05 and retention returns >1.0 noise** — hence the MIN_N refusal rather than a number that looks like a result | §14; `tests/test_contracts.py` |
| R66 | **Contract-verified codegen, clean-room — and the retroactive audit convicts exactly ONE of the 7 functions the old gates certified: a supervised selector whose feature DEFINITION is a function of the test labels** (NEW `tomato_fl/agent/sandbox.py` [AST allow-list + restricted exec + **subprocess around EVERY execution**, not just validation] + `tomato_fl/agent/codegen.py` [one `KINDS` table; cache key covers description|model|papers|**suite digest**; repair delegates to `SuiteResult.repair_prompt`]. NEW `SameShapeAsInput` gate; `preprocess` is now RowIndependent by choice. NEW `tests/test_sandbox.py` (26) + `tests/test_codegen.py` (22). Suite 244→**292 green**) | replay of the predecessor's `generated_dsp/` + `generated_dsp_milk/` caches (7 fns, all `status: registered`) against the new suite; tomato + milk grids; 0-API — same cached source, stricter oracle | **(1) 6/7 still pass; `fisher_band_selection` is REJECTED on RowIndependent** (max|d| 1.85e4 at col 7). It passed the old AST gate, the old probe (finite/non-constant/deterministic) AND the AUC-sign transfer gate. Note WHICH gate catches it: **not NoLabelLeak** — it never returns y and permuting y does destroy its score, so it is honest by that test. It picks its 8 bands using every row's label, so under `_core_matrix` (featurize all of X, THEN split) the feature *definition* depends on the test labels. **This is the first live instance of the invariant the whole harness silently assumes.** **(2) THE LEAK COSTS NOTHING HERE — my own framing was wrong.** Measured (in-fed 70/30, 20 paired seeds): select-on-all-labels **0.6621** vs select-on-train-only **0.7039** → optimism **−0.0418**, and the leaky variant is WORSE in **19/20** seeds. Diagnosed rather than reported: pooled-Fisher's top-8 is **931/933/935/938/942/944/947/953 nm — eight adjacent bands spanning 10 of 300 columns**, i.e. one feature reported as eight (σ2/σ1 = 0.12); train-subset noise scatters picks into 405/631/690 nm and accidentally REGULARISES by diversifying (σ2/σ1 = 0.51). Control (one band per 50 nm, decorrelated) shrinks the gap to −0.0138 at 8/20 seeds ≈ no effect. **At n=469, p=300, k=8 the Fisher ranking barely moves when you add the test 30% (8/8 overlap on 2 of 5 seeds) — there is nothing to memorise.** Textbook selection-leak optimism needs p>>n; we don't have it. So the contribution is that the invariant is now CHECKED, NOT that checking it recovered points. **(3) A GAP THE SUITE STILL HAS, named:** `ColumnwiseNonDegenerate` passes the 8-adjacent-band block (each column varies) — per-column non-degeneracy cannot see collinear near-duplicates. Same structural lesson as R65: marginal statistics don't see multivariate geometry. **(4) THE PRE-REGISTERED FALSIFIER (plan risk R2) FAILED, as pre-registered — 6/6 plausible-wrong corruptions REGISTER** (MTVI1 coeff 2.5→1.5, bands 550↔670 swapped, sign flipped; RDVI denom +→−; TCARI 0.2→0.4; MSAVI 8→6), alongside 4/4 published forms. **Claim reworded per the plan's own instruction: a safety net with a narrow correctness core, NOT an oracle.** Structure is machine-checked; semantics are not, because the only contract that could catch these (`Reference`) needs a trusted implementation to diff against — exactly what you lack when generating something new | §15; `tomato_fl/agent/{sandbox,codegen}.py` |
| R67 | **Task-agnostic agent: ONE unchanged pipeline over 6 tasks / 2 modalities — and the 6-way accuracy spread is CHEMISTRY, exactly as pre-registered from band physics** (NEW `tomato_fl/agent/registry.py` [grid → curated bank; the first registry in the repo — the mapping was hardcoded per `DataDomain` subclass] + NEW `scripts/run_agent.py` [`--data <csv> --question '...' --target Fat --groups SET`, no domain class]. This also finally ADOPTS `spec.py` in production: R63 port-locked the merged evaluator and then left it with zero callers outside tests. NEW `tests/test_registry.py` (33). Suite 292→**325 green**) | milk × {Fat, Prot, Lact, Urea, SCC} + tomato bacterial spot; in-fed 70/30 + cold-LOTO, 3 seeds; predictions written to `PREREG_phase7.md` BEFORE any run | **(1) THE PRE-REGISTERED ORDER IS EXACT: Fat 0.852 > Prot 0.707 > Lact 0.653 > Urea 0.570 > SCC 0.544**, spread **0.308** (pre-registered Fat−SCC ≥ 0.20 ✓). Read as LIFT over each target's own majority baseline: Fat **+0.349**, Prot +0.194, Lact +0.143, SCC +0.043, **Urea +0.005 (dead null)**. The pipeline is constant across rows, so the spread is the analyte's NIR detectability, not engineering. **(2) THE TRANSFER GATE REPRODUCES THE SAME RANKING FROM AN INDEPENDENT STATISTIC** — anchors unanimous on every fold: Fat 8/8, Prot 8/8, Lact 4/8, **Urea 0/8, SCC 0/8**. No feature has a consistent cross-client direction for the two null targets. **(3) LLM: routing 5/5, physics 1/5.** Given the question + all 5 columns it picked the right target every time. Its pre-accuracy detectability call was [yes, yes, yes, yes, weak] — near-constant, one bit of information; Spearman +0.707 (p=0.182, n=5) driven ENTIRELY by the single SCC='weak'. **It got SCC right for the qualitative reason (no NIR band exists at any wavelength) and Urea wrong for the quantitative one**: it said *"N-H first overtone ~1500-1650 nm, which lies within the 960-1690 window"* — a CORRECT statement about band POSITION — but urea is 28 mg/dL ≈ 0.028% w/v, **126× weaker than Fat's 3.54%**, and sits under the water O-H envelope. The model checks whether a band EXISTS in range; it does not weigh CONCENTRATION. Same shape as R47/R49/[lumir-repro]: a literature retriever, not a quantitative engine. **(4) FOUR DEFECTS IN MY OWN NEW CODE, caught by an adversarial review (19 agents, 9 confirmed / 4 refuted) and by a test I wrote expecting to pass** — see §16. The worst: `covers()` was a pure EXTENSION test, so `resolve(200-3400 nm)` returned **nir_transmittance** — the module confidently resolved exactly the Raman-grid case its docstring promised to refuse | §16; `tomato_fl/agent/registry.py`, `scripts/run_agent.py` |
| R69 | **Phase A of the hybrid pivot: a 5-stage spectral novelty-verification gate, 0-API — and it convicts the project's own "discovery" GRR as a rediscovery** (NEW `tomato_fl/discovery/{catalogue,canonicalize,stats,gate}.py` + `scripts/run_gate_acceptance.py`; NEW `tests/test_discovery_catalogue`(5)/`test_canonicalize`(8)/`test_discovery_stats`(6)/`test_novelty_gate`(3) = **22 green**, full 0-API suite green [only failures are the pre-existing `torch`-missing collection errors]. Reuses `agent/spec.SpectralIndexSpec` [18/30 named indices port-locked to `features.py` at rtol 1e-9], `anchors.consistent_features` [Stage 5], `index_bridge._clean_template` [canonicalization]) | 469 tomato spectra, `clip_saturation=False`; 35 planted KNOWN (30 named + GRR=R573/R696 + 2 band-offset greenness variants + 2 random ratios/NDs) vs 6 synthetic NOVEL (grounded 2nd-deriv curvatures + a continuum-depth ratio); within-client permutation `n_perm=1000` + BH-FDR | **(1) Stage-3 rediscovery detection is PERFECT: recall 1.000 / precision 1.000 / false-rediscovery-rate 0.000 (tp/fp/tn/fn 35/0/6/0).** **(2) The novelty definition FALLS OUT of the data: "novel" = (a) not a named index (structural OR monotone-numeric via |Pearson|+Spearman vs a DATA-DRIVEN null, thr 0.972) AND (b) not a trivially enumerable simple band ratio/ND (structural-kind, grid-independent).** A fixed corr≥0.95 was rejected (guardrail G2 — vegetation indices are collinear by construction); the null is calibrated from random band templates (false-rediscovery 2%). **(3) GRR=R573/R696 is flagged `family` (trivially enumerable) — it numerically DECORRELATES from every named index (max 0.72, R696 on the steep red edge) yet is a simple ratio.** Confirms R26/R48 + the mid-2026 audit: the LLM proposes rediscoveries, not novelties. **(4) 4/6 synthetic novels PROMOTED (novel+grounded+BH-significant+cross-site-replicating): curvatures @940 nm disease dip / @680 red well / @550 green + a continuum-depth ratio.** Genuine novelty must be structurally richer than a simple ratio. **(5) Make-or-break milestone (plan Phase A) PASSED before any generator/federation exists** | Phase A of [`docs/11`]; `00_eda/gate_acceptance.json`; `tomato_fl/discovery/` |
| R70 | **Phase B: replaced the SDAAP `index_bridge` substring/mechanism lexicon with canonical-form resolution — the TCARI→Tray1-inverter fan-out is gone** (NEW `tomato_fl/sdaap/index_library.py` [`match_named`: a recommendation's FORMULA canonicalized to a `SpectralIndexSpec` and structurally matched to the catalogue, grid-independent]; `index_bridge.finalize_candidates` now (a) maps a near-named formula to the named feature, (b) DROPS mechanism/technique-only recs instead of fanning them into a family. Removed `MECHANISM_FAMILIES` + `_family_for`. NEW `tests/test_index_library.py` (6). `torch 2.8.0+cpu` installed → the 4 pre-existing collection errors + 2 failures now green) | deterministic, 0-API; recommendation dicts on the 380–1021 nm grid | **(1) TCARI (name "...Chlorophyll...(TCARI)" + compound formula) now injects ZERO features (was → [CTR2, red_trough_depth, CIgreen, Cl_rededge, NDRE], i.e. it silently added CTR2+NDRE, the Tray1 inverters — the exact mid-2026 adversarial finding).** **(2) The 25 existing SDAAP tests all still pass** — exact-name, word-boundary alias, OOR-drop, compound-reject, new-index-no-shadow behaviours preserved; only the mechanism fan-out changed. **(3) A formula that canonically IS a named index (e.g. `(R802-R672)/(R802+R672)` ≈ NDVI) now routes to the existing feature instead of creating a near-duplicate 'new' column.** Full non-torch suite + torch suite green | Phase B of [`docs/11`]; `tomato_fl/sdaap/index_library.py`, `index_bridge.py` |
| R71 | **Phase C: an evolutionary feature-discovery loop (LLM-FE/FunSearch style) proposes structurally-rich transfer-safe composites — "novel" by the gate, with winner's-curse optimism made explicit** (NEW `tomato_fl/discovery/{program,mock_operator,evolve}.py` + `scripts/run_discovery.py`; NEW `tests/test_evolve_mock`(6). `program` = a typed ROW-INDEPENDENT, canonicalizable grammar [ratio/nd/continuum/curvature/composite]; `mock_operator` = a deterministic CODE-emitting operator (guardrail G1 — NOT the BlackBoxLLM label mock); `evolve` = islands + migration + leakage-clean transfer fitness `stats.nested_cv_auc`. Wired `CODEGEN_ALLOWLIST` `feature`/`supervised_feature` entries [predictor stays UNBUILT]. Real-LLM operator is a drop-in) | tomato 469, mock operator, 4 islands × 12 pop × 8 gen, seed 0; reward = LOTO transfer AUC on TRAINING trays only | **(1) Top programs reach transfer fitness ~0.90, all structurally-rich composites of the PRI (531/570), red-edge (700/705) and NIR-dip/water (930/940/970) regions — the project's universal-anchor bands.** **(2) 20/20 → gate `novel` + promoted WITHIN-SITE, but this is SELECTION OPTIMISM (fitness selected for transfer on the same data the within-site gate checks); the honest number is R72's held-out survival.** **(3) Deterministic (same seed → identical population); every survivor passes row-independence + physical grounding** | Phase C of [`docs/11`]; `00_eda/discovery.json`; `tomato_fl/discovery/` |
| R72 | **Phase D: the cross-site SURVIVAL RATE of discovered novel features IS the shift wall — 1.0 on normal trays, 0.0 on the concept-inverted Tray1, and the failure is the KNOWN inversion, not spuriousness** (NEW `tomato_fl/discovery/{federated,external_domain}.py` + `scripts/run_survival_rate.py`; NEW `tests/test_federated_discovery`(3)/`test_external_domain`(2). `federated` = the wire contract G5 [ONLY per-candidate AUC/permutation-p scalars + per-feature moments + a k×k feature Gram leave a client; `assert_wire_safe` enforces it; exact fed-Gram == pooled]; `external_domain` = a swappable adapter for PMC10175501 cropped to 380–1021 nm (G4), DATA-PENDING [download needs user action]. `torch 2.8.0+cpu` installed → whole suite 372 green) | internal LOTO as the honest replication testbed: discover on N−1 trays (leakage-clean), test survival on the held tray; survive = held-out direction agrees with training majority AND permutation-p clears BH; seed 0 | **(1) SURVIVAL: held-Tray3/4/5 = 1.00; held-Tray1 = 0.00 — failure split 25/25 `inverts_on_holdout`, 0 `not_significant`, so the zero is the concept inversion, NOT spurious-feature prevalence (G4).** **(2) Overall 0.737 incl-Tray1 / 1.00 excl-Tray1 — the survival rate mirrors the project's headline cold-LOTO 0.738 baseline: the METHOD reproduces "the shift is the wall" through a novel-feature-discovery lens.** **(3) The internal 1.0/0.0 split is clean because trays share instrument+cultivar (only Tray1 is concept-shifted); a cross-instrument/cultivar survival rate needs the external cohort (wired, pending download). All 4 phases integrate; 372 tests green** | Phase D of [`docs/11`]; `00_eda/survival_rate.json`; `tomato_fl/discovery/{federated,external_domain}.py` |
| R73 | **Adversarial review of the discovery package (GO-WITH-FIXES): the survival "1.0/0.0" was seed-fragile + inflated (eff-rank ~2 counted as ~23); corrected, and 3 real bugs fixed** (fixes across `discovery/{stats,gate,federated,canonicalize}.py`, `sdaap/index_bridge.py`, `scripts/run_{survival_rate,gate_acceptance}.py`; 64 discovery/sdaap tests green, full suite 372) | independent adversarial reviewer over ~1500 LOC; then LOTO survival re-run over DE-DUPLICATED (|corr|<0.9) representatives across 3 seeds; noisy-NDVI-twin recall added to the gate acceptance | **(1) LEAKAGE-CLEAN confirmed** — the reviewer traced the survival protocol end-to-end: the held tray never enters discovery fitness / screen fit / holdout p (every program is row-independent). BH, within-client permutation, nested-CV verified correct. **(2) HONEST survival (de-duplicated, 3 seeds): normal-tray mean 0.945 [range 0.75–1.0], Tray1 mean 0.083 [0.0–0.125]; EFFECTIVE RANK ~2 — the ~22 "novel" programs are ~2 independent signals, now reported not counted as 22. The qualitative split (normal replicate; Tray1 inverts) is robust; the exact 1.0/0.0 was a seed-0 artifact.** **(3) Numeric rediscovery-tier recall MEASURED: catches noisy NDVI twins to ~0.98 corr, MISSES a 0.957-corr twin (passes as novel) — the collinearity limit quantified, per G2 (measure, don't claim). "Novel" is largely structural (not-a-simple-ratio + not-a-named-index).** **(4) Bugs fixed: `acat_combine` was pinned to 1.0 by single-class Tray2 (now excluded); canonical routing tol 12→5 nm (was silently absorbing red-edge-offset new formulas onto named bands); Stage-1 now re-checks row-independence + pre-sanitize non-finite fraction (was vacuous) and fails-closed on unwired `source`; tautological wire-safety assert fixed** | review + fixes; `00_eda/{survival_rate,gate_acceptance}.json`; `tomato_fl/discovery/` |
| R74 | **Full hybrid-pipeline CLASSIFICATION on the tomato disease task (the end-to-end run): adding evolutionarily-discovered novel features to the literature/known indices moves cold-LOTO accuracy by ~0 — the METHOD-not-accuracy thesis demonstrated through the WHOLE pipeline, not just components** (NEW `scripts/run_hybrid_classification.py`; leakage-clean per-fold novel discovery on TRAIN trays only, then known∪novel → pooled-train L1-logistic downstream; 3 seeds) | cold-LOTO over dual trays {1,3,4,5}; arms = known (30 indices) / novel-only / hybrid; seeds 0,1,2 | **(1) known-only cold MEAN = 0.730 (rock-stable across 3 seeds) — matches the project's FedAvg full-spectrum baseline 0.738, so the unified pipeline WORKS end-to-end and lands at the saturated ceiling.** **(2) hybrid cold MEAN = 0.728 / 0.730 / 0.733; Δ vs known = −0.002 / +0.000 / +0.003 → ~ZERO across seeds. Adding novel discovered features adds NO cold-transfer accuracy.** **(3) novel-only = 0.725 / 0.654 / 0.646 — always ≤ known (confirms R48: novel-only underperforms).** **(4) Tray1 collapses to ~0.40 (below chance) in EVERY arm — the concept inversion is feature-invariant.** The end-to-end classification confirms the whole premise: accuracy is saturated, novel features don't move it, so the contribution is the novelty-verification METHOD + federated protocol + survival-rate | end-to-end validation; `00_eda/hybrid_classification.json`; `scripts/run_hybrid_classification.py` |
| R75 | **The ACTUAL LLM-driven discovery run (not the mock): NaviGator llama-3.3-70b as the mutation operator proposes physically-motivated structurally-rich features — red-well curvature, the 940 nm disease-dip continuum depth, red-edge depth, PRI** (NEW `tomato_fl/discovery/llm_operator.py` [prompts the LLM with task + physics + known-indices-to-AVOID + parent scores; parses a JSON DSL into the typed grammar; defensive top-up] + `scripts/run_discovery_llm.py`; NEW `tests/test_llm_operator.py` (3, offline). `evolve` now passes parent fitness in context) | LIVE NaviGator, model llama-3.3-70b-instruct, temp 0.8, max_tokens 2000; bounded 2 islands × 8 pop × 3 gen; 8 query calls | **(1) GENUINE LLM search: 8 live calls, 88% of proposals (36/41) LLM-authored + parsed, 12% grammar top-up.** **(2) The LLM proposes DIFFERENT, more physically-interpretable features than the deterministic mock: `curv(680,690,700)` (red chlorophyll-well curvature), `depth(940;920,960)` (the documented ~940 nm disease NIR dip as a continuum depth), `depth(700;680,720)` (red-edge depth), `R531/R570` (PRI), combined via ratio/diff.** **(3) Top transfer fitness 0.826 — LOWER than the mock's 0.897 (the mock over-fit transfer by recombining ~2 axes; the LLM explores more diverse grounded forms). All categorised novel + within-site promoted (same selection-optimism caveat as R71).** **(4) CORRECTION to R71: those "discovered features" were the deterministic-MOCK outputs; the LLM operator was built but not run until now. This is the real LLM-FE-style run the pivot called for** | live LLM; `00_eda/discovery_llm.json`; `tomato_fl/discovery/llm_operator.py` |
| R76 | **gpt-oss-120b as the discovery operator — 100% LLM-authored, and the novelty gate CATCHES rediscoveries in LIVE LLM output** (`scripts/run_discovery_llm.py gpt-oss-120b`; max_tokens 6000 for the reasoning model — else `content` returns empty) | LIVE NaviGator gpt-oss-120b, temp 0.8, bounded 2 islands × 8 pop × 3 gen, 8 calls | **(1) 8 calls, 40/40 proposals LLM-authored (0 grammar fallback) — a fully LLM-driven search, cleaner than llama's 88%.** **(2) Features emphasise CURVATURE at meaningful bands — red-edge `curv(710..750)`, NIR-plateau `curv(880,900,920)`, green `curv(520,540,560)` — plus PRI `(R570−R531)/(R570+R531)` and 940–970 nm disease-dip continuum depths.** **(3) THE GATE DID ITS JOB ON LIVE LLM OUTPUT: it flagged `(R685−R970)/(R685+R970)` as `family` (trivially enumerable) and `ratio(R550/R670, R750/R710)` as `named_numeric` (rediscovery of a known index) and did NOT promote them — the harness filtering real LLM rediscoveries, i.e. the core METHOD contribution demonstrated end-to-end on a live model.** **(4) Top fitness 0.808 (< llama 0.826 < mock 0.897): a more diverse/grounded search has lower raw transfer fitness; still no accuracy win over known indices (R74)** | live LLM; `00_eda/discovery_llm_gpt-oss-120b.json` |
| R77 | **The gpt-oss LLM-discovered features put through the ACTUAL downstream classifier (answering "did the LLM run classify?"): they classify but do NOT beat known indices — hybrid cold 0.715 vs known 0.730 (Δ −0.015), novel-only 0.617** (`scripts/run_hybrid_classification.py gpt-oss-120b`: per-fold LEAKAGE-CLEAN gpt-oss discovery on train trays, then known/novel-only/hybrid feature sets → pooled-train L1-logistic) | cold-LOTO, seed 0; 24 live gpt-oss calls, 100% LLM-authored (80/80 parsed) | **(1) CLARIFICATION: the discovery runs R75/R76 did NOT classify — they scored each feature by SINGLE-feature transfer AUC + gated novelty. THIS run trains the multi-feature classifier on the LLM feature set.** **(2) known cold MEAN 0.730 (≈ baseline 0.738); hybrid 0.715 (Δ −0.015 — novel features marginally HURT via added redundant dimensions the L1 head doesn't fully prune); novel-only 0.617 (LLM features alone classify worse than the known indices).** **(3) Tray1 ~0.40 in every arm. Same conclusion as R74's mock run: LLM-discovered novel features add no cold-transfer accuracy — the saturation / METHOD-not-accuracy thesis holds under the real LLM search** | end-to-end LLM classification; `00_eda/hybrid_classification_gpt-oss-120b.json` |
| R78 | **Domain-specific prompt STEERS the LLM: naming BST (Xanthomonas perforans, on seedlings) + its pathophysiology shifts gpt-oss proposals from generic red-edge/NIR curvature toward water-soaking (970 nm) + necrosis-depth + carotenoid features** (`llm_operator.py` prompt corrected: tomato seedlings; BST bacterial mechanism — water-soaked lesions→water/NIR, pheophytin/necrosis→chlorophyll well + red edge, carotenoid/anthocyanin stress) | LIVE gpt-oss-120b, bounded 2×8×3, 8 calls, temp 0.8; compared to the generic-prompt run R76 | **(1) Clear QUALITATIVE shift: the BST-aware run's top features are dominated by the WATER band as a continuum depth `depth(970;950,990)` (recurring), water-soaking NDs `(R800−R970)/(R800+R970)`, carotenoid `depth(510;470,560)`, and necrosis depths at the chlorophyll well/red edge — matching the added pathophysiology. The generic run (R76) favoured PRI + red-edge/NIR-plateau CURVATURE.** **(2) The shift is PERVASIVE (water-970 across many features), so it is a real steer, not just sampling noise — but temperature 0.8 is uncontrolled, so single-run attribution is only partial.** **(3) Fitness is LOWER (top 0.697 vs 0.808): the BST-mechanism features are LESS transfer-discriminative here than the generic PRI/curvature composites.** **(4) No accuracy implication — these overlap the known BST indices (NDWI970 water-soaking, NPQI pheophytin, CRI carotenoid), so per R74/R77 they won't beat them: the LLM re-derives the known BST mechanisms (recombination, not novelty)** | prompt-steering; `00_eda/discovery_llm_gpt-oss-120b.json` |
| R79 | **Logistic regression on 3 representations (head FIXED): B-spline > raw >> novel-only-LLM. The LLM's novel-only features are the WORST representation — because "novel" excludes the known-good indices by construction** (NEW `scripts/run_repr_comparison.py`; StandardScaler + L2 LogisticRegression throughout; per-fold LEAKAGE-CLEAN gpt-oss discovery for the novel arm; 30 LLM calls, 98/100 authored) | in-fed (per-client 70/30) + cold-LOTO; seed 0 | **(1) cold-LOTO MEAN: B-SPLINE(10) 0.862 > RAW(300) 0.803 > NOVEL-LLM(14) 0.604. in-fed: bspline 0.936 > raw 0.908 > novel 0.688.** **(2) B-spline is best AND transfers to the inverted Tray1 (cold 0.792) far better than raw (0.567) or novel (0.292) — matching the project's 'only B-spline linear terms break 0.90' finding.** **(3) Novel-only is worst by a wide margin, in-fed AND cold — EXPECTED: the novelty gate EXCLUDES the known discriminative indices (PRI, NIR ratios, water/pheophytin) by design, so novel-only discards the primary signal; its ~14 features are also only ~2 effective signals (redundant).** **(4) Confirms the thesis from the representation angle — the LLM's novel features are NOT a competitive standalone representation; classical reps (raw, B-spline) dominate. (Head is pooled-train, a ceiling vs FedAvg; relative ranking is the point.)** | representation comparison; `00_eda/repr_comparison.json` |
| R80 | **Disabling the novelty gate for the LLM arm makes NO difference — CORRECTS R79's interpretation: the LLM feature arm is weak from representational NARROWNESS, not because the gate filters good features** (`run_repr_comparison.py` extended: novel_only [gate ENABLED] vs llm_all [gate DISABLED = all top-15 evolved], SAME discovery, head-fixed logistic) | gpt-oss-120b, in-fed + cold-LOTO, seed 0; 30 LLM calls, 100% authored | **(1) novel_only ≈ llm_all: in-fed 0.759 = 0.759; cold 0.618 vs 0.616 — indistinguishable per-tray too.** **(2) The gate removed only ~1.0 of the top-15 features per cold fold as a rediscovery, and adding it back did NOT help. So R79's hypothesis ("novel-only is worst because the gate excludes the known-good indices") is REFUTED — the gate is not the bottleneck.** **(3) Both LLM arms stay far below B-spline (cold 0.862) and raw (0.803). The real limit: ~15 evolved scalar composites are a narrow, ~2-effective-signal representation that cannot span the spectrum the way 300 raw bands or a 10-D B-spline basis do.** **(4) Reinforces the thesis: the LLM's value is NOT as a standalone representation; the gate's value is the METHOD (catching rediscoveries, R76), not boosting a classifier** | gate on/off; `00_eda/repr_comparison_nogate.json` |
| R81 | **Giving the LLM a DATA-derived per-wavelength discriminability profile (not raw spectra) steers it onto the real signal — but it re-derives the KNOWN features (PRI, the 944 nm dip), not better novel ones** (NEW `llm_operator.spectral_summary`: a 28-band TRAIN-ONLY profile [standardized mean diff d, single-band AUC, cross-site consistency] injected into the prompt; `run_discovery_llm.py <model> data`) | LIVE gpt-oss-120b, data-grounded, bounded 2×8×3, 8 calls; central run (full-data profile, no eval split) | **(1) The profile pinpoints 944 nm as the strongest AND only fully cross-tray-consistent band (d=−0.73, AUC 0.30, cons 4/4), plus red 600–650 (diseased brighter → chlorophyll loss) and NIR 750–920.** **(2) The LLM LOCKED ONTO it: `depth(945;920,970)` recurs across the top features, and its single highest-fitness proposal is `R531/R570` = PRI (0.820), which the gate correctly flags as a `named_numeric` REDISCOVERY. Data access makes the LLM re-derive the known-best index + the known disease band.** **(3) Top NOVEL fitness ~0.719 — NOT better than the non-grounded run (R78 ~0.697). Data-grounding improves TARGETING, not novel-feature quality.** **(4) On the hypothesis "few known indices restrict generation": generation was NOT information-starved — the discriminative signal is finite and already captured by known indices, so given the data the LLM converges ONTO them (recombination), rather than finding new better signal** | data-grounded LLM; `00_eda/discovery_llm_gpt-oss-120b_datagrounded.json` |
| R82 | **Confirmed (option a): data-grounding does NOT improve the LLM feature arm's classification — data-grounded novel cold 0.590 vs non-grounded 0.618 (R79/R80), both far below raw 0.803 / B-spline 0.862** (`run_repr_comparison.py gpt-oss-120b data`: per-fold TRAIN-ONLY discriminability profile injected, leakage-clean; StandardScaler+L2 logistic held fixed) | cold-LOTO + in-fed, seed 0; 30 gpt-oss calls, 100% authored | **(1) Data-grounded novel_only cold 0.590 / in-fed 0.773; llm_all (gate off) cold 0.590 / in-fed 0.730 — NO gain over the non-grounded run (~0.618), marginally lower.** **(2) Grounding produced FEWER features (5–6 vs 13): the LLM converged onto the 944 nm dip + PRI signal (R81), so the surviving set is even NARROWER — hence no better as a representation.** **(3) Settles the hypothesis: giving the LLM the data does not lift classification. The ceiling is representational (a handful of scalar composites cannot span the spectrum) AND the disease signal is already captured by known indices / full-curve reps. raw 0.803 and B-spline 0.862 remain far ahead** | data-grounded classification; `00_eda/repr_comparison_datagrounded.json` |
| R83 | **Option (b): feeding CLASS-MEAN reflectance CURVES (the richest data context) gives the LLM its highest single-feature fitness (0.908) and marginally its best novel classification (cold 0.637) — but STILL far below raw 0.803 / B-spline 0.862** (NEW `llm_operator.class_mean_curves` [56-band self-normalised healthy-vs-diseased SHAPE, train-only]; `run_discovery_llm.py <m> curves`, `run_repr_comparison.py <m> curves`) | LIVE gpt-oss-120b; central discovery (8 calls) + leakage-clean cold-LOTO classification (30 calls) | **(1) DISCOVERY: curves grounding produced the highest-fitness NOVEL features of ANY run — `ratio(depth(690;650,730), curv(720,760,800))` 0.908, `ratio(depth(531;500,560), curv(720,760,800))` 0.893 — beating even the deterministic mock (0.897) and all prior LLM runs, and genuinely novel (not PRI rediscoveries).** **(2) CLASSIFICATION: curves-novel cold 0.637 > profile 0.590 (R82) ≈ non-grounded 0.618 (R79); the BEST novel variant, but the gain is ~0.02 (within seed/temperature noise) and still ≪ raw 0.803 / B-spline 0.862. Tray1 collapses hardest (0.267).** **(3) Verdict on "give the LLM the data": richer context measurably helps single-feature TARGETING/fitness and marginally helps classification, but does NOT make the LLM features a competitive representation — the representational ceiling (a few scalar composites can't span the spectrum) + the finite/known disease signal dominate** | option (b); `00_eda/{discovery_llm_gpt-oss-120b_curves,repr_comparison_curves}.json` |
| R84 | **Integrating B-splines into LLM discovery (features on SMOOTHED spectra + a B-spline∪novel hybrid) does NOT robustly beat B-splines — hybrid 0.869 [0.855–0.880] vs bspline 0.862 over 3 seeds; the seed-0 0.880 was noise** (NEW `scripts/run_bspline_integration.py`: LLM features computed on B-spline-SMOOTHED spectra [row-independent denoise, n_basis=16], grounding reverted to (a)-profile; + a bspline-coeffs∪novel hybrid arm; head-fixed logistic) | LIVE gpt-oss-120b, cold-LOTO, seeds 0/1/2; ~24 calls/seed | **(1) Smoothing gave the novel arm a marginal, seed-fragile bump: novel_smooth 0.695/0.584/0.601 (mean 0.627) vs ~0.62 non-smoothed — not robust.** **(2) Hybrid bspline+novel = 0.880/0.855/0.872 (mean 0.869) vs bspline 0.862 — TIED within noise (seed 1 is BELOW bspline). The seed-0 0.880>0.862 was a single-seed artifact, caught by multi-seed (echoes the R79→R80 lesson).** **(3) Consistent micro-signal: the hybrid improves the HARDEST tray (Tray3: bspline 0.757 → 0.793/0.820/0.847 across seeds) but drops Tray4/5 slightly — net neutral. The deterministic-MOCK hybrid HURT (0.808).** **(4) Verdict: even smoothed + hybridised, the LLM features are non-additive to B-splines; B-spline (0.862) and raw (0.803) remain the representations, and the LLM's value is not predictive** | B-spline integration; `00_eda/bspline_integration.json` |
| R85 | **`docs/12` improvement #2 (P1, the enabler): a discovery RUN-LEDGER + a 0-API RE-GATE — a paid LLM discovery run is now re-scorable for FREE, and re-gating reproduces IDENTICAL verdicts** (NEW `tomato_fl/discovery/ledger.py` [`RunLedger` JSONL persisting per-call prompt+reply+parsed+fallback and per-run the FULL evaluated trace; `parse_describe` = the exact inverse of `Program.describe()`, paren-depth-aware for nested composites] + `scripts/regate_from_ledger.py`; wired `LLMOperator(ledger=)` + `evolve(ledger=)`; NEW `tests/test_ledger.py` (4)) | 0-API; mock discovery (seed 0) -> ledger -> re-gate | **(1) The load-bearing guarantee HOLDS: re-gating reconstructs the typed programs from the ledger and returns the SAME (category, is_novel, promoted) for every one — `test_ledger` asserts it, and on the real tomato mock run `regate_from_ledger.py` rebuilt 223 evaluated programs and re-gated the top-15 (0.897/0.887/0.881... identical fitness+category+promoted) with ZERO LLM calls.** **(2) Closes the CLAUDE.md rule-4 "persist prompts" gap and is the hard dependency for #1's re-score and #7's free multi-seed. `describe()` round-trips exactly because grammar bands are integer-valued (asserted).** | `docs/12` #2; `tomato_fl/discovery/ledger.py`, `scripts/regate_from_ledger.py` |
| R86 | **`docs/12` improvement #11 (P2): algebraic simplification before rediscovery canonicalization — composites that are a simple ratio IN DISGUISE no longer escape as 'novel'** (NEW `Program.canonical_spec()` [provably-exact, positivity-safe collapses: ratio-of-ratios sharing a band, reciprocal-pair `nd`; fires ONLY when both leaves are plain `Ratio` over raw bands, since `Combine('ratio')` uses `a/(|b|+e)`]; `evolve` now sets `spec=canonical_spec()`; planted composites + a pre/post A/B in `run_gate_acceptance.py`; NEW `tests/test_canonical_spec.py` (5)) | 0-API, 469 tomato spectra, seed 0 | **(1) THE FIX: of 4 planted disguised composites, escaped-as-novel BEFORE=3 -> AFTER=0 — including the exact `discovery.json` example `nd(R930/R700, R700/R930)` (a monotone reparameterization of R930/R700, Spearman=1), now flagged `family`.** **(2) Stage-3 confusion stays tp/fp/tn/fn = 39/0/6/0 (recall/precision 1.0); the genuine curvature novels (curv940_dip etc.) are STILL promoted — the collapse touches only `spec`, never `to_column`/fitness.** **(3) Strengthens the "genuinely new indices" claim that is Tomato's differentiator from LLM-FE/CAAFE (which re-derive NDVI); the noisy-twin statistical boundary at `canonicalize.py:169-178` is separate and unchanged** | `docs/12` #11; `tomato_fl/discovery/program.py`, `scripts/run_gate_acceptance.py` |
| R87 | **`docs/12` improvement #5 (P2): complexity reporting — `Program.complexity()` (defined, never read) is now surfaced next to every promoted feature; interpretability is the product** (added `complexity` to the `Discovered` dataclass via `program.complexity()`, emitted in `run_discovery*.py`; **sort key UNCHANGED** — no parsimony penalty in-loop, which would starve the rich-composite discovery the gate exists to produce) | 0-API | **(1) The mock top novels span complexity 3–7 (e.g. `diff(R570/R531, R940/R531)` at 3; the top `ratio(diff(...), diff(...))` at 7) — the "few named rules vs 300 weights" interpretability claim is now concrete, at zero risk to the search or the headline number.** **(2) Report-only, as the adversarial pass required (a default tie-break is inert since `nested_cv_auc` rarely ties; an in-loop penalty corrupts parent selection)** | `docs/12` #5; `tomato_fl/discovery/evolve.py`, `scripts/run_discovery*.py` |
| R88 | **`docs/12` improvement #6 (P2): deterministic, MACHINE-CHECKED physics provenance — every promoted feature ships a `{band -> chromophore}` audit line (CAAFE's `# Usefulness`, but computed not written)** (NEW `gate.provenance_line`; the drivers now persist gate Stage-2's grounding map [previously discarded, only the `grounded` bool kept] + a template one-liner from `describe()` + the map) | 0-API | **(1) e.g. `depth(...)`/composite features render `970 nm->water_970, 930 nm->nir_scatter_dip, 531 nm->xanthophyll_531, 700 nm->anthocyanin_700, ...` — deterministic, works in the mock AND CI, grounded by construction.** **(2) Report-only: it can NEVER influence promotion (else the model learns to write grounding-flavored prose to game the gate). Serves the interpretability pillar / paper figures directly** | `docs/12` #6; `tomato_fl/discovery/gate.py`, `scripts/run_discovery*.py` |
| R89 | **`docs/12` improvement #1 (P1): complementarity-aware transfer fitness — the univariate-fitness confound LLM-FE/CAAFE both avoid is now closable; the 0-API diagnostic returns the predicted SMALL upside (a fair Thesis-B null)** (NEW `stats.marginal_transfer_auc` [LOGO loop fitting a fixed-C standardized L2 logistic on `hstack([base, col])`, returns mean(AUC_with)−mean(AUC_base_alone)]; wired into `_Evaluator` behind an **OFF-by-default** `DiscoveryConfig.marginal_base`, gate's reported `nested_cv_auc` UNCHANGED; NEW `scripts/run_marginal_transfer.py`; `tests/test_discovery_stats.py` +2) | 0-API; mock gate-passing novels vs base = {PRI=NormDiff(531,570), nir_ratio_930_860=Ratio(930,860)}, seed 0 | **(1) DIAGNOSTIC: of 43 gate-passing novels, 17 carry POSITIVE marginal transfer AUC over the base and 8 are positive AND truncated by the univariate top-15 — technically "rewire justified," BUT the magnitudes are TINY (+0.0002 .. +0.005 AUC).** **(2) This is exactly the doc's honest impact: the realistic accuracy upside is small (the wash is dragged by the inverted Tray1 + near-ceiling Tray4, which no fitness change can move), and an L1 selector already captures complementarity at evaluation. The value is METHODOLOGICAL — a FAIR test of Thesis B, not a bid to beat the 0.738 bar.** **(3) The full rewire is available but stays OFF (univariate remains the comparable default), leakage-clean (fit inside training trays, exactly as `nested_cv_auc`)** | `docs/12` #1; `tomato_fl/discovery/stats.py`, `scripts/run_marginal_transfer.py`, `00_eda/marginal_transfer.json` |
| R90 | **`docs/12` improvement #8 (P2): evidence-based avoid-list from SDAAP — gate-flagged INVERTERS are appended to the discovery prompt's avoid-slot (MONOTONE; never a scaffold menu)** (NEW `sdaap.bootstrap.gate_flagged_inverters` [0-API: cached RAG -> `gate_and_template` -> inverted/inconsistent verdicts] + pure `augment_avoid_list` [expand-only, catalogued-filtered, case-insensitive]; wired `run_discovery_llm.py --sdaap-avoid`; NEW `tests/test_sdaap_avoid.py` (3)) | 0-API pre-check on cached `sdaap_rag*.json` | **(1) On `sdaap_rag.json` the transfer gate flags inverters {NDVI, RENDVI, BGR, mRSR}; 3 are NEW (uncatalogued) and get appended: RENDVI, BGR, mRSR. On the BST RAG: {mrNDVI, mrSRI, CRI1} appended. It can only EXPAND the avoid-list, so it cannot introduce rediscoveries (R42/R30/R40: the LLM ignores generic vegetation-index priors, and re-listing forms would invite them).** **(2) Framed as interpretability/provenance (encodes the R60/R27 inverter finding into the generator), NOT a cold-transfer accuracy play — that lever is already negative (R74/R77). Live run gated on this non-empty 0-API delta** | `docs/12` #8; `tomato_fl/sdaap/bootstrap.py`, `scripts/run_discovery_llm.py` |
| R91 | **`docs/12` improvement #7 (P2): a context-detail blinding ablation harness (CAAFE's Semantic Blinding, on the transfer axis) — built + plumbing-validated 0-API; the publishable multi-seed LIVE run is deferred to the user's budget** (NEW `scripts/run_semantic_blinding.py`: cells full/physics_blind/task_blind/all_blind; PRIMARY signal = the PRE-selection proposal distribution [grounding-rate, rediscovery-rate of parsed proposals, operator top-up fraction], `require_grounded=False`, `data_mode=None` pinned, ledger-backed >=5 seeds) | mock smoke (0-API, 2 seeds) validates plumbing | **(1) The adversarial pass's fix is implemented: measuring survivor metrics would be floored by `require_grounded`+`fitness=transfer` (grounding~1.0 in every cell), so the harness measures the RAW proposal distribution before selection instead.** **(2) Mock smoke runs all 4 cells across seeds, writes+reads per-run ledgers, topup=1.0 (mock emits labels not JSON -> n_parsed=0, rates null — as expected). Depends on #2 for the free multi-seed. LIVE run (~40 calls) NOT executed — flagged as the user's budget call** | `docs/12` #7; `scripts/run_semantic_blinding.py` |
| R92 | **Adversarial review of the 7 `docs/12` improvements (7 skeptics + a verifier per finding, 11 agents, end-to-end reproductions) — 2 MAJOR bugs found, both in the #2 re-gate, both FIXED; #5/#6/#7 verified faithful** (workflow: one reviewer per improvement checking faithfulness-to-sharpest-version + correctness + leakage + §6-compliance, then an independent verifier reproducing each claimed defect against the real code paths) | 0-API; findings verified by scratch reproductions on the real evolve/ledger/gate | **(1) CONFIRMED bug A (`regate_from_ledger.py`): re-gate selected candidates from the `programs_from_ledger` UNION — which includes LLM over-emission (`parsed>n`, logged but never evaluated) and unscored last-generation offspring — so Stage-4 BH-FDR ran across a LARGER set, shifting every shared candidate's bh_q; the verifier demonstrated a concrete promoted->rejected flip at alpha=0.04. This broke #2's OWN "identical verdicts" guarantee (the existing test missed it — it re-gated the already-gated top_k with MockOperator, which returns exactly n).** **(2) CONFIRMED bug B (same file): the fitness fallback recomputed univariate `nested_cv_auc` even for a run ranked by the #1 MARGINAL objective, mixing incompatible scales (~0.4-0.8 vs delta -0.06..+0.002) and floating never-evaluated extras to the top.** **(3) FIX (both at once): re-gate now uses ONLY the evaluated set (new `ledger.evaluated_programs_from_records`) ranked by the run's RECORDED fitness (drop-not-recompute), honoring persisted `top_k`/`objective`; NEW regression test with an over-emitting fake LLM asserts union⊋evaluated AND identical verdicts. Re-verified: mock re-gate reproduces 15/15.** **(4) 2 findings REFUTED as not-a-bug by verifiers; provably-exact HARDENING added — #11 extended with `nd(Ra/Rb,Ra/Rc)=(Rc-Rb)/(Rc+Rb)` and `nd(Ra/Rb,Rc/Rb)=(Ra-Rc)/(Ra+Rc)` norm_diff collapses; #1 now asserts `marginal_base` row-independence; #7 warns if n_seeds<5. Suite 391->393 green; gate acceptance still 39/0/6/0 (escaped-as-novel 3->0)** | adversarial review + fixes; `tomato_fl/discovery/{ledger,program,evolve}.py`, `scripts/regate_from_ledger.py`, `tests/test_ledger.py` |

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
folds.** [⚠️ **GRR's novelty RETRACTED by R69** — `family`/rediscovery, twin of catalogued GI; see the R26 row.] Reproduces their METHOD not their weights; gpt-oss needs 4096 tok (1024 silently mock-fell-back →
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

## 11. Phase-0 verified detail tables (R51–R54)

*Independently recomputed from the source JSONs (0-API re-verification, 2026-07-16); every headline number reproduced to the digit. Narrative is in the Run Log rows R51–R54; full tables kept here (the paper drafts are throwaway — this log is the durable record).*


### R51 — robustness retention (L3-most-degraded / clean, mean over seeds; RANDOM partition, NO shift)

| method | few_data | missing | noise | label |
|---|---|---|---|---|
| fedavg_logistic | **0.929** | **0.934** | 1.011 | **0.983** |
| nn_fedprox | 0.957 | 0.890 | 1.001 | 0.851 |
| rulefit_linear | 0.814 | 0.904 | 1.009 | 0.853 |
| rulefit_sdaap | 0.798 | 0.881 | 1.000 | 0.828 |
| rb_showwork\* | 0.856 | 0.787 | 0.977 | 0.856 |

\*rb_showwork clean baseline is collapsed to constant-classifier pins (0.5278/0.7569) → its ratios are artifacts, not graceful degradation. nn_fedprox edges fedavg only on few_data; fedavg is the most graceful *simple* model and both dense classical arms beat all rule/LLM arms. Noise axis saturated (all classical ~1.0). This is within-distribution robustness only — orthogonal to the cold-LOTO concept-shift wall.


### R52 — few-label recovery on the concept-inverted Tray1 (accuracy, mean±sd; 5 seeds / llm_icl 3)

| k | global | local_logit | psh_router | llm_icl |
|---|---|---|---|---|
| 0 | 0.567 | 0.567 | 0.567 | 0.481±0.040 |
| 2 | 0.563 | **0.754±0.048** | 0.637±0.101 | 0.568±0.070 |
| 5 | 0.570 | **0.826±0.035** | 0.713±0.120 | 0.504±0.043 |
| 10 | 0.562 | **0.827±0.060** | 0.687±0.159 | 0.539±0.049 |
| 20 | 0.572 | 0.862±0.050 | 0.862±0.050 | 0.500±0.000 |

Honest recovery figure = `local_logit` ~0.83 @k=5. The PSH-router 0.785 (R23) is **STALE** (→ 0.724 R24 → 0.687±0.159 R52). `llm_icl` never recovers even with an explicit override instruction (0.500 all-healthy @k=20). NO `rb_showwork`/rule-head arm exists → interpretable few-label recovery is UNTESTED.


### R53 — ALE inversion flags (coefficient-free) + interpretability paragraph

ALE(logit) Tray1-inversion flags = **{CTR2, nir_ratio_950_800, red_trough_depth, NDWI970}**; **PRI NOT flagged** (transfer-safe, merit-confirmed). ALE∩coef = {CTR2, nir_ratio_950_800, NDWI970} (union agreement 3/4); RuleFit-ALE arm largely degenerate (25/40 curves flat).


**A third, coefficient-free view corroborates the inversion (ALE).** Accumulated Local Effects (Apley & Zhu, 2020) recover each feature's effect from *local prediction differences within the feature's own distribution*, so — unlike PDP or LIME — they remain unbiased when the spectral bands are correlated and never inspect a single model coefficient. Computing per-tray ALE of the per-tray logistic and comparing slope signs flags exactly {CTR2, nir_ratio_950_800, red_trough_depth, NDWI970} as *sign-inverted on Tray 1 relative to every other site*, while PRI's slope stays consistent across all four trays — an independent, correlation-robust endorsement of PRI as the transfer-safe feature. This agrees with the parameter-space coefficient-sign detector on three of the four flagged features (both name CTR2, nir_ratio_950_800, NDWI970; ALE additionally flags red_trough_depth) and, like it, unanimously singles out Tray 1 as the sole inverted regime — a third detector reaching the same verdict from prediction differences rather than parameters. The parallel RuleFit-ALE arm is largely degenerate — 25 of 40 per-tray step curves are exactly flat, including CTR2 and NDWI970 on Tray 1 — so the finding rests on the smooth logistic arm: the discrete-rule model simply lacks the resolution to render the inversion as an effect curve, consistent with its measured expressiveness ceiling.


### R54 — conformal cold-LOTO coverage / abstain / selective-acc (3-seed, α=0.1, Mondrian)

### Conformal cold-LOTO: two failure modes under concept shift (3-seed, α=0.1, Mondrian per-class; from `conformal_full.json`)

Empirical coverage / abstain-rate / selective-accuracy, 3-seed mean±std, per held-out tray × base. The probabilistic base (FedAvg-logistic) is the **detector**; the discrete rule bases are the **abstainers**.

| Base | Metric | Tray1 (inverted) | Tray3 | Tray4 | Tray5 |
|---|---|---|---|---|---|
| **fedavg-logistic** (prob) | coverage | **0.289 ± 0.034** | 0.898 ± 0.064 | 0.931 ± 0.014 | 0.882 ± 0.027 |
| | abstain | **0.022 ± 0.031** | 0.174 | 0.333 | 0.354 |
| | selective-acc | 0.291 | 0.862 | 0.889 | 0.820 |
| **llm** (rule) | coverage | 0.697 ± 0.137 | 1.000 | 1.000 | 1.000 |
| | abstain | 0.606 ± 0.196 | 0.880 | 0.895 | 1.000 |
| | selective-acc | 0.190 | 1.000 † | 1.000 † | — ‡ |
| **reasoningbank** (rule) | coverage | 0.711 ± 0.201 | 0.976 | 1.000 | 0.990 |
| | abstain | 0.617 ± 0.225 | 0.724 | 0.941 | 0.886 |
| | selective-acc | 0.283 | 0.927 | 1.000 † | 0.892 |
| **expel** (rule) | coverage | 0.767 ± 0.119 | 0.991 | 0.984 | 0.997 |
| | abstain | 0.575 ± 0.147 | 0.946 | 0.784 | 0.865 |
| | selective-acc | 0.439 | 0.864 | 0.924 † | 0.985 |
| **expelbank** (rule) | coverage | 0.814 ± 0.079 | 1.000 | 0.987 | 0.976 |
| | abstain | 0.689 ± 0.109 | 0.961 | 0.944 | 0.791 |
| | selective-acc | 0.413 | 1.000 † | 0.765 † | 0.904 |

† selective-acc rests on ≤2 seeds' accepted points (cold accept-rate on normal trays is only 0.04–0.28); ‡ full abstention, no singletons.

**Reading.** On the concept-inverted Tray 1, the logistic base keeps ~92% of its predictions (abstain 0.022) yet is right about the true label only 29% of the time (coverage 0.289) — a *confidently-wrong detector*: the coverage collapse from ~0.90 on normal trays is a sharp, label-quantified inversion signature. The rule bases instead *decline*, abstaining on 58–69% of Tray 1 and thereby holding nominal-set coverage of 0.70–0.81 — an *honest abstainer*. Two caveats keep this honest: (i) "holds coverage" is **relative** — 0.70–0.81 still undershoots the nominal 0.90, so no base attains the guarantee on a truly unseen inverted tray; and (ii) on the Tray-1 points the rule bases *do* accept, selective accuracy is only 0.19–0.44, i.e. they are not better *at* Tray 1, they merely refuse to commit.

**Reconciliation note (for the draft).** §2 already sources these figures from `conformal_full.json` (logistic 0.29±0.03 / abstain 0.02; rule abstain 0.58–0.69). §6's conformal sentence quotes different numbers (logistic 0.48/0.05/0.67, reasoningbank 0.85/0.79/0.24) carried over from the R24 unified-accuracy run — a different protocol (80/20 + carved cal fold, PSH on core indices vs dense on B-spline(10)) that even names methods (PSH, NN) absent from the conformal artifact. Standardize the coverage/abstain/selective claim on `conformal_full.json` and align §6 to §2. (Also: `conformal.py::federated_calibrate` is coded and unit-tested but never invoked — the run pools the calibration fold via `calibrate`.)


### Known-stale claims in the (throwaway) paper drafts — captured here so the rewrite doesn't inherit them

- `paper/intro_methods_draft.md` H1 “SDAAP 0.766 vs 0.773 (recovers hand-picked)” predates the R27 parse fix. Corrected: static-PRI **beats** SDAAP on tomato (in-fed 0.812 vs 0.676; cold 0.749 vs 0.520); SDAAP helps only on milk fat (R44, +0.066). Reframe as a CONDITIONAL finding, not a leading hypothesis. (Draft not edited — will be rewritten from scratch.)
- `paper/DRAFT_conformal_hybrid_section.md` §6 conformal numbers (logistic 0.48/0.05/0.67, reasoningbank 0.85/0.79/0.24) are R24-protocol and contradict §2 / `conformal_full.json` (logistic 0.289/0.022/0.291). Standardize on `conformal_full.json` (R54).
- `Report 7-13.md` (l.25/66/80) still asserts the stale few-label 0.785; corrected figure is R52 above (report not edited — it's a dated snapshot).
- `conformal.py::federated_calibrate` is coded + unit-tested but NEVER run in the pipeline (run_conformal.py pools the calibration fold).


## 12. Phase-1: induced covariate-drift foil detail (R55)

*The mirror of Tray1: covariate drift (P(x) changes, P(y|x) intact) applied to TEST rows only;
federated logistic trained on CLEAN train, scored on the drifted test. `gain` is a control
(mean-normalized B-spline absorbs a global multiplicative factor). 0-API, 5 seeds. The AUC-sign
transfer gate flipped in 0 of 100 cells.*

Retention = acc(drift)/acc(clean), mean over 5 seeds, by drift component and severity (L0=clean → L3=max):

| mode (Fc / Cbs / Fsc) | L1 | L2 | L3 |
|---|---|---|---|
| gain (control) | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| tilt | 0.99 / 1.00 / 0.98 | 0.98 / 0.98 / 0.89 | 0.93 / 0.96 / 0.81 |
| baseline | 1.00 / 1.00 / 1.00 | 0.98 / 1.00 / 0.98 | 0.97 / 1.00 / 0.95 |
| warp | 0.97 / 0.96 / 0.97 | 0.95 / 0.83 / 0.81 | **0.94 / 0.74 / 0.65** |
| combined | 0.95 / 0.97 / 0.99 | 0.92 / 0.88 / 0.95 | **0.98 / 0.79 / 0.83** |

**Absolute-accuracy crossover** (mean over seeds): clean base **Cbs 0.900** > Fc 0.831 > Fsc 0.818, but
under drift the indices overtake — combined-L3 **Fc 0.815 > Cbs 0.711 > Fsc 0.681**; warp-L3
**Fc 0.779 > Cbs 0.669 > Fsc 0.535**. The richer shape code wins *in-instrument*, the scale-invariant
narrow-band indices win *cross-instrument*. Driver = wavelength warp + spectral tilt (a small
miscalibration nearly cancels in a ratio of two nearby bands but distorts the whole-spectrum shape);
additive baseline barely moves any rep. Gate: 0/100 cells flip → covariate drift is correctly admitted
as "safe," the exact opposite of the Tray1 concept inversion (4 features flip). This is the recoverable
half of the shift dichotomy and the one place the LLM's physics-grounded feature bias is protective.


## 13. Phase-1: degradation & robustness batch detail (R56–R59)

*0-API. Reuses the run_robustness degradation machinery (degrade_cell/run_method) + the new
`mask_contiguous_bands` and `drift.py`. All numbers mean over seeds.*

### R56 — clean cold-transfer accuracy per method × held tray (the wall; retention is in the Run Log row)
| held | fedavg | nn_fedprox | rulefit_linear | rulefit_sdaap |
|---|---|---|---|---|
| **Tray1 (inverted)** | 0.492 | 0.497 | 0.450 | 0.333 |
| Tray3 | 0.766 | 0.835 | 0.775 | 0.820 |
| Tray4 | 0.961 | 0.964 | 0.902 | 0.912 |
| Tray5 | 0.919 | 0.923 | 0.919 | 0.717 |

Retention > 1 (degradation IMPROVED cold acc) occurs only at: rulefit_sdaap Tray1 label 1.13 (the sole
confidently-below-chance cell); Tray3 missing 1.10 (fedavg) / 1.08 (rulefit_linear); Tray5 noise 1.24
(rulefit_sdaap). Everywhere else degradation hurts — the wall is degradation-invariant.

### R57 — MCAR vs contiguous band-dropout, retention = acc(60% drop)/acc(clean), random partition
| method | MCAR (cell-level) | contiguous region |
|---|---|---|
| fedavg_logistic | 0.933 | **0.619** |
| nn_fedprox | 0.890 | 0.684 |
| rulefit_linear | 0.904 | 0.685 |
| rulefit_sdaap | 0.881 | 0.684 |

Contiguous dropout is ~0.25 more damaging at matched 60%; the shape-coding fedavg (best under MCAR) is
worst under structured loss — realistic detector failure is structured, so MCAR (R51) is optimistic.

### R58 — accuracy vs #features (top-k by train |AUC−0.5|)
| k | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| in-fed | 0.767 | 0.753 | 0.795 | 0.817 | 0.829 |
| cold mean | 0.664 | 0.622 | 0.670 | 0.650 | 0.753 |
| **cold Tray1 (inv)** | 0.258 | 0.217 | 0.192 | 0.192 | 0.375 |

In-fed ~monotone up; cold-Tray1 below chance at every k → the wall is feature-count-invariant, no
"less-is-more" crossing.

### R59 — gate reliability under degradation (ref anchors {ARI, PRI, nir_ratio_930_860}, kept/3)
| axis (L1 / L2 / L3) | anchors kept | PRI kept | inverters admitted |
|---|---|---|---|
| noise | 3.0 / 2.6 / 2.6 | 1.0 / 1.0 / 1.0 | 1.2 / 0.4 / 0.8 |
| label | 2.8 / 2.4 / 1.8 | 1.0 / 1.0 / 0.8 | 0.8 / 0.6 / 0.8 |
| band_drop | 1.6 / 1.2 / **0.2** | 0.6 / 0.4 / **0.2** | 0.6 / 0.0 / 0.0 |
| few_data | 2.8 / 2.4 / 2.4 | 1.0 / 0.8 / 1.0 | **2.2 / 2.0 / 2.2** |

Robust to spectral noise (PRI never dropped); broken by band-loss that removes the anchor's own bands
(PRI kept only 0.2 at 60% dropout); few-data leaks ~2 spurious "safe" features.


## 14. Phase-5/6: predictor slot + drift properties detail (R64–R65)

### R64 — `fed_elm == pooled_elm` on every REAL cold-LOTO fold (the deliverable)
The Gram sum is exact by construction in ℝ — `sum_c H_c'H_c` *is* the pooled `H'H` — so the only
federated-vs-pooled difference is float summation ORDER, amplified by `cond(A + lam*I)`.

| held | n_train | L used | cond | rel. err (‖Δβ‖∞ / ‖β‖∞) | exact @ rtol 1e-9 |
|---|---|---|---|---|---|
| Tray1 | 312 | 156 | 4.06e+04 | 9.64e-11 | ✓ |
| Tray3 | 321 | 160 | 3.95e+04 | 7.83e-11 | ✓ |
| Tray4 | 330 | 165 | 4.03e+04 | 4.00e-11 | ✓ |
| Tray5 | 333 | 166 | 4.94e+04 | 1.91e-11 | ✓ |

`L used` is the clamp: `min(200, max(8, n_train//2))`. Privacy, stated precisely: what crosses the
wire is `(L,L)` + `(L,2)` per client — **independent of n_c**, no verbatim training row. NOT
"strictly better" than R46: with `W` public and `n_c ≤ L`, the Gram determines `H_c` up to an
orthogonal factor.

### R64 — the ELM in the R45 cold-LOTO table (3 seeds, identical protocol)
| method | cold-LOTO mean |
|---|---|
| centralized_logistic* | 0.8409 |
| fedavg_logistic | 0.8336 |
| nn_fedprox | 0.7989 |
| fedsvm_svagg | 0.7771 |
| rulefit_linear | 0.7755 |
| **fed_elm (NEW)** | **0.7549** |
| centralized_svc_rbf* | 0.7467 |

Pre-registered **before** running: ELM in 0.75–0.80 ✓ (0.7549); ELM below fedavg 0.834 ✓ (−0.0787);
Tray1 at chance ✓ (0.544). The ELM lands exactly where R22/R45/R49 said the nonlinear family lands —
between `nn_fedprox` and `svc_rbf`. **This is the framework working**: it predicted a negative
cheaply and then verified it. The literature's #1 recommendation for this task now has a slot, has
been tested, and loses to a linear model — which is itself the R21/R30 finding again (expressiveness
is not the wall; shift is).

### R65 — the two drift properties, side by side (why only one is usable)
| rep | metric | gain (control) | tilt | warp | combined |
|---|---|---|---|---|---|
| Fc (named indices) | **DriftRetention** | 1.0000 | 0.7789 | **0.9849** | 0.7990 |
| Cbs (B-spline shape) | **DriftRetention** | 1.0000 | 1.0242 | **0.5990** | 0.6039 |
| Fsc (SDAAP composites) | **DriftRetention** | 1.0000 | 0.8429 | 0.7016 | 0.8063 |
| Fc (named indices) | FeatureDriftStability | ~1.0 | — | **0.9707** | — |
| Cbs (B-spline shape) | FeatureDriftStability | ~1.0 | — | **0.9836** | — |

Read the warp column twice. `DriftRetention` says **Fc 0.985 > Cbs 0.599** — R55's ordering, the
named indices survive a wavelength warp and the shape code does not. `FeatureDriftStability` says
**Cbs 0.984 > Fc 0.971** — *backwards*. The B-spline coefficients are individually the more stable
numbers; the classifier built on them is the one that dies. Marginal per-column stability and
decision-boundary retention are not the same quantity and do not correlate in sign here.

**Why this matters beyond the contract:** the tempting agent objective — "generate features that are
stable under drift" — is now measured to be actively misleading on our own data. The only signal
that tracks what we care about requires fitting a classifier and scoring it under drift, i.e. it is
not a cheap per-feature score. Pinned as `test_feature_stability_does_not_predict_retention`.

Both are Properties by design (R55: clean `Cbs 0.900 > Fc 0.831`, drifted `Fc 0.815 > Cbs 0.711` —
gate on invariance and you delete B-splines, the best in-distribution representation).


## 15. Phase-4: contract-verified codegen detail (R66)

### R66 — retroactive audit: the predecessor's 7 `registered` functions, re-judged
Same cached source, no LLM calls. Every one of these passed the old AST gate, the old probe
(finite / non-constant / deterministic) **and** the AUC-sign transfer gate.

| method | kind | grid | now | first failing contract |
|---|---|---|---|---|
| wavelet_denoise | preprocess | tomato | PASS | — |
| glcm_haralick_texture | feature | tomato | PASS | — |
| nir_shape_water_disease_indices | feature | tomato | PASS | — |
| **fisher_band_selection** | **supervised_feature** | tomato | **FAIL** | **RowIndependent** (max&#124;d&#124;=1.85e4, col 7) |
| compound_vegetation_indices | feature | tomato | PASS | — |
| nir_baseline_corrected_band_area_features | feature | milk | PASS | — |
| nir_second_derivative_overtone_features | feature | milk | PASS | — |

**Two false rejections were found and fixed in the harness before this table was trusted** —
both would have been reported as the candidate's fault:
* `wavelet_denoise` "failed" with `ModuleNotFoundError: pywt` — pywt is in the predecessor's
  venv, absent from this repo's. Installed; not a contract finding.
* it then "failed" with `ValueError: buffer source array is read-only` — **our bug**:
  `np.frombuffer` hands the child a read-only view and pywt needs a writable buffer. Fixed by
  copying in `_unb64`. Pinned by `test_child_receives_a_WRITABLE_array`.

### R66 — what the one real rejection actually costs (in-fed 70/30, 20 paired seeds)
| selection | test accuracy | interpretation |
|---|---|---|
| Fisher on **all** labels (what `_core_matrix` would do) | 0.6621 ± 0.0237 | the leak |
| Fisher on **train** labels only | 0.7039 ± 0.0650 | honest |
| **optimism** | **−0.0418** | leaky is WORSE, in 19/20 seeds |
| decorrelated control (1 band per 50 nm) | 0.7961 vs 0.8099 | **−0.0138**, 8/20 seeds ≈ no effect |

The negative sign is not a leak that helps; it is a **degenerate selector**. Pooled-Fisher's
top-8 is 931–953 nm — eight adjacent bands, 10 of 300 columns, σ2/σ1 = 0.12, i.e. one feature
wearing eight hats. Train-subset noise scatters picks into 405/631/690 nm (σ2/σ1 = 0.51) and
accidentally regularises. Once the selector is forced to spread (control row), the leak's
effect is ≈ 0.

Why so small? Textbook selection-leak optimism needs **p >> n**. Here n=469, p=300, k=8, and
adding the test 30% barely perturbs a Fisher ranking computed over ~230 rows per class —
8/8 band overlap on 2 of 5 seeds. **There is nothing to memorise.**

> The honest claim: `RowIndependent` makes the harness's load-bearing assumption
> machine-checked. It did **not** recover accuracy, and on this dataset the leak it caught was
> worth ~0. A contribution about correctness, not about points.

### R66 — the pre-registered falsifier (plan risk R2). It failed, on purpose.
Pinned as `test_the_suite_CANNOT_tell_a_correct_index_from_a_plausible_wrong_one`.

| variant | verdict |
|---|---|
| MTVI1 / RDVI / TCARI / MSAVI (published) | 4/4 **PASS** |
| MTVI1 coefficient 2.5 → 1.5 | PASS |
| MTVI1 bands 550 ↔ 670 swapped | PASS |
| MTVI1 sign flipped | PASS |
| RDVI denominator + → − | PASS |
| TCARI 0.2 → 0.4 | PASS |
| MSAVI 8 → 6 | PASS |

Every corruption is finite, deterministic, row-independent and non-degenerate, so it registers
exactly like the published formula. The plan pre-registered the consequence: *"If it doesn't,
contracts are a safety net, not an oracle — and the claim must be reworded."* **Reworded.**
The only contract that could separate these is `Reference`, and it needs a trusted
implementation to diff against — precisely what you do not have when generating something new.

### R66 — the four predecessor defects the rewrite fixes (each pinned by a test)
| defect | what it did | now |
|---|---|---|
| **jail covered validation only** | subprocess+timeout to validate, then `restricted_exec` back into the PARENT and call it on real data **untimed** — code that terminates on a 12-row probe and loops on 1296 rows hangs the harness, fully certified | both paths spawn; `test_timeout_kills_a_hang_at_EXECUTION_not_just_validation`. Note `while True: pass` **passes every static gate** — the subprocess is the only defense |
| **cache key omitted the prompt** | `sha256(method/kind/version)` → editing `description`, swapping the model, or changing retrieved papers silently returned the OLD function. You could rewrite the prompt, see no movement, and conclude prompts don't matter | key covers description/model/papers **+ a suite digest**, so tightening a gate invalidates code that only passed the loose one |
| **bare-name attribute denylist** | banned the string `"replace"` → rejected `"a_b".replace("_","-")`; could not tell `np.load` (pickle execution) from any object's `.load` | denies **module-qualified paths**; `str.replace` passes, `np.load` and aliased `nump.load` do not |
| **kind dispatch in 5 places** | `ENTRY`, `N_ARGS`, prompt if/elif, probe branch, registration dispatch — whose `else` silently registers an unknown kind **as a plain feature**. (Latent, not live: the three tables happen to agree today, and `ENTRY[kind]` KeyErrors first. It fires the moment a 4th kind lands in one table and not the others.) | one `KINDS` table; `kind_spec` **raises** `UnknownKind`, before any token is spent |

Also: `preprocess` is now **RowIndependent by choice**. MSC/EMSC/batch-SNV are the canonical NIR
preprocessors and every one fits on the dataset — under this codebase's definition ("a feature is
a per-sample measurement; anything that needs the dataset is a model") those are predictors.
Leaving `preprocess` ungated would reintroduce the exact leak through the side door.


## 16. Phase-7: the task-agnostic agent (R67)

### R67 — one pipeline, six tasks, two modalities
`run_agent.py` is byte-identical across every row. Only `--target` and `--question` change
(and `--domain tomato` for the last row, because the tomato data is a directory of per-tray
CSVs rather than one table — a difference in INGEST, not in the pipeline).

| task | n | majority | in-fed acc (seed sd) | **lift** | cold-LOTO mean | worst client | anchors |
|---|---|---|---|---|---|---|---|
| milk:Fat | 1224 | 0.503 | 0.852 ± 0.006 | **+0.349** | 0.860 | week 6 · 0.810 | **8/8** |
| milk:Prot | 1224 | 0.513 | 0.707 ± 0.012 | **+0.194** | 0.710 | week 3 · 0.646 | **8/8** |
| milk:Lact | 1224 | 0.511 | 0.653 ± 0.023 | **+0.143** | 0.622 | week 5 · 0.548 | 4/8 |
| milk:Urea | 1224 | **0.565** | 0.570 ± 0.004 | **+0.005** | 0.597 | week 2 · 0.368 | **0/8** |
| milk:SCC | 1224 | 0.502 | 0.544 ± 0.033 | **+0.043** | 0.561 | week 1 · 0.522 | **0/8** |
| tomato:bacterial_spot | 469 | 0.537 | 0.822 ± 0.016 | **+0.285** | 0.758 | **Tray1 · 0.567** | 3/10 |

Every bank passed the same contract suite that judges generated code — no double standard.

**The claim this supports, precisely:** task-agnostic on a SUPPORTED modality. Not
modality-agnostic — there is no Raman or SWIR data on this machine, so that claim would have
zero rows behind it.

### R67 — the physics pre-registration (`PREREG_phase7.md`, written before any run)
| target | what carries it in 960–1690 nm | predicted | measured (lift) |
|---|---|---|---|
| Fat | C–H 2nd overtone ~1210 nm; the classic NIR analyte, 3.54 % w/v | 0.90–1.00 | 0.852 (**+0.349**) |
| Prot | N–H 2nd overtone ~1500 nm; 3.37 % but a narrow range | 0.75–0.90 | 0.707 (+0.194) |
| Lact | O–H/C–H ~1060 nm, buried under water; range 3.98–5.10 | 0.65–0.85 | 0.653 (+0.143) |
| Urea | N–H in window, but **0.028 % w/v — 126× below Fat** | 0.55–0.70 | 0.570 (**+0.005**) |
| SCC | **no molecular band at any wavelength** — a cell count | 0.55–0.70 | 0.544 (+0.043) |

Ordering **Fat > Prot > Lact > {Urea, SCC}**: confirmed exactly. Absolute levels ran low for
Fat (0.852 vs a predicted 0.90+) — the prediction was directionally right and numerically
optimistic, and on **lift** Urea drops BELOW SCC (+0.005 vs +0.043), which matches the physics
better than the raw ranking does: urea's band is real but 126× too faint, SCC's indirect
composition signal is faint but not zero.

### R67 — the LLM: 5/5 on routing, ~1 bit on physics
| target | predicted detectability | measured lift | the model's stated reason |
|---|---|---|---|
| Fat | yes | +0.349 | "abundant C–H bonds produce strong first and second overtone absorptions" |
| Prot | yes | +0.194 | "N–H combination/overtone absorptions appear prominently" |
| Lact | yes | +0.143 | "strong O–H overtone near 1450 nm" |
| **Urea** | **yes** | **+0.005** | "N–H first overtone ~1500–1650 nm, **which lies within the 960–1690 nm window**" |
| SCC | weak | +0.043 | "lacks a distinct NIR overtone; only indirect signals via protein and water" |

Routing (free-text question → correct lab column, given all 5): **5/5**. Detectability:
[2,2,2,2,1] — Spearman +0.707 but p=0.182 (n=5), and the correlation is carried entirely by
the one SCC="weak". **The Urea sentence is not false** — that band really is in the window.
It is the wrong ANSWER, because the model reasoned about whether a band exists in range and
never weighed concentration. It succeeds exactly where the question is qualitative ("does a
band exist at all?" → SCC, correct) and fails where it is quantitative ("is it detectable at
0.028 % under the water envelope?" → Urea, wrong).

> This is the sharpest statement yet of what the model is for here. On the same data it is a
> dead-last CLASSIFIER (68.2 centralized, [[lumir-repro]]), but it routes a free-text question
> to the right assay 5/5. Retrieval and naming: yes. Quantitative spectroscopy: no.

### R67 — four defects in the new code, found by review and by a test written to pass
An adversarial review (19 agents; 9 findings survived refutation, 4 were refuted) plus one
test that failed when it was supposed to pass. All are mine, all are now pinned.

| defect | what it did | how it was caught |
|---|---|---|
| **`covers()` was a pure EXTENSION test** | asked only "does the grid reach past both ends of the bank's span?", with no upper bound on width. So `resolve(200–3400 nm)` → **nir_transmittance**, `resolve(400–1690)` → **nir_transmittance**. The module confidently resolved exactly the Raman/SWIR grids its docstring promised to refuse, and the multi-hit branch then sorted by span width and handed a *reflectance* grid the milk *absorbance* bank. Fix: separate the **instrument window** (`grid_lo/grid_hi`) from the **bank's band span** (`lo_nm/hi_nm`) and require both. | review |
| **cold-LOTO `±` was between-client dispersion** | `np.std` over one flattened seeds×folds list, printed in the same "±" column as the in-fed *seed* sd. Tomato's "0.758 ± 0.117" was never an error bar — it is the **Tray1 concept inversion** (0.567 vs ~0.85), i.e. the project's headline finding rendered as noise. Compounded: `cold_loto` at `train_frac=1.0` never consumes `seed` (task.py:138), so all 3 seeds gave byte-identical folds and the deterministic model was re-fit for nothing. Fix: report `seed_sd` (now visibly **0.000**) and `between_client_sd` separately, and name the worst client. | review |
| **"balanced by construction" was false** | `tv > thr` is strict, so every sample tied at the median falls to class 0. Fat (333 distinct values) lands at 0.497 — which is why the overclaim survived — but **Urea has 36 distinct values and 97 rows exactly ON the median**, giving balance 0.435 and a **majority baseline of 0.565**. Scoring Urea's 0.570 against 0.5 would have called it "above chance" when it is AT baseline. Fix: report `majority_baseline`; read every accuracy against it. | a test I wrote expecting it to pass |
| **`class_names` was a tuple** | `SpectralTask.class_names` is `Dict[int, str]` and `.labels` does `.get(0)`. The frozen dataclass type-checks nothing, so the tuple was accepted at construction and would only detonate inside the path that feeds `gate_and_template(labels=...)`. Latent, not live — but the `--data` front door could never have reached show_work. The sibling front door `from_domain` built a dict correctly, which is how they drifted. | review |

Three further **documentation** defects were confirmed and corrected rather than argued with:
the header promised "a federated, **gated** result" and listed gate before fit, when the
anchors are **report-only** and computed *after* the fits; "`SpectralValidator` is the only
thing in the codebase that ever checked this" is false (`index_bridge.finalize_candidates`
range-checks too); and "CODEGEN TRIGGER" was written in the present tense for wiring that does
not exist — nothing calls `is_allowed`/`allowed` outside tests, and `codegen.py` does not import
`registry`. The allowlist is a **decision on record, not an enforced gate**, and now says so.


## 17. Codebase audit (2026-07-17) — corrections to code and to these results

A full-codebase audit (13 lenses, every finding adversarially verified) found 14 real defects.
Fixes applied to code; two items change or caveat NUMBERS in this log and are recorded here so
the log stays honest.

**R68a — a PUBLISHED number was inflated by a tie-break bug (`hybrid_ensemble.rule_proba`).**
The cold PSH "transfer-safe rules" accuracy did NOT measure the rule set it claims to. For
no-fire rows `rule_proba` returned `[0.5, 0.5]`, and `np.argmax` silently sent them to class 0,
whereas the rule set's own `predict`/`predict_one` (and the rendered "ELSE diseased" text) send
them to `default_cls` (train-majority = 1). On the inverted trays class 0 is right more often, so
the bug *helped*, overstating the metric. Corrected per-fold cold accuracy of the transfer-safe
rule set (now `rule_proba.argmax == rules.predict` exactly):

| held | was (argmax bug) | now (honest = rule set's own acc) |
|---|---|---|
| Tray3 | 0.676 | 0.604 |
| Tray4 | 0.814 | 0.637 |
| Tray5 | 0.849 | 0.606 |
| Tray1 | 0.517 | 0.500 |

Any `safe_rules_acc` / PSH-cold-"general" figure in §8 or the Run Log that predates this fix is
the inflated version and should be regenerated. The correction LOWERS the discrete-rule cold
numbers toward ~0.60 — which is consistent with the project's spine (transfer-safe rules do not
crack the concept inversion; R23/R45).

**R68b — `clip_saturation` is a small row-DEPENDENT leak in the load path (default True).**
It winsorizes each band's top 0.5% to the 99.5th percentile computed over ALL rows, before the
train/test split — so a train-row feature depends on the held-out tray. Measured impact is small
(899/140700 cells moved, of which only 4 are truly saturated; max ~0.19 relative, largely
cancelled by band ratios), which is why every tomato number stands, but it is a genuine
violation of the row-independence invariant sitting upstream of where the contract suite checks.
Documented in `data_spectra.load_dataset`; not silently re-numbered.

**Also fixed (no effect on logged numbers):** `sandbox.ast_gate` closed a `from numpy import
save` I/O-denylist bypass (it wrote a real file at runtime); process-salted `hash()` RNG seeds in
`run_gate_robustness`/`run_feature_source_ab` made those 0-API experiments non-reproducible
across runs (now deterministic offsets); the `black_box_llm` mock claimed to be
feature-correlated and deterministic and was neither; four docstrings mislabelled the 70/30
in-fed split as "80/20"; `run_robustness` said "four axes" for five; `run_arnab_protocol` said
"8-dim" for 10; and two `test_pairwise_features` assertions were vacuous (`or True`; `n_cons >= 0`)
and now test discriminative power.

**R68c — an unbacked results claim.** §10 / Run-Log R12–R13 describe a prompt-optimization
experiment "IMPLEMENTED + LIVE-EVALUATED" backed by `tomato_fl/prompt_opt.py`,
`RoundConfig.prompt_opt`, and `scripts/run_promptopt_matrix.py` — none of which exist in the
repository. Those numbers cannot currently be regenerated from any named script; treat R12–R13 as
unverifiable until the code is restored or the rows are marked as such.
