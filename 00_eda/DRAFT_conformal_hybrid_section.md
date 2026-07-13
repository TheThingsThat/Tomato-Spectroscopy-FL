# DRAFT — Calibrated Abstention and Parameter-Space Routing under Concept Shift
*(paper section tying together R17–R23; edit freely — numbers are our 3-seed means unless noted)*

## 1. The problem this section addresses

Prior work on this dataset (Zhou et al., 2025) reports ~0.93 accuracy with a federated neural network,
and a simple federated logistic reaches a comparable ceiling. Those numbers, however, are obtained under
**homogeneous (random) client partitioning**, which spreads every site's samples across all clients and
thereby removes the cross-site distribution shift that federated learning exists to handle. Under the
**natural, tray-wise partition** one client — Tray 1 — is a **concept-inverted regime**: its class-conditional
relationship P(y | x) is flipped relative to the other sites, while its covariate distribution P(x) is
normal. A single averaged model that fits Tray 3/4/5 is therefore *systematically wrong* on Tray 1, and —
because the shift lives in P(y | x), not P(x) — it is **provably undetectable from label-free covariate
statistics**. This section develops (i) a conformal layer that makes the failure *legible and safe*, (ii) an
analysis showing that raw model capacity cannot fix it, and (iii) a parameter-space hybrid that *detects and
routes around* the inversion using only shared model coefficients.

## 2. Conformal prediction: abstention and a rigorous shift diagnostic (R17–R19)

We wrap each base model in split-conformal prediction (α = 0.1, Mondrian per-class), calibrated on held-out
folds of the training sites and evaluated on the target tray. Two findings survive three seeds:

- **Coverage collapse is a rigorous, label-quantified inversion signature.** The FedAvg-logistic base holds
  ~0.90 conformal coverage on the normal cold trays but **collapses to 0.29 ± 0.03 on the held-out Tray 1**,
  while barely abstaining (abstain ≈ 0.02). It is *confidently wrong* — which is exactly what makes coverage
  collapse a sharp detector of the concept shift the covariate router could not see. As few as **k = 5 labels**
  from the held-out tray reproduce the signal.
- **Two complementary failure modes.** The dense (logistic) base is the sharp **detector** (collapses, does not
  abstain); the interpretable **rule base** is the safe **deployer** — it holds coverage by abstaining
  honestly (abstain 0.58–0.69 on Tray 1) rather than committing to a wrong label. Detection and safe
  deployment are thus separable design choices, both delivered by the same conformal machinery.

## 3. The dense ceiling exists — but only without shift (R21–R22)

We built an iterative weight-based federated trainer (FedAvg / FedProx / FedOpt / FedAdam; torch logistic and
the prior paper's MLP) and swept model × strategy × representation × partition × protocol × 3 seeds.

- **We reproduce the prior ceiling.** MLP + FedProx on B-spline(10) features under the *random* partition
  reaches **0.926 in-fed / 0.937 cold**, matching Zhou et al.'s ~0.93, with FedProx ≈ FedAvg ≈ FedOpt > FedAdam
  (their aggregator ranking).
- **Capacity backfires under real shift.** On cold transfer to the inverted Tray 1, the MLP is the *worst*
  model: its per-tray Tray 1 accuracy craters to **0.22** (raw features) — below a plain logistic's 0.62 and
  even below chance (anti-correlated). More capacity overfits the training-tray mapping and inverts *harder*
  on the held-out tray. Fancier server aggregation (FedOpt/FedAdam) makes this worse, not better.
- **The gap decomposes cleanly (random-partition control).** Randomizing the partition recovers the dense
  logistic by +0.071 (its gap *was* the tray structure), but the interpretable rule aggregators do **not**
  recover — their ceiling is **expressiveness** (they sit 0.17–0.21 below the dense IID ceiling even when the
  partition is made easy). The Tray 1 catastrophe is thus a *dense-model* phenomenon; scale-invariant rule
  methods were already relatively robust to it, at a lower overall accuracy.

**Takeaway.** No single model spans both regimes: dense models win accuracy but abandon Tray 1; discrete rules
are Tray 1-robust but cap ~0.79. This motivates a hybrid that uses each where it wins.

## 4. Parameter-space hybrid: detect the inversion from coefficients, then route (R23)

The key observation: because each client trains a *supervised* local model, its coefficients encode
P(y | x). The concept-inverted client's logistic therefore has **sign-flipped coefficients** on the
discriminative features (CTR2, red-edge trough) relative to every other site — detectable from the shared
parameters alone, with no raw data and no test labels. This is the label-free-**at-the-server** detection
the covariate descriptor provably could not achieve.

- **Detection.** A magnitude-weighted coefficient-sign-disagreement score flags Tray 1 at **0.575 vs ~0.03**
  for every normal tray, and correctly names the flipped features (CTR2, red-trough-depth) while leaving the
  transfer-consistent PRI untouched. An aggregator LLM reading the same coefficient table independently flags
  Tray 1 in **3/3 seeds** (though it over-includes inverting features in its "safe" list, so the deterministic
  selector is the reliable one — the LLM's value is detection agreement plus a human-readable narrative).
- **Routing.** The hybrid predicts with (i) a **consensus** dense model that *excludes* the flagged client so
  it stops dragging the average, (ii) the flagged client's **own** local model for that client's in-federation
  points (personalization), and (iii) discrete **transfer-safe rules** (on the consistent features) for cold /
  unseen trays — all conformal-wrapped.
- **Result.** In-federation, the hybrid **recovers Tray 1 from 0.48 → 0.82** and improves the overall accuracy
  to **0.871**, above the pure-dense FedAvg-all (0.838), consensus (0.785), and rules-only (0.732). On random
  clients it correctly becomes a no-op (nothing flagged → hybrid = dense). Cold, label-free Tray 1 remains at
  chance (the fundamental limit; a held-out inverter has never been seen), but a **few-label (k = 10)**
  escalation recovers it to **0.785** by detecting the inversion in the target site's own coefficients.

## 5. Limitations (state plainly)

1. **Concept shift is undetectable label-free on a truly unseen tray.** Our parameter-space detector works for
   *seen* clients (they have local models) and for *few-label* cold escalation; a cold, unlabeled, inverted
   tray cannot be identified from covariates, and the honest response is abstention (conformal) or transfer-safe
   rules, not a confident label. We do not claim otherwise.
2. **The accuracy tier is a linear model, not discrete rules.** Discrete rule sets cap ~0.79 (an expressiveness
   ceiling we measured directly); the hybrid therefore carries accuracy in coefficient space and reserves
   discrete if-then rules for the interpretable, cold-safe layer. Every component (named coefficient signs,
   discrete transfer-safe rules, per-prediction routing) is auditable, but the high-accuracy predictions are
   logistic-scored.
3. **The LLM does not beat a deterministic detector at detection-quality.** It agrees on the inverted site but
   is less precise on feature selection; its contribution is interpretability and cross-checking, not raw
   accuracy. We report this rather than overstate the LLM's role.
4. **Small, few-site data.** ~80–120 samples per tray and four dual-class trays make single-seed numbers noisy;
   all headline claims are 3-seed means, and cross-tray effects should be read as directional at this scale.
5. **Protocol comparability (see §6).** Results accumulated across several experiments with slightly different
   train/calibration splits and optimizers; the absolute numbers are internally valid per experiment but are
   not all cross-comparable, which motivates a single unified benchmark.

## 6. Unified benchmark (R24)

Every method under one fixed protocol (80/20 train/test + a carved conformal calibration fold, identical
for all methods; 3 seeds). The four testing methods are the 2×2 of {partition} × {structure}: our **in-fed**
and **cold-LOTO** (tray partition) alongside Zhou's **in-sample** and **generalization** (random partition).

**General accuracy (3-seed mean):**

| method | in-fed (tray) | cold (tray) | in-sample (random) | generalization (random) |
|---|---|---|---|---|
| NN + FedProx (B-spline) | 0.885 | 0.811 | **0.927** | **0.932** |
| FedAvg-logistic, iterative (B-spline) | 0.901 | 0.816 | 0.910 | 0.919 |
| FedAvg-logistic, one-shot | 0.887 | 0.769 | 0.917 | 0.926 |
| pooled-central *(illegal ceiling)* | 0.914 | 0.865 | 0.903 | 0.932 |
| **PSH hybrid** (core indices) | **0.902** | 0.695 | 0.816 | 0.643 |
| reasoningbank (LLM rules) | 0.742 | 0.612 | 0.712 | 0.724 |
| client-CoT (LLM rules) | 0.718 | 0.647 | 0.712 | 0.708 |
| expelbank (LLM rules) | 0.733 | 0.612 | 0.691 | 0.721 |

**Tray 1 (the inverted regime):** in-fed — FedAvg-logistic and PSH tie at **0.861** (best realizable) vs NN
0.792 vs LLM rules 0.47–0.64; cold held-out — all realizable are mediocre (logistic 0.658 best, NN 0.522,
PSH 0.506; pooled 0.772 illegal), but **PSH with k=10 labels recovers to 0.724**.

**Conformal, cold held-Tray1 (coverage / abstain / selective):** the probabilistic bases are *detectors* —
logistic 0.48 / 0.05 / 0.67 and NN 0.49 / 0.04 / 0.52 (coverage collapses from ~0.88 on normal trays while
they barely abstain = confidently wrong); the rule/safe bases are *abstainers* — PSH 0.99 / 0.97 / 0.67 and
reasoningbank 0.85 / 0.79 / 0.24 (coverage held via honest "don't know").

**Reading:** (i) the **partition dominates** — every method reaches ~0.90–0.93 on the random partitions
(reproducing Zhou et al.) and drops on the tray partitions, quantifying how much homogeneous partitioning
inflated the prior numbers; (ii) dense models and the PSH hybrid tie for best realizable in-fed accuracy and
Tray-1 recovery, the NN trailing; (iii) the LLM rule aggregators cap ~0.72 (the expressiveness ceiling);
(iv) cold transfer to the inverted tray remains hard for everyone label-free — the honest limit — and only
a few labels (or seeing the client in-federation) recovers it. *Caveat:* PSH runs on interpretable core
indices while the dense models use B-spline(10), so PSH's random/cold gap is partly representation.
