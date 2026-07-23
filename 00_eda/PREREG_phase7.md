# Phase 7 pre-registration — written BEFORE running any of the 6 tasks

The claim under test: **one unchanged pipeline spans 6 tasks on 2 modalities, and the spread
in accuracy is a fact about CHEMISTRY, not about engineering.**

If the pipeline were the thing being measured, the six numbers would cluster. If the chemistry
is the thing being measured, they should spread in a specific, physically predictable order.

## The physics (NIR 960–1690 nm = 1st/2nd overtone + combination region)

| target | what carries it in THIS window | predicted in-fed acc |
|---|---|---|
| **Fat** | C–H 2nd overtone ~1210 nm; C–H combination ~1400–1450. The classic NIR analyte. Range 1.54–7.60 %, wide. | **0.90–1.00** — best |
| **Prot** | N–H 2nd overtone ~1500 nm; amide C–H. Real but weaker; range 2.63–4.34 %, narrow. | **0.75–0.90** |
| **Lact** | O–H / C–H ~1060 nm, heavily overlapped by the water O–H band. Range 3.98–5.10 %, very narrow. | **0.65–0.85** |
| **Urea** | N–H. Its STRONG band is ~2050 nm — **outside** 960–1690. Concentration ~9–44 mg/dL, i.e. ~0.03 %, three orders below fat. | **0.55–0.70** — poor |
| **SCC** | **Nothing.** A somatic cell COUNT is not a molecular species; it has no NIR absorption band. Only detectable via correlated composition shifts (lactose depletion, protein rise). Memory records a ~0.65 AUC ceiling. | **0.55–0.70** — poor |
| tomato bacterial spot | chlorophyll/red-edge/PRI in 380–1021 nm | in-fed ~0.90; cold ~0.83 (R45 fedavg 0.834) |

## Pre-registered orderings

1. **Fat > Prot > Lact > {Urea, SCC}** on in-fed accuracy.
2. **Fat − SCC ≥ 0.20.** The spread is the result; a narrow spread refutes the claim that
   chemistry drives it.
3. **Urea and SCC are both near chance (≤ 0.70)** — for DIFFERENT reasons (Urea: band out of
   window + trace concentration; SCC: no band exists at any wavelength). The pipeline cannot
   distinguish those two reasons, and should not pretend to.
4. **Every task's bank passes the contract suite.** A curated bank that fails the gates it
   judges candidates by is a double standard.
5. **Cold-LOTO ≤ in-fed for every task.** Shift is the wall (Thesis A). If any task shows
   cold > in-fed, that is a finding to chase, not to average away.
6. All five milk targets are **median-binarised**, so 0.5 is chance for all of them and the
   numbers are comparable across targets by construction.

## What would REFUTE the headline claim

* Numbers cluster (spread < 0.10) → the pipeline, not the chemistry, dominates.
* SCC ≈ Fat → the "no molecular band" argument is wrong.
* Urea > Prot → the band-position argument is wrong.
