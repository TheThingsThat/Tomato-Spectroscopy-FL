# Phase 3 (LIVE) — federated insight-refinement, cold transfer to an unseen tray

Backend: **llama-3.1-8b-instruct** clients + **gpt-oss-120b** aggregator, both via UF
NaviGator. concurrency 8, 16 examples/client, ≤4 rounds, 4-fold leave-one-tray-out.
Clean run (no 429s, no errors). Reproduce: `python scripts/run_live_experiment.py
--aggregator {cluster|llm|hybrid|expel}` → `00_eda/live_<agg>.json`.

## Headline: cold transfer to an UNSEEN tray (no peeking, no personalization)
Insights derived from the OTHER trays, applied cold to the held-out tray.

| held-out | cluster | hybrid | llm | **expel** | tree | logistic |
|---|---|---|---|---|---|---|
| Tray1 | 0.233 | 0.233 | 0.233 | **0.400** | 0.350 | 0.600 |
| Tray3 | 0.604 | 0.766 | 0.946 | 0.928 | 0.730 | 0.874 |
| Tray4 | 0.637 | 0.814 | 0.794 | 0.755 | 0.853 | 0.912 |
| Tray5 | 0.606 | 0.606 | 0.828 | 0.798 | 0.838 | 0.879 |
| **MEAN** | 0.520 | 0.605 | 0.700 | **0.720** | 0.693 | **0.816** |
| agg calls | 0 | 21 | 16 | 148 | — | — |

## Findings
1. **The LLM-synthesized insights beat the interpretable tree baseline on cold transfer.**
   `expel` 0.720 and `llm` 0.700 both edge out the decision-tree oracle (0.693) — i.e.
   insights written by gpt-oss-120b generalize to a *new* tray slightly better than a
   tree fit on the same training trays.
2. **Nothing beats the full-spectrum logistic (0.816).** Accuracy is saturated and the
   black-box logistic uses all 300 bands; the LLM insights live on the *interpretable*
   frontier (a handful of named-feature rules), not the raw-accuracy frontier.
3. **Faithful ExpeL is the best aggregator — and the only one that helps the hardest tray.**
   `expel` is the sole method to lift Tray1 above the 0.233 floor (→ 0.400), via a PRI
   rule its richer insight sets discovered. Cost: ~9× the API calls of `llm` (148 vs 16)
   for +0.02 mean — a real cost/quality trade-off.
4. **`hybrid` underperformed `llm`/`expel`** (0.605): its one-rule-per-cluster synthesis
   is too conservative on this thin-consensus data.
5. **Tray1 stays the stress test.** Even logistic gets only 0.600; most insights
   (`CTR2 <= 0.7 -> healthy`) point the *wrong way* for Tray1, whose disease signal is
   idiosyncratic (consistent with PHASE0/PHASE2).

## The synthesized insight sets (interpretability deliverable)
`llm` converges to a single CTR2 threshold per fold; `expel` builds richer multi-feature sets:
- **llm**, held-out Tray3 (0.946): `CTR2 <= 0.633 -> healthy`
- **expel**, held-out Tray5 (0.798): `PRI > 0 -> healthy` ; `NDRE <= 0 -> diseased` ;
  `CTR2 <= 0.7 -> healthy` ; `WBI <= 3.5 -> diseased`
- **expel**, held-out Tray1 (0.400): `CTR2 <= 0.7 -> healthy` ; `PRI <= -0.01 -> diseased`

All are tiny (K=1–4), auditable, and physiologically sensible (CTR2/PRI/NDRE/WBI thresholds).

## Cost
Client (8B) calls: 768 per experiment (4 folds × 4 rounds × 3 trays × 16). Aggregator
(gpt-oss-120b) calls: cluster 0 / llm 16 / hybrid 21 / **expel 148** (sequential —
ExpeL's operators chain). concurrency 8 stayed well under the 429 onset; no backoff fired.

## Privacy-corrected framing (the baselines above are not all realizable)
The `tree` and `logistic` baselines above POOL every training tray's raw data on one
server — which violates the project's hard constraint (raw spectra must stay private,
no central pooling). So they are **unrealizable CEILINGS**, not fair competitors. The
fair non-LLM baseline under the same constraint is a **FedAvg full-spectrum logistic**
(`evaluation.fedavg_logistic_cold_transfer`): federated standardization from aggregate
(count/mean/var) stats only, local per-tray logistic, server averages WEIGHTS — no raw
rows leave a client. Same 300 bands as the pooled ceiling, so the gap isolates the cost
of not pooling.

| | cluster | hybrid | llm | **expel** | **FedAvg logistic** | pooled logistic | pooled tree |
|---|---|---|---|---|---|---|---|
| Tray1 | 0.23 | 0.23 | 0.23 | **0.40** | 0.29 | 0.60* | 0.35* |
| MEAN | 0.52 | 0.61 | 0.70 | **0.72** | **0.738** | 0.816* | 0.693* |

\* central-pooling ceiling, not federated-realizable.

- The fair federated bar is **0.738**, not 0.816 — pooling bought only ~8 pp.
- **`expel` (0.72) ≈ ties the federated logistic (0.738)** (within noise at this n) while
  sharing ~3 human-readable rules vs 300 opaque weights, and **beats it on Tray1**
  (0.40 vs 0.29) — the interpretable insight is more robust on the idiosyncratic client.

## Takeaway
Under the actual privacy constraint (no raw-data pooling), the federated **interpretable**
insight loop is **competitive with the fair federated full-spectrum logistic** on cold
cross-tray transfer (expel 0.72 vs 0.738), beats it on the hardest tray, and is far more
interpretable and communication-light (rules, not 300 weights). The faithful ExpeL operator
loop is the strongest, most robust aggregator. Open problem: Tray1, genuinely idiosyncratic.

NOTE: the insight loop's server-side grounding/selection still uses a pooled validation
fold of ENGINEERED features (`F_val`) — to be strictly no-pooling, that must be federated
(clients return per-insight scalar scores; only rules + scalars leave). Tracked as change 2.
