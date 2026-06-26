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

## Takeaway
A federated, black-box, **interpretable** insight loop can match-or-slightly-beat a
decision tree on cross-site (cold-tray) transfer while emitting a small, human-readable,
physiologically-grounded rule set — but does not close the gap to a full-spectrum
logistic. The faithful ExpeL operator loop is the strongest and most robust aggregator.
The honest open problem remains Tray1: genuinely idiosyncratic, only partially recovered.
