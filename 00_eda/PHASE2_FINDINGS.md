# Phase 2 findings — semantic rule clustering + personalization

Reproducible: `python scripts/phase2_aggregation.py` (PYTHONPATH = project root).
Modules: `tomato_fl/rule_embedding.py` (feature-stance embedding),
`tomato_fl/server_semantic.py` (FedDTPT Alg 2 on rules: cross-client attention +
elbow→DBSCAN + max-attention representative + `personalize`).

## What semantic clustering does (and it works)
Rules are embedded by **physiological stance** (which feature, which direction →
diseased), so "high CTR2 → diseased" and "low CTR2 → healthy" map to the same
vector. Over all 4 dual-class clients' rules (12 rules), DBSCAN finds **exactly one
cross-client cluster** — the `CTR2`/`NDRE` stance shared by Tray3 + Tray4 — and
correctly flags the other 8 rules (Tray1's `red_trough_depth`, Tray5's `PRI`/`WBI`)
as **idiosyncratic / single-client noise**. The mechanism is faithful and correct;
the consensus is just genuinely thin.

## Protocol A — cross-client transfer (held-out tray never seen)
| held-out | v0 structural | semantic consensus | union-of-rules | raw logreg |
|---|---|---|---|---|
| Tray1 | 0.500 | 0.417 | 0.417 | 0.533 |
| Tray3 | 0.604 | 0.631 | 0.622 | 0.856 |
| Tray4 | 0.637 | 0.637 | 0.775 | 0.912 |
| Tray5 | 0.606 | 0.606 | 0.747 | 0.869 |
| **MEAN** | 0.587 | 0.573 | 0.640 | **0.792** |

- Consensus-only global rules transfer **poorly** (1-rule global set). `union` (pool
  all client rules, weighted vote) is better (0.640) but still trails raw spectra.
- **Tray1 is unrecoverable by ANY method (0.42–0.53), including raw full-spectrum.**
  Its discriminative feature (`red_trough_depth`) is not used/corroborated by other
  trays, so no aggregation of *other* clients can serve it.

## Protocol B — federated personalization (within-client test split)
| client | global-only | local-only | personalized (global + own) |
|---|---|---|---|
| Tray1 | 0.458 | 0.771 | 0.771 |
| Tray3 | 0.622 | 0.956 | 0.956 |
| Tray4 | 0.659 | 0.902 | 0.902 |
| Tray5 | 0.600 | 0.800 | 0.800 |
| **MEAN** | 0.585 | 0.857 | **0.857** |

- **Personalization is the decisive lever:** each client served by its own rules
  reaches 0.857 mean (Tray1 **0.46 → 0.77**) vs any global model ~0.46–0.66.
- **But sharing adds nothing here:** personalized ≡ local-only, because the
  cross-client consensus is too thin to change any prediction. On this 4-client
  heterogeneous data, the non-IID problem is solved by *personalization*, not by
  rule *sharing*.

## Honest conclusion
1. The semantic aggregator is correct and interpretable — it surfaces the real
   consensus (CTR2/NDRE) and isolates client-specific rules.
2. Federated rule **sharing** does not help on this dataset: clients are too
   heterogeneous (different diagnostic features per tray). Personalization does.
3. This raises a provenance question: **do all 5 trays carry the same disease /
   cultivar / conditions?** If trays differ, heterogeneity is expected and
   personalization is the right design. If they should be homogeneous, the
   per-tray feature disagreement itself is a finding worth probing.

## Implications for next steps
- Promote **personalization** to a first-class mode (global consensus as a shared
  prior + per-client local rules), and report per-client served-accuracy, not just
  LOTO.
- Test whether consensus thickens with more clients (sub-partition trays) or under
  a shared feature-selection prior.
- The first **live** NaviGator run should compare the LLM-as-classifier against the
  no-LLM rule path on (a) the consensus ruleset and (b) personalized rulesets.
