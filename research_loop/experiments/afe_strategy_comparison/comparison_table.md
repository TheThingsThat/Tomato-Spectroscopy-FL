## AFE strategy comparison (tomato, nested LOTO, gpt-oss-120b, single seed)

Baselines under the identical protocol: **B-spline 0.7672**, raw spectrum 0.6941. Budget 16 LLM calls/fold. Genuine improvement = beats B-spline by >0.01; parity = within +/-0.01.

| strategy | cold acc | fold sd | d vs B-spline | d vs know-only | LLM calls | cands | wall s | verdict |
|---|---|---|---|---|---|---|---|---|
| Knowledge-only (Family A) | 0.5660 | 0.1818 | -0.2013 | +0.0000 | 64 | 64 | 366 | worse |
| CAAFE (Family B) | 0.5859 | 0.2301 | -0.1814 | +0.0199 | 64 | 31 | 384 | worse |
| OCTree (Family B) | 0.5314 | 0.2161 | -0.2359 | -0.0346 | 64 | 15 | 380 | worse |
| LLM-FE (Family C) | 0.6623 | 0.1739 | -0.1049 | +0.0963 | 64 | 64 | 606 | worse |
| DrSR (Family D) | 0.6280 | 0.1990 | -0.1392 | +0.0620 | 64 | 63 | 598 | worse |

Every number is the mean tomato accuracy across the 10 held-out heads, meaned over the 4 outer folds. Strategies B-D use training labels for their fitness signal and so, unlike knowledge-only, are not data-independent / federated-legal.