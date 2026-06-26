# Phase 0 findings — data foundation & locked baselines

Reproducible via `python -m tomato_fl.baselines` and `python 00_eda/preprocess_probe.py`
(set `PYTHONPATH` to the project root). All numbers below are on the **deduplicated**
dataset (Tray2_day5_diseased.csv dropped as a byte-identical copy of Tray1_diseased).

## Dataset (after dedup)
- **469 spectra** = 252 diseased / 217 healthy, 300 bands, **380.3–1020.9 nm**, 4 saturated cells (clipped).
- Federated partition is **4 dual-class clients (Tray1,3,4,5) + 1 healthy-only client (Tray2)**.
  Tray2 has **0 diseased** spectra after dedup (its diseased file was the duplicate).
- ~94 spectra/tray → tiny n, high variance.

## Baselines — IID vs leave-one-tray-out (LOTO)
| model | IID 5-fold | LOTO mean | LOTO min (Tray1) |
|---|---|---|---|
| logistic / raw spectra | 0.938 | **0.847** | **0.600** |
| randomforest / raw | 0.817 | 0.619 | 0.233 |
| PCA(.95)+logistic / raw | 0.904 | 0.813 | 0.558 |
| logistic / 18 engineered features | 0.857 | 0.744 | 0.367 |
| logistic / scale-invariant features | 0.834 | 0.739 | 0.358 |
| depth-3 tree / features (interpretable bar) | 0.804 | 0.728 | 0.317 |

## Decisive results
1. **Accuracy is saturated and uninformative.** Raw logistic = 0.938 IID; every tray is
   internally separable at **0.92–0.99** within-tray CV. The LLM/rule system cannot win on accuracy.
2. **The real problem is cross-client boundary shift.** Global model trained on the other
   trays gets **Tray1 = 0.60** despite Tray1 being internally separable at **0.96**.
   Trays 3/4/5 transfer fine (0.87–0.91). So Tray1 is the federated **stress test**:
   a single global decision rule catastrophically fails one client.
3. **Textbook VIS vegetation indices UNDERPERFORM here (course-correction).** NDVI/NDRE/PRI/…
   lose information (IID 0.86 vs 0.94) AND transfer worse (LOTO 0.74 vs 0.85). The disease
   signal lives in the **NIR ~928–953 nm intensity shape**, not the classic VIS indices.
   Rules/features must be built around the NIR plateau (~900–1010 nm) + the 970 nm water band.
4. **Preprocessing barely moves LOTO.** SNV gives a small IID bump (0.951) and LOTO 0.851,
   but Tray1 stays ~0.61 under SNV / 1st- / 2nd-derivative. Tray1's shift is in the
   discriminative signal itself, not a removable illumination-scale artifact.

## Implications for the design
- Headline experiment = recover Tray1 (and LOTO mean) via **federated rule synthesis +
  per-client adaptation**, where a single global model gets 0.60.
- Feature/rule basis must be **NIR-shape-centric** (add NIR band ratios, NIR slope, 970 water
  depth), keeping VIS indices only as secondary/interpretable context.
- Treat **Tray2 as a healthy-only client** (label-skew) — a natural non-IID robustness case.
- Keep splits **tray-grouped**; never reintroduce the duplicate.

## Files
- `tomato_fl/data_spectra.py` — leakage-safe loader (dedup, tray-grouped splits, saturation).
- `tomato_fl/features.py` — feature engineering (to be extended NIR-ward per finding #3).
- `tomato_fl/baselines.py` — locked baselines → `00_eda/baselines.json`.
- `00_eda/preprocess_probe.py` — SNV/derivative LOTO probe.
