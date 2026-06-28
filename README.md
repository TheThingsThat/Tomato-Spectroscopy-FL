# Federated Black-Box Discrete Rule-Prompt Learning for Tomato Spectroscopy

Identify tomato leaf disease (diseased vs healthy) from VIS/NIR spectroscopy in a
**federated, black-box, interpretable** setting — generalizing FedDTPT's discrete
*token* prompts to interpretable **rules** over engineered spectral features, refined
by an LLM insight loop. **Hard constraint: raw data never leaves a client.**

Reuses the prior project
[`LLM-Federated-Learning`](../LLM-Federated-Learning) (FedDTPT reimpl, arXiv:2411.00985)
— its UF NaviGator black-box LLM client and server stance-clustering.

## Architecture — LLM-driven insight-refinement loop
- **Clients (8B):** each gets `features + a STATIC prompt + current global insights`;
  the LLM **classifies + explains its rules**. The prompt is fixed (never optimized).
  The live experiments route the 8B (`llama-3.1-8b-instruct`) through the UF NaviGator
  API; a local Ollama 8B and a deterministic mock are also supported.
- **Aggregator:** NaviGator **`gpt-oss-120b`** (a *reasoning* model) fuses clients' rules
  into a small **global insight set**.
- **Dynamic rounds:** round 1 has no insights; round 2+ injects the prior round's
  insights as **soft priors the client can override**.
- **Privacy (provably no pooling):** ONLY rules + scalar scores cross the wire — no raw
  spectra *and* no engineered features. Per-client validation folds stay client-side;
  grounding + selection are **federated** (`federated_eval.py`): clients score a candidate
  rule on their own data and return only scalars, the server aggregates (`mean`/`min`/`worst2`).
- **Grounding gate (no-LLM):** a rule must hold (lift-margin) on a **majority of clients'**
  own data before it can be kept/injected — anti-hallucination + anti-echo-chamber.
- **Four aggregators, compared:** `cluster` (no-LLM stance reps), `hybrid`
  (cluster→LLM-synthesize), `llm` (Mixture-of-Agents), `expel` (faithful
  [ExpeL](https://github.com/LeapLabTHU/ExpeL) operators, verbatim port in `expel_core.py`).
- **Goal:** an optimal *minimal* insight set ("more is not better") + a **data-agnostic**
  method (`DataDomain`); tomato is case study #1.

**Headline metric:** **cold leave-one-tray-out transfer** — derive insights from the
*other* trays, apply them COLD to an unseen tray (no peeking, no personalization).
Accuracy is saturated (~0.94 IID) and is *not* the hero; **privacy-respecting transfer +
interpretability** are. (Personalization, which would use the new tray's own labels, is
reported only as an *oracle upper bound*, not a result.)

## Results — live (llama-3.1-8b clients + gpt-oss-120b aggregator, fully federated)
Cold transfer to an unseen tray, mean over the 4 dual-class held-out trays
(`00_eda/PHASE3_LIVE_FINDINGS.md`, `00_eda/live_*.json`):

| | cluster | hybrid | llm | **expel** | FedAvg logistic | pooled logistic | pooled tree |
|---|---|---|---|---|---|---|---|
| MEAN | 0.52 | 0.54 | 0.60 | **0.68** | **0.738** | 0.82\* | 0.69\* |
| Tray1 | 0.23 | 0.23 | 0.23 | **0.37** | 0.29 | 0.60\* | 0.35\* |

\* **central-pooling CEILINGS** — pool every tray's raw data on one server, so they are
*not realizable* under the no-raw-data-sharing constraint. The **fair** non-LLM baseline
is **FedAvg full-spectrum logistic** (0.738, federated standardization + weights-only).

- Among privacy-respecting methods, faithful **ExpeL is the strongest aggregator (0.68)** —
  just below the FedAvg logistic on the mean but it **beats it on the hardest tray**
  (Tray1 0.37 vs 0.29), while sharing **1–4 human-readable rules** vs 300 opaque weights.
- Federating the grounding/selection lowered the LLM aggregators ~4–10 pp vs an earlier
  pooled-feature variant — stricter and more honest. Single-seed (LLM non-determinism caveat).

## Data reality (see `00_eda/PHASE0_FINDINGS.md`)
- 469 unique spectra after dropping a byte-identical duplicate diseased tray;
  380–1021 nm (no SWIR), raw 16-bit intensities. Partition = **4 dual-class clients
  (Tray1,3,4,5) + 1 healthy-only client (Tray2)**.
- Every tray is internally separable (0.92–0.99) but a global model gets **Tray1 = 0.60**
  → the federated stress test. Disease signal lives in NIR ~928–953 nm; textbook VIS
  indices underperform.

## Repo structure
```
tomato_fl/
  data_spectra.py      # leakage-safe loader: dedup, tray-grouped splits, saturation
  features.py          # engineered features (FEATURE_NAMES, CORE_FEATURES curated top-8)
  rules.py             # Predicate/Rule/RuleSet + no-LLM rule oracle (from decision tree)
  black_box_llm.py     # NaviGator OpenAI-compatible client (+ Ollama, mock); reasoning-model safe
  server_semantic.py   # FedDTPT Alg-2 stance clustering (cluster/hybrid aggregators)
  baselines.py         # locked IID + LOTO baselines -> 00_eda/baselines.json
  # --- insight-refinement loop ---
  insight.py           # Insight + InsightStore (importance accumulator)
  insight_prompt.py    # STATIC client prompt + classify/explain parsers + mock stub
  grounding.py         # no-LLM verifier (lift-margin) — the anti-hallucination gate
  federated_eval.py    # FEDERATED scoring: clients return scalars, server aggregates (change 2)
  expel_core.py        # VERBATIM ExpeL operators + prompt templates (Apache-2.0, attributed)
  aggregator.py        # 4 strategies + federated set-cover selection
  round_loop.py        # the federated loop: 2 LLMs, rounds, stopping, rollback, budget
  domain.py            # DataDomain interface + TomatoSpectraDomain (data-agnostic)
  evaluation.py        # loto_cold_transfer, fedavg_logistic_cold_transfer, Pareto, comparisons
00_eda/                # characterization, baselines, probes, findings, live_*.json results
scripts/
  run_insight_loop_mock.py   # full loop, all 4 aggregators, ZERO API
  run_live_experiment.py     # one live experiment per aggregator, checkpointed
tests/                 # 18 fast tests (no network)
```

## Run
```bash
pip install -r requirements.txt
export PYTHONPATH="$PWD"          # Windows PowerShell: $env:PYTHONPATH=$PWD
python scripts/run_insight_loop_mock.py   # full loop, all 4 aggregators, 0 API
python -m tomato_fl.baselines             # locked baselines (IID + leave-one-tray-out)
python -m pytest tests/ -q                # 18 regression tests

# live cold-transfer (spends API): one experiment per aggregator, checkpointed
python scripts/run_live_experiment.py --aggregator expel --fed-mode mean
```
Live runs route both models through NaviGator (key in `~/.navigator_key` or
`NAVIGATOR_API_KEY`); concurrency 8 with backoff, per-fold atomic checkpoints + `--resume`.
`FEDDTPT_MOCK=1` forces the offline stub everywhere.

## Status
- **Phase 0–2 (done):** leakage-safe data foundation, locked baselines, feature
  engineering, rule layer + no-LLM oracle, semantic clustering, EDA findings.
- **Insight-refinement loop (done):** static client prompt, federated grounding gate,
  4 aggregators (incl. verbatim ExpeL), round loop with stopping/rollback, data-agnostic
  `DataDomain`, evaluation harness. 18 tests pass.
- **Live cold-transfer experiments (done):** all four aggregators run live under the fully
  federated (no-pooling) pipeline; ExpeL strongest, FedAvg logistic the fair bar. See
  `00_eda/PHASE3_LIVE_FINDINGS.md`.
- **Optional next:** multi-seed repeat to put error bars on the 0.68 vs 0.738 comparison
  and separate methodology from LLM-non-determinism noise.
