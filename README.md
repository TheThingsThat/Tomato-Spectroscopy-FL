# Federated Black-Box Discrete Rule-Prompt Learning for Tomato Spectroscopy

Identify tomato leaf disease (diseased vs healthy) from VIS/NIR spectroscopy in a
**federated, black-box, discrete** setting — generalizing FedDTPT's discrete *token*
prompts to interpretable **rules** over engineered spectral features.

Reuses the prior project
[`LLM-Federated-Learning`](../LLM-Federated-Learning) (FedDTPT reimpl, arXiv:2411.00985)
— its UF NaviGator black-box LLM client and server DBSCAN aggregation.

## Architecture (current — insight-refinement loop)
A federated, iterative, **LLM-driven insight-refinement** loop (plan:
`~/.claude/plans/there-is-a-change-smooth-hare.md`). The earlier FedDTPT-style
prompt/rule *optimization* is superseded (see `git`/memory).

- **Clients = local Ollama-8B** (free): each gets `features + a STATIC prompt +
  current global insights`; the LLM **classifies + explains its rules**. The prompt
  is fixed (never optimized).
- **Aggregator = NaviGator `gpt-oss-120b`** (on-prem, the only API spend): fuses
  clients' rules into a small **global insight set**.
- **Dynamic rounds:** round 1 has no insights; round 2+ injects the prior round's
  insights as **soft priors the client can override** (preserves personalization).
- **Grounding gate** (no-LLM): every LLM-proposed/synthesized rule must hold on data
  before it is kept/injected — anti-hallucination + anti-echo-chamber.
- **Four aggregators, compared:** `cluster` (no-LLM stance reps), `hybrid`
  (cluster→LLM-synthesize), `llm` (Mixture-of-Agents), `expel` (faithful
  [ExpeL](https://github.com/LeapLabTHU/ExpeL) operators, verbatim port in `expel_core.py`).
- **Goal:** an optimal *minimal* insight set ("more is not better") + a **data-agnostic**
  method (`DataDomain`); tomato is case study #1.

**Headline metrics:** (1) leave-one-tray-out **non-IID transfer** + personalization;
(2) **insight quality / minimality** (size-vs-accuracy Pareto). Accuracy is saturated
(~0.94 IID) and is *not* the hero.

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
  black_box_llm.py     # NaviGator OpenAI-compatible client (ported, KEEP) + mock mode
  spectra_task.py      # render features+ruleset -> prompt; parse answer (replaces GLUE task)
  spectra_evaluator.py # LLM accuracy (costs queries) + no-LLM rule accuracy (inner loop)
  server_semantic.py   # FedDTPT Alg-2 stance clustering (used by cluster/hybrid aggregators)
  baselines.py         # locked IID + LOTO baselines -> 00_eda/baselines.json
  # --- insight-refinement loop (current architecture) ---
  insight.py           # Insight + InsightStore (importance accumulator)
  insight_prompt.py    # STATIC client prompt + classify/explain parsers + mock stub
  grounding.py         # no-LLM verifier (lift-margin) — the anti-hallucination gate
  expel_core.py        # VERBATIM ExpeL operators + prompt templates (Apache-2.0, attributed)
  aggregator.py        # 4 strategies (cluster/hybrid/llm/expel) + set-cover selection
  round_loop.py        # the federated loop: 2 LLMs, rounds, stopping, rollback, budget
  domain.py            # DataDomain interface + TomatoSpectraDomain (data-agnostic)
  evaluation.py        # aggregator comparison, Pareto, baselines, personalization
00_eda/                # characterization, baselines, probes, findings
scripts/run_insight_loop_mock.py  # full insight loop, all 4 aggregators, ZERO API
tests/                 # 16 fast tests (no network)
```

## Run
```bash
pip install -r requirements.txt
export PYTHONPATH="$PWD"          # Windows PowerShell: $env:PYTHONPATH=$PWD
python scripts/run_insight_loop_mock.py   # insight-refinement loop, all 4 aggregators, 0 API
python -m tomato_fl.baselines             # locked baselines (IID + leave-one-tray-out)
python -m pytest tests/ -q                # 16 regression tests
```
Live runs (later): clients need a local Ollama serving an 8B model; the aggregator
needs a NaviGator key in `~/.navigator_key` (or `NAVIGATOR_API_KEY`). `FEDDTPT_MOCK=1`
forces the offline stub everywhere.

## Status
- **Phase 0–2 (done):** leakage-safe data foundation, locked baselines, feature
  engineering, rule layer + no-LLM oracle, semantic clustering, EDA findings.
- **Insight-refinement loop (built, mock-verified, zero-API):** static client prompt,
  grounding gate, 4 aggregators (incl. verbatim ExpeL), round loop with stopping/rollback,
  data-agnostic `DataDomain`, evaluation harness. 16 tests pass.
- **Next:** one budgeted **live** run — Ollama-8B clients + `gpt-oss-120b` aggregator —
  comparing the four aggregators and consensus-vs-personalized on the LOTO/Pareto metrics.
