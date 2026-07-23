# afe — LLM feature-engineering strategy comparison

Runs five LLM-driven automated-feature-engineering technique families head-to-head on the tomato
bacterial-spot VIS/NIR task, under one protocol and one budget, to see which **beat** the classical
B-spline baseline rather than merely matching it.

## The five strategies (one per survey family)

| key | family | distinguishing mechanism (what makes it *not* a generic loop) |
|---|---|---|
| `knowledge_only` | A | single-pass knowledge prompting; keep every valid feature; **no** score-selection. The parity control and the current pipeline. |
| `caafe` | B | propose → execute → **accept only if the set's CV fitness improves**; feed accept/reject + execution error back. |
| `octree` | B | same accept-if-improves loop, but the feedback is a **decision tree fit on the current bank, verbalized** into which region/feature drives the errors. |
| `llm_fe` | C | **island population + memory of high-scoring programs** sampled as in-context exemplars, mutated/crossed; code-execution fitness; greedy multi-feature refinement to assemble the final bank. |
| `drsr` | D | `llm_fe` **plus** a data-aware insight block (per-wavelength class separability + class-mean shape) and a **learn-from-failures memory**. |

Family E (tool-augmented safe code execution with self-debugging) is not a competitor — it is the
shared substrate all five run on: `tomato_fl/agent/{sandbox,contracts,codegen}.py`.

## Protocol

- **Nested leave-one-tray-out**, single seed. Each strategy sees only the dev trays and uses
  leave-one-dev-tray-out CV as its in-loop fitness; the held-out tray is scored only at the end,
  across 10 downstream heads (`EVAL_HEADS`). Headline = mean tomato **accuracy** over the 4 folds.
- Same `Budget(max_calls, max_seconds)` ceiling for every strategy.
- References scored identically: the B-spline classical baseline and the raw spectrum.
- **Genuine improvement** = beats B-spline by more than `MARGIN` (0.01); within ±`MARGIN` = parity.
- Strategies B–D use training labels for their fitness, so — unlike `knowledge_only` — they are **not**
  data-independent / federated-legal. Stated, not hidden.

## Run

```bash
# 0-API smoke test (MockCodeLLM returns valid feature code)
PYTHONPATH=. .venv-nvflare/Scripts/python.exe -m research_loop.afe.run --mock --max-calls 8

# real run
PYTHONPATH=. .venv-nvflare/Scripts/python.exe -m research_loop.afe.run --max-calls 16 --model gpt-oss-120b

# a subset of strategies
PYTHONPATH=. .venv-nvflare/Scripts/python.exe -m research_loop.afe.run --strategies caafe,octree

# analysis: comparison table (md + tex), per-head breakdown, convergence figure
PYTHONPATH=. .venv-nvflare/Scripts/python.exe -m research_loop.afe.analyze
```

Outputs land in `research_loop/experiments/afe_strategy_comparison/`:
`afe_runs.sqlite` (full process log), `metrics.json`, `comparison_table.{md,tex}`,
`per_head_table.md`, `convergence.{png,pdf}`.

## Everything is logged (queryable)

The SQLite ledger has one table per event type — `calls` (every prompt/reply + latency), `candidates`
(every source), `executions` (every sandbox outcome), `evals` (every fitness), `decisions` (every
accept/reject + best-so-far), `results`, `runs`. Convergence and the table are plain SELECTs. Example:

```sql
-- best-so-far vs budget for one strategy/fold (the convergence view)
SELECT call_ix, best_so_far FROM decisions WHERE strategy='caafe' AND fold='Tray1' ORDER BY call_ix;
-- how often each strategy's generated code passed the sandbox first try
SELECT strategy, AVG(ok) FROM executions GROUP BY strategy;
```

## Adding a sixth method

It is a subclass + one registry line, not a rewrite:

```python
# strategies.py
class MyMethod(Strategy):
    name = "my_method"
    def run(self, fold, budget, llm, ledger):
        pr = Proposer(self.name, fold, llm, ledger)
        sources, trace = [], []
        while not budget.exhausted(pr.call_ix):
            src = pr.ask(my_prompt(...))          # sandbox-validated, repaired, logged for free
            if src and fold.dev_column(src) is not None:
                sources.append(src)
                ledger.evaluation(self.name, fold.held, src_hash(src), fold.fitness_of(sources), len(sources))
        return BankResult(sources, trace, pr.call_ix, len(sources), fold.fitness_of(sources))

REGISTRY["my_method"] = MyMethod(); ORDER.append("my_method")
```

`Proposer.ask` handles the LLM call, code extraction, sandbox validation with repair, and all logging.
`fold.fitness_of(sources)` is the shared cross-tray CV fitness. `fold.dev_column(source)` executes and
caches a feature's column. You never touch the sandbox, the ledger schema, or the held-out data directly.
