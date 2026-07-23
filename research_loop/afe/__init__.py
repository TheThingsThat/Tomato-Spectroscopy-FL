"""afe - a pluggable comparison harness for LLM-driven automated feature engineering.

Five strategy families, one shared interface, run head-to-head on the tomato bacterial-spot
VIS/NIR task under an identical protocol and budget, to see which (if any) BEAT the classical
B-spline baseline rather than merely matching it:

  knowledge_only  single-pass knowledge prompting, no feedback, no score-selection (the current
                  pipeline; the parity control)
  caafe           execute-and-validate: accept a feature only if it improves validation fitness,
                  feed the accept/reject + execution error back to the LLM
  octree          same loop, but the feedback is a decision tree fit on the current bank, verbalized
                  into which feature/region is driving the errors
  llm_fe          island-model evolutionary search with a memory of high-scoring feature programs
                  sampled as in-context exemplars; code-execution downstream score as fitness
  drsr            llm_fe plus a data-aware insight block and a learn-from-failures memory

WHAT IS REUSED (not reinvented), all from the existing repo:
  tomato_fl.agent.sandbox / .contracts / .codegen  safe subprocess execution of LLM feature CODE,
      correctness gates (row-independence, finiteness, non-degeneracy), and the repair loop
  tomato_fl.discovery.llm_operator.spectral_summary / class_mean_curves  DrSR's data-aware block
  research_loop.sweep.load_task / feature_sets     data + the classical B-spline baseline
  research_loop.models.make_all_models             the downstream heads
  research_loop.exp_020_model_benchmark.fit_score / dual_groups  scoring under the frozen protocol

The ONE mechanism with no prior implementation in the repo is octree's decision-tree-to-text feedback;
it is built here in strategies.py.

Adding a sixth method is a subclass of Strategy + one line in REGISTRY - not a rewrite.

Run:  PYTHONPATH=. .venv-nvflare/Scripts/python.exe -m research_loop.afe.run [--mock] [--strategies ...]
Then: PYTHONPATH=. .venv-nvflare/Scripts/python.exe -m research_loop.afe.analyze
"""
from __future__ import annotations
