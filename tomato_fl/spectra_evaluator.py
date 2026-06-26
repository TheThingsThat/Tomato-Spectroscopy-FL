"""SpectraEvaluator -- bridges SpectraTask + BlackBoxLLM into accuracy signals.

Two scorers, matching the HYBRID design:
  * llm_accuracy(...)  : the black-box LLM classifies each example from its
                         features + the ruleset-as-prompt-content (+ optional
                         few-shot). Concurrent via a thread pool. COSTS queries.
  * rule_accuracy(...) : the no-LLM RuleSet scorer (cheap) -- the inner-loop
                         objective the bandit/optimizer drives, so we spend LLM
                         queries only to validate, not to search.

Mirrors the prior project's evaluator.TaskEvaluator shape (tokens->accuracy),
generalized from prompt tokens to a (ruleset, few-shot) payload.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import List, Optional, Sequence

import numpy as np

from tomato_fl.rules import RuleSet
from tomato_fl.spectra_task import Example, SpectraTask


class SpectraEvaluator:
    def __init__(self, task: SpectraTask, llm, concurrency: int = 4):
        self.task = task
        self.llm = llm
        self.concurrency = max(1, concurrency)

    # -- black-box LLM scorer (costs queries) ---------------------------------
    def _predict_one(self, ex: Example, ruleset: Optional[RuleSet],
                     fewshot: Optional[Sequence[Example]]) -> Optional[int]:
        prompt = self.task.build_prompt(ex.features, ruleset=ruleset, fewshot=fewshot)
        return self.task.parse(self.llm.complete(prompt))

    def llm_accuracy(self, examples: Sequence[Example],
                     ruleset: Optional[RuleSet] = None,
                     fewshot: Optional[Sequence[Example]] = None) -> float:
        if not examples:
            return 0.0
        if self.concurrency == 1:
            preds = [self._predict_one(ex, ruleset, fewshot) for ex in examples]
        else:
            with ThreadPoolExecutor(max_workers=self.concurrency) as pool:
                preds = list(pool.map(lambda ex: self._predict_one(ex, ruleset, fewshot), examples))
        correct = sum(1 for ex, p in zip(examples, preds) if p is not None and p == ex.label)
        return correct / len(examples)

    def make_llm_eval_fn(self, examples: Sequence[Example],
                         fewshot: Optional[Sequence[Example]] = None):
        """Closure ruleset -> llm accuracy (for an LLM-in-the-loop search step)."""
        return lambda ruleset: self.llm_accuracy(examples, ruleset=ruleset, fewshot=fewshot)

    # -- no-LLM rule scorer (cheap inner-loop objective) ----------------------
    @staticmethod
    def rule_accuracy(ruleset: RuleSet, examples: Sequence[Example]) -> float:
        if not examples:
            return 0.0
        correct = sum(1 for ex in examples if ruleset.predict_one(ex.features) == ex.label)
        return correct / len(examples)

    @staticmethod
    def make_rule_eval_fn(examples: Sequence[Example]):
        """Closure ruleset -> no-LLM accuracy (the bandit/optimizer objective)."""
        return lambda ruleset: SpectraEvaluator.rule_accuracy(ruleset, examples)
