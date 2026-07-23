"""The evolutionary feature-discovery loop (LLM-FE / FunSearch style).

An operator (``MockOperator`` by default, or a real-LLM operator with the same interface) acts
as a knowledge-guided mutation/crossover operator over an island population of typed
``program.Program`` structures. Fitness is a LEAKAGE-CLEAN cross-client transfer estimate
(``stats.nested_cv_auc`` — the 1-D model is fit inside training groups only), so the loop
rewards features that generalise across sites, not ones that overfit the pooled data. Islands +
periodic migration + a novelty/diversity guard keep the population from collapsing onto the
trivial greenness ratios the LLM is biased toward (REFeat's motivation).

The loop is the candidate GENERATOR; it does NOT itself decide novelty — every survivor is
adjudicated afterwards by the 5-stage ``gate.NoveltyGate``. Fitness never sees the held-out
replication cohort (guardrail: BH q is a replication statistic, not a discovery one).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from tomato_fl.discovery import stats as st
from tomato_fl.discovery.mock_operator import MockOperator
from tomato_fl.discovery.program import Program, column, grounded_bands, is_row_independent


@dataclass
class DiscoveryConfig:
    n_islands: int = 4
    pop: int = 12
    generations: int = 8
    elite: int = 4
    migrate_every: int = 3
    require_grounded: bool = True
    seed: int = 0
    # #1 complementarity fitness (docs/12 §7.1): OFF by default (keeps the univariate nested_cv_auc
    # objective as the comparable default). When set to a sequence of anchor-base Programs, fitness
    # becomes the marginal cross-site transfer AUC a candidate ADDS over that base. The gate's
    # reported nested_cv_auc (Stage 4) is UNCHANGED either way.
    marginal_base: Optional[Sequence[Program]] = None


@dataclass
class Discovered:
    program: Program
    describe: str
    fitness: float
    spec: object                      # Optional[SpectralIndexSpec]
    bands: Tuple[float, ...]
    complexity: int                   # program.complexity() — REPORTED only, never a sort key (#5)
    column: np.ndarray = field(repr=False)


class _Evaluator:
    """Caches fitness by program description so a survivor is scored once across generations."""

    def __init__(self, X, wl, y, groups, require_grounded: bool,
                 marginal_base: Optional[Sequence[Program]] = None):
        self.X = np.asarray(X, dtype=float)
        self.wl = np.asarray(wl, dtype=float)
        self.y = np.asarray(y).astype(int)
        self.groups = np.asarray(groups)
        self.require_grounded = require_grounded
        # #1: precompute the fixed anchor-base columns once (None => univariate nested_cv_auc).
        # Guard the leakage invariant: a row-DEPENDENT base would leak held-out rows into the
        # per-fold marginal fit, so require every base program to be row-independent (the anchors
        # always are; this only fires on caller misuse).
        if marginal_base:
            for p in marginal_base:
                if not is_row_independent(p, self.X, self.wl):
                    raise ValueError("marginal_base program %s is not row-independent — a "
                                     "row-dependent base leaks held-out rows into the per-fold fit"
                                     % p.describe())
            self.base_cols = np.column_stack([column(p, self.X, self.wl) for p in marginal_base])
        else:
            self.base_cols = None
        self.cache: Dict[str, Tuple[float, np.ndarray]] = {}
        self.programs: Dict[str, Program] = {}

    def _score(self, col: np.ndarray) -> float:
        if self.base_cols is not None:                        # complementarity-aware (#1)
            return st.marginal_transfer_auc(col, self.base_cols, self.y, self.groups)
        return st.nested_cv_auc(col, self.y, self.groups)     # univariate default

    def fitness(self, p: Program) -> Tuple[float, np.ndarray]:
        key = p.describe()
        self.programs.setdefault(key, p)
        if key in self.cache:
            return self.cache[key]
        try:
            if self.require_grounded and not grounded_bands(p, self.wl):
                out = (0.0, np.zeros(self.X.shape[0]))
            else:
                col = column(p, self.X, self.wl)
                if np.std(col) < 1e-12 or not is_row_independent(p, self.X, self.wl):
                    out = (0.0, col)
                else:
                    out = (float(self._score(col)), col)
        except Exception:
            out = (0.0, np.zeros(self.X.shape[0]))
        self.cache[key] = out
        return out


def evolve(X, wl, y, groups, operator=None, config: Optional[DiscoveryConfig] = None,
           top_k: int = 20, ledger=None) -> List[Discovered]:
    operator = operator or MockOperator()
    cfg = config or DiscoveryConfig()
    rng = np.random.default_rng(cfg.seed)
    wl = np.asarray(wl, dtype=float)
    ev = _Evaluator(X, wl, y, groups, cfg.require_grounded, marginal_base=cfg.marginal_base)

    def score(pop: Sequence[Program]) -> List[Tuple[Program, float]]:
        return sorted(((p, ev.fitness(p)[0]) for p in pop), key=lambda t: -t[1])

    islands: List[List[Program]] = [operator.initialize(cfg.pop, rng, wl)
                                    for _ in range(cfg.n_islands)]
    for gen in range(cfg.generations):
        new_islands = []
        for pop in islands:
            ranked = score(pop)
            elite = [p for p, _f in ranked[:cfg.elite]]
            # de-duplicate elite parents by description for diversity
            seen, parents = set(), []
            for p in elite:
                if p.describe() not in seen:
                    seen.add(p.describe()); parents.append(p)
            pscores = {p.describe(): ev.fitness(p)[0] for p in parents}
            offspring = operator.propose(parents, cfg.pop - len(parents), rng, wl,
                                         context={"generation": gen, "parent_scores": pscores})
            new_islands.append(parents + offspring)
        islands = new_islands
        if cfg.migrate_every and (gen + 1) % cfg.migrate_every == 0 and cfg.n_islands > 1:
            bests = [score(pop)[0][0] for pop in islands]                # best of each island
            for i in range(cfg.n_islands):                              # ring migration
                islands[i] = islands[i] + [bests[(i - 1) % cfg.n_islands]]

    # collect every unique program evaluated across ALL generations, rank, return top_k
    scored = []
    for key, p in ev.programs.items():
        f, col = ev.fitness(p)
        if f <= 0.0:
            continue
        scored.append(Discovered(program=p, describe=key, fitness=f,
                                 spec=p.canonical_spec(), bands=p.bands(),
                                 complexity=p.complexity(), column=col))
    scored.sort(key=lambda d: -d.fitness)                    # sort key UNCHANGED — fitness only (#5)
    if ledger is not None:                       # persist the FULL search trace for 0-API re-gate (#2)
        ledger.log_evaluated(ev.programs, ev.cache)
    return scored[:top_k]
