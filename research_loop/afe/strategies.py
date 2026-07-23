"""afe.strategies - the five technique families, each faithful to its source paper's mechanism.

Every strategy shares one interface (Strategy.run) and one budget, and proposes feature CODE through
the same sandboxed Proposer (validate-in-jail + repair). What DISTINGUISHES each is exactly the thing
the survey says distinguishes it - nothing here is a generic "ask for a feature" loop relabeled:

  knowledge_only  no feedback at all; keep every valid feature, select on nothing            (Family A)
  caafe           accept a feature ONLY if it improves cross-validation fitness; feed the
                  accept/reject + execution error back                                       (Family B)
  octree          feedback is a decision tree fit on the current bank, VERBALIZED into which
                  region/feature drives the errors                                           (Family B)
  llm_fe          island population + memory of high-scoring programs sampled as exemplars,
                  mutated/crossed; code-execution fitness; multi-feature refinement at the end (Family C)
  drsr            llm_fe + a data-aware insight block + a learn-from-FAILURES memory          (Family D)

Adding a sixth: subclass Strategy, implement run(), add one line to REGISTRY.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from research_loop.afe.common import (
    CONTRACT_BLOCK, TASK_LINE, Budget, Fold, src_hash, validate_source)
from tomato_fl.agent.codegen import extract_code

_NAME_RE = re.compile(r"names\s*=\s*\[\s*['\"]([^'\"]+)['\"]|\[\s*['\"]([A-Za-z0-9_]+)['\"]\s*\]")


def _name_of(source: str) -> str:
    m = _NAME_RE.search(source or "")
    if m:
        return m.group(1) or m.group(2) or "feat"
    return "feat"


@dataclass
class BankResult:
    sources: List[str]
    trace: List[Tuple[int, float]]        # (call_ix, best_so_far) - the convergence view
    n_calls: int
    n_candidates: int
    dev_fitness: float


# --------------------------------------------------------------------------- shared proposer
class Proposer:
    """One logical proposal = one LLM call plus up to `max_repair` sandbox-driven repair calls.

    Every call, candidate, and execution outcome is logged. Returns the validated source or None.
    Owns the per-fold call counter the budget is measured against.
    """

    def __init__(self, strategy: str, fold: Fold, llm, ledger, max_repair: int = 2):
        self.strategy = strategy; self.fold = fold; self.llm = llm; self.ledger = ledger
        self.max_repair = max_repair
        self.call_ix = 0

    def ask(self, prompt: str, gen: int = 0, parents: Sequence[str] = ()) -> Optional[str]:
        cur = prompt
        for rnd in range(1 + self.max_repair):
            t0 = time.time()
            try:
                reply = self.llm.complete(cur)
            except Exception as e:                       # noqa: BLE001 - a dead call is not a crash
                reply = ""
                self.ledger.call(self.strategy, self.fold.held, self.call_ix + 1, "error",
                                 cur, "LLMError: %s" % str(e)[:200], time.time() - t0)
                self.call_ix += 1
                return None
            self.call_ix += 1
            self.ledger.call(self.strategy, self.fold.held, self.call_ix,
                             "propose" if rnd == 0 else "repair", cur, reply, time.time() - t0)
            src = extract_code(reply)
            if not src or "def compute" not in src:
                cur = ("Return ONLY one ```python code block with `def compute(X, wavelengths):` "
                       "returning (F, names). No prose.\n\n" + CONTRACT_BLOCK)
                continue
            res = validate_source(src, self.fold.probe)
            self.ledger.candidate(self.strategy, self.fold.held, gen, _name_of(src),
                                  src_hash(src), src, parents)
            self.ledger.execution(self.strategy, self.fold.held, src_hash(src),
                                  res.ok, res.stage, res.error, rnd)
            if res.ok:
                return src
            cur = res.repair or cur                       # previous source + numeric diagnosis fed back
        return None


# --------------------------------------------------------------------------- base
class Strategy:
    name = "base"

    def run(self, fold: Fold, budget: Budget, llm, ledger) -> BankResult:
        raise NotImplementedError

    # a small shared helper: record an accept/reject + the running best, for the convergence view
    def _decide(self, ledger, fold, call_ix, source, accepted, reason, best):
        ledger.decision(self.name, fold.held, call_ix, src_hash(source), accepted, reason, best)


# --------------------------------------------------------------------------- A. knowledge only
class KnowledgeOnly(Strategy):
    """Family A / the current pipeline. Single-pass knowledge prompting; keep every valid feature;
    select on NOTHING (no labels, no scores touch the bank). This is the parity control."""
    name = "knowledge_only"

    def run(self, fold, budget, llm, ledger):
        pr = Proposer(self.name, fold, llm, ledger)
        sources, trace = [], []
        while not budget.exhausted(pr.call_ix):
            prompt = "\n\n".join([
                TASK_LINE,
                "Propose ONE physically-motivated scalar feature from plant-pathology domain knowledge. "
                "Do NOT use any training labels, scores, or data statistics - knowledge only.",
                CONTRACT_BLOCK])
            src = pr.ask(prompt)
            if src is not None and fold.dev_column(src) is not None:
                sources.append(src)
                f = fold.fitness_of(sources)
                ledger.evaluation(self.name, fold.held, src_hash(src), f, len(sources))
                trace.append((pr.call_ix, f))
                self._decide(ledger, fold, pr.call_ix, src, True, "kept (no selection)", f)
        return BankResult(sources, trace, pr.call_ix, len(sources), fold.fitness_of(sources))


# --------------------------------------------------------------------------- B. CAAFE
class CAAFE(Strategy):
    """Family B. Propose -> execute -> ACCEPT only if the set's cross-validation fitness improves,
    else reject; feed the accept/reject decision and any execution error back into the next prompt."""
    name = "caafe"

    def run(self, fold, budget, llm, ledger):
        pr = Proposer(self.name, fold, llm, ledger)
        accepted: List[str] = []
        names: List[str] = []
        best = -np.inf
        trace: List[Tuple[int, float]] = []
        feedback = "This is the first feature; the bank is empty."
        while not budget.exhausted(pr.call_ix):
            bank_desc = ("Current accepted features: %s (set cross-validation accuracy %.3f)."
                         % (", ".join(names), best) if names else "No features accepted yet.")
            prompt = "\n\n".join([
                TASK_LINE, bank_desc, "Feedback on the last attempt: " + feedback,
                "Propose ONE NEW scalar feature that will RAISE the set's accuracy - complementary to "
                "those above, not a near-duplicate.", CONTRACT_BLOCK])
            src = pr.ask(prompt)
            if src is None:
                feedback = "The last attempt failed to produce runnable code; try a simpler band-math form."
                continue
            col = fold.dev_column(src)
            if col is None or np.std(col) < 1e-12:
                feedback = "That feature was constant or failed on the full data; propose a different one."
                self._decide(ledger, fold, pr.call_ix, src, False, "degenerate", best)
                continue
            f = fold.fitness_of(accepted + [src])
            ledger.evaluation(self.name, fold.held, src_hash(src), f, len(accepted) + 1)
            improved = np.isfinite(f) and f > best + 1e-9
            if improved:
                accepted.append(src); names.append(_name_of(src)); best = f
                feedback = "ACCEPTED '%s': it raised set accuracy to %.3f. Keep improving." % (names[-1], best)
            else:
                feedback = ("REJECTED '%s': set accuracy would be %.3f, not above the current %.3f. "
                            "Propose something that separates the samples the current set gets wrong."
                            % (_name_of(src), f if np.isfinite(f) else float('nan'), best))
            self._decide(ledger, fold, pr.call_ix, src, improved, "accept-if-improves", best)
            trace.append((pr.call_ix, best if np.isfinite(best) else float("nan")))
        return BankResult(accepted, trace, pr.call_ix, len(accepted), best if np.isfinite(best) else float("nan"))


# --------------------------------------------------------------------------- B. OCTree
class OCTree(Strategy):
    """Family B, structured feedback. Same accept-if-improves loop, but the signal handed back is a
    decision tree fit on the current bank, VERBALIZED: which split/region the tree gets wrong, so the
    LLM targets the next feature at the confusion rather than guessing from a scalar."""
    name = "octree"

    def run(self, fold, budget, llm, ledger):
        pr = Proposer(self.name, fold, llm, ledger)
        accepted: List[str] = []; names: List[str] = []
        best = -np.inf
        trace: List[Tuple[int, float]] = []
        diagnosis = "No features yet - propose a first discriminative band-math feature."
        while not budget.exhausted(pr.call_ix):
            prompt = "\n\n".join([
                TASK_LINE,
                "Current features: %s (set accuracy %.3f)." % (", ".join(names), best) if names
                else "No features accepted yet.",
                "DECISION-TREE DIAGNOSIS of where the current features fail:\n" + diagnosis,
                "Propose ONE NEW scalar feature that separates the confused region the diagnosis names.",
                CONTRACT_BLOCK])
            src = pr.ask(prompt)
            if src is None:
                diagnosis = "The last attempt failed to run; propose a simpler band-math feature."
                continue
            col = fold.dev_column(src)
            if col is None or np.std(col) < 1e-12:
                diagnosis = "That feature was degenerate; propose a different band combination."
                self._decide(ledger, fold, pr.call_ix, src, False, "degenerate", best)
                continue
            f = fold.fitness_of(accepted + [src])
            ledger.evaluation(self.name, fold.held, src_hash(src), f, len(accepted) + 1)
            improved = np.isfinite(f) and f > best + 1e-9
            if improved:
                accepted.append(src); names.append(_name_of(src)); best = f
            self._decide(ledger, fold, pr.call_ix, src, improved, "accept-if-improves(tree)", best)
            trace.append((pr.call_ix, best if np.isfinite(best) else float("nan")))
            diagnosis = _tree_diagnosis(fold, accepted, names)
        return BankResult(accepted, trace, pr.call_ix, len(accepted), best if np.isfinite(best) else float("nan"))


def _tree_diagnosis(fold: Fold, sources: Sequence[str], names: Sequence[str]) -> str:
    """Fit a shallow tree on the current bank and describe, in words, the region it gets most wrong.
    This IS the OCTree mechanism - a structured, interpretable feedback signal, not a scalar."""
    from sklearn.tree import DecisionTreeClassifier, export_text
    cols = []
    for s in sources:
        c = fold.dev_column(s)
        if c is not None and np.std(c) > 1e-12:
            cols.append(c)
    if not cols:
        return "No usable features yet - propose a first discriminative band-math feature."
    M = np.column_stack(cols)
    fn = list(names[:M.shape[1]]) or ["f%d" % i for i in range(M.shape[1])]
    clf = DecisionTreeClassifier(max_depth=3, min_samples_leaf=5, random_state=0).fit(M, fold.y_dev)
    leaves = clf.apply(M); pred = clf.predict(M); err = pred != fold.y_dev
    worst, worst_n = None, -1
    for lf in np.unique(leaves):
        ne = int(err[leaves == lf].sum())
        if ne > worst_n:
            worst_n, worst = ne, lf
    m = leaves == worst
    frac_dis = float(fold.y_dev[m].mean()) if m.any() else 0.0
    txt = export_text(clf, feature_names=fn, max_depth=3).strip()
    return ("A depth-3 tree on the current features misclassifies %d of %d dev samples. Its worst leaf "
            "holds %d samples (%d wrong), %.0f%% diseased mixed with healthy - the features do not "
            "separate that region. Tree:\n%s\nTarget the next feature at that confusion."
            % (int(err.sum()), len(fold.y_dev), int(m.sum()), worst_n, 100 * frac_dis, txt))


# --------------------------------------------------------------------------- C. LLM-FE
@dataclass
class _Prog:
    source: str
    name: str
    fitness: float


class LLMFE(Strategy):
    """Family C. Island-model evolutionary search: each island is a memory pool of scored feature
    PROGRAMS; each generation samples an island's best as in-context exemplars, asks the LLM to
    mutate/cross them into a MORE COMPLEX feature, executes it, scores it (code-execution fitness),
    and inserts it. Best programs migrate around a ring. The final bank is assembled by greedy
    multi-feature refinement over the whole population."""
    name = "llm_fe"
    N_ISLANDS = 3
    POP = 6
    MIGRATE_EVERY = 3
    MAX_BANK = 12

    def run(self, fold, budget, llm, ledger):
        pr = Proposer(self.name, fold, llm, ledger)
        islands: List[List[_Prog]] = [[] for _ in range(self.N_ISLANDS)]
        trace: List[Tuple[int, float]] = []
        best_seen = -np.inf

        def insert(isl: int, src: str):
            nonlocal best_seen
            if src is None:
                return
            col = fold.dev_column(src)
            if col is None or np.std(col) < 1e-12:
                self._decide(ledger, fold, pr.call_ix, src, False, "degenerate", best_seen)
                return
            f = fold.fitness_of([src])
            ledger.evaluation(self.name, fold.held, src_hash(src), f, 1, island=isl)
            if not np.isfinite(f):
                return
            islands[isl].append(_Prog(src, _name_of(src), f))
            islands[isl].sort(key=lambda p: -p.fitness)
            del islands[isl][self.POP:]
            if f > best_seen:
                best_seen = f
            accepted = f >= (islands[isl][-1].fitness if len(islands[isl]) >= self.POP else -np.inf)
            self._decide(ledger, fold, pr.call_ix, src, accepted, "island-insert", best_seen)
            trace.append((pr.call_ix, best_seen))

        # ---- seed each island with one COMPLEX feature
        for isl in range(self.N_ISLANDS):
            if budget.exhausted(pr.call_ix):
                break
            seed_prompt = "\n\n".join([
                TASK_LINE,
                "Propose ONE COMPLEX scalar feature (a ratio-of-ratios, a continuum-removed depth, or a "
                "curvature/second-derivative term - NOT a plain 2-band ratio). LLMs default to simple "
                "features; deliberately make this one structurally rich.", CONTRACT_BLOCK])
            insert(isl, pr.ask(seed_prompt, gen=0))

        # ---- evolutionary generations
        gen = 0
        while not budget.exhausted(pr.call_ix):
            gen += 1
            isl = gen % self.N_ISLANDS
            pool = islands[isl] or [p for I in islands for p in I]
            if not pool:
                insert(isl, pr.ask("\n\n".join([TASK_LINE, "Propose ONE complex band-math feature.",
                                                CONTRACT_BLOCK]), gen=gen))
                continue
            exemplars = sorted(pool, key=lambda p: -p.fitness)[:2]
            block = "\n\n".join("[cross-validation accuracy %.3f] %s:\n```python\n%s\n```"
                                % (p.fitness, p.name, p.source) for p in exemplars)
            mutate = "\n\n".join([
                TASK_LINE,
                "Here are the highest-scoring feature programs found so far:\n" + block,
                "MUTATE or COMBINE them into ONE NEW, more complex feature that should score higher - "
                "shift a band, take the ratio of two of them, add a curvature term, remove a continuum. "
                "Return one new compute().", CONTRACT_BLOCK])
            insert(isl, pr.ask(mutate, gen=gen, parents=[p.name for p in exemplars]))
            if gen % self.MIGRATE_EVERY == 0:                # ring migration of the island's best
                dst = (isl + 1) % self.N_ISLANDS
                if islands[isl]:
                    islands[dst].append(islands[isl][0]); islands[dst].sort(key=lambda p: -p.fitness)
                    del islands[dst][self.POP:]

        pool = {src_hash(p.source): p.source for I in islands for p in I}
        final, dev_fit = _greedy_select(fold, list(pool.values()), self.MAX_BANK)
        return BankResult(final, trace, pr.call_ix, sum(len(I) for I in islands), dev_fit)


# --------------------------------------------------------------------------- D. DrSR
class DrSR(LLMFE):
    """Family D. LLM-FE's island search PLUS two modules the survey credits DrSR with:
      (a) a data-aware insight block - per-wavelength class separability and class-mean shape,
          computed on the dev spectra, prepended to every prompt;
      (b) a learn-from-FAILURES memory - failed / chance-level features and WHY, plus what worked,
          reflected back so the search steers away from dead ends.
    """
    name = "drsr"

    def run(self, fold, budget, llm, ledger):
        from tomato_fl.discovery.llm_operator import spectral_summary, class_mean_curves
        try:
            data_block = ("DATA OBSERVATIONS (dev split only):\n"
                          + spectral_summary(fold.X_dev, fold.wl, fold.y_dev, fold.g_dev)
                          + "\n" + class_mean_curves(fold.X_dev, fold.wl, fold.y_dev))
        except Exception:
            data_block = ""
        works: List[str] = []            # "name (acc)"
        avoid: List[str] = []            # "name: reason"

        pr = Proposer(self.name, fold, llm, ledger)
        islands: List[List[_Prog]] = [[] for _ in range(self.N_ISLANDS)]
        trace: List[Tuple[int, float]] = []
        best_seen = -np.inf

        def memory_block() -> str:
            b = []
            if works:
                b.append("WHAT HAS WORKED:\n" + "\n".join("- " + w for w in works[-4:]))
            if avoid:
                b.append("WHAT TO AVOID (failed or scored at chance):\n" + "\n".join("- " + a for a in avoid[-4:]))
            return "\n\n".join(b)

        def insert(isl: int, src: str, parent_names=()):
            nonlocal best_seen
            if src is None:
                avoid.append("a proposal that did not produce runnable code")
                return
            nm = _name_of(src)
            col = fold.dev_column(src)
            if col is None or np.std(col) < 1e-12:
                avoid.append("%s: degenerate/constant on the data" % nm)
                self._decide(ledger, fold, pr.call_ix, src, False, "degenerate", best_seen)
                return
            f = fold.fitness_of([src])
            ledger.evaluation(self.name, fold.held, src_hash(src), f, 1, island=isl)
            if not np.isfinite(f):
                avoid.append("%s: could not be scored" % nm)
                return
            if f <= 0.55:
                avoid.append("%s: only %.3f (near chance)" % (nm, f))
            else:
                works.append("%s (%.3f)" % (nm, f))
            islands[isl].append(_Prog(src, nm, f)); islands[isl].sort(key=lambda p: -p.fitness)
            del islands[isl][self.POP:]
            if f > best_seen:
                best_seen = f
            self._decide(ledger, fold, pr.call_ix, src, True, "island-insert(drsr)", best_seen)
            trace.append((pr.call_ix, best_seen))

        def header(extra: str) -> str:
            parts = [TASK_LINE]
            if data_block:
                parts.append(data_block)
            mb = memory_block()
            if mb:
                parts.append(mb)
            parts.append(extra)
            parts.append(CONTRACT_BLOCK)
            return "\n\n".join(parts)

        for isl in range(self.N_ISLANDS):
            if budget.exhausted(pr.call_ix):
                break
            insert(isl, pr.ask(header(
                "Using the data observations, propose ONE COMPLEX scalar feature targeting the "
                "wavelengths where the classes separate most. Make it structurally rich."), gen=0))

        gen = 0
        while not budget.exhausted(pr.call_ix):
            gen += 1
            isl = gen % self.N_ISLANDS
            pool = islands[isl] or [p for I in islands for p in I]
            if not pool:
                insert(isl, pr.ask(header("Propose ONE complex band-math feature."), gen=gen))
                continue
            exemplars = sorted(pool, key=lambda p: -p.fitness)[:2]
            block = "\n\n".join("[accuracy %.3f] %s:\n```python\n%s\n```" % (p.fitness, p.name, p.source)
                                for p in exemplars)
            insert(isl, pr.ask(header(
                "Highest-scoring programs so far:\n" + block +
                "\n\nReflecting on what worked and what to avoid above, MUTATE or COMBINE these into ONE "
                "NEW, more complex feature that should score higher."), gen=gen,
                parents=[p.name for p in exemplars]), parent_names=[p.name for p in exemplars])
            if gen % self.MIGRATE_EVERY == 0:
                dst = (isl + 1) % self.N_ISLANDS
                if islands[isl]:
                    islands[dst].append(islands[isl][0]); islands[dst].sort(key=lambda p: -p.fitness)
                    del islands[dst][self.POP:]

        pool = {src_hash(p.source): p.source for I in islands for p in I}
        final, dev_fit = _greedy_select(fold, list(pool.values()), self.MAX_BANK)
        return BankResult(final, trace, pr.call_ix, sum(len(I) for I in islands), dev_fit)


# --------------------------------------------------------------------------- multi-feature refinement
def _greedy_select(fold: Fold, pool: Sequence[str], max_k: int) -> Tuple[List[str], float]:
    """Greedy forward selection over the population, maximising cross-tray CV. This is the
    'multi-feature refinement' the survey credits the evolutionary methods with; it costs NO LLM
    calls (selection over already-generated programs) and never touches the held-out tray."""
    remaining = [s for s in pool if fold.dev_column(s) is not None
                 and np.std(fold.dev_column(s)) > 1e-12]
    selected: List[str] = []
    best = -np.inf
    while remaining and len(selected) < max_k:
        scored = [(fold.fitness_of(selected + [s]), s) for s in remaining]
        f, s = max(scored, key=lambda t: (t[0] if np.isfinite(t[0]) else -np.inf))
        if not np.isfinite(f) or f <= best:
            break
        selected.append(s); remaining.remove(s); best = f
    if not selected and remaining:                     # never return empty if the pool is non-empty
        selected = [remaining[0]]; best = fold.fitness_of(selected)
    return selected, best if np.isfinite(best) else float("nan")


# --------------------------------------------------------------------------- registry
REGISTRY: Dict[str, Strategy] = {s.name: s for s in
                                 (KnowledgeOnly(), CAAFE(), OCTree(), LLMFE(), DrSR())}
ORDER = ["knowledge_only", "caafe", "octree", "llm_fe", "drsr"]


def get_strategies(names: Optional[Sequence[str]] = None) -> List[Strategy]:
    names = list(names) if names else ORDER
    return [REGISTRY[n] for n in names]
