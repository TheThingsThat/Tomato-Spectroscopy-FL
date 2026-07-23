"""Discovery run-ledger + invertible describe() parser (improvement #2, docs/12 §7.2).

The load-bearing guarantee: a ledger written by a paid run reconstructs the EXACT typed programs
0-API, so re-gating an old run reproduces identical gate verdicts for free.
"""

from __future__ import annotations

import numpy as np

import json

from tomato_fl.discovery.evolve import DiscoveryConfig, evolve
from tomato_fl.discovery.gate import Candidate, NoveltyGate
from tomato_fl.discovery.ledger import (RunLedger, evaluated_programs_from_records,
                                        fitness_from_records, parse_describe, programs_from_ledger,
                                        read_records)
from tomato_fl.discovery.llm_operator import LLMOperator
from tomato_fl.discovery.mock_operator import MockOperator
from tomato_fl.discovery.program import (Combine, Continuum, Curvature, NormDiff, Ratio, column)


def _syn(n=150, seed=0):
    """Synthetic spectra with a planted signal band, 3 clients — enough for a real gate run."""
    rng = np.random.default_rng(seed)
    wl = np.linspace(410, 1000, 48)
    y = (rng.random(n) < 0.5).astype(int)
    groups = np.array(["c%d" % (i % 3) for i in range(n)])
    base = rng.normal(0.4, 0.05, size=(n, wl.size))
    j = int(np.argmin(np.abs(wl - 670)))                      # plant a chlorophyll-well signal
    base[:, j] += 0.15 * y
    return np.clip(base, 1e-3, None), wl, y, groups


def test_parse_describe_round_trips_every_grammar_form():
    progs = [
        Ratio(930, 700), NormDiff(800, 680), Continuum(730, 680, 770), Curvature(700, 720, 740),
        Combine("ratio", Ratio(930, 700), Ratio(700, 930)),          # reciprocal pair
        Combine("nd", Ratio(573, 696), NormDiff(800, 680)),
        # nested combine whose leaves' describe() strings CONTAIN commas (depth/curv)
        Combine("ratio", Continuum(690, 650, 730), Curvature(720, 760, 800)),
        Combine("diff", Combine("ratio", Ratio(550, 670), Ratio(700, 670)), Curvature(660, 680, 700)),
    ]
    for p in progs:
        back = parse_describe(p.describe())
        assert back is not None, p.describe()
        assert back.describe() == p.describe()


def test_parse_describe_rejects_malformed():
    for bad in ["", "garbage", "R800/", "depth(700,680,770)", "ratio(R800/R700)",
                "(R800-R680)/(R800+R690)"]:                   # last: mismatched ND operands
        assert parse_describe(bad) is None


def test_runledger_persists_and_reconstructs(tmp_path):
    path = str(tmp_path / "run.jsonl")
    led = RunLedger(path, meta={"model": "unit-test"})
    parsed = [Ratio(800, 670), Continuum(730, 680, 770)]
    fallback = [Curvature(700, 720, 740)]
    led.log_call(prompt="P", reply="[...]", parsed=parsed, fallback=fallback, model="unit-test")
    led.log_evaluated({p.describe(): p for p in parsed + fallback},
                      cache={p.describe(): (0.6, None) for p in parsed + fallback})
    recs = read_records(path)
    assert recs[0]["kind"] == "run_meta"
    assert any(r["kind"] == "call" and r["prompt"] == "P" for r in recs)
    got = {p.describe() for p in programs_from_ledger(path)}
    assert got == {p.describe() for p in parsed + fallback}


def test_ledger_regate_reproduces_identical_gate_verdicts(tmp_path):
    """The core #2 guarantee: reconstruct the evaluated programs from the ledger and the gate
    returns the SAME category / promoted / is_novel for every one (0-API)."""
    X, wl, y, groups = _syn()
    path = str(tmp_path / "disc.jsonl")
    led = RunLedger(path)
    disc = evolve(X, wl, y, groups, operator=MockOperator(),
                  config=DiscoveryConfig(generations=3, seed=0), top_k=8, ledger=led)
    assert disc, "discovery produced nothing to test"

    gate = NoveltyGate(X, wl, y, groups, n_perm=200, seed=0)
    orig = {r.name: r for r in gate.evaluate(
        [Candidate(d.describe, d.column, spec=d.spec, bands_nm=d.bands, program=d.program)
         for d in disc])}

    # every top discovered program is present in the ledger and parses back identically
    ledger_set = {p.describe() for p in programs_from_ledger(path)}
    for d in disc:
        assert d.describe in ledger_set
        p2 = parse_describe(d.describe)
        assert p2 is not None and np.allclose(column(p2, X, wl), d.column, atol=1e-9)

    # re-gate the RECONSTRUCTED programs -> identical verdicts (spec via canonical_spec, exactly as
    # the shipped drivers + regate_from_ledger.py do)
    recon = [parse_describe(d.describe) for d in disc]
    regated = gate.evaluate([Candidate(p.describe(), column(p, X, wl), spec=p.canonical_spec(),
                                       bands_nm=p.bands(), program=p) for p in recon])
    for d, r in zip(disc, regated):
        o = orig[d.describe]
        assert (r.category, r.is_novel, r.promoted) == (o.category, o.is_novel, o.promoted)


class _OverEmitLLM:
    """A fake LLM that emits MORE grammar programs (as the DSL JSON) than any population asks for,
    so ``parsed>n``: the surplus is logged to the ledger's call records but NEVER evaluated/gated.
    This is the exact condition (LLM over-emission) that a paid gpt-oss run hits."""
    model = "fake-overemit"

    def __init__(self):
        self.n_calls = 0
        bands = [670, 700, 550, 800, 860, 930, 940, 970, 531, 570, 705, 720]
        self._reply = json.dumps([{"type": "ratio", "a": bands[i], "b": bands[(i + 1) % len(bands)]}
                                  for i in range(len(bands))])   # 12 grounded ratios, deterministic

    def complete(self, prompt):
        self.n_calls += 1
        return self._reply


def test_regate_uses_only_the_evaluated_set_not_the_union(tmp_path):
    """Regression for the adversarial finding: when the LLM over-emits (parsed>n), the ledger's
    programs_from_ledger UNION is a strict superset of what the run gated. Re-gating must use the
    EVALUATED set (evaluated_programs_from_records) so the candidate set — and thus the Stage-4
    BH-FDR across it — matches the run, reproducing identical verdicts."""
    X, wl, y, groups = _syn()
    path = str(tmp_path / "overemit.jsonl")
    led = RunLedger(path, meta={"model": "fake-overemit", "seed": 0, "top_k": 8,
                                "objective": "nested_cv_auc"})
    op = LLMOperator(_OverEmitLLM(), ledger=led)
    top_k = 8
    disc = evolve(X, wl, y, groups, operator=op,
                  config=DiscoveryConfig(n_islands=1, pop=6, generations=2, seed=0),
                  top_k=top_k, ledger=led)
    assert disc, "discovery produced nothing to test"

    records = read_records(path)
    union = {p.describe() for p in programs_from_ledger(path)}
    evaluated = {p.describe() for p in evaluated_programs_from_records(records)}
    # the surplus really exists: the union carries LLM-parsed programs the run never evaluated
    assert union - evaluated, "expected LLM over-emission surplus in the ledger union"
    assert {d.describe for d in disc} <= evaluated                  # the gated set came from evaluated

    gate = NoveltyGate(X, wl, y, groups, n_perm=200, seed=0)
    run_verdicts = {r.name: (r.category, r.is_novel, r.promoted) for r in gate.evaluate(
        [Candidate(d.describe, d.column, spec=d.spec, bands_nm=d.bands, program=d.program)
         for d in disc])}

    # reconstruct exactly as regate_from_ledger.py does: evaluated set, ranked by RECORDED fitness
    ledger_fit = fitness_from_records(records)
    progs = evaluated_programs_from_records(records)
    scored = sorted(((p, ledger_fit[p.describe()]) for p in progs if p.describe() in ledger_fit
                     and ledger_fit[p.describe()] > 0.0), key=lambda t: -t[1])[:top_k]
    regated = gate.evaluate([Candidate(p.describe(), column(p, X, wl), spec=p.canonical_spec(),
                                       bands_nm=p.bands(), program=p) for p, _f in scored])
    # SAME candidate set as the run, and identical verdicts
    assert [p.describe() for p, _ in scored] == [d.describe for d in disc]
    for p, _f in scored:
        r = next(rr for rr in regated if rr.name == p.describe())
        assert (r.category, r.is_novel, r.promoted) == run_verdicts[p.describe()]
