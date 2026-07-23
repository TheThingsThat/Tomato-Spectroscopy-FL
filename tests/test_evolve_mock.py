"""Phase C — the typed grammar, the deterministic mock operator, and the evolutionary loop
(guardrail G1: a CODE-emitting mock, reproducible, row-independent survivors)."""

from __future__ import annotations

import numpy as np
import pytest

from tomato_fl.agent import registry as reg
from tomato_fl.discovery import program as pr
from tomato_fl.discovery.evolve import DiscoveryConfig, evolve
from tomato_fl.discovery.mock_operator import MockOperator, mutate, random_program


@pytest.fixture(scope="module")
def data():
    from tomato_fl.domain import TomatoSpectraDomain
    dom = TomatoSpectraDomain(clip_saturation=False)
    X, y, g, meta = dom.load()
    return np.asarray(X, dtype=float), np.asarray(meta["wavelengths"], dtype=float), np.asarray(y), np.asarray(g)


# -- grammar ----------------------------------------------------------------
def test_program_specs_and_columns():
    X = np.array([[1.0, 2.0, 4.0], [2.0, 1.0, 8.0]])
    wl = np.array([500.0, 700.0, 900.0])
    assert pr.Ratio(500, 700).to_spec().kind == "ratio"
    assert pr.NormDiff(500, 700).to_spec().kind == "norm_diff"
    assert pr.Curvature(500, 700, 900).to_spec() is None          # rich -> no simple spec
    comb = pr.Combine("ratio", pr.Ratio(900, 700), pr.NormDiff(500, 700))
    col = pr.column(comb, X, wl)
    assert col.shape == (2,) and np.isfinite(col).all()
    assert comb.to_spec() is None and len(comb.bands()) == 4


def test_programs_are_row_independent(data):
    X, wl, _y, _g = data
    rng = np.random.default_rng(0)
    for _ in range(30):
        p = random_program(rng, wl)
        assert pr.is_row_independent(p, X, wl)


# -- mock operator ----------------------------------------------------------
def test_mock_operator_is_deterministic(data):
    X, wl, _y, _g = data
    op = MockOperator()
    a = [p.describe() for p in op.initialize(10, np.random.default_rng(1), wl)]
    b = [p.describe() for p in op.initialize(10, np.random.default_rng(1), wl)]
    assert a == b
    parents = op.initialize(5, np.random.default_rng(2), wl)
    p1 = [p.describe() for p in op.propose(parents, 8, np.random.default_rng(3), wl)]
    p2 = [p.describe() for p in op.propose(parents, 8, np.random.default_rng(3), wl)]
    assert p1 == p2


def test_mock_is_code_not_labels():
    """G1: the operator emits typed programs (code), never the BlackBoxLLM label mock."""
    rng = np.random.default_rng(0)
    wl = np.linspace(380.0, 1021.0, 300)
    p = random_program(rng, wl)
    assert isinstance(p, pr.Program) and p.describe() not in ("healthy", "diseased")


# -- the loop ---------------------------------------------------------------
def test_evolve_deterministic_and_valid(data):
    X, wl, y, g = data
    cfg = DiscoveryConfig(n_islands=3, pop=8, generations=3, seed=0)
    d1 = evolve(X, wl, y, g, config=cfg, top_k=10)
    d2 = evolve(X, wl, y, g, config=cfg, top_k=10)
    assert [d.describe for d in d1] == [d.describe for d in d2]     # reproducible
    assert len(d1) > 0
    for d in d1:
        assert pr.is_row_independent(d.program, X, wl)              # leakage-safe
        assert pr.grounded_bands(d.program, wl)                     # physically grounded
        assert 0.0 < d.fitness <= 1.0


# -- allowlist wiring -------------------------------------------------------
def test_codegen_allowlist_has_feature_kinds_not_predictor_for_discovery():
    assert reg.is_allowed("spectral-feature-program")
    assert reg.allowed("spectral-feature-program").kind == "feature"
    assert reg.allowed("supervised-band-selection").kind == "supervised_feature"
    # the predictor entry stays, but is a distinct method (discovery never routes to it)
    assert reg.allowed("TLBO-ELM").kind == "predictor"
