"""Fast regression tests for the Phase 0/1 foundation (no network, no LLM)."""
import numpy as np

from tomato_fl import data_spectra, features
from tomato_fl.rules import Predicate, Rule, RuleSet, fit_rule_oracle
from tomato_fl.server_rules import aggregate_rules
from tomato_fl.spectra_task import SpectraTask


def test_dedup_and_counts():
    ds = data_spectra.load_dataset(clip_saturation=True)
    assert ds.n_samples == 469                       # duplicate diseased tray dropped
    assert ds.class_balance() == (252, 217)
    assert "Tray2_day5_diseased.csv" in ds.dropped_files
    assert ds.unique_trays() == ["Tray1", "Tray2", "Tray3", "Tray4", "Tray5"]
    assert ds.wavelengths.min() > 380 and ds.wavelengths.max() < 1021.5


def test_tray_grouped_splits_are_disjoint():
    ds = data_spectra.load_dataset()
    for held, train, test in ds.leave_one_tray_out():
        assert set(ds.trays[train]).isdisjoint(set(ds.trays[test]))
        assert set(ds.trays[test]) == {held}


def test_feature_determinism_and_finite():
    ds = data_spectra.load_dataset()
    F1, names = features.compute_feature_matrix(ds.X[:8], ds.wavelengths)
    F2, _ = features.compute_feature_matrix(ds.X[:8], ds.wavelengths)
    assert np.allclose(F1, F2)
    assert np.isfinite(F1).all()
    assert names == features.FEATURE_NAMES
    assert set(features.CORE_FEATURES).issubset(set(names))


def test_parse_answers():
    p = SpectraTask.parse
    assert p("Answer: diseased") == 1
    assert p("healthy") == 0
    assert p("I think it is DISEASED.") == 1
    assert p("Reasoning... Answer: healthy") == 0
    assert p("no idea") is None


def test_rule_oracle_recovers_local_signal():
    ds = data_spectra.load_dataset(clip_saturation=True)
    F, names = features.compute_feature_matrix(ds.X, ds.wavelengths)
    ci = [names.index(n) for n in features.CORE_FEATURES]
    idx = ds.client_indices()["Tray1"]
    rs = fit_rule_oracle(F[np.ix_(idx, ci)], ds.y[idx], features.CORE_FEATURES, max_depth=2)
    assert len(rs.rules) >= 2
    assert rs.accuracy(F[np.ix_(idx, ci)], ds.y[idx], features.CORE_FEATURES) > 0.85


def test_aggregate_median_threshold():
    r1 = RuleSet([Rule((Predicate("PRI", "<=", 0.00),), 1, 1.0)], 0)
    r2 = RuleSet([Rule((Predicate("PRI", "<=", 0.10),), 1, 0.9)], 0)
    g = aggregate_rules([r1, r2], min_clients=2)
    assert isinstance(g, RuleSet) and len(g.rules) == 1
    assert abs(g.rules[0].predicates[0].threshold - 0.05) < 1e-9   # median reconciliation


def test_rule_embedding_stance_equivalence():
    from tomato_fl.rule_embedding import embed_rule
    feats = ["CTR2", "NDRE"]
    # "high CTR2 -> diseased" and "low CTR2 -> healthy" are the SAME stance
    a = embed_rule(Rule((Predicate("CTR2", ">", 0.70),), 1), feats)
    b = embed_rule(Rule((Predicate("CTR2", "<=", 0.60),), 0), feats)
    assert float(np.dot(a, b)) > 0.99
    # opposite stance -> opposite vector
    c = embed_rule(Rule((Predicate("CTR2", ">", 0.70),), 0), feats)
    assert float(np.dot(a, c)) < -0.99


def test_semantic_aggregation_finds_consensus():
    from tomato_fl.server_semantic import aggregate_rules_semantic, personalize
    feats = ["CTR2", "NDRE", "PRI"]
    c1 = RuleSet([Rule((Predicate("CTR2", ">", 0.70),), 1, 1.0)], 0)
    c2 = RuleSet([Rule((Predicate("CTR2", ">", 0.66),), 1, 1.0)], 0)
    res = aggregate_rules_semantic([c1, c2], feats, min_samples=2)
    assert len(res.global_ruleset.rules) >= 1
    assert any(p.feature == "CTR2" for r in res.global_ruleset.rules for p in r.predicates)
    # personalization keeps a client's own (idiosyncratic) rule
    local = RuleSet([Rule((Predicate("PRI", "<=", -0.01),), 1, 0.9)], 0)
    pers = personalize(res.global_ruleset, local)
    assert any(p.feature == "PRI" for r in pers.rules for p in r.predicates)
