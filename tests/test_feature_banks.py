"""P0.3 regression tests for the named, content-hashed LLM feature banks.

WHY. `exp_006.reconstruct_bank` read mutable run artifacts, so the same code produced a 90- and
then a 476-feature tomato bank, and the ICL verdict flipped with it (0.719 rank-1 -> 0.578
rank-9). Nothing in either artifact recorded which bank had been used. These tests pin the sizes,
pin that the hash is content-addressed, and pin that the two historically-published banks which
CANNOT be regenerated are refused loudly rather than silently substituted.
"""
import numpy as np
import pytest

from research_loop import feature_banks as FB


@pytest.fixture(scope="module")
def tomato():
    from research_loop.sweep import load_task
    X, y, g, wl, _ = load_task("tomato")
    return X, wl


def test_default_banks_are_the_published_ones(tomato):
    assert FB.default_bank_name("tomato") == "tomato_union"
    assert FB.default_bank_name("milk") == "milk_bank"


def test_tomato_union_size_is_pinned(tomato):
    X, wl = tomato
    progs, meta = FB.load_bank("tomato_union", X, wl)
    assert len(progs) == 476, "the paper-run tomato bank is 476 after filtering"
    assert meta["bank_size"] == 476
    assert meta["bank"] == "tomato_union"


def test_tomato_persisted_is_the_40_committed_strings(tomato):
    """exp_005 claims n_llm_features=90 but only 40 strings were ever committed."""
    X, wl = tomato
    progs, meta = FB.load_bank("tomato_persisted", X, wl)
    assert len(progs) == 40
    assert meta["bank_size"] == 40


def test_persisted_is_a_strict_subset_of_the_union(tomato):
    X, wl = tomato
    u, _ = FB.load_bank("tomato_union", X, wl)
    p, _ = FB.load_bank("tomato_persisted", X, wl)
    assert {x.describe() for x in p} < {x.describe() for x in u}


def test_unrecoverable_banks_raise_rather_than_silently_substitute(tomato):
    """The 0.719 pilot bank and the 87-feature milk bank are gone. Refuse, do not guess."""
    X, wl = tomato
    for name in ("tomato_gated90", "milk_bank87"):
        assert name in FB.UNRECOVERABLE
        with pytest.raises(ValueError, match="NOT recoverable"):
            FB.load_bank(name, X, wl)


def test_unknown_bank_raises(tomato):
    X, wl = tomato
    with pytest.raises(KeyError):
        FB.load_bank("no_such_bank", X, wl)


def test_hash_is_content_addressed_and_order_independent(tomato):
    X, wl = tomato
    progs, meta = FB.load_bank("tomato_union", X, wl)
    assert FB.bank_hash(progs) == meta["bank_hash"]
    assert FB.bank_hash(list(reversed(progs))) == meta["bank_hash"], "order must not matter"
    assert FB.bank_hash(progs[:-1]) != meta["bank_hash"], "content must matter"


def test_hash_distinguishes_the_two_tomato_banks(tomato):
    X, wl = tomato
    _, mu = FB.load_bank("tomato_union", X, wl)
    _, mp = FB.load_bank("tomato_persisted", X, wl)
    assert mu["bank_hash"] != mp["bank_hash"]


def test_meta_is_json_serializable_for_artifacts(tomato):
    import json
    X, wl = tomato
    _, meta = FB.load_bank("tomato_persisted", X, wl)
    json.loads(json.dumps(meta))
    assert set(meta) == {"bank", "bank_task", "bank_size", "bank_hash", "bank_provenance"}


def test_reconstruct_bank_is_unchanged_for_existing_callers(tomato):
    """Backward compatibility: published numbers must keep their meaning."""
    from research_loop.exp_006_classifiers_on_llm_feats import reconstruct_bank
    X, wl = tomato
    assert len(reconstruct_bank("tomato", X, wl)) == 476


def test_every_bank_is_row_independent(tomato):
    """The leakage invariant: a bank member whose column depends on other rows would make the
    featurize-then-split protocol unsound. `_filter` drops them; assert none survive."""
    from tomato_fl.discovery.program import is_row_independent
    X, wl = tomato
    progs, _ = FB.load_bank("tomato_persisted", X, wl)
    assert all(is_row_independent(p, X, wl) for p in progs)
