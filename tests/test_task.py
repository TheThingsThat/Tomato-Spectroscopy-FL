"""Tests for SpectralTask / EvalProtocol / DomainBank (tomato_fl/agent/task.py).

The load-bearing test is BIT-IDENTITY: routing an existing domain through
SpectralTask + DomainBank + core_matrix must return exactly what
`evaluation._core_matrix(domain)` returns. It is the same array through the same code
path, so anything less means the adapter is lying and every reproduced number is suspect.
"""
import numpy as np
import pytest

from tomato_fl.agent.task import (DomainBank, EvalProtocol, Fold, SpectralTask, core_matrix)
from tomato_fl.domain import Custom28Domain, TomatoBSplineDomain, TomatoSpectraDomain
from tomato_fl.evaluation import _core_matrix

WL = np.linspace(400.0, 1000.0, 20)


def _toy(n=24, seed=0, wl=WL):
    rng = np.random.default_rng(seed)
    X = rng.uniform(0.1, 0.9, size=(n, len(wl)))
    y = np.array([0, 1] * (n // 2))
    groups = np.array([f"C{i % 3}" for i in range(n)])
    return SpectralTask(X=X, wavelengths=wl, y=y, groups=groups, name="toy")


# --------------------------------------------------------------------------- construction
def test_rejects_length_mismatch():
    with pytest.raises(ValueError, match="length mismatch"):
        SpectralTask(X=np.zeros((4, 20)), wavelengths=WL, y=np.zeros(3), groups=np.array(["a"] * 4))


def test_rejects_descending_axis_when_spectral():
    """drift.apply_drift resamples with np.interp, which needs ascending xp."""
    with pytest.raises(ValueError, match="ascending"):
        SpectralTask(X=np.zeros((4, 20)), wavelengths=WL[::-1], y=np.zeros(4),
                     groups=np.array(["a"] * 4))


def test_rejects_width_mismatch_when_spectral():
    with pytest.raises(ValueError, match="is_spectral"):
        SpectralTask(X=np.zeros((4, 7)), wavelengths=WL, y=np.zeros(4), groups=np.array(["a"] * 4))


def test_non_spectral_task_skips_the_axis_checks():
    """Custom28Domain's X is a 28-col FEATURE matrix while its wavelengths are the 300-band
    grid — flipping X's columns to 'canonicalize' would silently reorder features."""
    t = SpectralTask(X=np.zeros((4, 7)), wavelengths=WL, y=np.zeros(4),
                     groups=np.array(["a"] * 4), is_spectral=False)
    assert t.X.shape == (4, 7) and not t.is_spectral


def test_labels_come_from_class_names():
    t = SpectralTask(X=np.zeros((2, 20)), wavelengths=WL, y=np.array([0, 1]),
                     groups=np.array(["a", "b"]), class_names={0: "low_fat", 1: "high_fat"})
    assert t.labels == ("low_fat", "high_fat")          # what gate_and_template(labels=) wants


def test_clients_drop_single_class_groups():
    t = SpectralTask(X=np.zeros((4, 20)), wavelengths=WL, y=np.array([0, 0, 0, 1]),
                     groups=np.array(["mono", "mono", "dual", "dual"]))
    assert t.clients() == ["dual"]                      # a single-class client cannot train or be scored
    assert sorted(t.client_indices(dual_only=False)) == ["dual", "mono"]


# --------------------------------------------------------------------------- BIT-IDENTITY
@pytest.mark.parametrize("factory,label", [
    (TomatoSpectraDomain, "TomatoSpectraDomain"),
    (Custom28Domain, "Custom28Domain"),
    (TomatoBSplineDomain, "TomatoBSplineDomain"),
])
def test_adapter_is_bit_identical_to_core_matrix(factory, label):
    dom = factory()
    F1, n1, s1, Fc1, y1, g1, ci1 = _core_matrix(dom)
    F2, n2, s2, Fc2, y2, g2, ci2 = core_matrix(SpectralTask.from_domain(dom), DomainBank(dom))
    assert np.array_equal(F1, F2), f"{label}: feature matrix diverged"
    assert n1 == n2 and s1 == s2 and ci1 == ci2
    assert np.array_equal(Fc1, Fc2)
    assert np.array_equal(np.asarray(y1), np.asarray(y2))
    assert np.array_equal(np.asarray(g1).astype(str), np.asarray(g2).astype(str))


def test_from_domain_carries_clients_and_labels():
    t = SpectralTask.from_domain(Custom28Domain())
    assert t.clients() == ["Tray1", "Tray3", "Tray4", "Tray5"]      # Tray2 is healthy-only
    assert t.labels == ("healthy", "diseased")
    assert not t.is_spectral                            # X is the 28-col feature matrix, not spectra


def test_from_domain_flags_passthrough_width():
    t = SpectralTask.from_domain(TomatoBSplineDomain())
    assert t.X.shape[1] == 10 and len(t.wavelengths) == 300 and not t.is_spectral


# --------------------------------------------------------------------------- folds
def test_cold_loto_holds_out_each_client_entirely():
    t = _toy()
    cidx = t.client_indices()
    folds = list(EvalProtocol.cold_loto(t))
    assert [f.held for f in folds] == t.clients()
    for f in folds:
        assert np.array_equal(f.test_idx, cidx[f.held])             # the ENTIRE held client
        assert f.held not in f.clients
        assert len(np.intersect1d(f.train_pool, f.test_idx)) == 0   # disjoint


def test_cold_loto_train_frac_encodes_the_two_runner_protocols():
    """`run_allengines_fed` (tomato) trains on 100% of every other client;
    `run_milk_cold_loto` trains on 80% and holds 20% back — even when tune=False.
    The two runners disagree on what 'cold-LOTO' means; make it explicit."""
    t = _toy(n=60)
    full = next(iter(EvalProtocol.cold_loto(t, train_frac=1.0)))
    part = next(iter(EvalProtocol.cold_loto(t, train_frac=0.8, seed=0)))
    assert full.val_idx is None
    assert part.val_idx is not None and len(part.val_idx) > 0
    assert len(part.train_pool) < len(full.train_pool)              # genuinely less training data
    # fit / validation / held-out test are mutually disjoint
    assert len(np.intersect1d(part.train_pool, part.val_idx)) == 0
    assert len(np.intersect1d(part.val_idx, part.test_idx)) == 0
    assert len(np.intersect1d(part.train_pool, part.test_idx)) == 0


def test_cold_loto_is_deterministic_given_seed():
    t = _toy(n=60)
    a = [f.train_pool for f in EvalProtocol.cold_loto(t, train_frac=0.8, seed=1)]
    b = [f.train_pool for f in EvalProtocol.cold_loto(t, train_frac=0.8, seed=1)]
    assert all(np.array_equal(x, z) for x, z in zip(a, b))


def test_in_fed_sees_every_client_and_does_not_leak():
    t = _toy(n=60)
    f = EvalProtocol.in_fed(t, seed=0, test_size=0.3)
    assert f.clients == t.clients()                                  # every client seen
    assert len(np.intersect1d(f.train_pool, f.test_idx)) == 0


def test_in_fed_matches_run_showwork_eval_sss():
    """Folds must reproduce, so the split helper is kept behaviourally identical."""
    from run_showwork_eval import _sss as ref_sss
    from tomato_fl.agent.task import _sss as ours

    t = _toy(n=60)
    idx = t.client_indices()["C0"]
    a1, b1 = ours(idx, t.y, 0.3, 0)
    a2, b2 = ref_sss(idx, t.y, 0.3, 0)
    assert np.array_equal(a1, a2) and np.array_equal(b1, b2)


# --------------------------------------------------------------------------- banks
def test_domain_bank_exposes_subset_and_meanings():
    dom = TomatoSpectraDomain()
    bank = DomainBank(dom)
    assert bank.subset() == dom.feature_subset()
    assert isinstance(bank.meanings(), dict)            # absent hook -> {} rather than AttributeError


def test_core_matrix_subset_indexes_into_names():
    dom = TomatoSpectraDomain()
    F, names, subset, Fc, y, groups, ci = core_matrix(SpectralTask.from_domain(dom), DomainBank(dom))
    assert Fc.shape[1] == len(subset)
    assert all(names[c] == s for c, s in zip(ci, subset))
    assert np.array_equal(Fc, F[:, ci])
