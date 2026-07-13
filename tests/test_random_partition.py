"""Tests for the random-partition control domain (deterministic, no network)."""
import numpy as np

from tomato_fl.domain import RandomPartitionDomain, TomatoSpectraDomain


def test_random_partition_deterministic_and_balanced():
    d0 = RandomPartitionDomain(n_clients=4, seed=0)
    d0b = RandomPartitionDomain(n_clients=4, seed=0)
    X, y, g0, meta = d0.load()
    _, _, g0b, _ = d0b.load()
    assert np.array_equal(g0, g0b)                      # same seed -> identical partition
    clients = sorted(set(g0.tolist()))
    assert clients == ["R0", "R1", "R2", "R3"]
    # every client is DUAL-class (stratified round-robin) and roughly balanced in size
    sizes = [int((g0 == c).sum()) for c in clients]
    for c in clients:
        assert len(set(y[g0 == c].tolist())) == 2
    assert max(sizes) - min(sizes) <= 2                 # round-robin => near-equal client sizes


def test_random_partition_differs_by_seed_but_shares_features():
    d0 = RandomPartitionDomain(n_clients=4, seed=0)
    d1 = RandomPartitionDomain(n_clients=4, seed=1)
    assert not np.array_equal(d0.load()[2], d1.load()[2])   # different seed -> different clients
    # features/subset are identical to the tray domain (only grouping changed)
    tray = TomatoSpectraDomain()
    Fr, nr = tray.compute_features(tray.load()[0], tray.load()[3])
    Fp, npn = d0.compute_features(d0.load()[0], d0.load()[3])
    assert np.array_equal(Fr, Fp) and nr == npn
    assert d0.feature_subset() == tray.feature_subset()
    # raw X is unchanged
    assert np.array_equal(d0.load()[0], tray.load()[0])
