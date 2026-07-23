"""Tests for the training-data degradation utilities (deterministic, no network)."""
import numpy as np

from tomato_fl import degrade as DG


def _xy(n=200, wl=60, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.uniform(1000, 5000, size=(n, wl))
    y = rng.integers(0, 2, size=n)
    return X, y, rng


def test_subsample_keeps_balance_and_shrinks():
    X, y, rng = _xy()
    idx = np.arange(len(y))
    sub = DG.subsample_balanced(idx, y, 0.25, rng)
    assert len(sub) < len(idx) and len(set(sub.tolist())) == len(sub)          # smaller, distinct
    assert set(y[sub].tolist()) == {0, 1}                                       # both classes survive
    frac_pos = (y[sub] == 1).mean(); assert abs(frac_pos - (y == 1).mean()) < 0.15  # ~preserves ratio
    assert np.array_equal(DG.subsample_balanced(idx, y, 1.0, rng), idx)         # frac>=1 -> unchanged


def test_mask_impute_finite_and_train_only():
    X, y, rng = _xy()
    rows = np.arange(0, 100)                                                    # "train" rows
    Xo = DG.mask_and_impute_bands(X, rows, 0.4, rng)
    assert np.isfinite(Xo).all()                                               # imputed -> no NaN
    assert np.array_equal(Xo[100:], X[100:])                                    # test rows untouched
    assert not np.array_equal(Xo[rows], X[rows])                                # train rows changed
    # imputed cells equal a per-band mean -> degraded rows move toward the band mean (variance drops)
    assert Xo[rows].std(0).mean() < X[rows].std(0).mean()


def test_contiguous_band_dropout_is_one_block_and_train_only():
    X, y, rng = _xy()
    rows = np.arange(0, 100)                                                    # "train" rows
    Xo = DG.mask_contiguous_bands(X, rows, 0.4, rng)
    assert np.isfinite(Xo).all()
    assert np.array_equal(Xo[100:], X[100:])                                    # test rows untouched
    changed = np.where(~np.all(np.isclose(Xo[rows], X[rows]), axis=0))[0]
    assert len(changed) > 0
    assert np.array_equal(changed, np.arange(changed[0], changed[-1] + 1))      # ONE contiguous block
    assert abs(len(changed) - int(round(0.4 * X.shape[1]))) <= 1                # ~40% of the band axis
    assert np.allclose(Xo[rows][:, changed].std(0), 0.0)                        # region collapsed to per-band mean
    assert np.array_equal(DG.mask_contiguous_bands(X, rows, 0.0, rng), X)       # p=0 -> unchanged


def test_spectral_noise_scales_and_train_only():
    X, y, rng = _xy()
    rows = np.arange(0, 100)
    lo = DG.add_spectral_noise(X, rows, 0.05, rng)
    hi = DG.add_spectral_noise(X, rows, 0.20, rng)
    assert np.array_equal(lo[100:], X[100:]) and np.array_equal(hi[100:], X[100:])   # test untouched
    dev_lo = np.abs(lo[rows] - X[rows]).mean(); dev_hi = np.abs(hi[rows] - X[rows]).mean()
    assert dev_hi > dev_lo > 0                                                  # more sigma -> more perturbation


def test_flip_labels_fraction_and_train_only():
    X, y, rng = _xy()
    rows = np.arange(0, 100)
    yo = DG.flip_labels(y, rows, 0.2, rng)
    assert np.array_equal(yo[100:], y[100:])                                    # test labels untouched
    n_flip = int((yo[rows] != y[rows]).sum())
    assert n_flip == 20                                                         # exactly 20% of 100
    assert set(np.unique(yo).tolist()) <= {0, 1}


def test_degraded_domain_roundtrip():
    X, y, rng = _xy(n=40, wl=64)
    wl = np.linspace(400, 1000, 64)
    groups = np.array(["R0", "R1"] * 20)
    dom = DG.DegradedDomain(X, y, groups, wl)
    Xl, yl, gl, meta = dom.load()
    assert Xl.shape == X.shape and np.array_equal(yl, y) and meta["wavelengths"].shape == (64,)
    F, names = dom.compute_features(Xl, meta)
    assert F.shape[0] == 40 and len(names) == F.shape[1]
    assert set(dom.feature_subset()).issubset(set(names))                       # CORE subset present
