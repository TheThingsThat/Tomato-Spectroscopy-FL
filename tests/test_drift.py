"""Unit tests for the induced covariate-drift model (tomato_fl/drift.py)."""
import numpy as np

from tomato_fl.drift import apply_drift, drift_spec, modes

WL = np.linspace(400.0, 1000.0, 60)


def _X(n=8, seed=0):
    rng = np.random.default_rng(seed)
    return rng.uniform(0.1, 0.9, size=(n, WL.size))


def test_identity_is_noop():
    X = _X()
    assert np.allclose(apply_drift(X, WL, rows=[0, 1, 2], gain=1.0), X)      # all-default = identity


def test_empty_rows_is_noop():
    X = _X()
    assert np.allclose(apply_drift(X, WL, rows=[], gain=2.0, tilt=0.5), X)


def test_only_rows_touched_and_input_not_mutated():
    X = _X()
    X_before = X.copy()
    Xd = apply_drift(X, WL, rows=[1, 3], gain=1.5, tilt=0.2, offset=0.05)
    assert Xd is not X and np.allclose(X, X_before)                          # returns a copy
    untouched = [0, 2, 4, 5, 6, 7]
    assert np.allclose(Xd[untouched], X[untouched])
    assert not np.allclose(Xd[[1, 3]], X[[1, 3]])
    assert Xd.shape == X.shape


def test_global_gain_scales_and_cancels_in_a_ratio():
    X = _X()
    r = [0, 1]
    g = 1.7
    Xd = apply_drift(X, WL, rows=r, gain=g)
    assert np.allclose(Xd[r], X[r] * g)                                      # pure multiplicative
    assert np.allclose(X[r][:, 10] / X[r][:, 20], Xd[r][:, 10] / Xd[r][:, 20])  # ratio invariant


def test_offset_is_additive():
    X = _X()
    Xd = apply_drift(X, WL, rows=[0], offset=0.1)
    assert np.allclose(Xd[0], X[0] + 0.1)


def test_tilt_distorts_a_band_ratio():
    X = _X()
    Xd = apply_drift(X, WL, rows=[0], tilt=0.3)
    assert not np.isclose(X[0][10] / X[0][20], Xd[0][10] / Xd[0][20])        # shape change moves the ratio


def test_warp_shifts_a_ramp_by_one_sample():
    ramp = np.linspace(0.0, 1.0, WL.size)[None, :].repeat(3, 0)
    Xd = apply_drift(ramp, WL, rows=[0, 1, 2], warp_nm=(WL[1] - WL[0]))
    assert np.allclose(Xd[0][:-1], ramp[0][1:], atol=1e-9)                   # +1 sample miscalibration


def test_drift_spec_level0_is_identity_for_every_mode():
    for m in modes():
        s = drift_spec(m, 0.0, ref_scale=1.0)
        assert s == dict(gain=1.0, tilt=0.0, offset=0.0, slope=0.0, warp_nm=0.0)


def test_drift_spec_is_monotone_in_severity():
    lo, hi = drift_spec("combined", 0.5, 1.0), drift_spec("combined", 1.0, 1.0)
    assert hi["gain"] > lo["gain"] > 1.0
    assert hi["tilt"] > lo["tilt"] > 0.0
    assert hi["warp_nm"] > lo["warp_nm"] > 0.0


def test_gain_mode_is_pure_multiplicative():
    s = drift_spec("gain", 1.0, ref_scale=5.0)
    assert s["gain"] > 1.0 and s["tilt"] == 0.0 and s["offset"] == 0.0 and s["slope"] == 0.0


def test_baseline_offset_scales_with_ref():
    s1 = drift_spec("baseline", 1.0, ref_scale=1.0)
    s10 = drift_spec("baseline", 1.0, ref_scale=10.0)
    assert np.isclose(s10["offset"], 10.0 * s1["offset"]) and s1["offset"] > 0.0


def test_unknown_mode_raises():
    try:
        drift_spec("bogus", 0.5, 1.0)
    except ValueError:
        return
    raise AssertionError("expected ValueError for unknown mode")
