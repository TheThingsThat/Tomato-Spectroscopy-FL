"""Tests for Accumulated Local Effects (deterministic, no network)."""
import numpy as np

from tomato_fl import ale as ALE


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def _data(n=400, seed=0):
    rng = np.random.default_rng(seed)
    x0 = rng.normal(size=n)
    x1 = x0 + 0.05 * rng.normal(size=n)          # x1 ~ x0 (strongly correlated)
    return np.column_stack([x0, x1]), rng


# ---- monotone effect -> positive slope; inverted model -> negative; centering -> mean ~ 0 ----
def test_slope_sign_and_centering():
    X, _ = _data()
    up = lambda Z: _sigmoid(2.0 * Z[:, 0])       # prediction rises with feature 0
    dn = lambda Z: _sigmoid(-2.0 * Z[:, 0])      # inverted
    e_u, a_u = ALE.ale_1d(up, X, 0, bins=10)
    e_d, a_d = ALE.ale_1d(dn, X, 0, bins=10)
    assert ALE.ale_slope_sign(e_u, a_u) == 1
    assert ALE.ale_slope_sign(e_d, a_d) == -1
    # Apley centering: the data-weighted mean of the curve is ~0 (curve straddles zero)
    assert abs(float(a_u.mean())) < 0.25 and a_u.min() < 0 < a_u.max()


# ---- correlation robustness: an UNUSED but strongly-correlated feature gets a ~flat ALE ----
def test_correlated_unused_feature_is_flat():
    X, _ = _data()
    model = lambda Z: _sigmoid(3.0 * Z[:, 0])    # depends ONLY on feature 0; feature 1 is a correlated decoy
    e0, a0 = ALE.ale_1d(model, X, 0, bins=10)
    e1, a1 = ALE.ale_1d(model, X, 1, bins=10)
    assert ALE.ale_slope_sign(e0, a0) == 1                       # real effect recovered
    assert np.ptp(a1) < 0.05                                     # decoy: ALE nearly flat (no fabricated effect)
    assert abs(a1).max() < abs(a0).max()


# ---- per-group reveals a direction that FLIPS across groups (the concept-shift view) ----
def test_per_group_inversion():
    X, _ = _data(n=600, seed=1)
    groups = np.array(["A"] * 300 + ["B"] * 300)
    # group A: rises with feature 0; group B: inverted (concept shift)
    def predict_A(Z): return _sigmoid(2.5 * Z[:, 0])
    def predict_B(Z): return _sigmoid(-2.5 * Z[:, 0])
    per = ALE.ale_per_group({"A": predict_A, "B": predict_B}, X, groups, 0, bins=8)
    sA = ALE.ale_slope_sign(*per["A"])
    sB = ALE.ale_slope_sign(*per["B"])
    assert sA == 1 and sB == -1                                 # slope flips group A -> B


# ---- determinism + edge cases ----
def test_determinism_and_constant_feature():
    X, _ = _data()
    f = lambda Z: _sigmoid(Z[:, 0])
    e1, a1 = ALE.ale_1d(f, X, 0, bins=10)
    e2, a2 = ALE.ale_1d(f, X, 0, bins=10)
    assert np.array_equal(e1, e2) and np.array_equal(a1, a2)     # deterministic
    Xc = X.copy(); Xc[:, 0] = 3.0                                # constant feature -> flat, no crash
    ec, ac = ALE.ale_1d(f, Xc, 0, bins=10)
    assert ALE.ale_slope_sign(ec, ac) == 0
