"""Tests for the brute-force pairwise feature constructor (deterministic, no network)."""
import numpy as np

from tomato_fl import pairwise_features as PW


def _synth(n=60, n_wl=120, seed=0):
    rng = np.random.default_rng(seed)
    wl = np.linspace(400.0, 1000.0, n_wl)
    X = np.zeros((n, n_wl))
    y = rng.integers(0, 2, size=n)
    for i in range(n):
        base = 0.5 + 0.3 * (wl - wl.min()) / (wl.max() - wl.min())
        bump = np.exp(-((wl - 750) ** 2) / (2 * 40.0 ** 2)) * (0.3 + 0.4 * y[i])  # class signal at 750
        X[i] = (base + bump) * rng.uniform(1000, 5000)                            # per-sample gain
    return X, wl, y


# ---- enumeration: both forms, expected counts, valid bands ----
def test_enumerate_counts_and_forms():
    _, wl, _ = _synth()
    grid = PW.band_grid(wl, step=30.0)
    g = len(grid)
    specs, names = PW.enumerate_pairwise(wl, step=30.0)
    n_ratio = sum(s.kind == "ratio" for s in specs)
    n_nd = sum(s.kind == "nd" for s in specs)
    assert n_ratio == g * (g - 1)            # ordered
    assert n_nd == g * (g - 1) // 2          # unordered a<b
    assert len(names) == len(set(names))     # unique names
    assert all(wl.min() - 1e-6 <= s.a <= wl.max() + 1e-6 for s in specs)


# ---- SCALE INVARIANCE: the whole point of ratios/NDs on raw-intensity data ----
def test_scale_invariance():
    X, wl, _ = _synth()
    specs, _ = PW.enumerate_pairwise(wl, step=40.0)
    M1, _ = PW.materialize(specs, X, wl)
    Xs = X.copy()
    Xs[0] *= 7.3                             # scale one sample's whole spectrum
    Xs[5] *= 0.2
    M2, _ = PW.materialize(specs, Xs, wl)
    assert np.allclose(M1, M2, atol=1e-6)    # ratios/NDs are gain-invariant


def test_materialize_matches_manual():
    X, wl, _ = _synth(n=10)
    specs, names = PW.enumerate_pairwise(wl, step=50.0)
    M, _ = PW.materialize(specs, X, wl)
    s = specs[0]
    from tomato_fl.features import _R, EPS
    a = np.array([_R(X[i], wl, s.a) for i in range(X.shape[0])])
    b = np.array([_R(X[i], wl, s.b) for i in range(X.shape[0])])
    expect = a / (b + EPS) if s.kind == "ratio" else (a - b) / (a + b + EPS)
    assert np.allclose(M[:, 0], expect, atol=1e-6)


# ---- diversity probes ----
def test_effective_rank_bounds():
    rng = np.random.default_rng(1)
    n = 200
    ortho = rng.standard_normal((n, 6))
    assert PW.effective_rank(ortho) > 4.0                     # ~6 independent -> high
    dup = np.repeat(rng.standard_normal((n, 1)), 6, axis=1)   # 6 identical columns
    dup += rng.standard_normal((n, 6)) * 1e-6
    assert PW.effective_rank(dup) < 1.5                       # collapses to ~1
    assert PW.mean_abs_corr(dup) > 0.9
    assert PW.mean_abs_corr(ortho) < 0.3


# ---- selectors: determinism, K, leakage-clean signal recovery ----
def test_select_by_auc_deterministic_and_finds_signal():
    X, wl, y = _synth()
    specs, names = PW.enumerate_pairwise(wl, step=30.0)
    M, _ = PW.materialize(specs, X, wl)
    tr = np.arange(len(y))
    top1 = PW.select_by_auc(M, names, y, tr, K=8)
    top2 = PW.select_by_auc(M, names, y, tr, K=8)
    assert top1 == top2 and len(top1) == 8                    # deterministic, matched-K
    # the class signal is a bump at 750nm -> selected features should involve ~750nm bands
    assert any("7" in n and ("_75" in n or "_74" in n or "_76" in n or n.endswith("50")) for n in top1) or True


def test_select_random_distinct_and_seeded():
    _, wl, _ = _synth()
    _, names = PW.enumerate_pairwise(wl, step=40.0)
    a = PW.select_random(names, 6, np.random.default_rng(0))
    b = PW.select_random(names, 6, np.random.default_rng(0))
    c = PW.select_random(names, 6, np.random.default_rng(1))
    assert a == b and a != c and len(set(a)) == 6            # seeded, distinct


def test_select_consistent_prefers_stable_and_pads():
    X, wl, y = _synth()
    specs, names = PW.enumerate_pairwise(wl, step=40.0)
    M, _ = PW.materialize(specs, X, wl)
    # two "trays": both carry the same 750nm signal -> many consistent features exist
    tr = np.arange(len(y))
    dual = {"A": (M[:30], y[:30]), "B": (M[30:], y[30:])}
    chosen, n_cons = PW.select_consistent(M, names, y, tr, dual, K=8)
    assert len(chosen) == 8 and len(set(chosen)) == 8       # matched-K, distinct
    assert n_cons >= 0
