"""Tests for the B-spline functional representation (deterministic, no network)."""
import numpy as np

from tomato_fl import bspline_features as BS


def _synth(n=40, n_wl=120, seed=0):
    rng = np.random.default_rng(seed)
    wl = np.linspace(400.0, 1000.0, n_wl)
    # smooth curves: sum of a few gaussians on a rising baseline, per-sample scale
    X = np.zeros((n, n_wl))
    for i in range(n):
        base = 0.5 + 0.3 * (wl - wl.min()) / (wl.max() - wl.min())
        bump = np.exp(-((wl - rng.uniform(600, 900)) ** 2) / (2 * 40.0 ** 2))
        X[i] = (base + 0.4 * bump) * rng.uniform(1000, 5000)      # per-sample magnitude
    return X, wl


# ---- design matrix: shape, clamped cubic, partition of unity ----
def test_design_partition_of_unity():
    _, wl = _synth()
    B, knots = BS.bspline_design(wl, n_basis=10, degree=3)
    assert B.shape == (len(wl), 10)
    assert len(knots) == 10 + 3 + 1                       # n_basis + degree + 1
    assert np.allclose(B.sum(axis=1), 1.0, atol=1e-8)     # B-splines sum to 1
    assert (B >= -1e-12).all()                            # non-negative basis


def test_design_rejects_too_few_basis():
    _, wl = _synth()
    try:
        BS.bspline_design(wl, n_basis=3, degree=3)        # need >= degree+1 = 4
        assert False, "should have raised"
    except ValueError:
        pass


# ---- coefficient matrix: shape, names, determinism ----
def test_compute_matrix_shape_and_determinism():
    X, wl = _synth()
    C1, names = BS.compute_bspline_matrix(X, wl, n_basis=10, spectrum_norm="mean")
    C2, _ = BS.compute_bspline_matrix(X, wl, n_basis=10, spectrum_norm="mean")
    assert C1.shape == (X.shape[0], 10)
    assert names == [f"bspline_c{i}" for i in range(10)]
    assert np.array_equal(C1, C2)                         # fixed basis + lstsq => byte-identical


# ---- more basis functions reconstruct better ----
def test_reconstruction_improves_with_basis():
    X, wl = _synth()
    e8 = BS.reconstruction_error(X, wl, n_basis=8, spectrum_norm="mean")
    e16 = BS.reconstruction_error(X, wl, n_basis=16, spectrum_norm="mean")
    assert 0.0 <= e16 < e8                                # richer basis => lower error


# ---- normalization modes are distinct and mean-norm removes magnitude ----
def test_norm_modes_differ():
    X, wl = _synth()
    Cn, _ = BS.compute_bspline_matrix(X, wl, n_basis=10, spectrum_norm="none")
    Cm, _ = BS.compute_bspline_matrix(X, wl, n_basis=10, spectrum_norm="mean")
    assert not np.allclose(Cn, Cm)
    # under mean-norm, scaling a spectrum by a constant leaves coefficients unchanged
    Xs = X.copy(); Xs[0] *= 7.3
    C0, _ = BS.compute_bspline_matrix(X, wl, n_basis=10, spectrum_norm="mean")
    C1, _ = BS.compute_bspline_matrix(Xs, wl, n_basis=10, spectrum_norm="mean")
    assert np.allclose(C0[0], C1[0], atol=1e-6)           # scale-invariant
    assert not np.allclose(C0[0], C1[0] * 7.3)            # (sanity: not the 'none' behavior)


# ---- domain wiring: load() and compute_features() agree; canonical FedAvg runs on it ----
def test_bspline_domain_end_to_end():
    from tomato_fl.domain import TomatoBSplineDomain, TomatoSpectraDomain
    from tomato_fl.evaluation import _core_matrix, fedavg_logistic_cold_transfer

    dom = TomatoBSplineDomain(n_basis=10, spectrum_norm="mean")
    C, y, groups, meta = dom.load()
    assert C.shape[1] == 10 and C.shape[0] == len(y)
    F, names, subset, Fc, y2, g2, ci = _core_matrix(dom)
    assert np.array_equal(F, C)                           # compute_features returns the coeffs
    assert names == subset and len(subset) == 10          # all coefficients are the subset
    assert np.array_equal(Fc, C)                          # subset == full coeff matrix

    rows = fedavg_logistic_cold_transfer(dom)             # canonical FedAvg on B-splines
    assert "MEAN" in rows and 0.0 <= rows["MEAN"] <= 1.0

    # the raw-index domain is untouched (matches the canonical feature bank)
    from tomato_fl import features as _ft
    raw = TomatoSpectraDomain()
    Fr, nr = raw.compute_features(*[raw.load()[0], raw.load()[3]])
    assert nr == _ft.FEATURE_NAMES and "PRI" in nr
