"""B1: the representation panel must not break the leakage invariant.

`_base_set` featurizes ALL of X and only then splits, which is sound **only if** every featurizer
is row-independent -- the output for row i depends on X[i] alone (`docs/05`). A rep with fitted
state (a reference spectrum, a PCA basis, a percentile) makes a training row's features depend on
the held-out fold, which silently invalidates every cold-LOTO number computed on it.

These tests mechanically check that invariant for every registered rep, so a future rep cannot be
added to `_BASE_SETS` without it being caught. MSC and PCA are deliberately absent from
`_BASE_SETS` for exactly this reason; they belong in a per-fold fitted path.
"""
import numpy as np
import pytest

from research_loop.sweep import _BASE_SETS, feature_sets, load_task

TASKS = ("tomato",)          # tomato is the fast one; milk is covered by the smoke test below


@pytest.fixture(scope="module")
def tom():
    X, y, g, wl, _ = load_task("tomato")
    return X, wl


@pytest.mark.parametrize("rep", sorted(_BASE_SETS))
def test_rep_is_row_independent(tom, rep):
    """Featurizing a SUBSET must give the same rows as featurizing everything and then slicing.

    If they differ, the rep saw other rows -- the definition of a leak in this protocol.
    """
    X, wl = tom
    idx = np.array([0, 5, 17, 100, 200, 300, 400])
    F_all, _ = feature_sets("tomato", X, wl, [rep])[rep]
    F_sub, _ = feature_sets("tomato", X[idx], wl, [rep])[rep]
    assert F_sub.shape[1] == F_all.shape[1], f"{rep}: feature COUNT depends on which rows are present"
    np.testing.assert_allclose(
        F_sub, F_all[idx], rtol=1e-9, atol=1e-9,
        err_msg=f"{rep} is NOT row-independent -- it must not live in _BASE_SETS")


@pytest.mark.parametrize("rep", sorted(_BASE_SETS))
def test_rep_is_finite_and_nonempty(tom, rep):
    X, wl = tom
    F, names = feature_sets("tomato", X, wl, [rep])[rep]
    assert F.shape[0] == X.shape[0]
    assert F.shape[1] == len(names) > 0
    assert np.isfinite(F).all(), f"{rep} produced non-finite values"


@pytest.mark.parametrize("rep", sorted(_BASE_SETS))
def test_rep_is_deterministic(tom, rep):
    X, wl = tom
    a, _ = feature_sets("tomato", X, wl, [rep])[rep]
    b, _ = feature_sets("tomato", X, wl, [rep])[rep]
    np.testing.assert_array_equal(a, b, err_msg=f"{rep} is not deterministic")


# ------------------------------------------------------------------ the new B1 arms specifically
def test_snv_centres_and_scales_each_row(tom):
    X, wl = tom
    F, _ = feature_sets("tomato", X, wl, ["snv"])["snv"]
    np.testing.assert_allclose(F.mean(axis=1), 0.0, atol=1e-9)
    np.testing.assert_allclose(F.std(axis=1), 1.0, atol=1e-6)


def test_snv_is_invariant_to_multiplicative_scatter(tom):
    """The property SNV exists for: a scaled+offset spectrum must map to the same SNV vector."""
    X, wl = tom
    Y = 3.7 * X + 120.0
    a, _ = feature_sets("tomato", X, wl, ["snv"])["snv"]
    b, _ = feature_sets("tomato", Y, wl, ["snv"])["snv"]
    np.testing.assert_allclose(a, b, atol=1e-7)


def test_first_derivative_kills_an_additive_baseline(tom):
    X, wl = tom
    a, _ = feature_sets("tomato", X, wl, ["sg1"])["sg1"]
    b, _ = feature_sets("tomato", X + 500.0, wl, ["sg1"])["sg1"]
    np.testing.assert_allclose(a, b, atol=1e-6)


def test_second_derivative_kills_a_linear_baseline(tom):
    X, wl = tom
    ramp = np.linspace(0.0, 400.0, X.shape[1])[None, :]
    a, _ = feature_sets("tomato", X, wl, ["sg2"])["sg2"]
    b, _ = feature_sets("tomato", X + ramp, wl, ["sg2"])["sg2"]
    np.testing.assert_allclose(a, b, atol=1e-5)


def test_continuum_removal_is_bounded_and_scale_invariant(tom):
    X, wl = tom
    F, _ = feature_sets("tomato", X, wl, ["contrem"])["contrem"]
    assert F.max() <= 1.0 + 1e-6, "hull-normalized values cannot exceed 1"
    assert F.min() >= 0.0
    G, _ = feature_sets("tomato", 5.0 * X, wl, ["contrem"])["contrem"]
    np.testing.assert_allclose(F, G, atol=1e-7)


def test_pairwise_brute_matches_the_R41_enumerator(tom):
    """The panel's brute-force arm must be the SAME enumerator R41/R43 used as `Br_brute`."""
    from tomato_fl import pairwise_features as pw
    X, wl = tom
    specs, _ = pw.enumerate_pairwise(wl, step=18.0)
    F, names = feature_sets("tomato", X, wl, ["pairwise_brute"])["pairwise_brute"]
    assert len(specs) == 1890 == F.shape[1] == len(names)


def test_msc_and_pca_are_not_registered_as_row_independent_reps():
    """Both fit state and would leak here. Their absence is deliberate -- keep it that way."""
    assert "msc" not in _BASE_SETS
    assert "pca" not in _BASE_SETS


def test_concatenation_still_works(tom):
    X, wl = tom
    out = feature_sets("tomato", X, wl, ["snv+bspline"])["snv+bspline"]
    F, names = out
    assert F.shape[1] == 300 + 10 == len(names)


def test_unknown_rep_names_are_listed_in_the_error(tom):
    X, wl = tom
    with pytest.raises(ValueError, match="known:"):
        feature_sets("tomato", X, wl, ["no_such_rep"])
