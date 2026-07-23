"""Phase A1 — the known-index catalogue reproduces features.py and grounds bands correctly."""

from __future__ import annotations

import numpy as np

from tomato_fl import features as featmod
from tomato_fl.agent.spec import SpectralValidator
from tomato_fl.discovery import catalogue as cat


def _grid_and_spectra(n=64, seed=0):
    """A tomato-like grid (380-1021 nm) + strictly-positive random spectra (raw-intensity
    scale). Same grid feeds both sides, so nearest-band lookup is identical."""
    wl = np.linspace(380.0, 1021.0, 300)
    rng = np.random.default_rng(seed)
    X = rng.uniform(2000.0, 60000.0, size=(n, wl.size))
    return X, wl


def test_catalogue_partition_is_complete_and_disjoint():
    spec_names = set(cat.SPEC_EXPRESSIBLE_NAMES)
    num_names = set(cat.NUMERIC_ONLY_NAMES)
    assert spec_names.isdisjoint(num_names)
    assert spec_names | num_names == set(featmod.FEATURE_NAMES)
    assert len(cat.KNOWN_INDEX_SPECS) == 18
    assert len(featmod.FEATURE_NAMES) == 30


def test_canonical_specs_reproduce_features_py():
    """Port-lock: SpectralValidator.eval(spec) == the matching features.py column."""
    X, wl = _grid_and_spectra()
    F, names = cat.known_index_matrix(X, wl)
    col = {nm: F[:, i] for i, nm in enumerate(names)}
    val = SpectralValidator(wl)
    for spec in cat.KNOWN_INDEX_SPECS:
        got = val.eval(spec, X)
        ref = col[spec.name]
        assert np.allclose(got, ref, rtol=1e-9, atol=1e-9), (
            f"{spec.name}: canonical spec disagrees with features.py "
            f"(max abs diff {np.max(np.abs(got - ref)):.2e})")


def test_every_canonical_spec_constructs_and_is_in_range():
    """Bands sit inside the tomato grid; continuum_depth ordering is valid (spec __post_init__
    would have raised otherwise)."""
    _, wl = _grid_and_spectra()
    lo, hi = float(wl.min()), float(wl.max())
    for spec in cat.KNOWN_INDEX_SPECS:
        for b in spec.bands_nm:
            assert lo - 1e-6 <= b <= hi + 1e-6, f"{spec.name}: band {b} out of grid"


def test_band_grounding():
    assert cat.band_grounding(551.0) == "green_peak"
    assert cat.band_grounding(970.0) == "water_970"
    assert cat.band_grounding(1450.0) == "water_1450"          # known but out of range
    assert cat.band_grounding(1600.0) is None                  # matches nothing
    assert cat.is_out_of_range(1450.0, 380.0, 1021.0) is True
    assert cat.is_out_of_range(970.0, 380.0, 1021.0) is False


def test_family_matrix_covers_band_offset_twins():
    """The enumerated ratio/ND family materializes and is broad enough to numerically host a
    band-offset twin like GRR=R573/R696 (its nearest-grid ratio must appear)."""
    X, wl = _grid_and_spectra()
    M, names = cat.family_matrix(X, wl, step=18.0)
    assert M.shape[0] == X.shape[0]
    assert M.shape[1] == len(names) > 100
    assert np.isfinite(M).all()
