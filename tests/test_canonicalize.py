"""Phase A2 — canonicalization + the data-driven rediscovery screen (guardrail G2).

Uses the real tomato spectra so the correlation structure is physical (random per-band noise
would not make band-offset twins correlate). Verifies the three-signal categorisation the
exploration established.
"""

from __future__ import annotations

import numpy as np
import pytest

from tomato_fl.agent.spec import SpectralIndexSpec
from tomato_fl.discovery import canonicalize as cz
from tomato_fl.discovery import catalogue as cat


@pytest.fixture(scope="module")
def screen_data():
    from tomato_fl.domain import TomatoSpectraDomain
    dom = TomatoSpectraDomain(clip_saturation=False)   # stats work: no upstream clip leak
    X, _y, _g, meta = dom.load()
    wl = np.asarray(meta["wavelengths"], dtype=float)
    screen = cz.RediscoveryScreen(X, wl, n_random=300, seed=0)
    return np.asarray(X, dtype=float), wl, screen


def _band(X, wl, nm):
    return X[:, int(np.argmin(np.abs(wl - nm)))]


# -- canonicalization -------------------------------------------------------
def test_to_canonical_parses_clean_band_math():
    s = cz.to_canonical("(R800-R680)/(R800+R680)")
    assert s is not None and s.kind == "norm_diff" and tuple(s.bands_nm) == (800.0, 680.0)
    r = cz.to_canonical("R573/R696")
    assert r is not None and r.kind == "ratio" and tuple(r.bands_nm) == (573.0, 696.0)


def test_to_canonical_rejects_compound_and_passes_through_spec():
    # TCARI carries a coefficient + >2 bands -> not band-math grammar -> None (never fanned out)
    assert cz.to_canonical("3*((R700-R670)-0.2*(R700-R550)*(R700/R670))") is None
    spec = SpectralIndexSpec("x", "ratio", (800.0, 670.0))
    assert cz.to_canonical(spec) is spec


def test_structural_match_maps_to_named_index():
    assert cz.structural_match(cz.to_canonical("(R800-R672)/(R800+R672)")) == "NDVI"
    assert cz.structural_match(cz.to_canonical("R550/R668")) == "GI"
    assert cz.structural_match(cz.to_canonical("R500/R900")) is None   # not a catalogued form


# -- the three signals ------------------------------------------------------
def test_named_index_is_flagged_structurally(screen_data):
    X, wl, screen = screen_data
    K, names = cat.known_index_matrix(X, wl)
    r = screen.score(K[:, names.index("NDVI")], cz.to_canonical("(R800-R670)/(R800+R670)"))
    assert r.category == "named_structural" and r.is_rediscovery


def test_monotone_reparameterization_is_flagged(screen_data):
    """The rank (Spearman) tier catches a monotone transform of a named index that a raw
    Pearson threshold would miss."""
    X, wl, screen = screen_data
    K, names = cat.known_index_matrix(X, wl)
    for name in ("NDVI", "PRI"):
        r = screen.score(K[:, names.index(name)] ** 3, spec=None)
        assert r.is_rediscovery and r.category == "named_numeric", (name, r)


def test_grr_is_flagged_as_trivially_enumerable_family(screen_data):
    """GRR=R573/R696 numerically DECORRELATES from every named index (max ~0.72 on real data,
    because R696 is on the steep red edge, not the red well) -- yet it is a simple band ratio,
    so the structural family signal flags it. This is the project's 'novel discovery' shown to
    be a rediscovery."""
    X, wl, screen = screen_data
    grr = _band(X, wl, 573) / (_band(X, wl, 696) + 1e-9)
    r = screen.score(grr, cz.to_canonical("R573/R696"))
    assert r.category == "family" and r.is_rediscovery
    assert r.named_similarity < screen.named_threshold   # NOT caught as a named rediscovery


def test_genuinely_novel_structurally_rich_features_pass(screen_data):
    """2nd-derivative curvature features (not a simple ratio, not a named index) are kept
    novel -- the strong bar that makes 'novel' mean 'beyond dumb enumeration'."""
    X, wl, screen = screen_data
    kept = 0
    rng = np.random.default_rng(7)
    N = 40
    for _ in range(N):
        c = int(rng.integers(20, wl.size - 20))
        col = _band(X, wl, wl[c - 10]) - 2 * _band(X, wl, wl[c]) + _band(X, wl, wl[c + 10])
        if not screen.score(col, spec=None).is_rediscovery:
            kept += 1
    assert kept / N >= 0.85, f"only {kept}/{N} curvature features kept novel"


def test_simple_ratios_and_nds_are_family(screen_data):
    X, wl, screen = screen_data
    nd = (_band(X, wl, 712) - _band(X, wl, 488)) / (_band(X, wl, 712) + _band(X, wl, 488) + 1e-9)
    r = screen.score(nd, cz.to_canonical("(R712-R488)/(R712+R488)"))
    assert r.category == "family" and r.is_rediscovery
