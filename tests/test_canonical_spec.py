"""Algebraic simplification before rediscovery canonicalization (improvement #11, docs/12 §7.3).

A composite that is algebraically a simple 2-band ratio in disguise must be caught by the gate's
STRUCTURAL tier, not slip through as 'novel'. ``Program.canonical_spec`` performs the provably-
exact, positivity-safe collapses; only plain-``Ratio`` leaves over raw bands are ever collapsed.
"""

from __future__ import annotations

import numpy as np

from tomato_fl.discovery.canonicalize import RediscoveryScreen
from tomato_fl.discovery.program import (Combine, Continuum, Curvature, NormDiff, Ratio, column)


def _pos_spectra(n=160, seed=0):
    rng = np.random.default_rng(seed)
    wl = np.linspace(410, 1000, 60)
    X = np.clip(rng.normal(0.4, 0.08, size=(n, wl.size)), 5e-2, None)   # strictly positive
    return X, wl


def test_shared_denominator_ratio_collapses_exactly():
    # (Ra/Rb)/(Rc/Rb) == Ra/Rc
    comp = Combine("ratio", Ratio(800, 670), Ratio(700, 670))
    sp = comp.canonical_spec()
    assert sp is not None and sp.kind == "ratio" and sp.bands_nm == (800.0, 700.0)
    X, wl = _pos_spectra()
    assert np.allclose(column(comp, X, wl), column(Ratio(800, 700), X, wl), rtol=1e-6, atol=1e-6)


def test_shared_numerator_ratio_collapses_exactly():
    # (Ra/Rb)/(Ra/Rc) == Rc/Rb
    comp = Combine("ratio", Ratio(800, 680), Ratio(800, 700))
    sp = comp.canonical_spec()
    assert sp is not None and sp.kind == "ratio" and sp.bands_nm == (700.0, 680.0)
    X, wl = _pos_spectra()
    assert np.allclose(column(comp, X, wl), column(Ratio(700, 680), X, wl), rtol=1e-6, atol=1e-6)


def test_reciprocal_pair_nd_collapses_to_the_ratio_monotonically():
    # nd(Ra/Rb, Rb/Ra) is a monotone reparameterization of Ra/Rb (the discovery.json example)
    comp = Combine("nd", Ratio(930, 700), Ratio(700, 930))
    sp = comp.canonical_spec()
    assert sp is not None and sp.kind == "ratio" and sp.bands_nm == (930.0, 700.0)
    X, wl = _pos_spectra()
    c = column(comp, X, wl); base = column(Ratio(930, 700), X, wl)
    # perfectly monotone -> Spearman == 1
    from tomato_fl.discovery.stats import _avg_ranks
    assert np.corrcoef(_avg_ranks(c), _avg_ranks(base))[0, 1] > 0.999


def test_nd_of_ratios_sharing_a_band_collapses_to_norm_diff_exactly():
    X, wl = _pos_spectra()
    # nd(Ra/Rb, Ra/Rc) == (Rc-Rb)/(Rc+Rb) == norm_diff(c, b)
    comp1 = Combine("nd", Ratio(800, 670), Ratio(800, 700))
    sp1 = comp1.canonical_spec()
    assert sp1 is not None and sp1.kind == "norm_diff" and sp1.bands_nm == (700.0, 670.0)
    assert np.allclose(column(comp1, X, wl), column(NormDiff(700, 670), X, wl), rtol=1e-6, atol=1e-6)
    # nd(Ra/Rb, Rc/Rb) == (Ra-Rc)/(Ra+Rc) == norm_diff(a, c)
    comp2 = Combine("nd", Ratio(800, 670), Ratio(700, 670))
    sp2 = comp2.canonical_spec()
    assert sp2 is not None and sp2.kind == "norm_diff" and sp2.bands_nm == (800.0, 700.0)
    assert np.allclose(column(comp2, X, wl), column(NormDiff(800, 700), X, wl), rtol=1e-6, atol=1e-6)


def test_non_collapsible_composites_return_none():
    # no shared band
    assert Combine("ratio", Ratio(800, 670), Ratio(700, 550)).canonical_spec() is None
    # a non-Ratio leaf can go negative -> never positivity-safe to collapse
    assert Combine("ratio", Curvature(660, 680, 700), Ratio(800, 670)).canonical_spec() is None
    assert Combine("nd", Ratio(800, 670), NormDiff(700, 550)).canonical_spec() is None
    # diff is not an algebraic ratio-collapse we prove
    assert Combine("diff", Ratio(800, 670), Ratio(700, 670)).canonical_spec() is None
    # nd of two DIFFERENT ratios (not a reciprocal pair)
    assert Combine("nd", Ratio(800, 670), Ratio(700, 930)).canonical_spec() is None


def test_screen_now_flags_collapsible_composite_via_structure():
    """With the canonical spec, the disguised composite is flagged as a rediscovery (structural
    'family'); this is the fp>0 -> fp=0 fix. A genuinely composite curvature stays novel-capable."""
    X, wl = _pos_spectra()
    screen = RediscoveryScreen(X, wl, seed=0)

    comp = Combine("nd", Ratio(930, 700), Ratio(700, 930))
    col = column(comp, X, wl)
    # pre-fix view (no spec): structural tier can't see it
    pre = screen.score(col, spec=None)
    # post-fix view (canonical spec): structural family fires -> flagged
    post = screen.score(col, spec=comp.canonical_spec())
    assert post.is_rediscovery and post.category in ("named_structural", "family", "named_numeric")
    assert not (post.category == "novel")
    # a real curvature composite is NOT collapsible and remains eligible to be novel
    curv = Curvature(660, 680, 700)
    assert curv.canonical_spec() is None
    _ = pre  # pre-fix category is data-dependent; the guarantee we assert is the post-fix flag
