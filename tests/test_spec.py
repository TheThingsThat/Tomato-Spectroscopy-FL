"""PORT-LOCKS for the merged evaluator (tomato_fl/agent/spec.py).

These are the tests that make the merge safe, and they did not exist before. We shipped two
parallel band-math implementations that disagree on FIVE axes (nearest-pixel vs window-mean,
continuum band order, continuum form, modality transform, and EPS), so a merged evaluator
that silently picks one convention would not merely return a wrong number: the value flows
into `bootstrap.gate_and_template` -> its AUC-SIGN sets the rule direction ->
`build_worked_example` renders that direction INTO THE LLM PROMPT. Neither dataset ever
exercises the other's path, so nothing would have caught it.

Every test here pins the NEW evaluator to an ORIGINAL at rtol 1e-12 on that original's own
grid. If a port-lock fails, we do not understand the semantics well enough to merge.
"""
import numpy as np
import pytest

from tomato_fl import features as featmod
from tomato_fl import milk_features as MF
from tomato_fl.agent.spec import (ARITY, EPS_MILK, EPS_TOMATO, KINDS, SpectralIndexSpec,
                                  SpectralValidator, canon_kind)
from tomato_fl.sdaap.index_bridge import _template_fn

TOM_WL = np.linspace(380.0, 1021.0, 300)          # the tomato grid
MILK_WL = np.linspace(960.0, 1690.0, 256)         # the milk grid


def _tom_X(n=25, seed=0):
    rng = np.random.default_rng(seed)
    return rng.uniform(0.05, 0.95, size=(n, TOM_WL.size))


def _milk_T(n=25, seed=1):
    rng = np.random.default_rng(seed)
    return rng.uniform(0.02, 0.98, size=(n, MILK_WL.size))     # transmittance in (0,1)


def _tom_ref(template, wls, X):
    """EXACTLY what index_bridge.compute_new_columns does: per-row _template_fn + nan_to_num."""
    fn = _template_fn(template, wls)
    col = np.array([float(fn(X[i], TOM_WL)) for i in range(X.shape[0])], dtype=float)
    return np.nan_to_num(col, nan=0.0, posinf=0.0, neginf=0.0)


# ======================================================================== PORT-LOCK: tomato
@pytest.mark.parametrize("template,wls", [
    ("ratio", (800.0, 680.0)),
    ("ratio", (573.0, 696.0)),                     # GRR, the SDAAP discovery
    ("norm_diff", (800.0, 680.0)),                 # NDVI
    ("norm_diff", (750.0, 705.0)),
    ("difference", (700.0, 670.0)),
])
def test_portlock_tomato_two_band(template, wls):
    X = _tom_X()
    ref = _tom_ref(template, wls, X)
    v = SpectralValidator(TOM_WL, eps=EPS_TOMATO)
    spec = SpectralIndexSpec.from_index_bridge("x", template, wls)
    got = v.eval(spec, X)
    assert np.allclose(got, ref, rtol=1e-12, atol=0.0), \
        f"{template}{wls}: max|d|={np.max(np.abs(got - ref)):.3g}"


def test_portlock_tomato_continuum_depth():
    """index_bridge passes (lo, center, hi) into features._continuum_depth, whose form is the
    scale-invariant RATIO 1 - rf/cont. Our canonical order is (center, lo, hi)."""
    X = _tom_X()
    wls = (670.0, 700.0, 750.0)                    # (shoulder_lo, feature, shoulder_hi)
    ref = _tom_ref("continuum_depth", wls, X)
    v = SpectralValidator(TOM_WL, eps=EPS_TOMATO)
    spec = SpectralIndexSpec.from_index_bridge("cd", "continuum_depth", wls)
    assert spec.bands_nm == (700.0, 670.0, 750.0)  # reordered AT THE PARSE BOUNDARY
    assert spec.depth_form == "ratio" and spec.window_nm == 0.0
    got = v.eval(spec, X)
    assert np.allclose(got, ref, rtol=1e-12, atol=0.0), f"max|d|={np.max(np.abs(got - ref)):.3g}"


def test_portlock_tomato_uses_nearest_pixel_not_a_window():
    """_R is a single pixel. A window-mean would silently change every tomato index."""
    X = _tom_X()
    ref = _tom_ref("ratio", (800.0, 680.0), X)
    v = SpectralValidator(TOM_WL, eps=EPS_TOMATO)
    windowed = SpectralIndexSpec("w", "ratio", (800.0, 680.0), window_nm=6.0)
    assert not np.allclose(v.eval(windowed, X), ref, rtol=1e-6), \
        "a +/-6nm window must NOT reproduce nearest-pixel — the axes are genuinely different"


def test_portlock_tomato_eps_matters():
    """features.EPS=1e-9 vs milk_features.EPS=1e-6 — the fifth divergent axis."""
    X = np.full((3, TOM_WL.size), 1e-7)            # tiny denominators magnify the eps choice
    ref = _tom_ref("ratio", (800.0, 680.0), X)
    spec = SpectralIndexSpec.from_index_bridge("r", "ratio", (800.0, 680.0))
    assert np.allclose(SpectralValidator(TOM_WL, eps=EPS_TOMATO).eval(spec, X), ref, rtol=1e-12)
    assert not np.allclose(SpectralValidator(TOM_WL, eps=EPS_MILK).eval(spec, X), ref, rtol=1e-3)


# ========================================================================== PORT-LOCK: milk
@pytest.mark.parametrize("kind,bands", [
    ("ratio", (1150.0, 1210.0)),
    ("normalized_difference", (1150.0, 1210.0)),
    ("band", (1450.0,)),                           # milk-only kind; tomato has no band template
])
def test_portlock_milk_simple(kind, bands):
    T = _milk_T()
    mf = MF.MilkFeature(name="m", kind=kind, bands=bands, window=6.0)
    ref = MF._eval(mf, MF.absorbance(T), MILK_WL)
    v = SpectralValidator(MILK_WL, eps=EPS_MILK)
    got = v.eval(SpectralIndexSpec.from_milk_feature(mf), T)   # NOTE: raw T -> `on="absorbance"`
    assert np.allclose(got, ref, rtol=1e-12, atol=0.0), f"max|d|={np.max(np.abs(got - ref)):.3g}"


def test_portlock_milk_continuum_depth():
    """milk's bands are ALREADY (center, lo, hi) and its form is the DIFFERENCE b0 - cont,
    in absorbance units — the opposite convention to tomato on two axes at once."""
    T = _milk_T()
    mf = MF.MilkFeature(name="cd", kind="continuum_depth", bands=(1450.0, 1300.0, 1600.0), window=6.0)
    ref = MF._eval(mf, MF.absorbance(T), MILK_WL)
    spec = SpectralIndexSpec.from_milk_feature(mf)
    assert spec.bands_nm == (1450.0, 1300.0, 1600.0) and spec.depth_form == "difference"
    assert spec.on == "absorbance" and spec.window_nm == 6.0
    got = SpectralValidator(MILK_WL, eps=EPS_MILK).eval(spec, T)
    assert np.allclose(got, ref, rtol=1e-12, atol=0.0), f"max|d|={np.max(np.abs(got - ref)):.3g}"


def test_portlock_milk_whole_bank_matrix():
    """The real shipped bank, end to end, against compute_milk_feature_matrix."""
    T = _milk_T()
    specs = list(MF.MILK_FEATURES)
    if not specs:
        pytest.skip("MILK_FEATURES bank is empty")
    ref, ref_names = MF.compute_milk_feature_matrix(T, MILK_WL, specs)
    v = SpectralValidator(MILK_WL, eps=EPS_MILK)
    got, names = v.matrix([SpectralIndexSpec.from_milk_feature(s) for s in specs], T)
    assert names == ref_names
    assert np.allclose(got, ref, rtol=1e-12, atol=0.0), f"max|d|={np.max(np.abs(got - ref)):.3g}"


def test_portlock_tomato_real_sdaap_bank_end_to_end():
    """The decisive tomato lock: the REAL shipped SDAAP bank (the R26/R48 feature path),
    finalize_candidates -> compute_new_columns, vs the merged evaluator on the same specs
    and the REAL grid."""
    import json
    import os

    from tomato_fl.domain import TomatoSpectraDomain
    from tomato_fl.sdaap.index_bridge import compute_new_columns, finalize_candidates

    rag = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "00_eda", "sdaap_rag.json")
    if not os.path.exists(rag):
        pytest.skip("sdaap_rag.json not present")
    raw = json.load(open(rag, encoding="utf-8")).get("raw_indices") or []
    X, y, groups, meta = TomatoSpectraDomain().load()
    wl = np.asarray(meta["wavelengths"], float)

    specs, _dropped = finalize_candidates(raw, wl)
    new = [s for s in specs if s.kind == "new"]
    if not new:
        pytest.skip("no NEW specs in the shipped bank")

    M_ref, names_ref, _m = compute_new_columns(new, X, wl)
    v = SpectralValidator(wl, eps=EPS_TOMATO)
    canon = [SpectralIndexSpec.from_index_bridge(s.name, s.template, s.wavelengths) for s in new]
    M_got, names_got = v.matrix(canon, X)

    assert names_got == names_ref
    assert np.allclose(M_got, M_ref, rtol=1e-12, atol=0.0), \
        f"real SDAAP bank diverged: max|d|={np.max(np.abs(M_got - M_ref)):.3g}"


def test_portlock_milk_window_fallback_to_nearest_pixel():
    """_band falls back to the nearest pixel when the window catches no band."""
    T = _milk_T()
    mf = MF.MilkFeature(name="n", kind="band", bands=(1000.0,), window=1e-6)
    ref = MF._eval(mf, MF.absorbance(T), MILK_WL)
    got = SpectralValidator(MILK_WL, eps=EPS_MILK).eval(SpectralIndexSpec.from_milk_feature(mf), T)
    assert np.allclose(got, ref, rtol=1e-12)


# =============================================================== the silent-miscompute guard
def test_misordered_continuum_RAISES_instead_of_computing():
    """THE point of the canonical order. index_bridge's (lo, center, hi) handed straight in
    as (center, lo, hi) must fail loudly — silently computing it is the failure mode that
    would reach the LLM prompt."""
    with pytest.raises(ValueError, match="lo < center < hi"):
        SpectralIndexSpec("bad", "continuum_depth", (670.0, 700.0, 750.0))   # tomato order


def test_canonical_continuum_is_accepted():
    s = SpectralIndexSpec("ok", "continuum_depth", (700.0, 670.0, 750.0))
    assert s.bands_nm[0] == 700.0                  # bands_nm[0] is the subject for EVERY kind


def test_equal_shoulders_raise():
    with pytest.raises(ValueError, match="lo < center < hi"):
        SpectralIndexSpec("bad", "continuum_depth", (700.0, 700.0, 750.0))


# =============================================================================== validation
def test_arity_is_enforced_per_kind():
    for kind, need in ARITY.items():
        bands = (700.0, 670.0, 750.0)[:need] if kind == "continuum_depth" else (800.0, 680.0)[:need]
        SpectralIndexSpec("ok", kind, bands)       # correct arity constructs
        with pytest.raises(ValueError, match="band"):
            SpectralIndexSpec("bad", kind, (800.0,) * (need + 1))


def test_kind_aliases_unify_the_two_vocabularies():
    assert canon_kind("normalized_difference") == "norm_diff"   # milk's name
    assert canon_kind("norm_diff") == "norm_diff"               # tomato's name
    assert canon_kind("nd") == "norm_diff"
    with pytest.raises(ValueError, match="unknown kind"):
        canon_kind("wavelet")


def test_range_is_derived_from_the_grid_not_hardcoded():
    """index_bridge already derived it (its 380-1021 docstring was stale); milk hardcoded
    (960,1690) as a default arg in two signatures. One rule now: the grid decides."""
    v = SpectralValidator(TOM_WL, eps=EPS_TOMATO)
    assert v.validate(SpectralIndexSpec("in", "ratio", (800.0, 680.0))) is None
    why = v.validate(SpectralIndexSpec("swir", "ratio", (1240.0, 860.0)))
    assert why and "out-of-range" in why and "380-1021" in why

    vm = SpectralValidator(MILK_WL, eps=EPS_MILK)
    assert vm.validate(SpectralIndexSpec("milk", "ratio", (1150.0, 1210.0))) is None
    assert "out-of-range" in vm.validate(SpectralIndexSpec("veg", "ratio", (800.0, 680.0)))


def test_allow_bands_collapses_into_the_kinds_set():
    """milk's `allow_bands: bool` becomes `"band" in kinds` — one axis, not two."""
    band = SpectralIndexSpec("b", "band", (1450.0,))
    assert SpectralValidator(MILK_WL, kinds={"band", "ratio"}).validate(band) is None
    why = SpectralValidator(MILK_WL, kinds={"ratio", "norm_diff"}).validate(band)
    assert why and "not allowed here" in why


def test_filter_returns_a_dropped_list_rather_than_printing():
    """milk's validator print()s its drops to stdout; index_bridge returns them. Return wins."""
    v = SpectralValidator(TOM_WL, eps=EPS_TOMATO)
    keep, dropped = v.filter([
        SpectralIndexSpec("good", "ratio", (800.0, 680.0)),
        SpectralIndexSpec("swir", "ratio", (1240.0, 860.0)),
        SpectralIndexSpec("good", "ratio", (750.0, 705.0)),      # duplicate name
    ])
    assert [s.name for s in keep] == ["good"]
    assert {d["reason"].split()[0] for d in dropped} == {"out-of-range", "duplicate"}


def test_nonfinite_is_scrubbed_like_both_originals():
    """index_bridge nan_to_num's in compute_new_columns; milk_features in _eval. Same result."""
    X = np.zeros((4, TOM_WL.size))                 # all-zero -> 0/eps, and 0/0 in norm_diff
    v = SpectralValidator(TOM_WL, eps=EPS_TOMATO)
    out = v.eval(SpectralIndexSpec("nd", "norm_diff", (800.0, 680.0)), X)
    assert np.isfinite(out).all()
