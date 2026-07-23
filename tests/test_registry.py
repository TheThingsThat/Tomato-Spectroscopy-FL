"""Tests for bank resolution (tomato_fl/agent/registry.py) and the Phase-7 entrypoint.

The headline is `test_a_tomato_index_computes_SILENT_NONSENSE_on_the_milk_grid`: it demonstrates
the failure the registry exists to prevent, on real code, before asserting that the registry
prevents it. Without that first half, "resolve raises" is a test of a raise statement.
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))

from tomato_fl import features as tomato_features
from tomato_fl import milk_features
from tomato_fl.agent import registry
from tomato_fl.agent.task import SpectralTask

TOM_WL = np.linspace(380.0, 1021.0, 300)
MILK_WL = np.linspace(960.0, 1690.0, 256)
MILK_CSV = r"C:\Users\ziyou.tian\Desktop\Milk Near Infared Data\data_table.csv"


def _task(wl, n=40, seed=0):
    rng = np.random.default_rng(seed)
    return SpectralTask(X=rng.uniform(0.1, 0.9, (n, len(wl))), wavelengths=np.asarray(wl, float),
                        y=np.array([0, 1] * (n // 2)),
                        groups=np.array([f"C{i % 4}" for i in range(n)]))


# ====================================================== THE HEADLINE
def test_a_tomato_index_computes_SILENT_NONSENSE_on_the_milk_grid():
    """WHY the registry exists. `features._R` is `argmin|wl - target|` with NO range guard, so
    asking for R680 on a 960-1690 nm grid returns the 960 nm EDGE band and every index computes
    a finite, plausible, physically meaningless number. Nothing in features.py objects."""
    R680 = tomato_features._R(np.ones(len(MILK_WL)), MILK_WL, 680.0)
    assert np.isfinite(R680), "it does not raise, it does not warn — it just answers"

    i = tomato_features._bi(MILK_WL, 680.0)
    assert i == 0 and MILK_WL[i] == pytest.approx(960.0), \
        "the 'R680' it returns is actually the 960 nm band, 280 nm away"

    F, names = tomato_features.compute_feature_matrix(_task(MILK_WL).X, MILK_WL)
    assert F.shape[1] == len(names) == 30, "a full 30-column tomato feature matrix, on milk data"
    # 93.3% of the cells are perfectly ordinary numbers. The 6.7% that are not sit ONLY in the
    # two np.polyfit features. Nothing raised; nothing warned. A caller reading this matrix has
    # no way to tell it from a real one — which is the entire argument for the registry.
    assert np.isfinite(F).mean() > 0.9
    nonfinite = {names[j] for j in np.where(~np.isfinite(F).all(0))[0]}
    assert nonfinite <= {"REP_nm", "rededge_slope"}, nonfinite


def test_resolve_refuses_that_instead_of_computing_it():
    """The other half. The refusal IS the contribution — it is what stands between the silent
    nonsense above and a gated, fitted, reported result."""
    assert registry.resolve(MILK_WL).key == "nir_transmittance"
    assert registry.resolve(TOM_WL).key == "vis_nir_reflectance"
    with pytest.raises(registry.NoBankForGrid, match="no curated bank covers"):
        registry.resolve(np.linspace(2000, 2500, 100))


# ====================================================== resolution
@pytest.mark.parametrize("lo,hi,want", [
    (380, 1021, "vis_nir_reflectance"),        # the real tomato grid
    (400, 1000, "vis_nir_reflectance"),        # exactly the declared span
    (960, 1690, "nir_transmittance"),          # the real milk grid
])
def test_real_grids_resolve(lo, hi, want):
    assert registry.resolve(np.linspace(lo, hi, 128)).key == want


@pytest.mark.parametrize("lo,hi", [(200, 400), (2000, 2500), (1100, 1300), (700, 900)])
def test_grids_no_bank_covers_are_refused(lo, hi):
    """Including (1100,1300) and (700,900): a NARROW slice inside a bank's span is still a
    refusal, because the bank's own indices reach outside it. Partial overlap is not coverage."""
    with pytest.raises(registry.NoBankForGrid):
        registry.resolve(np.linspace(lo, hi, 100))


@pytest.mark.parametrize("lo,hi,label", [
    (200, 3400, "a Raman/FTIR sweep"),
    (400, 1690, "VIS reflectance run through into NIR"),
    (380, 2500, "a VIS-SWIR instrument"),
])
def test_a_grid_that_merely_CONTAINS_a_banks_bands_is_not_covered_by_it(lo, hi, label):
    """The regression for the bug an adversarial review caught in the first version.

    `covers()` was a pure EXTENSION test — "does the grid reach past both ends of the bank's
    span?" — with no upper bound on width. So every grid here RESOLVED, and to `nir_transmittance`
    at that: a 200-3400 nm sweep does contain milk's 970-1510 nm bands, and the multi-hit branch
    sorted by span width and silently handed a reflectance grid the milk ABSORBANCE bank. The
    module confidently resolved exactly the grids its own docstring promised to refuse.

    Containing a bank's bands is not being that instrument. The milk indices are calibrated to a
    256-band transmittance spectrometer; an FTIR sweep that happens to span those nanometres is
    a category error that computes."""
    with pytest.raises(registry.NoBankForGrid, match="no curated bank covers"):
        registry.resolve(np.linspace(lo, hi, 512))


def test_an_ambiguous_grid_raises_rather_than_silently_picking():
    """The first version sorted multi-hits by span width and returned hits[0] under a comment
    reading "Report rather than silently pick". It did not report; the sort WAS the silent pick.
    Disjoint instrument windows make this unreachable now — which is exactly when a guard costs
    nothing to add."""
    wide = registry.Modality(key="wide", description="overlaps everything",
                             lo_nm=400.0, hi_nm=1000.0, grid_lo=380.0, grid_hi=1021.0,
                             build=registry._tomato_bank, signal="absorbance")
    saved = registry.MODALITIES
    try:
        registry.MODALITIES = saved + (wide,)
        with pytest.raises(registry.AmbiguousGrid, match="disagree about the signal"):
            registry.resolve(TOM_WL)
    finally:
        registry.MODALITIES = saved


def test_a_degenerate_grid_is_refused_not_indexed():
    for bad in (np.array([500.0]), np.zeros((4, 4))):
        with pytest.raises(registry.NoBankForGrid, match="1-D grid"):
            registry.resolve(bad)


def test_resolve_accepts_a_task_or_a_bare_grid():
    assert registry.resolve(_task(MILK_WL)).key == registry.resolve(MILK_WL).key


def test_milk_span_is_DERIVED_from_the_bank_not_asserted():
    """So coverage cannot drift away from the specs it is supposed to describe. Add a spec with
    a 1700 nm band and hi_nm must follow; a hardcoded constant would silently lie."""
    lo, hi = registry._milk_span()
    bands = [float(b) for mf in milk_features.MILK_FEATURES for b in mf.bands]
    assert lo == min(bands) and hi == max(bands)
    m = [m for m in registry.MODALITIES if m.key == "nir_transmittance"][0]
    assert (m.lo_nm, m.hi_nm) == (lo, hi)


def test_the_tomato_span_is_hardcoded_and_that_is_stated():
    """Honesty check on our own docstring: the tomato bank's span CANNOT be derived, because
    red_edge/rededge_slope are np.gradient over the whole grid and declare no band centres. The
    Modality docstring says 'derived from the specs WHERE POSSIBLE' — this pins the 'where'."""
    assert registry._tomato_span() == (400.0, 1000.0)
    names = [s.name for s in tomato_features.FEATURE_SPECS]
    assert any("rededge_slope" == n or "red_edge" in n for n in names), \
        "if the shape features ever leave, the span could become derivable and this should change"


# ====================================================== banks
def test_the_milk_bank_is_built_through_the_port_locked_evaluator():
    """Phase 3 merged the two divergent band-math evaluators behind port-locks at rtol 1e-12 —
    and then had NO production caller; only tests imported it. This is the adoption."""
    bank, mod = registry.bank_for(_task(MILK_WL))
    assert isinstance(bank, registry.SpecBank)
    from tomato_fl.agent.spec import SpectralValidator
    assert isinstance(bank.validator, SpectralValidator)
    assert len(bank.specs) == len(milk_features.MILK_FEATURES)


def test_the_milk_bank_matches_the_original_milk_evaluator_on_real_specs():
    """The port-lock, exercised through the REGISTRY rather than through the test fixture — the
    path production actually takes."""
    task = _task(MILK_WL, n=8)
    bank, _ = registry.bank_for(task)
    F_new, names_new = bank.compute(task.X, MILK_WL)
    F_old, names_old = milk_features.compute_milk_feature_matrix(
        task.X, MILK_WL, list(milk_features.MILK_FEATURES))
    assert names_new == names_old
    assert np.allclose(F_new, F_old, rtol=1e-12, atol=0.0)


def test_the_milk_bank_uses_MILK_eps_not_the_validator_default():
    """SpectralValidator defaults eps=EPS_TOMATO (1e-9) while defaulting absorbance_floor=
    EPS_MILK (1e-6) — a default-constructed validator silently applies tomato's eps to milk band
    math. SpecBank takes eps explicitly for exactly this reason."""
    from tomato_fl.agent.spec import EPS_MILK
    bank, _ = registry.bank_for(_task(MILK_WL))
    assert bank.validator.eps == EPS_MILK


def test_the_tomato_bank_keeps_its_original_implementation():
    bank, mod = registry.bank_for(_task(TOM_WL))
    assert isinstance(bank, registry.TomatoVisNirBank)
    F, names = bank.compute(_task(TOM_WL).X, TOM_WL)
    assert names == tomato_features.FEATURE_NAMES
    assert set(bank.subset()) == set(tomato_features.CORE_FEATURES)


def test_every_bank_exposes_meanings_for_its_subset():
    """meanings() feeds build_worked_example -> the published LLM prompt. A missing meaning is
    a silently empty explanation."""
    for wl in (TOM_WL, MILK_WL):
        bank, _ = registry.bank_for(_task(wl))
        mean = bank.meanings()
        missing = [n for n in bank.subset() if not mean.get(n)]
        assert not missing, f"no meaning for {missing}"


def test_a_bank_whose_specs_all_drop_raises_rather_than_returning_empty():
    from tomato_fl.agent.spec import EPS_MILK, SpectralIndexSpec
    spec = SpectralIndexSpec(name="way_out", kind="band", bands_nm=(5000.0,))
    with pytest.raises(ValueError, match="every spec was dropped"):
        registry.SpecBank("doomed", [spec], MILK_WL, eps=EPS_MILK)


def test_subset_falls_back_to_kept_names_when_the_requested_subset_is_gone():
    from tomato_fl.agent.spec import EPS_MILK, SpectralIndexSpec
    specs = [SpectralIndexSpec(name="in_range", kind="band", bands_nm=(1200.0,))]
    b = registry.SpecBank("t", specs, MILK_WL, eps=EPS_MILK, subset=["a_name_that_dropped"])
    assert b.subset() == ["in_range"], "an empty subset would silently fit on zero features"


# ====================================================== the codegen allowlist
def test_the_allowlist_is_the_trigger_not_every_registry_miss():
    """R48 ran `unsupported -> codegen` wholesale: -0.17 cold, and the 'novel' indices it wrote
    were NDVI@680 variants that invert on Tray1 (cold-Tray1 0.200). A human vets the name."""
    assert registry.is_allowed("TLBO-ELM") and registry.is_allowed("  tlbo-elm  ")
    assert not registry.is_allowed("novel_ndvi_variant")
    with pytest.raises(LookupError, match="not on the codegen allowlist"):
        registry.allowed("novel_ndvi_variant")


def test_TLBO_ELM_is_on_the_allowlist_and_says_why():
    a = registry.allowed("TLBO-ELM")
    assert a.kind == "predictor"
    assert "R26" in a.why and "predictor slot" in a.why


# ====================================================== the Phase-7 entrypoint
@pytest.mark.skipif(not os.path.exists(MILK_CSV), reason="milk CSV not on this machine")
def test_load_csv_task_ingests_a_real_csv_with_no_domain_class():
    from run_agent import load_csv_task

    task, meta = load_csv_task(MILK_CSV, target="Fat", groups="SET",
                               spectra_prefix="Trans_Tot_", wavelength_range=(960, 1690))
    assert task.X.shape == (1224, 256) and len(task.wavelengths) == 256
    assert meta["class_balance"] == pytest.approx(0.5, abs=0.01), "median split -> balanced"
    assert "ASSUMED" in meta["grid_source"], "the synthesized grid must be declared, not hidden"
    assert registry.resolve(task).key == "nir_transmittance"


@pytest.mark.skipif(not os.path.exists(MILK_CSV), reason="milk CSV not on this machine")
def test_all_five_milk_targets_load_through_one_code_path():
    """The task-agnostic claim's actual evidence: five different chemistries, ONE set of spectra,
    one code path, no domain class."""
    from run_agent import load_csv_task

    for t in ("Fat", "Prot", "Lact", "Urea", "SCC"):
        task, meta = load_csv_task(MILK_CSV, target=t, groups="SET",
                                   spectra_prefix="Trans_Tot_", wavelength_range=(960, 1690))
        assert task.X.shape == (1224, 256)
        assert len(set(np.asarray(task.groups).tolist())) == 8, "SET = 8 collection weeks"
        assert meta["majority_baseline"] >= 0.5


@pytest.mark.skipif(not os.path.exists(MILK_CSV), reason="milk CSV not on this machine")
def test_a_median_split_does_NOT_guarantee_balance_and_the_report_says_so():
    """The bug this test was written to catch, after it had already shipped in a comment.

    `tv > thr` is STRICT, so every sample tied at the median falls to class 0. On a coarsely
    quantised assay that is a lot of samples: Urea takes 36 distinct integer values and 97 of
    1224 rows sit exactly ON the median, giving balance 0.435 and a majority baseline of 0.565.
    Scoring Urea against 0.5 would have called its measured 0.570 'above chance' when it is at
    baseline. Fat, with 333 distinct values, does land at ~0.5 — which is exactly why the
    overclaim survived until a coarse target was tried."""
    from run_agent import load_csv_task

    _, fat = load_csv_task(MILK_CSV, target="Fat", groups="SET",
                           spectra_prefix="Trans_Tot_", wavelength_range=(960, 1690))
    _, urea = load_csv_task(MILK_CSV, target="Urea", groups="SET",
                            spectra_prefix="Trans_Tot_", wavelength_range=(960, 1690))

    assert fat["class_balance"] == pytest.approx(0.497, abs=0.01)
    assert fat["majority_baseline"] == pytest.approx(0.503, abs=0.01)

    assert urea["n_distinct_target_values"] == 36
    assert urea["n_tied_at_threshold"] == 97
    assert urea["class_balance"] == pytest.approx(0.435, abs=0.01)
    assert urea["majority_baseline"] == pytest.approx(0.565, abs=0.01),         "chance for Urea is 0.565, NOT 0.5 — read its accuracy against this"
    assert "balanced by construction" not in urea["threshold_rule"]


def test_a_prefix_without_a_wavelength_range_is_refused():
    """The milk CSV's columns are Trans_Tot_1..256 — no band centres anywhere in the file.
    Guessing the grid would silently mis-place every band-nm lookup downstream."""
    from run_agent import load_csv_task

    with pytest.raises(SystemExit, match="--wavelength-range"):
        load_csv_task(MILK_CSV, target="Fat", groups="SET", spectra_prefix="Trans_Tot_")


def test_spectral_columns_sort_NUMERICALLY_not_lexically(tmp_path):
    """`Trans_10` must not sort before `Trans_9`. Lexical order would shuffle the spectrum
    against the wavelength grid and every band lookup would silently read the wrong column."""
    from run_agent import load_csv_task

    p = tmp_path / "s.csv"
    cols = [f"B_{i}" for i in range(1, 13)]
    lines = [",".join(cols + ["t", "g"])]
    rng = np.random.default_rng(0)
    for i in range(40):
        row = [f"{float(j)}" for j in range(1, 13)]          # value == band number
        lines.append(",".join(row + [str(rng.normal()), f"C{i % 4}"]))
    p.write_text("\n".join(lines), encoding="utf-8")

    task, _ = load_csv_task(str(p), target="t", groups="g", spectra_prefix="B_",
                            wavelength_range=(100, 1200))
    assert list(task.X[0]) == [float(j) for j in range(1, 13)], "columns are out of band order"


@pytest.mark.skipif(not os.path.exists(MILK_CSV), reason="milk CSV not on this machine")
def test_class_names_is_a_dict_so_labels_actually_works():
    """A frozen dataclass with no type check accepted a 2-tuple for a `Dict[int, str]` field.
    Construction succeeded; `.labels` (which does `class_names.get(0)`) raised AttributeError —
    and `.labels` is precisely what feeds `bootstrap.gate_and_template(labels=...)`, so the
    whole --data front door could never have reached the show_work path. The sibling front door
    (`from_domain`) built a dict correctly, which is how the two drifted apart unnoticed."""
    from run_agent import load_csv_task

    task, _ = load_csv_task(MILK_CSV, target="Fat", groups="SET",
                            spectra_prefix="Trans_Tot_", wavelength_range=(960, 1690))
    assert isinstance(task.class_names, dict)
    assert task.labels == ("low_Fat", "high_Fat")


def test_the_transfer_gate_sees_only_training_clients(tmp_path):
    """The one change that matters vs the predecessor, which passed `ds.client_indices()` — ALL
    rows, pre-split — so the gate chose 'transfer-safe' features using the held-out client's own
    labels. Proven by poisoning the HELD-OUT rows: if the gate could see them, its answer would
    move. It must not."""
    from run_agent import transfer_gate

    rng = np.random.default_rng(0)
    n = 200
    y = np.array([0, 1] * (n // 2))
    # `C{i % 4}` would put every EVEN index in C0 -- and y is [0,1,0,1,...], so every client
    # would be single-class, the gate would correctly return [] with "fewer than 2 dual-class
    # clients", and the assertion below would pass vacuously. Block-assign instead.
    groups = np.array([f"C{i // 50}" for i in range(n)])
    Fc = np.column_stack([y + rng.normal(0, 0.3, n), rng.normal(0, 1, n)])
    names = ["signal", "noise"]
    tr = {c: np.where(groups == c)[0] for c in ("C0", "C1", "C2")}     # C3 is held out
    held = np.where(groups == "C3")[0]
    assert all(len(set(y[i].tolist())) == 2 for i in tr.values()), "fixture must be dual-class"

    before = transfer_gate(Fc, y, names, tr)["anchors"]
    Fc[held, 0] = -Fc[held, 0] * 50          # invert + inflate the held-out client, violently
    after = transfer_gate(Fc, y, names, tr)["anchors"]
    assert before == after, "the gate's answer moved when only HELD-OUT rows changed -> it is looking"
    assert "signal" in before and "noise" not in before
