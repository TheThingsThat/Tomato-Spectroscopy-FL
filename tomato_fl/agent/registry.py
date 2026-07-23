"""Which curated bank applies to this task? Resolved from the WAVELENGTH GRID, not a flag.

WHY A REGISTRY AT ALL. Until now there wasn't one — the bank was hardcoded inside each
`DataDomain` subclass as its `compute_features`/`feature_subset` pair, so "use the milk bank"
meant "instantiate MilkNIRDomain". That is fine when a human picks the class. It is not fine
for an agent handed a CSV and a question, which has to DECIDE.

RESOLUTION IS PHYSICAL, AND THAT IS THE WHOLE CLAIM. What makes the tomato bank inapplicable
to milk is not a label; it is that there is no chlorophyll red edge at 960-1690 nm. Bank
choice is therefore a function of the grid the instrument actually sampled:

    task-agnostic  — ANY question about ANY target, on a grid we have a bank for
    NOT modality-agnostic — a grid no bank covers is REFUSED, loudly

That refusal is the honest half. `features._R` is `argmin|wl - target|` with **no range
guard**: ask it for R680 on a 960-1690 nm grid and it silently returns the 960 nm edge band,
and 93% of the resulting 30-column matrix is finite, well-shaped and physically meaningless.
`resolve()` raises instead. Two other modules DO range-check bands
(`sdaap/index_bridge.finalize_candidates` drops out-of-range candidates with a reason, and so
does `SpectralValidator.validate`) — but both check candidates against a grid they were already
handed. Neither asks the prior question this module asks: is this bank the right bank for this
instrument at all?

WHY MILK GOES THROUGH `spec.py` AND TOMATO DOES NOT. `spec.py` merged the two divergent
band-math evaluators behind port-locks (R63) but had no production caller — it was verified
and unused. The milk bank IS pure band math, so it is expressible as `SpectralIndexSpec`s and
is built that way here: that adopts the merged evaluator, with the range check, in production.
The tomato bank is not fully spec-expressible: the features `REP_nm` and `rededge_slope` are
computed by the `_red_edge` / `_slope_norm` helpers via `np.gradient` and `np.polyfit`, which
no band-math DSL covers. So it keeps its original implementation. Stating that asymmetry is
more useful than pretending it away.

CODEGEN TRIGGER — DESIGNED AND DECLARED HERE, NOT YET WIRED. `CODEGEN_ALLOWLIST` below is the
POLICY (a method-family miss in the SDAAP menu, plus a human-vetted name, may reach codegen);
NOT `unsupported -> codegen` wholesale, because R48 ran that and it cost -0.17 cold — the
"novel" indices it wrote were NDVI@680 variants that invert on Tray1 (cold-Tray1 0.200).
As of Phase 7 nothing calls `is_allowed`/`allowed` outside tests, and `codegen.py` does not
import this module: the Phase-7 pipeline is ingest -> resolve -> verify -> gate -> fit -> report,
with no codegen stage. The allowlist is therefore a decision on record, not an enforced gate.
Wiring it is the next step, and until then no reader should believe a live safety policy is
running here.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from tomato_fl import features as tomato_features
from tomato_fl import milk_features
from tomato_fl.agent.spec import EPS_MILK, EPS_TOMATO, SpectralIndexSpec, SpectralValidator
from tomato_fl.agent.task import FeatureBank


# --------------------------------------------------------------------------- banks
class SpecBank(FeatureBank):
    """A bank that IS band math, evaluated through the merged, port-locked evaluator.

    Every spec carries its own `on` (raw vs absorbance) and `depth_form`; `eps` belongs to the
    validator. That split is real and limits how unified a bank can be: one validator cannot
    host tomato-locked and milk-locked specs at their respective eps values, so a bank is
    per-convention by construction.
    """

    def __init__(self, name: str, specs: Sequence[SpectralIndexSpec], wavelengths, *,
                 eps: float, subset: Optional[Sequence[str]] = None):
        self.name = name
        self.wavelengths = np.asarray(wavelengths, float)
        # eps is passed EXPLICITLY, always: SpectralValidator defaults to eps=EPS_TOMATO while
        # defaulting absorbance_floor=EPS_MILK, so a default-constructed validator would apply
        # tomato's eps to milk band math and silently diverge (test_spec.py:86-92).
        self.validator = SpectralValidator(self.wavelengths, eps=eps)
        self.specs, self.dropped = self.validator.filter(list(specs))
        if not self.specs:
            raise ValueError(f"bank {name!r}: every spec was dropped on this grid "
                             f"({self.wavelengths.min():.0f}-{self.wavelengths.max():.0f} nm): "
                             f"{[d['reason'] for d in self.dropped][:4]}")
        kept = [s.name for s in self.specs]
        self._subset = [n for n in (subset or kept) if n in kept]
        if not self._subset:
            self._subset = kept

    def compute(self, X, wavelengths) -> Tuple[np.ndarray, List[str]]:
        return self.validator.matrix(self.specs, np.asarray(X, float))

    def subset(self) -> List[str]:
        return list(self._subset)

    def meanings(self) -> Dict[str, str]:
        return self.validator.meanings(self.specs)


class TomatoVisNirBank(FeatureBank):
    """The tomato leaf VIS/NIR bank, kept on its original implementation.

    Not a shortcut: the `REP_nm` and `rededge_slope` FEATURES are produced by the `_red_edge`
    and `_slope_norm` helpers using `np.gradient` / `np.polyfit`, which `SpectralIndexSpec`'s
    five kinds cannot express. Forcing them into the DSL would mean dropping them, and R30
    already showed the named indices are what the LLM actually cites. So this bank is band math
    PLUS shape math, and only the first half could be spec-expressed.

    CONSEQUENCE, stated because it is a real weakness: no `SpectralValidator` runs here, so
    nothing range-checks a band at COMPUTE time. `Modality.covers` is the only thing standing
    between this bank and `features._R` silently returning an edge band.
    """
    name = "tomato_vis_nir"

    def __init__(self, subset: Optional[Sequence[str]] = None):
        self._subset = list(subset or tomato_features.CORE_FEATURES)

    def compute(self, X, wavelengths) -> Tuple[np.ndarray, List[str]]:
        return tomato_features.compute_feature_matrix(np.asarray(X, float),
                                                      np.asarray(wavelengths, float))

    def subset(self) -> List[str]:
        return list(self._subset)

    def meanings(self) -> Dict[str, str]:
        return {s.name: s.meaning for s in tomato_features.FEATURE_SPECS}


# --------------------------------------------------------------------------- modalities
@dataclass(frozen=True)
class Modality:
    """A bank, the bands its indices need, AND the instrument window it belongs to.

    THOSE ARE TWO DIFFERENT THINGS, and conflating them was a real bug here. The first version
    of this class had only the bank span and asked "does the grid reach past both ends?" — a
    pure EXTENSION test with no upper bound on grid width. Measured consequence:

        resolve(linspace(200, 3400, 512))  -> nir_transmittance      # a Raman/FTIR grid
        resolve(linspace(400, 1690, 512))  -> nir_transmittance      # VIS reflectance data

    i.e. the module confidently resolved exactly the grids its docstring promised to refuse.
    A 200-3400 nm instrument does contain 970-1510 nm, so the milk indices would *evaluate* —
    but they are calibrated to a specific 256-band transmittance instrument, and handing them
    an FTIR sweep is not coverage, it is a category error that computes.

    So a grid must satisfy BOTH:
      * `grid_lo`/`grid_hi` -- it looks like THIS instrument (endpoints within `tol`), and
      * `lo_nm`/`hi_nm`     -- it actually contains the bands the indices read.
    `lo_nm`/`hi_nm` are derived from the specs where possible (milk); the tomato bank cannot
    derive them, because its shape features declare no band centres — see `_tomato_span`.
    """
    key: str
    description: str
    lo_nm: float                             # bands the bank's indices read
    hi_nm: float
    grid_lo: float                           # the instrument window this bank belongs to
    grid_hi: float
    build: Callable[[np.ndarray], FeatureBank]
    signal: str = "raw"                      # what the instrument reports
    notes: str = ""

    def covers(self, wl: np.ndarray, tol: float = 80.0) -> bool:
        """Both tests. `tol` absorbs instrument-to-instrument variation in the SAME modality
        (a 400-1000 vs a 380-1021 leaf spectrometer), not a different instrument.

        Note the asymmetry in what a near-miss costs, because it is not the same for both banks:
        for `SpecBank` a shortfall drops the affected specs BY NAME with a reason, via
        `SpectralValidator.filter`. `TomatoVisNirBank` has no validator — `features._R` would
        silently read an edge band — so for that bank `tol` is the ONLY guard, and it is why
        `tol` is tight rather than generous.
        """
        looks_like_this_instrument = (abs(wl.min() - self.grid_lo) <= tol
                                      and abs(wl.max() - self.grid_hi) <= tol)
        contains_the_bands = (wl.min() <= self.lo_nm + tol) and (wl.max() >= self.hi_nm - tol)
        return looks_like_this_instrument and contains_the_bands


def _milk_bank(wl: np.ndarray) -> FeatureBank:
    specs = [SpectralIndexSpec.from_milk_feature(mf) for mf in milk_features.MILK_FEATURES]
    return SpecBank("milk_nir", specs, wl, eps=EPS_MILK,
                    subset=list(milk_features.CORE_MILK_FEATURES))


def _tomato_bank(wl: np.ndarray) -> FeatureBank:
    return TomatoVisNirBank()


def _milk_span() -> Tuple[float, float]:
    """Derive milk's coverage from the bank itself, so the two cannot drift apart."""
    b = [float(x) for mf in milk_features.MILK_FEATURES for x in mf.bands]
    return min(b), max(b)


def _tomato_span() -> Tuple[float, float]:
    return 400.0, 1000.0     # the VIS/NIR window the leaf indices live in (red edge ~680-750)


MODALITIES: Tuple[Modality, ...] = (
    Modality(key="vis_nir_reflectance",
             description="leaf VIS/NIR reflectance (chlorophyll, red edge, water)",
             lo_nm=_tomato_span()[0], hi_nm=_tomato_span()[1],
             grid_lo=380.0, grid_hi=1021.0,           # the leaf spectrometer we actually own
             build=_tomato_bank, signal="raw",
             notes="30 named indices, 10 CORE. Includes shape features (REP_nm, rededge_slope) "
                   "that no band-math DSL expresses, so this bank is not spec-built and has no "
                   "validator -- the grid check is its only range guard."),
    Modality(key="nir_transmittance",
             description="liquid NIR transmittance (C-H / N-H / O-H overtones)",
             lo_nm=_milk_span()[0], hi_nm=_milk_span()[1],
             grid_lo=960.0, grid_hi=1690.0,           # the 256-band milk instrument
             build=_milk_bank, signal="transmittance",
             notes="15 specs, spec-built through the port-locked evaluator; absorbance and "
                   "difference-form continuum are per-spec, eps=1e-6 is per-validator."),
)


class NoBankForGrid(LookupError):
    """No curated bank covers this instrument's grid. The honest failure of a task-agnostic —
    NOT modality-agnostic — claim, and the alternative to computing nonsense."""


class AmbiguousGrid(LookupError):
    """Two modalities claim this grid. Never silently pick one — the banks disagree about
    whether the signal is reflectance or absorbance, so guessing wrong is not a near-miss."""


def resolve(task_or_wl, *, tol: float = 80.0) -> Modality:
    """Pick the modality whose bank is physically valid on this grid.

    Raises rather than guessing, in both directions. That refusal is the point: without it,
    `features._R` (argmin, no range guard) returns the nearest EDGE band for an out-of-range
    request, and every index downstream computes a number that looks exactly like a result.
    """
    wl = np.asarray(getattr(task_or_wl, "wavelengths", task_or_wl), float)
    if wl.ndim != 1 or wl.size < 2:
        raise NoBankForGrid("wavelengths must be a 1-D grid with >= 2 bands")
    hits = [m for m in MODALITIES if m.covers(wl, tol)]
    if not hits:
        raise NoBankForGrid(
            f"no curated bank covers {wl.min():.0f}-{wl.max():.0f} nm. Known instrument "
            "windows: "
            + "; ".join(f"{m.key} {m.grid_lo:.0f}-{m.grid_hi:.0f} (bands {m.lo_nm:.0f}-"
                        f"{m.hi_nm:.0f})" for m in MODALITIES)
            + ". This is the modality boundary: the claim is task-agnostic on a SUPPORTED "
              "modality, and a Raman or SWIR grid belongs here only once a bank exists for it. "
              "Note a grid that merely CONTAINS a bank's bands is not covered by it — a "
              "200-3400 nm sweep contains 970-1510 nm, but those indices are calibrated to a "
              "256-band transmittance instrument, not to an FTIR.")
    if len(hits) > 1:
        # The earlier version sorted by span width and returned hits[0] under a comment that
        # claimed it would "report rather than silently pick". It did not report. With disjoint
        # instrument windows this is now unreachable, which is exactly when a guard is cheap.
        raise AmbiguousGrid(
            f"{wl.min():.0f}-{wl.max():.0f} nm matches {[m.key for m in hits]}. These banks "
            f"disagree about the signal itself ({[m.signal for m in hits]}), so there is no "
            f"safe default. Narrow the instrument windows in MODALITIES.")
    return hits[0]


def bank_for(task, *, tol: float = 80.0) -> Tuple[FeatureBank, Modality]:
    m = resolve(task, tol=tol)
    return m.build(np.asarray(task.wavelengths, float)), m


# --------------------------------------------------------------------------- codegen allowlist
@dataclass(frozen=True)
class AllowedMethod:
    """A method a HUMAN vetted for codegen. The name is not enough — `kind` decides which
    contract suite judges it, and `why` records who wanted it and on what evidence."""
    method: str
    kind: str
    why: str
    description: str = ""


CODEGEN_ALLOWLIST: Tuple[AllowedMethod, ...] = (
    AllowedMethod(
        method="TLBO-ELM",
        kind="predictor",
        why="R26: the #1 TF-IDF-retrieved paper for tomato recommends it, and the SDAAP "
            "registry discarded it with 'No matching family' because there was no predictor "
            "slot. Phase 5 built the slot. Pre-registered: TLBO-ELM < plain ELM cold, because "
            "the metaheuristic optimises on the training trays and overfits transfer.",
        description="Teaching-Learning-Based Optimisation to select the input weights of an "
                    "Extreme Learning Machine, readout solved in closed form."),
    AllowedMethod(
        method="spectral-feature-program",
        kind="feature",
        why="Phase C evolutionary discovery: the loop proposes ROW-INDEPENDENT, canonicalizable "
            "band-math feature programs (ratio/nd/continuum/curvature/composite). kind='feature' "
            "routes them to the RowIndependent + contract suite before they reach _core_matrix. "
            "The predictor path stays UNBUILT — the sandbox has no fit_predict and TLBO-ELM is "
            "pre-registered to lose cold.",
        description="A typed feature-transformation program (tomato_fl.discovery.program), "
                    "emitted as a numpy compute(X, wavelengths) for the sandbox/live arm."),
    AllowedMethod(
        method="supervised-band-selection",
        kind="supervised_feature",
        why="Phase C: a label-guided feature program (selects/weights bands using y). kind="
            "'supervised_feature' ensures NoLabelLeak runs (the gate that catches a feature "
            "whose DEFINITION is a function of the test labels — the R66 fisher_band_selection "
            "leak). Not used by the unsupervised grammar, but reserved so the kind is gated.",
        description="A supervised feature program; NoLabelLeak-gated."),
)

_ALLOWED = {a.method.strip().lower(): a for a in CODEGEN_ALLOWLIST}


def is_allowed(method: str) -> bool:
    return (method or "").strip().lower() in _ALLOWED


def allowed(method: str) -> AllowedMethod:
    a = _ALLOWED.get((method or "").strip().lower())
    if a is None:
        raise LookupError(
            f"{method!r} is not on the codegen allowlist. Routing every registry MISS to "
            f"codegen is the R48 mistake: it cost -0.17 cold and the 'novel' indices it wrote "
            f"were NDVI@680 variants that invert on Tray1 (cold-Tray1 0.200). A human vets the "
            f"name first. Allowed: {sorted(_ALLOWED)}")
    return a
