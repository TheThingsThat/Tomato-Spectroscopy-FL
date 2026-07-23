"""Contracts — the correctness oracle for featurizers and predictors.

WHY THIS EXISTS. The existing gates check three things and miss the fourth:
  * AST gate      -> is it SAFE to run?
  * contract probe -> does it RUN (finite / non-constant / deterministic)?
  * anchors.consistent_features -> does it TRANSFER (cross-group AUC-sign agreement)?
  * ...nothing checks whether the math is RIGHT.
A supervised featurizer that simply `return y` passes ALL THREE: ptp=1 (not
degenerate), finite, deterministic, and AUC 1.0 unanimously on every group -> the
transfer gate CERTIFIES it. That is the landmine this module exists to disarm.

THE LOAD-BEARING INVARIANT. `evaluation._core_matrix` and `scripts/run_robustness.build_ctx`
compute features on ALL of X and only then split into train/test. That is leakage-clean
*only because every featurizer we happen to own is row-independent* — f(X)[i] depends
on X[i] alone. Nothing has ever checked it. `RowIndependent` makes that assumption
machine-checked, which is the point of the module; the codegen oracle falls out of it.

    A "feature" is a per-sample measurement. Anything that needs the dataset is a model.

So `RowIndependent` is MANDATORY for kind="feature". Methods that legitimately need the
dataset (MSC/EMSC/OSC, PCA/PLS scores, band-wise standardisation, Fisher band selection)
are not features under this definition — they are predictors, and a predictor gets the
train/test split structurally via `fit_predict(X_train, y_train, X_test)`.

GATES vs PROPERTIES ARE DIFFERENT TYPES — they must not share a list.
  * Gate     -> pass/fail, BLOCKS registration, short-circuits cheapest-first.
  * Property -> scored, LOGGED, never blocks.
Drift-invariance is a PROPERTY, not a gate. R55 is the proof: clean Cbs 0.900 > Fc 0.831,
but under combined-L3 drift Fc 0.815 > Cbs 0.711 — the ranking FLIPS. Gate on invariance
and you delete B-splines, the best in-distribution representation we own. (And `gain` is
absorbed by mean-normalisation by construction, so a gain-invariance gate would pass
trivially and carry zero information.)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import roc_auc_score

Severity = str          # "gate" | "property"
Kind = str              # "feature" | "supervised_feature" | "predictor"

FEATURE_KINDS = ("feature", "supervised_feature")


# --------------------------------------------------------------------------- verdict
@dataclass(frozen=True)
class Verdict:
    """Outcome of one contract. `detail` is what the repair loop shows the LLM, so it
    must state EXPECTED vs OBSERVED with numbers — not a bare stage name."""
    contract: str
    severity: Severity
    ok: bool                                  # properties: always True; read `score`
    detail: str = ""
    evidence: Dict[str, object] = field(default_factory=dict)
    score: Optional[float] = None             # properties only

    def __str__(self) -> str:
        tag = "ok" if self.ok else "FAIL"
        s = f"[{tag}] {self.contract}"
        return f"{s}: {self.detail}" if self.detail else s


# --------------------------------------------------------------------------- probe data
@dataclass
class ProbeData:
    """Inputs a contract runs against.

    Probe rows are REAL data by default, not synthetic noise: the clone's probe is
    `rng.rand(...)*100 + 1` described as "non-negative reflectance-like", which bakes a
    physical-domain assumption into the thing that is supposed to be domain-agnostic
    (absorbance is legitimately negative; an all-zeros row is pathological for
    reflectance but is an ordinary dark frame elsewhere). Real rows also exercise band
    structure that uniform noise cannot.
    """
    X: np.ndarray                              # (m, n_bands)
    wavelengths: np.ndarray                    # (n_bands,) ascending
    y: Optional[np.ndarray] = None             # (m,) binary
    groups: Optional[np.ndarray] = None
    kind: Kind = "feature"
    pathological: Dict[str, int] = field(default_factory=dict)   # label -> row index

    @classmethod
    def from_arrays(cls, X, wavelengths, y=None, groups=None, kind: Kind = "feature",
                    m: int = 12, seed: int = 0, add_pathological: bool = True) -> "ProbeData":
        """Stratified real rows (+ optional pathological rows appended)."""
        X = np.asarray(X, float)
        wl = np.asarray(wavelengths, float)
        rng = np.random.default_rng(seed)
        idx = _stratified_idx(y, len(X), m, rng)
        Xp = X[idx].copy()
        yp = None if y is None else np.asarray(y)[idx].copy()
        gp = None if groups is None else np.asarray(groups)[idx].copy()
        path: Dict[str, int] = {}
        if add_pathological:
            base = len(Xp)
            zeros = np.zeros((1, X.shape[1]))                       # divide-by-zero stress
            const = np.full((1, X.shape[1]), float(np.median(np.abs(X)) or 1.0))  # ratio/ND stress
            Xp = np.vstack([Xp, zeros, const])
            path = {"zeros": base, "constant": base + 1}
            if yp is not None:
                yp = np.concatenate([yp, np.array([0, 1])])         # keep both classes present
            if gp is not None:
                gp = np.concatenate([gp, gp[:2]])
        return cls(X=Xp, wavelengths=wl, y=yp, groups=gp, kind=kind, pathological=path)

    @classmethod
    def from_task(cls, task, kind: Kind = "feature", m: int = 12, seed: int = 0,
                  add_pathological: bool = True) -> "ProbeData":
        """Probe a candidate on the REAL task it will be used for."""
        return cls.from_arrays(task.X, task.wavelengths, task.y, task.groups, kind=kind,
                               m=m, seed=seed, add_pathological=add_pathological)

    # -- call adapters: normalize ALL THREE entry shapes to a plain (m,k) matrix ----
    def split(self, cut: Optional[int] = None):
        """(X_train, y_train, X_test, y_test) for the predictor kind."""
        n = len(self.X)
        cut = cut if cut is not None else max(2, n // 2)
        return self.X[:cut], np.asarray(self.y)[:cut], self.X[cut:], np.asarray(self.y)[cut:]

    @property
    def n_expected(self) -> int:
        """Rows a correct output must have — the whole probe for a featurizer, the TEST
        split for a predictor."""
        return len(self.split()[2]) if self.kind == "predictor" else len(self.X)

    def features_of(self, fn: Callable, X: Optional[np.ndarray] = None,
                    y: Optional[np.ndarray] = None) -> np.ndarray:
        """A predictor is fn(X_train, y_train, X_test) -> scores, NOT fn(X, wl). Dispatch on
        kind and normalize to (m, k) so one set of structural gates covers every kind."""
        if self.kind == "predictor":
            Xtr, ytr, Xte, _ = self.split()
            if y is not None:
                ytr = np.asarray(y)[:len(Xtr)]              # NoLabelLeak permutes the TRAIN labels
            if X is not None:
                Xte = X                                      # Deterministic/NoInputMutation override
            out = fn(Xtr, ytr, Xte)
            F = np.asarray(out[0] if isinstance(out, tuple) else out, dtype=float)
            return F.reshape(-1, 1) if F.ndim == 1 else F
        Xi = self.X if X is None else X
        if self.kind == "supervised_feature":
            yi = self.y if y is None else y
            out = fn(Xi, yi, self.wavelengths)
        else:
            out = fn(Xi, self.wavelengths)
        F = out[0] if isinstance(out, tuple) else out
        return np.asarray(F, dtype=float)

    def names_of(self, fn: Callable) -> Optional[List[str]]:
        out = (fn(self.X, self.y, self.wavelengths) if self.kind == "supervised_feature"
               else fn(self.X, self.wavelengths))
        return list(out[1]) if isinstance(out, tuple) and len(out) > 1 else None

    def probe_rows(self, k: int, seed: int = 0) -> List[int]:
        """k sampled rows PLUS every pathological row — O(k), not O(m)."""
        rng = np.random.default_rng(seed)
        n_real = len(self.X) - len(self.pathological)
        k = int(min(k, max(n_real, 1)))
        sel = list(rng.choice(n_real, size=k, replace=False)) if n_real > 0 else []
        return sorted({int(i) for i in sel} | {int(v) for v in self.pathological.values()})


def _stratified_idx(y, n: int, m: int, rng) -> np.ndarray:
    if y is None:
        return rng.choice(n, size=min(m, n), replace=False)
    y = np.asarray(y)
    out: List[int] = []
    classes = np.unique(y)
    per = max(1, m // max(len(classes), 1))
    for c in classes:
        pool = np.where(y == c)[0]
        out.extend(rng.choice(pool, size=min(per, len(pool)), replace=False).tolist())
    return np.array(sorted(out), dtype=int)


# --------------------------------------------------------------------------- gates
class Gate:
    """pass/fail; blocks registration."""
    name = "gate"
    severity: Severity = "gate"

    def check(self, fn: Callable, probe: ProbeData) -> Verdict:  # pragma: no cover
        raise NotImplementedError

    def repair_hint(self, v: Verdict) -> str:
        return ""


class MonotoneAxis(Gate):
    """Precondition, not a property of `fn`: the wavelength axis must be strictly monotone.

    `drift.apply_drift` resamples with `np.interp`, which REQUIRES ascending `xp` and
    returns silent garbage otherwise (Raman shift axes are conventionally descending).
    Fail loudly here rather than compute nonsense later."""
    name = "MonotoneAxis"

    def check(self, fn, probe):
        wl = np.asarray(probe.wavelengths, float)
        d = np.diff(wl)
        if np.all(d > 0):
            return Verdict(self.name, self.severity, True)
        direction = "descending" if np.all(d < 0) else "non-monotone"
        return Verdict(self.name, self.severity, False,
                       f"wavelength axis is {direction}; expected strictly ascending "
                       f"(np.interp silently returns garbage otherwise)",
                       {"first_bad": int(np.argmax(d <= 0)), "wl0": float(wl[0]), "wl1": float(wl[-1])})


class Shape(Gate):
    name = "Shape"

    def check(self, fn, probe):
        F = probe.features_of(fn)
        m = probe.n_expected                     # predictor -> the TEST split, not the whole probe
        if F.ndim != 2:
            return Verdict(self.name, self.severity, False,
                           f"expected a 2-D (n_samples, k) matrix; observed ndim={F.ndim} shape={F.shape}")
        if F.shape[0] != m:
            return Verdict(self.name, self.severity, False,
                           f"expected {m} rows (one per input sample); observed {F.shape[0]}",
                           {"expected_rows": m, "observed_rows": int(F.shape[0])})
        if F.shape[1] < 1:
            return Verdict(self.name, self.severity, False, "expected k>=1 feature columns; observed 0")
        return Verdict(self.name, self.severity, True, evidence={"shape": tuple(int(s) for s in F.shape)})

    def repair_hint(self, v):
        return "Return F with exactly one row per input sample and at least one column."


class SameShapeAsInput(Gate):
    """kind="preprocess" only: a cleaned spectrum is still a spectrum on the same grid.

    Without this, `preprocess` degenerates into `feature` with a different name — Shape only
    demands k>=1, so returning a 3-column summary would pass and then silently desynchronise
    the output from `wavelengths`, which every downstream band lookup indexes by.
    """
    name = "SameShapeAsInput"

    def check(self, fn, probe):
        F = probe.features_of(fn)
        want = probe.X.shape
        if F.shape != want:
            return Verdict(self.name, self.severity, False,
                           f"a preprocess must return the input's shape {want}; observed {F.shape}",
                           {"expected": tuple(int(s) for s in want),
                            "observed": tuple(int(s) for s in F.shape)})
        return Verdict(self.name, self.severity, True, evidence={"shape": tuple(int(s) for s in want)})

    def repair_hint(self, v):
        return ("Return an array of exactly the same shape as X — one value per (sample, band). "
                "Do not reduce the band axis.")


class Finite(Gate):
    name = "Finite"

    def check(self, fn, probe):
        F = probe.features_of(fn)
        bad = ~np.isfinite(F)
        if not bad.any():
            return Verdict(self.name, self.severity, True)
        r, c = (int(np.argwhere(bad)[0][0]), int(np.argwhere(bad)[0][1]))
        tag = next((k for k, v in probe.pathological.items() if v == r), "real")
        return Verdict(self.name, self.severity, False,
                       f"expected all-finite output; observed {int(bad.sum())} non-finite value(s), "
                       f"first at row {r} ({tag} row), column {c}",
                       {"n_bad": int(bad.sum()), "row": r, "col": c, "row_kind": tag})

    def repair_hint(self, v):
        return ("Guard every division/sqrt/log with an epsilon and clip negative radicands: the "
                f"{v.evidence.get('row_kind','')} probe row is what broke it.")


class NoInputMutation(Gate):
    """The clone cannot see this: its determinism probe re-runs on the SAME array, so a
    function that mutates X in place looks perfectly deterministic."""
    name = "NoInputMutation"

    def check(self, fn, probe):
        before = probe.X.copy()
        probe.features_of(fn)
        if np.array_equal(before, probe.X):
            return Verdict(self.name, self.severity, True)
        n = int((before != probe.X).sum())
        probe.X = before                                   # restore so later gates see clean input
        return Verdict(self.name, self.severity, False,
                       f"expected X untouched; observed {n} cell(s) modified in place",
                       {"n_modified": n})

    def repair_hint(self, v):
        return "Do not modify X in place; copy before writing (e.g. `X = np.asarray(X, float).copy()`)."


class Deterministic(Gate):
    name = "Deterministic"

    def check(self, fn, probe):
        F1 = probe.features_of(fn, X=probe.X.copy())       # FRESH copy each call
        F2 = probe.features_of(fn, X=probe.X.copy())
        if F1.shape == F2.shape and np.allclose(np.nan_to_num(F1), np.nan_to_num(F2), rtol=0, atol=0):
            return Verdict(self.name, self.severity, True)
        d = float(np.nanmax(np.abs(np.nan_to_num(F1) - np.nan_to_num(F2)))) if F1.shape == F2.shape else float("nan")
        return Verdict(self.name, self.severity, False,
                       f"expected identical output across two runs; observed max|d|={d:.3g}",
                       {"max_abs_diff": d})

    def repair_hint(self, v):
        return "Remove randomness; pass random_state=0 to any sklearn/scipy estimator."


class ColumnwiseNonDegenerate(Gate):
    """EVERY column must vary. The clone tests `ptp(F, axis=0).max() <= 0`, i.e. it only
    rejects when *every* column is constant — so `[varying | constant]` sails through and a
    dead column enters the bank silently."""
    name = "ColumnwiseNonDegenerate"

    def __init__(self, min_ptp: float = 0.0):
        self.min_ptp = float(min_ptp)

    def check(self, fn, probe):
        F = probe.features_of(fn)
        names = probe.names_of(fn)
        ptp = np.ptp(F, axis=0)
        dead = np.where(ptp <= self.min_ptp)[0]
        if dead.size == 0:
            return Verdict(self.name, self.severity, True, evidence={"min_ptp": float(ptp.min())})
        j = int(dead[0])
        nm = names[j] if names and j < len(names) else f"col{j}"
        return Verdict(self.name, self.severity, False,
                       f"expected every column to vary across samples; observed {dead.size} constant "
                       f"column(s) — first is column {j} ({nm!r}), constant at {float(F[0, j]):.6g} "
                       f"across all {len(F)} probe rows",
                       {"dead_cols": [int(d) for d in dead], "col": j, "name": nm,
                        "value": float(F[0, j])})

    def repair_hint(self, v):
        return (f"Column {v.evidence.get('col')} ({v.evidence.get('name')!r}) is constant — it likely "
                "divides by a band outside the grid, or references a band the sensor lacks.")


class RowIndependent(Gate):
    """f(X)[i] must equal f(X[[i]])[0] — the invariant `_core_matrix` silently assumes.

    NOT exact even for legitimate row-wise code: `compute_bspline_matrix` solves
    `lstsq(B, Xn.T)` for ALL samples at once, and batched vs single-row LAPACK differ.

    CALIBRATED against every real featurizer we own (worst |d|/|F| over sampled +
    pathological rows, tomato 469x300 and milk 1224x256):
        features.compute_feature_matrix          0.0        (exact; a literal per-row loop)
        bspline_matrix(mean / none / l2 / snv)   9.1e-14 / 1.0e-13 / 4.6e-14 / 8.2e-15
        milk_features.compute_milk_feature_matrix 2.2e-16
    Worst observed = 1.0e-13 (raw-coefficient B-splines, whose |F| is large, hence the
    atol floor of 1e-9 vs its 3.6e-11 absolute deviation). A genuinely row-DEPENDENT
    function (column-mean standardisation, PCA scores) deviates at order 1e-1, so the
    defaults sit in a ~12-order gap between float noise and a real violation.

    Legitimately violated by MSC/EMSC/OSC, PCA/PLS/ICA/NMF scores, band-wise
    StandardScaler, and any variance/Fisher/AUC band selection. Under this module's
    definition those are not features — they are predictors."""
    name = "RowIndependent"

    def __init__(self, rtol: float = 1e-8, atol: float = 1e-9, k: int = 4, seed: int = 0):
        self.rtol, self.atol, self.k, self.seed = float(rtol), float(atol), int(k), int(seed)

    def check(self, fn, probe):
        F_all = probe.features_of(fn)
        worst_i, worst_d = -1, 0.0
        for i in probe.probe_rows(self.k, self.seed):
            yi = None if probe.y is None else probe.y[[i]]
            F_i = probe.features_of(fn, X=probe.X[[i]], y=yi)
            if F_i.shape[0] != 1 or F_i.shape[1] != F_all.shape[1]:
                return Verdict(self.name, self.severity, False,
                               f"expected f(X[[{i}]]) to give shape (1, {F_all.shape[1]}); "
                               f"observed {F_i.shape} — output width depends on batch size",
                               {"row": i, "shape": tuple(int(s) for s in F_i.shape)})
            d = float(np.max(np.abs(np.nan_to_num(F_all[i]) - np.nan_to_num(F_i[0]))))
            if d > worst_d:
                worst_i, worst_d = i, d
            if not np.allclose(F_all[i], F_i[0], rtol=self.rtol, atol=self.atol, equal_nan=True):
                tag = next((k for k, v in probe.pathological.items() if v == i), "real")
                j = int(np.argmax(np.abs(np.nan_to_num(F_all[i]) - np.nan_to_num(F_i[0]))))
                return Verdict(self.name, self.severity, False,
                               f"expected f(X)[{i}] == f(X[[{i}]])[0] (a feature is a PER-SAMPLE "
                               f"measurement); observed max|d|={d:.3g} at column {j} on a {tag} row "
                               f"— this function depends on OTHER samples",
                               {"row": i, "col": j, "max_abs_dev": d, "row_kind": tag})
        return Verdict(self.name, self.severity, True,
                       evidence={"worst_row": worst_i, "worst_abs_dev": worst_d})

    def repair_hint(self, v):
        return ("Compute each sample from its own spectrum only. Do not use dataset-level statistics "
                "(column means/std, PCA/PLS fits, MSC reference spectra, band selection over all rows).")


class NoLabelLeak(Gate):
    """Catches a function that echoes its label argument instead of measuring the spectrum.

    Test: feed a RANDOM PERMUTATION of y. No honest function of X can track a random
    permutation of the labels — but `return y` tracks it perfectly. This is exactly the
    failure that passes every existing gate (ptp=1, finite, deterministic) AND the
    transfer gate (AUC 1.0 unanimous -> `registered`)."""
    name = "NoLabelLeak"

    def __init__(self, n_perm: int = 3, auc_margin: float = 0.45, seed: int = 0):
        self.n_perm, self.auc_margin, self.seed = int(n_perm), float(auc_margin), int(seed)

    def check(self, fn, probe):
        if probe.y is None or probe.kind not in ("supervised_feature", "predictor"):
            return Verdict(self.name, self.severity, True, "not applicable (no labels consumed)")
        rng = np.random.default_rng(self.seed)
        worst = []
        for _ in range(self.n_perm):
            if probe.kind == "predictor":
                # A predictor never sees y_test, so the echo test does not apply. Instead:
                # destroy the TRAIN labels. An honest model must collapse to chance on the
                # test split; one that stays predictive is getting the answer somewhere else.
                Xtr, ytr, Xte, yte = probe.split()
                y_perm = rng.permutation(ytr)
                if len(np.unique(y_perm)) < 2 or len(np.unique(yte)) < 2:
                    continue
                s = np.nan_to_num(probe.features_of(fn, y=y_perm)[:, 0])
                worst.append(0.0 if np.ptp(s) <= 0 else abs(float(roc_auc_score(yte, s)) - 0.5))
                continue
            y_perm = rng.permutation(np.asarray(probe.y))
            if len(np.unique(y_perm)) < 2:
                continue
            F = probe.features_of(fn, y=y_perm)
            dev = 0.0
            for j in range(F.shape[1]):
                col = np.nan_to_num(F[:, j])
                if np.ptp(col) <= 0:
                    continue
                dev = max(dev, abs(float(roc_auc_score(y_perm, col)) - 0.5))
            worst.append(dev)
        if not worst:
            return Verdict(self.name, self.severity, True, "not applicable (degenerate probe labels)")
        med = float(np.median(worst))
        if med <= self.auc_margin:
            return Verdict(self.name, self.severity, True, evidence={"median_dev": med})
        return Verdict(self.name, self.severity, False,
                       f"expected output to be independent of a RANDOM label permutation "
                       f"(|AUC-0.5| ~ 0); observed median |AUC-0.5|={med:.3f} over {len(worst)} "
                       f"permutations — this function is echoing its label argument, not measuring X",
                       {"median_dev": med, "per_perm": worst})

    def repair_hint(self, v):
        return ("Use y ONLY to score/select bands; the returned values must come from X. Never return "
                "y (or a monotone function of y) as a column.")


class BatchInvariantPrediction(Gate):
    """Predictors only. `fit_predict(X_train, y_train, X_test)` structurally blocks y_test —
    but NOT X_test, so a model may standardise/PCA over train+test (transductive leakage).
    A model that peeks at the test batch cannot be batch-invariant, so this forbids it
    mechanically. (It also makes `fed == pooled` meaningful: a transductive model cannot
    federate anyway.)"""
    name = "BatchInvariantPrediction"

    def __init__(self, rtol: float = 1e-6, atol: float = 1e-8, k: int = 3, seed: int = 0):
        self.rtol, self.atol, self.k, self.seed = float(rtol), float(atol), int(k), int(seed)

    def check(self, fn, probe):
        if probe.kind != "predictor" or probe.y is None:
            return Verdict(self.name, self.severity, True, "not applicable (not a predictor)")
        n = len(probe.X)
        cut = max(2, n // 2)
        Xtr, ytr, Xte = probe.X[:cut], np.asarray(probe.y)[:cut], probe.X[cut:]
        if len(Xte) < 2 or len(np.unique(ytr)) < 2:
            return Verdict(self.name, self.severity, True, "not applicable (probe too small)")
        full = np.asarray(fn(Xtr, ytr, Xte), float).ravel()
        rng = np.random.default_rng(self.seed)
        for i in rng.choice(len(Xte), size=min(self.k, len(Xte)), replace=False):
            one = np.asarray(fn(Xtr, ytr, Xte[[int(i)]]), float).ravel()
            d = float(abs(full[int(i)] - one[0]))
            if not np.allclose(full[int(i)], one[0], rtol=self.rtol, atol=self.atol):
                return Verdict(self.name, self.severity, False,
                               f"expected prediction for test row {int(i)} to be identical whether "
                               f"scored alone or in a batch; observed |d|={d:.3g} — this model uses the "
                               f"TEST BATCH at fit/transform time (transductive leakage)",
                               {"row": int(i), "abs_diff": d})
        return Verdict(self.name, self.severity, True)

    def repair_hint(self, v):
        return ("Fit everything (scalers, projections, thresholds) on X_train only, then apply to "
                "X_test. Never compute statistics over X_test.")


# --------------------------------------------------------------------------- properties
class Property:
    """Scored; NEVER blocks."""
    name = "property"
    severity: Severity = "property"

    def check(self, fn: Callable, probe: ProbeData) -> Verdict:  # pragma: no cover
        raise NotImplementedError


class Reference(Property):
    """Numeric diff against a trusted implementation.

    Two very different uses, hence `severity`:
      * severity="gate"     -> PORT-LOCK trusted code (pin a merged evaluator to the two
                               implementations it replaces at rtol 1e-12). This is the test
                               that makes the index_bridge/milk_features merge safe.
      * severity="property" -> score LLM-written code. It is NOT an oracle for novel code:
                               if a trusted reference existed you would call it, not generate it.
    """
    name = "Reference"

    def __init__(self, ref: Callable, rtol: float = 1e-12, atol: float = 0.0,
                 severity: Severity = "property", label: str = ""):
        self.ref, self.rtol, self.atol = ref, float(rtol), float(atol)
        self.severity = severity
        self.label = label or getattr(ref, "__name__", "reference")

    def check(self, fn, probe):
        F = probe.features_of(fn)
        R = probe.features_of(self.ref)
        nm = f"{self.name}({self.label})"
        if F.shape != R.shape:
            return Verdict(nm, self.severity, self.severity != "gate",
                           f"expected shape {R.shape} to match reference; observed {F.shape}",
                           {"shape": tuple(int(s) for s in F.shape)}, score=0.0)
        d = float(np.max(np.abs(np.nan_to_num(F) - np.nan_to_num(R))))
        ok = bool(np.allclose(F, R, rtol=self.rtol, atol=self.atol, equal_nan=True))
        j = int(np.unravel_index(np.argmax(np.abs(np.nan_to_num(F) - np.nan_to_num(R))), F.shape)[1])
        return Verdict(nm, self.severity, ok if self.severity == "gate" else True,
                       (f"matches {self.label} within rtol={self.rtol:g}" if ok else
                        f"expected agreement with {self.label} at rtol={self.rtol:g}; observed "
                        f"max|d|={d:.3g} (worst column {j})"),
                       {"max_abs_diff": d, "col": j, "agrees": ok},
                       score=float(ok))


def _drifted(probe, mode, level):
    from tomato_fl import drift as DR
    ref_scale = float(np.median(np.abs(probe.X))) or 1.0
    spec = DR.drift_spec(mode, float(level), ref_scale)
    return DR.apply_drift(probe.X, probe.wavelengths, np.arange(len(probe.X)), **spec), spec


class FeatureDriftStability(Property):
    """How much do the FEATURE VALUES move under a synthetic cross-instrument drift?

    HONEST WARNING — this does NOT predict accuracy retention, and we measured that rather
    than assuming it. On the tomato grid at warp@1.0 this scores Cbs 0.9836 > Fc 0.9707,
    i.e. the B-spline shape code looks MORE stable than the named indices — the exact
    OPPOSITE of R55, where the classifier retention is Fc 0.94 > Cbs 0.74. Normalising by
    class separation instead of spread does not fix it either (dF/sep: Fc 1.374 vs Cbs 1.336).

    The reason is structural, not a tuning bug: retention depends on the MULTIVARIATE
    geometry — whether drift displaces samples across a boundary fitted on clean data —
    and a per-column marginal statistic cannot see that. Correlated B-spline shifts ALONG
    the discriminative direction wreck a classifier despite small marginal movement.

    CONSEQUENCE: do not use this as an objective. Asking codegen to maximise per-column drift
    stability would select B-splines over named indices — backwards from what actually
    survives. Use `DriftRetention` (below), which measures what R55 measured.
    """
    name = "FeatureDriftStability"

    def __init__(self, mode: str = "combined", level: float = 1.0):
        self.mode, self.level = mode, float(level)

    def check(self, fn, probe):
        Xd, spec = _drifted(probe, self.mode, self.level)
        F0, F1 = probe.features_of(fn), probe.features_of(fn, X=Xd)
        nm = f"{self.name}({self.mode}@{self.level:g})"
        if F0.shape != F1.shape:
            return Verdict(nm, self.severity, True, "shape changed under drift", score=0.0)
        num = np.abs(np.nan_to_num(F1) - np.nan_to_num(F0))
        den = np.abs(np.nan_to_num(F0)) + np.ptp(np.nan_to_num(F0), axis=0) + 1e-12
        rel = float(np.median(num / den))
        score = float(max(0.0, 1.0 - rel))
        return Verdict(nm, self.severity, True,
                       f"median relative feature shift {rel:.4f} under {self.mode} drift "
                       f"(score {score:.3f}; marginal stability only — does NOT predict retention)",
                       {"median_rel_shift": rel, "spec": spec}, score=score)


class DriftRetention(Property):
    """acc(drifted) / acc(clean) for a model TRAINED ON CLEAN data — i.e. R55's own protocol.

    This is the quantity that matters and the one `FeatureDriftStability` cannot express:
    it sees the decision geometry, because it fits a boundary on clean features and then
    asks how many samples the drift pushes across it.

    NEVER a gate. R55 is exactly why: clean Cbs 0.900 > Fc 0.831, but under drift
    Fc 0.815 > Cbs 0.711 — the ranking FLIPS. Gating on drift robustness would delete
    B-splines, the best in-distribution representation we own. `gain` is the control:
    mean-normalised reps absorb a global multiplicative factor by construction -> ~1.0.

    NEEDS ADEQUATE n (measured, `MIN_N`). At probe scale (m=40 -> 20 test rows) accuracy is
    quantised to 0.05 and retention comes out as noise ABOVE 1.0. On the full tomato set
    (n=469) it reproduces R55's headline cleanly: warp -> Fc 0.985 > Fsc 0.702 > Cbs 0.599
    (R55: 0.94 / 0.65 / 0.74), and gain == 1.0000 exactly for every rep. So call it on the
    dataset, not on a 12-row probe — the returned Verdict says so when n is too small.
    """
    name = "DriftRetention"
    MIN_N = 120                       # below this the accuracy quantisation swamps the signal

    def __init__(self, mode: str = "combined", level: float = 1.0, seed: int = 0):
        self.mode, self.level, self.seed = mode, float(level), int(seed)

    def check(self, fn, probe):
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler

        nm = f"{self.name}({self.mode}@{self.level:g})"
        if probe.y is None or len(np.unique(probe.y)) < 2:
            return Verdict(nm, self.severity, True, "not applicable (no dual-class labels)", score=float("nan"))
        if len(probe.X) < self.MIN_N:
            return Verdict(nm, self.severity, True,
                           f"n={len(probe.X)} < MIN_N={self.MIN_N}: accuracy quantisation swamps "
                           f"retention (a 40-row probe returns >1.0 noise). Run this on the dataset.",
                           {"n": len(probe.X)}, score=float("nan"))
        Xd, spec = _drifted(probe, self.mode, self.level)
        F0, F1 = probe.features_of(fn), probe.features_of(fn, X=Xd)
        y = np.asarray(probe.y)
        cut = max(2, len(F0) // 2)
        if len(np.unique(y[:cut])) < 2 or len(np.unique(y[cut:])) < 2:
            return Verdict(nm, self.severity, True, "not applicable (degenerate split)", score=float("nan"))
        sc = StandardScaler().fit(F0[:cut])                       # fit on CLEAN train only
        clf = LogisticRegression(max_iter=3000).fit(sc.transform(F0[:cut]), y[:cut])
        a0 = float((clf.predict(sc.transform(F0[cut:])) == y[cut:]).mean())
        a1 = float((clf.predict(sc.transform(F1[cut:])) == y[cut:]).mean())
        ret = float(a1 / a0) if a0 > 0 else float("nan")
        return Verdict(nm, self.severity, True,
                       f"acc {a0:.3f} (clean) -> {a1:.3f} (drifted); retention {ret:.3f}",
                       {"acc_clean": a0, "acc_drift": a1, "spec": spec}, score=ret)


# --------------------------------------------------------------------------- suite
@dataclass
class SuiteResult:
    passed: bool
    verdicts: List[Verdict]
    failed_gate: Optional[Verdict] = None
    scores: Dict[str, float] = field(default_factory=dict)

    def repair_prompt(self, prev_source: str, probe: Optional[ProbeData] = None) -> str:
        """The four things the clone's repair loop omits — all four matter.

        The clone emits `YOUR PREVIOUS ATTEMPT FAILED at stage [degenerate: ]`: a stage
        name and an empty string, to a model that never sees the code it wrote."""
        if self.failed_gate is None:
            return ""
        v = self.failed_gate
        hint = ""
        for g in _ALL_GATES:
            if g.name == v.contract.split("(")[0]:
                hint = g.repair_hint(v)
                break
        parts = [
            "YOUR PREVIOUS ATTEMPT FAILED. Fix exactly this, changing nothing else.",
            "",
            "--- YOUR PREVIOUS CODE ---",                          # (1) the model can now see itself
            prev_source.strip(),
            "--- END PREVIOUS CODE ---",
            "",
            f"FAILED CONTRACT: {v.contract}",                       # (2) named, not a stage word
            f"WHY: {v.detail}",                                     # (3) expected vs observed, numeric
        ]
        if hint:
            parts.append(f"HOW TO FIX: {hint}")
        if v.evidence:
            parts.append(f"EVIDENCE: {v.evidence}")
        if probe is not None:                                       # (4) a reproducing slice
            parts.append(f"REPRODUCE WITH: X shape {probe.X.shape}, wavelengths "
                         f"{probe.wavelengths[0]:.1f}-{probe.wavelengths[-1]:.1f} nm, "
                         f"pathological rows {probe.pathological}")
        return "\n".join(parts)


@dataclass
class ContractSuite:
    gates: List[Gate] = field(default_factory=list)
    properties: List[Property] = field(default_factory=list)

    def evaluate(self, fn: Callable, probe: ProbeData) -> SuiteResult:
        """Gates in order, SHORT-CIRCUIT on first failure (cheapest + most diagnostic first).
        Properties ALWAYS all run — a function may register while scoring 0.2 on
        drift-invariance; that is data, not a defect."""
        verdicts: List[Verdict] = []
        failed: Optional[Verdict] = None
        for g in self.gates:
            try:
                v = g.check(fn, probe)
            except Exception as e:                                  # a crash IS a gate failure
                v = Verdict(g.name, "gate", False,
                            f"raised {type(e).__name__}: {str(e)[:200]}", {"exception": type(e).__name__})
            verdicts.append(v)
            if not v.ok:
                failed = v
                break
        scores: Dict[str, float] = {}
        if failed is None:
            for p in self.properties:
                try:
                    v = p.check(fn, probe)
                except Exception as e:
                    v = Verdict(p.name, "property", True,
                                f"raised {type(e).__name__}: {str(e)[:200]}", score=float("nan"))
                verdicts.append(v)
                if v.score is not None:
                    scores[v.contract] = v.score
        return SuiteResult(passed=failed is None, verdicts=verdicts, failed_gate=failed, scores=scores)


_ALL_GATES = [MonotoneAxis(), Shape(), SameShapeAsInput(), Finite(), NoInputMutation(),
              Deterministic(), ColumnwiseNonDegenerate(), RowIndependent(), NoLabelLeak(),
              BatchInvariantPrediction()]


def default_suite(kind: Kind = "feature", *, rtol: float = 1e-8, atol: float = 1e-9,
                  properties: Optional[Sequence[Property]] = None) -> ContractSuite:
    """Gate order = cheapest and most diagnostic first."""
    gates: List[Gate] = [MonotoneAxis(), Shape(), Finite(), NoInputMutation(), Deterministic()]
    if kind in FEATURE_KINDS:
        gates += [ColumnwiseNonDegenerate(), RowIndependent(rtol=rtol, atol=atol)]
    if kind == "supervised_feature":
        gates += [NoLabelLeak()]
    if kind == "preprocess":
        # RowIndependent, deliberately. MSC/EMSC and batch-SNV are the canonical NIR
        # preprocessors and every one of them fits on the dataset -- so under this module's
        # definition they are models, not preprocesses, and they belong in kind="predictor"
        # where the train/test split is structural. Leaving preprocess ungated would let a
        # batch-fitting transform back in through the side door and silently reintroduce the
        # exact leak `_core_matrix` assumes away. No ColumnwiseNonDegenerate: a dead band in,
        # a dead band out is honest behaviour for a cleaner.
        gates = [MonotoneAxis(), Shape(), SameShapeAsInput(), Finite(), NoInputMutation(),
                 Deterministic(), RowIndependent(rtol=rtol, atol=atol)]
    if kind == "predictor":
        gates = [Shape(), Finite(), NoInputMutation(), Deterministic(),
                 NoLabelLeak(), BatchInvariantPrediction()]
    return ContractSuite(gates=gates, properties=list(properties or ()))
