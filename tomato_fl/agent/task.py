"""SpectralTask — the one object the agent takes, and the fold protocol every runner shares.

`SpectralTask` is precisely `DataDomain` MINUS `compute_features`: `load()` already returns
(X, y, groups, meta); this promotes `meta` to typed fields and declares the four hooks that
are currently duck-typed and undeclared (`meanings`, `worked_example`, `instruction`,
`client_labels` — `instruction`/`client_labels` exist on exactly ONE class today, so a third
dataset would rediscover them by grep). Featurization is deliberately NOT here: the agent
GENERATES it, so it must not live in the data object — that is what `FeatureBank` is for.

WHY A SEPARATE FOLD PROTOCOL. `run_allengines_fed.cold_loto` builds whole-tray LOTO and
`run_robustness.build_ctx` builds per-client `_sss(0.3)` in-fed — each hand-rolled at its call
site. Without a shared generator, "dataset-agnostic" stops at the data boundary and every new
runner re-implements the split. `EvalProtocol` is the thing the two runners would actually share.

SCOPE (locked): task-agnostic, NOT modality-agnostic. There is no Raman/SWIR data here, so
`unit`/`modality` enums would have zero rows behind them. What is real today: MilkNIRDomain
parameterizes Fat/Prot/Lact/Urea/SCC (5 chemistries on the same spectra) + tomato bacterial
spot = 6 tasks over 2 modalities. Claim "any task on a supported modality" and nothing more.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit


# --------------------------------------------------------------------------- task
@dataclass(frozen=True)
class SpectralTask:
    """A dataset + what is being asked of it. Immutable.

    `X` is whatever `domain.load()` returns — for the raw-spectra domains that is the
    (n, n_bands) spectrum, but for the identity-passthrough domains (`TomatoBSplineDomain`,
    `Custom28Domain`) it is ALREADY a feature matrix whose width has nothing to do with the
    wavelength grid. Hence `is_spectral`: only when X's columns really are bands may we touch
    the wavelength axis. Getting this wrong would silently reorder feature columns.
    """
    X: np.ndarray
    wavelengths: np.ndarray
    y: np.ndarray
    groups: np.ndarray                                   # federated client key per sample
    name: str = "task"
    class_names: Dict[int, str] = field(default_factory=lambda: {0: "healthy", 1: "diseased"})
    question: str = ""
    instruction: str = ""
    wl_descending: bool = False                          # True if we flipped it to canonical ascending
    is_spectral: bool = True                             # X.shape[1] == len(wavelengths)

    def __post_init__(self):
        if len(self.X) != len(self.y) or len(self.X) != len(self.groups):
            raise ValueError(f"X/y/groups length mismatch: {len(self.X)}/{len(self.y)}/{len(self.groups)}")
        if self.is_spectral and self.X.shape[1] != len(self.wavelengths):
            raise ValueError(f"is_spectral but X has {self.X.shape[1]} columns and "
                             f"{len(self.wavelengths)} wavelengths")
        if self.is_spectral:
            d = np.diff(np.asarray(self.wavelengths, float))
            if not np.all(d > 0):
                raise ValueError("wavelengths must be strictly ascending after canonicalization "
                                 "(np.interp in drift.apply_drift returns silent garbage otherwise)")

    # -- construction ---------------------------------------------------------
    @classmethod
    def from_domain(cls, dom, *, question: str = "", name: Optional[str] = None) -> "SpectralTask":
        """Read ANY existing DataDomain. Zero changes required to domain.py."""
        X, y, groups, meta = dom.load()
        X = np.asarray(X, float)
        wl = np.asarray(meta["wavelengths"], float)
        spectral = X.shape[1] == len(wl)
        desc = False
        if spectral and len(wl) > 1 and np.all(np.diff(wl) < 0):     # canonicalize to ascending
            wl, X, desc = wl[::-1].copy(), X[:, ::-1].copy(), True
        return cls(
            X=X, wavelengths=wl, y=np.asarray(y), groups=np.asarray(groups).astype(str),
            name=name or getattr(dom, "name", "task"),
            class_names=dict(dom.class_names()) if hasattr(dom, "class_names") else {0: "0", 1: "1"},
            question=question,
            instruction=dom.instruction() if hasattr(dom, "instruction") else "",
            wl_descending=desc, is_spectral=spectral)

    # -- the four formerly-undeclared hooks, now declared with defaults --------
    @property
    def labels(self) -> Tuple[str, str]:
        """(negative, positive) — what `bootstrap.gate_and_template(labels=...)` wants."""
        return (self.class_names.get(0, "0"), self.class_names.get(1, "1"))

    # -- clients --------------------------------------------------------------
    def client_indices(self, dual_only: bool = True) -> Dict[str, np.ndarray]:
        idx = {g: np.where(self.groups == g)[0] for g in sorted(set(self.groups.tolist()))}
        if dual_only:                                    # a single-class client cannot train or be scored
            idx = {g: i for g, i in idx.items() if len(set(self.y[i].tolist())) == 2}
        return idx

    def clients(self, dual_only: bool = True) -> List[str]:
        return sorted(self.client_indices(dual_only))


# --------------------------------------------------------------------------- folds
@dataclass(frozen=True)
class Fold:
    """One train/test arrangement. `tr` maps client -> TRAIN row indices (the federated view)."""
    name: str
    tr: Dict[str, np.ndarray]
    clients: List[str]
    test_idx: np.ndarray
    held: Optional[str] = None                           # cold-LOTO only
    val_idx: Optional[np.ndarray] = None                 # held-back slice of the TRAINING clients

    @property
    def train_pool(self) -> np.ndarray:
        return np.concatenate([self.tr[c] for c in self.clients])


class EvalProtocol:
    """The protocols the project actually uses, lifted out of the runners that hand-roll them.

    cold_loto -> leave-one-client-out.
    in_fed    -> `run_robustness.build_ctx`: per-client stratified 70/30 (test_size=0.3);
                 every client seen. (NOT 80/20 -- an earlier version of this line said 80/20,
                 but build_ctx and in_fed both default test_size=0.3; run_showwork_eval's
                 canonical in-fed uses 0.2, so those two are NOT the same protocol.)

    THE TWO RUNNERS DISAGREE ON WHAT "cold-LOTO" MEANS, and nothing documented it:
      * `run_allengines_fed.cold_loto` (tomato; R45/R46) trains on the WHOLE of every other
        client            -> train_frac=1.0
      * `run_milk_cold_loto.cold_classical` (milk; R36/R37) carves a 20% validation slice out
        of every TRAINING client and trains on 80% — and carves it EVEN WHEN tune=False, so
        the model genuinely sees less data      -> train_frac=0.8
    Training on 100% instead of 80% moves milk's cold AUCs by roughly +0.002..+0.011. Making
    this a parameter rather than a per-runner constant is the entire point of this class.
    """

    @staticmethod
    def cold_loto(task: SpectralTask, *, train_frac: float = 1.0, seed: int = 0) -> Iterator[Fold]:
        cidx = task.client_indices()
        clients = sorted(cidx)
        for held in clients:
            others = [c for c in clients if c != held]
            if train_frac >= 1.0:
                tr, val = {c: cidx[c] for c in others}, None
            else:                                        # one stratified split per client -> disjoint
                sp = {c: _sss(cidx[c], task.y, 1.0 - train_frac, seed) for c in others}
                tr = {c: sp[c][0] for c in others}
                val = np.concatenate([sp[c][1] for c in others])
                assert len(np.intersect1d(val, cidx[held])) == 0, "held client leaked into validation"
            yield Fold(name=f"cold:{held}", tr=tr, clients=others,
                       test_idx=cidx[held], held=held, val_idx=val)

    @staticmethod
    def in_fed(task: SpectralTask, seed: int = 0, test_size: float = 0.3) -> Fold:
        cidx = task.client_indices()
        clients = sorted(cidx)
        tr, te = {}, []
        for c in clients:
            a, b = _sss(cidx[c], task.y, test_size, seed)
            tr[c] = a
            te.append(b)
        test = np.concatenate(te)
        assert len(np.intersect1d(np.concatenate([tr[c] for c in clients]), test)) == 0, "train/test leak"
        return Fold(name="in_fed", tr=tr, clients=clients, test_idx=test)


def _sss(idx, y, test_size, rs):
    """Verbatim behaviour of run_showwork_eval._sss (kept identical so folds reproduce)."""
    a, b = next(StratifiedShuffleSplit(1, test_size=test_size, random_state=rs).split(idx, y[idx]))
    return idx[a], idx[b]


# --------------------------------------------------------------------------- feature banks
class FeatureBank:
    """What the agent will eventually GENERATE, and what a domain already IS.

    Same shape as `DataDomain.compute_features` + `feature_subset` + `meanings`, so a
    contract-verified codegen bank and an existing hand-written domain are interchangeable
    at `core_matrix`."""
    name = "bank"

    def compute(self, X: np.ndarray, wavelengths: np.ndarray) -> Tuple[np.ndarray, List[str]]:
        raise NotImplementedError

    def subset(self) -> List[str]:
        raise NotImplementedError

    def meanings(self) -> Dict[str, str]:
        return {}


class DomainBank(FeatureBank):
    """Adapts an existing DataDomain into a FeatureBank.

    This is what makes Phase 2 a REAL regression test rather than a rewrite: routing a domain
    through SpectralTask + DomainBank must return a bit-identical 7-tuple, because it is the
    same array through the same code path.

    NOTE the identity-passthrough hazard: `TomatoBSplineDomain`/`Custom28Domain.compute_features`
    IGNORE their X argument and return the precomputed full matrix, so `compute(X[[0]], wl)`
    yields all n rows. Not a leak (the featurization ran in `__init__` via row-independent
    functions — audited in R61), but callers must not assume subsetting works."""

    def __init__(self, dom):
        self.dom = dom
        self.name = getattr(dom, "name", "domain")
        _, _, _, self._meta = dom.load()

    def compute(self, X, wavelengths):
        F, names = self.dom.compute_features(X, self._meta)
        return np.asarray(F, float), list(names)

    def subset(self):
        return list(self.dom.feature_subset())

    def meanings(self):
        return dict(self.dom.meanings()) if hasattr(self.dom, "meanings") else {}


def core_matrix(task: SpectralTask, bank: FeatureBank):
    """Agent-side twin of `evaluation._core_matrix`, returning the SAME 7-tuple
    (F, names, subset, Fc, y, groups, ci) so `run_allengines_fed._proba`,
    `run_allengines_fed.cold_loto` and `run_robustness.run_method` consume it unchanged."""
    F, names = bank.compute(task.X, task.wavelengths)
    subset = bank.subset()
    ci = [names.index(n) for n in subset]
    return F, names, subset, F[:, ci], task.y, task.groups, ci
