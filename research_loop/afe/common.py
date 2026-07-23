"""afe.common - the shared substrate every strategy runs on.

Protocol (frozen, single seed, tomato):
  * NESTED leave-one-tray-out. Outer: hold out tray T. The strategy sees only the other trays and
    uses leave-one-dev-tray-out CV as its fitness signal, so T is never touched during generation.
    The final bank is scored on T across EVAL_HEADS. The headline is the mean over the outer folds.
  * tomato is scored by ACCURACY (never AUC - the project rule).
  * FIT_HEAD is the single fast head used for the in-loop fitness; EVAL_HEADS (10) score the final
    bank. Using cross-tray CV as fitness means the strategies are optimising the very thing that has
    plateaued (transfer across the concept-shifted trays), which is the point.

Safe execution is delegated wholesale to tomato_fl.agent.{sandbox,contracts,codegen}: candidate CODE
is validated in a subprocess jail against the row-independence / finiteness / non-degeneracy gates,
and the numeric failure is fed back verbatim as a repair prompt. Nothing untrusted runs in-process.
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import accuracy_score

from research_loop.exp_020_model_benchmark import fit_score, dual_groups
from research_loop.models import make_all_models
from research_loop.sweep import load_task, feature_sets
from tomato_fl.agent import sandbox
from tomato_fl.agent.codegen import extract_code
from tomato_fl.agent.contracts import ProbeData

# --------------------------------------------------------------------------- protocol constants
TASK = "tomato"
SEED = 0
FIT_HEAD = "logistic_l2"                       # fast, robust, in-loop fitness head
EVAL_HEADS = ["logistic_l2", "ridge", "lda", "plsda", "calibrated_svm",
              "svm_rbf", "knn", "rf", "hgb", "extra_trees"]   # 10 heads for the final score
MARGIN = 0.01                                  # +MARGIN over B-spline = "genuine improvement"; +/-MARGIN = parity
ENTRY = "compute"
KIND = "feature"
WINDOW = (380, 1021)                           # tomato VIS/NIR instrument window (nm)
SANDBOX_TIMEOUT = 20.0

# The feature-code contract, cribbed VERBATIM from agent.codegen.build_prompt so generated code passes
# the same gates the sandbox enforces. Every strategy's prompt ends with this block.
CONTRACT_BLOCK = "\n".join([
    "Write EXACTLY this one top-level function and nothing else at top level:",
    "    def compute(X, wavelengths):",
    "    # X: numpy (n_samples, n_bands) float reflectance spectra, one row per sample",
    "    # wavelengths: numpy (n_bands,) nm, ASCENDING, aligned to X's columns (%d-%d nm)" % WINDOW,
    "        ...",
    "    # RETURN (F, names): F = numpy (n_samples, 1) float, ONE engineered scalar per sample;",
    "    #                    names = ['<short_name>']. Row i of F must depend ONLY on row i of X.",
    "",
    "CONTRACT - machine-checked in a sandbox, rejected on any violation:",
    "- ROW-INDEPENDENT: compute(X)[i] must equal compute(X[[i]])[0]. Use NO statistic computed across "
    "samples (no X.mean(axis=0), no column standardising, no PCA/MSC fit). This catches most attempts.",
    "- FINITE on every input, including an all-zeros row and a constant row. Guard every divide/sqrt/log "
    "(add ~1e-9; clip with np.maximum(., 0) before sqrt/log).",
    "- DETERMINISTIC: no randomness.",
    "- NON-DEGENERATE: the returned column must vary across samples.",
    "- NO INPUT MUTATION: never write into X; copy first.",
    "",
    "RULES:",
    "- Imports: numpy (as np) and optionally scipy / sklearn / math. Nothing else.",
    "- No file, network, or OS access. No eval/exec/getattr. No dunder attributes.",
    "- Band lookup by nearest wavelength: idx = int(np.argmin(np.abs(wavelengths - target_nm))).",
    "- Return ONLY one ```python code block containing the function. No prose.",
])

TASK_LINE = ("Engineer a scalar feature that helps a linear classifier distinguish tomato seedlings "
             "with Bacterial Spot (Xanthomonas perforans; water-soaked lesions ~970 nm, necrotic "
             "browning shifting the red well ~670-690 nm and red edge ~700-750 nm, altered NIR "
             "plateau 780-900 nm) from HEALTHY seedlings, from VIS/NIR leaf reflectance.")


def src_hash(source: str) -> str:
    return hashlib.sha256(source.encode()).hexdigest()[:16]


# --------------------------------------------------------------------------- data + folds
def load_tomato():
    X, y, g, wl, primary = load_task(TASK)
    trays = dual_groups(y, g)                  # tomato: Tray1/3/4/5, all dual-class
    return X, y, g, wl, trays


def bspline_matrix(X, wl):
    F, names = feature_sets(TASK, X, wl, ["bspline"])["bspline"]
    return np.nan_to_num(np.asarray(F, float), nan=0.0, posinf=0.0, neginf=0.0)


# --------------------------------------------------------------------------- budget
@dataclass
class Budget:
    """One ceiling, identical for every strategy per outer fold: whichever limit is hit first stops it."""
    max_calls: int = 20
    max_seconds: float = 900.0
    _t0: float = field(default_factory=time.time)

    def start(self):
        self._t0 = time.time()
        return self

    def elapsed(self) -> float:
        return time.time() - self._t0

    def exhausted(self, n_calls: int) -> bool:
        return n_calls >= self.max_calls or self.elapsed() >= self.max_seconds


# --------------------------------------------------------------------------- scoring helpers
def cross_tray_cv(cols: np.ndarray, y: np.ndarray, g: np.ndarray, trays: Sequence,
                  head: str = FIT_HEAD) -> float:
    """Leave-one-tray-out accuracy over `trays`, one head. This is the in-loop FITNESS.

    cols: (n, k) feature matrix already sliced to the dev rows. Returns mean accuracy (0.5=chance-ish).
    """
    if cols.ndim == 1:
        cols = cols.reshape(-1, 1)
    if cols.shape[1] == 0:
        return float("nan")
    accs = []
    for h in trays:
        tr, te = g != h, g == h
        if len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2:
            continue
        try:
            pred, _ = fit_score(make_all_models(SEED)[head], head, cols[tr], y[tr], cols[te])
            accs.append(accuracy_score(y[te], pred))
        except Exception:
            continue
    return float(np.mean(accs)) if accs else float("nan")


def score_on_heldout(cols_dev: np.ndarray, cols_te: np.ndarray, y_dev: np.ndarray,
                     y_te: np.ndarray, heads: Sequence[str] = EVAL_HEADS) -> Dict[str, float]:
    """Fit each head on the dev rows, predict the held-out tray. Returns {head: acc} plus 'mean'."""
    out = {}
    if cols_dev.ndim == 1:
        cols_dev = cols_dev.reshape(-1, 1)
        cols_te = cols_te.reshape(-1, 1)
    for h in heads:
        try:
            pred, _ = fit_score(make_all_models(SEED)[h], h, cols_dev, y_dev, cols_te)
            out[h] = float(accuracy_score(y_te, pred))
        except Exception:
            out[h] = float("nan")
    vals = [v for v in out.values() if np.isfinite(v)]
    out["mean"] = float(np.mean(vals)) if vals else float("nan")
    return out


# --------------------------------------------------------------------------- sandboxed execution
class ExecResult:
    __slots__ = ("ok", "stage", "error", "repair", "source")

    def __init__(self, ok, stage=None, error=None, repair=None, source=None):
        self.ok = ok; self.stage = stage; self.error = error; self.repair = repair; self.source = source


def validate_source(source: str, probe: ProbeData) -> ExecResult:
    """Run the whole correctness suite on the candidate IN THE JAIL. On failure, build the repair
    prompt (previous source + the numeric diagnosis) so a strategy can hand it straight back."""
    raw = sandbox.evaluate_sandboxed(source, ENTRY, KIND, probe, timeout=SANDBOX_TIMEOUT)
    if raw.get("ok"):
        return ExecResult(True, source=source)
    res = sandbox.as_suite_result(raw)
    return ExecResult(False, stage=raw.get("stage"), error=raw.get("error"),
                      repair=res.repair_prompt(source, probe), source=source)


def column_on(source: str, X: np.ndarray, wl: np.ndarray) -> Optional[np.ndarray]:
    """Execute validated code on real data (still jailed, still timed); return the (n,) column or None."""
    try:
        F, _ = sandbox.call_sandboxed(source, ENTRY, KIND, X, wl, timeout=SANDBOX_TIMEOUT)
    except sandbox.SandboxError:
        return None
    F = np.nan_to_num(np.asarray(F, float), nan=0.0, posinf=0.0, neginf=0.0)
    return F.reshape(F.shape[0], -1)[:, 0] if F.ndim > 1 else F.ravel()


# --------------------------------------------------------------------------- fold context
@dataclass
class Fold:
    """Everything a strategy sees for one outer fold. It NEVER receives the held-out tray's data."""
    held: object
    dev_trays: List
    X_dev: np.ndarray
    y_dev: np.ndarray
    g_dev: np.ndarray
    wl: np.ndarray
    probe: ProbeData
    # cache of dev columns so a source is executed on dev at most once
    _cache: Dict[str, Optional[np.ndarray]] = field(default_factory=dict)

    def dev_column(self, source: str) -> Optional[np.ndarray]:
        h = src_hash(source)
        if h not in self._cache:
            self._cache[h] = column_on(source, self.X_dev, self.wl)
        return self._cache[h]

    def fitness_of(self, sources: Sequence[str]) -> float:
        """Cross-tray CV accuracy of the bank made of these sources, on the dev trays."""
        cols = []
        for s in sources:
            c = self.dev_column(s)
            if c is not None and np.std(c) > 1e-12:
                cols.append(c)
        if not cols:
            return float("nan")
        return cross_tray_cv(np.column_stack(cols), self.y_dev, self.g_dev, self.dev_trays)


def make_fold(X, y, g, wl, trays, held) -> Fold:
    dev_trays = [t for t in trays if t != held]
    m = np.isin(g, dev_trays)
    Xd, yd, gd = X[m], y[m], g[m]
    probe = ProbeData.from_arrays(Xd, wl, yd, kind=KIND, m=12, seed=SEED)
    return Fold(held=held, dev_trays=dev_trays, X_dev=Xd, y_dev=yd, g_dev=gd, wl=wl, probe=probe)


# --------------------------------------------------------------------------- a 0-API mock backbone
class MockCodeLLM:
    """A deterministic stand-in for BlackBoxLLM.complete that returns VALID feature code, so the whole
    harness (folds, ledger, sandbox, analysis) runs with zero gateway calls for smoke tests.

    It rotates through band-math templates and reads any '<nm>' hints in the prompt, so 'mutation'
    prompts produce different-but-valid features. Not meant to be good - meant to exercise the plumbing.
    """
    model = "mock-code"

    def __init__(self, seed: int = 0):
        self.n_calls = 0
        self._rng = np.random.default_rng(seed)
        self._bands = [415, 450, 531, 550, 570, 670, 690, 705, 740, 780, 860, 900, 970]

    def complete(self, prompt: str) -> str:
        self.n_calls += 1
        b = list(self._rng.choice(self._bands, size=3, replace=False))
        kind = self.n_calls % 3
        if kind == 0:
            body = ("a = X[:, idx(%d)]; b = X[:, idx(%d)]\n"
                    "    f = (a - b) / (a + b + 1e-9)" % (b[0], b[1]))
            nm = "nd_%d_%d" % (b[0], b[1])
        elif kind == 1:
            body = ("a = X[:, idx(%d)]; b = X[:, idx(%d)]\n"
                    "    f = a / (b + 1e-9)" % (b[0], b[1]))
            nm = "ratio_%d_%d" % (b[0], b[1])
        else:
            body = ("lo = X[:, idx(%d)]; c = X[:, idx(%d)]; hi = X[:, idx(%d)]\n"
                    "    f = lo - 2.0 * c + hi" % (b[0], b[1], b[2]))
            nm = "curv_%d_%d_%d" % (b[0], b[1], b[2])
        return ("```python\n"
                "import numpy as np\n"
                "def compute(X, wavelengths):\n"
                "    X = np.asarray(X, float)\n"
                "    def idx(t): return int(np.argmin(np.abs(wavelengths - t)))\n"
                "    %s\n"
                "    return np.asarray(f, float).reshape(-1, 1), ['%s']\n"
                "```" % (body, nm))
