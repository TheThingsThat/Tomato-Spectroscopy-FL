"""The predictor slot — and an Extreme Learning Machine that federates EXACTLY.

WHY A PREDICTOR SLOT EXISTS. The #1 paper the SDAAP retrieval returns for tomato is
"Hyperspectral Latent Period Diagnosis of Tomato Gray Mold Based on TLBO-ELM Model". The
pipeline discards it with "No matching family in the registry" — correctly, because the
menu's only slot is a FEATURE extractor and TLBO-ELM is a CLASSIFIER. So the literature's
own top recommendation has never been tested. This module is the socket it needs.

WHY ELM. Its readout is a linear least-squares solve, and least squares federates exactly:

    beta = (sum_c H_c'H_c + lam I)^-1 (sum_c H_c'Y_c)

Each client sends a (L x L) Gram and a (L x k) cross-product; the server sums and solves
ONCE. The sum is EXACT by construction (sum_c H_c'H_c IS the pooled H'H), so federated and
pooled differ only by float SUMMATION ORDER -- which makes `fed == pooled` a machine-checkable
property rather than an empirical hope.

THE CONDITIONING SPEC (measured, and two corrections to the plan).

The plan asserted "pinv fails at L>=200 and ridge fixes it". BOTH HALVES ARE FALSE here.
Sweeping L x lambda on the 28-rep (n=432 dual-class rows, 4 clients):

    L=100  any lam   -> cond ~6e3  -> ~5e-14   exact       (pinv AND ridge both fine)
    L=200  any lam   -> cond ~5e4  -> ~3e-13   exact       (pinv AND ridge both fine)
    L=400  lam>=1e-1 -> cond 4.3e5 -> 1.8e-12  exact       (lam=1e-2 -> cond 3.1e6 -> NOT)
    L=500  lam=1.0 only                                    (L>n: H is RANK-DEFICIENT)

Correction 1: the controlling variable is `cond(A + lam*I)` -- float64 eps amplified by the
condition number -- NOT the choice of solver. Ridge does not rescue rank deficiency: at
L=500 with lam=1e-6 ridge was FIVE ORDERS WORSE than pinv. Hence the fix is the L < n_train
CLAMP in `fit_elm`, not the solver. On synthetic data max|d| ~= cond * 1e-17; on the REAL
28-rep that heuristic UNDER-PREDICTS BY ~134x (cond 4.06e4 predicted 4.1e-13, observed
5.5e-11), so treat it as an order-of-magnitude guide, never a guarantee. `cond` is reported
as a diagnostic; the CONTRACT is the measured error below.

Correction 2 (found only on real data): the exactness METRIC. `np.allclose(rtol=1e-9,
atol=1e-12)` is the wrong criterion for a linear solve -- it demands 1e-12 ABSOLUTE accuracy
on coefficients that are themselves ~1e-4, so it fails on the smallest beta entries while the
solution is perfectly good. State it the standard way, RELATIVE TO THE SOLUTION NORM:

    exactness_error(fed, pooled) = max|beta_fed - beta_pooled| / max|beta_pooled|  <=  1e-9

By that measure the real 28-rep folds pass at ~1e-10 while elementwise allclose "fails".

PRIVACY -- what is and is not true. No verbatim training row is ever transmitted (a real,
concrete improvement over R46's NVFlare SV-aggregation, which ships literal support vectors
= raw spectra). One Gram exchange. Exact recovery of the pooled solution. DP-compatible (a
Gaussian mechanism applies cleanly to the Gram). It is NOT "strictly better privacy": with W
public and n_c <= L, H_c'H_c determines H_c up to an orthogonal factor, which is a live path
to approximate reconstruction. Say the specific true thing, not the flattering vague one.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

DEFAULT_HIDDEN = 200          # clamped to n_train//2 at fit time -> H stays full rank
DEFAULT_LAM = 1e-2            # with L<=n/2 gives cond ~5e4 on both datasets
COND_EXACT_MAX = 5e5          # cond diagnostic ceiling (a GUIDE — see Correction 1)
EXACT_RTOL = 1e-9             # the CONTRACT: relative to the solution's inf-norm


def exactness_error(a: "ELMModel", b: "ELMModel") -> float:
    """max|beta_a - beta_b| / max|beta_b| — relative to the SOLUTION NORM.

    The right criterion for a linear solve, and the one that matters: elementwise
    `allclose(rtol=1e-9, atol=1e-12)` demands 1e-12 absolute accuracy on coefficients that
    are themselves ~1e-4, so it reports failure on solutions that are numerically perfect.
    Real 28-rep folds: this metric ~1e-10 (pass) while allclose said False."""
    denom = float(np.max(np.abs(b.beta))) or 1.0
    return float(np.max(np.abs(a.beta - b.beta)) / denom)


def federates_exactly(a: "ELMModel", b: "ELMModel", rtol: float = EXACT_RTOL) -> bool:
    return exactness_error(a, b) <= rtol


@dataclass(frozen=True)
class ELMModel:
    """A fitted ELM. `cond` is load-bearing: the exactness claim is conditional on it."""
    W: np.ndarray                 # (d, L) random, FROZEN — never trained
    b: np.ndarray                 # (L,)
    beta: np.ndarray              # (L, 2) closed-form readout
    mu: np.ndarray                # (d,) federated standardizer
    sd: np.ndarray                # (d,)
    lam: float
    cond: float                   # cond(A + lam*I) — the variable the exactness claim depends on
    n_rounds: int
    federated: bool
    n_hidden_used: int = 0        # after the L < n_train guard
    n_train: int = 0

    @property
    def exact_ok(self) -> bool:
        """Is this system well-conditioned enough for `fed == pooled` at rtol 1e-9?"""
        return bool(self.cond <= COND_EXACT_MAX)

    def _hidden(self, X: np.ndarray) -> np.ndarray:
        Xs = (np.asarray(X, float) - self.mu) / self.sd
        return 1.0 / (1.0 + np.exp(-(Xs @ self.W + self.b)))

    def scores(self, X: np.ndarray) -> np.ndarray:
        return self._hidden(X) @ self.beta

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """(n, 2) softmax-normalized, so it drops straight into the `proba(Fr)->(n,2)`
        contract every runner already consumes (`run_allengines_fed._proba`)."""
        S = self.scores(X)
        S = S - S.max(axis=1, keepdims=True)
        E = np.exp(S)
        return E / (E.sum(axis=1, keepdims=True) + 1e-12)


def _draw(d: int, n_hidden: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """Input weights are RANDOM and FROZEN — the defining trick of an ELM. Every client must
    draw the SAME W, so the seed is the only thing that needs broadcasting."""
    rng = np.random.default_rng(seed)
    return rng.normal(0.0, 1.0, size=(d, n_hidden)), rng.normal(0.0, 1.0, size=n_hidden)


def _moments(X: np.ndarray) -> Tuple[int, np.ndarray, np.ndarray]:
    """Sufficient statistics for a standardizer: (n, sum x, sum x^2). Exactly poolable."""
    Xa = np.asarray(X, float)
    return len(Xa), Xa.sum(axis=0), (Xa ** 2).sum(axis=0)


def _onehot(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y).astype(int)
    return np.column_stack([(y == 0).astype(float), (y == 1).astype(float)])


def fit_elm(F: np.ndarray, y: np.ndarray, tr: Dict[str, np.ndarray], clients: Sequence[str],
            *, n_hidden: int = DEFAULT_HIDDEN, lam: float = DEFAULT_LAM, seed: int = 0,
            federated: bool = True) -> Optional[ELMModel]:
    """Fit an ELM on the TRAINING clients only.

    federated=True  -> two exchanges, no raw rows leave a client:
                       (1) each client sends (n_c, sum x, sum x^2)  -> global standardizer
                       (2) each client sends (H_c'H_c, H_c'Y_c)     -> server sums, solves once
    federated=False -> the same arithmetic on the pooled rows (the reference).

    Both paths must yield identical beta up to float summation order — that IS the contract.
    """
    F = np.asarray(F, float)
    pool = np.concatenate([tr[c] for c in clients])
    if len(set(np.asarray(y)[pool].tolist())) < 2:
        return None
    d = F.shape[1]
    # GUARD (measured, not cosmetic): at L >= n_train, H is rank-deficient, cond(A+lam*I)
    # explodes, and `fed == pooled` dies -- L=n=200 gives cond 1.0e6 -> max|d| 1.1e-11, right
    # on the predicted cond*1e-17 law. An ELM with L >= n interpolates and is degenerate
    # anyway, so clamp to n/2 (-> full rank, cond ~1e4, exact) instead of silently shipping an
    # ill-conditioned solve. `n_hidden_used` records what actually ran.
    n_hidden = int(min(n_hidden, max(8, len(pool) // 2)))
    W, b = _draw(d, n_hidden, seed)

    # ---- round 1: standardizer from summed moments (identical either way) ----
    if federated:
        n_tot, s1, s2 = 0, np.zeros(d), np.zeros(d)
        for c in clients:
            nc, a1, a2 = _moments(F[tr[c]])
            n_tot += nc; s1 += a1; s2 += a2
    else:
        n_tot, s1, s2 = _moments(F[pool])
    mu = s1 / n_tot
    sd = np.sqrt(np.maximum(s2 / n_tot - mu ** 2, 0.0)) + 1e-9

    # ---- round 2: Gram sum ----
    Y = _onehot(y)
    A = np.zeros((n_hidden, n_hidden))
    B = np.zeros((n_hidden, Y.shape[1]))
    if federated:
        for c in clients:                                  # only (L,L) + (L,2) ever transmitted
            Hc = 1.0 / (1.0 + np.exp(-(((F[tr[c]] - mu) / sd) @ W + b)))
            A += Hc.T @ Hc
            B += Hc.T @ Y[tr[c]]
    else:
        H = 1.0 / (1.0 + np.exp(-(((F[pool] - mu) / sd) @ W + b)))
        A = H.T @ H
        B = H.T @ Y[pool]

    M = A + lam * np.eye(n_hidden)
    cond = float(np.linalg.cond(M))
    beta = np.linalg.solve(M, B)
    return ELMModel(W=W, b=b, beta=beta, mu=mu, sd=sd, lam=float(lam), cond=cond,
                    n_rounds=2 if federated else 1, federated=federated,
                    n_hidden_used=n_hidden, n_train=len(pool))


def fit_elm_proba(F, y, tr, clients, seed: int = 0, **kw):
    """Adapter to the `proba(Fr) -> (n,2)` shape `run_allengines_fed._proba` expects."""
    m = fit_elm(F, y, tr, clients, seed=seed, **kw)
    return None if m is None else (lambda Fr: m.predict_proba(np.asarray(Fr, float)))


# --------------------------------------------------------------------------- predictor kind
def elm_fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray,
                    *, n_hidden: int = DEFAULT_HIDDEN, lam: float = DEFAULT_LAM,
                    seed: int = 0) -> np.ndarray:
    """The `kind="predictor"` entrypoint: fit_predict(X_train, y_train, X_test) -> scores.

    The signature blocks y_test structurally. It does NOT block peeking at X_test, so this
    must also pass `BatchInvariantPrediction` — which it does BY CONSTRUCTION here: the
    standardizer and the readout are fit on X_train alone, so scoring one test row gives the
    same answer as scoring the whole batch. A transductive variant (standardising over
    vstack([X_train, X_test])) is what that gate is there to reject.
    """
    tr = {"c0": np.arange(len(X_train))}
    m = fit_elm(np.asarray(X_train, float), np.asarray(y_train), tr, ["c0"],
                n_hidden=n_hidden, lam=lam, seed=seed, federated=False)
    if m is None:
        return np.zeros(len(X_test))
    return m.predict_proba(np.asarray(X_test, float))[:, 1]
