"""Unsupervised, privacy-safe REGIME descriptors + matching — a domain-adaptation
layer for the insight loop.

A "regime" is a data distribution (here: a tray). Each tray gets a LABEL-FREE
descriptor of its OWN core-feature distribution: center (median), spread (MAD), and
the feature-feature CORRELATION structure (the part that captures Tray1's inverted
coupling). The descriptor is an aggregate statistic — privacy-safe (~K+K+K(K-1)/2
numbers, far less than the FedAvg baseline's per-band mean/var) and computable on an
UNLABELED tray, which is what makes cold-time regime matching possible.

Honest provenance: the conditional-store idea is inspired by AutoGuide; the regime
descriptor / nearest-match are standard domain-adaptation (distribution identification),
not a port of any one paper. (A label-free novelty gate was tried and removed — it can't
distinguish a concept-shifted tray from a normal one; see git history / phase-3 notes.)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Sequence, Tuple

import numpy as np


@dataclass
class RegimeDescriptor:
    center: np.ndarray            # (K,) median per core feature
    spread: np.ndarray            # (K,) MAD per core feature
    corr: np.ndarray              # (K(K-1)/2,) upper-tri of feature-feature correlation
    n: int
    feature_order: Tuple[str, ...]


def compute_regime_descriptor(Fc_rows, subset: Sequence[str], robust: bool = True
                              ) -> RegimeDescriptor:
    """Label-free descriptor from a tray's CORE-feature matrix (n_rows x K). No y."""
    X = np.asarray(Fc_rows, dtype=float)
    K = X.shape[1]
    if robust:
        center = np.median(X, axis=0)
        spread = np.median(np.abs(X - center), axis=0) * 1.4826   # MAD ~ std
    else:
        center = X.mean(axis=0)
        spread = X.std(axis=0)
    spread = np.where(spread > 1e-12, spread, 1e-9)
    if X.shape[0] >= 2:
        c = np.nan_to_num(np.corrcoef(X, rowvar=False), nan=0.0)
    else:
        c = np.eye(K)
    corr = c[np.triu_indices(K, k=1)]
    return RegimeDescriptor(center=center, spread=spread, corr=corr,
                            n=int(X.shape[0]), feature_order=tuple(subset))


def aggregate_descriptors(descs: Sequence[RegimeDescriptor]) -> RegimeDescriptor:
    """n-weighted aggregate of several tray descriptors (for a multi-tray regime)."""
    ns = np.array([d.n for d in descs], dtype=float)
    w = ns / ns.sum() if ns.sum() > 0 else np.ones(len(descs)) / len(descs)
    return RegimeDescriptor(
        center=np.average([d.center for d in descs], axis=0, weights=w),
        spread=np.average([d.spread for d in descs], axis=0, weights=w),
        corr=np.average([d.corr for d in descs], axis=0, weights=w),
        n=int(ns.sum()), feature_order=descs[0].feature_order)


def _safe_sd(M: np.ndarray) -> np.ndarray:
    sd = M.std(axis=0)
    return np.where(sd > 1e-12, sd, 1.0)


class RegimeMatcher:
    """Holds the normalization + per-regime packed vectors; assigns a cold tray to the
    NEAREST known regime. (No novelty gate: a label-free covariate descriptor can't tell
    a concept-shifted tray like Tray1 from a normal one — the live ablation showed the
    gate mis-fired on normal trays and discarded good branches, so cold transfer always
    routes to the nearest regime and adds the anchors.)"""

    def __init__(self, mu_c, sd_c, mu_s, sd_s, w_corr, regimes, regime_desc=None):
        self.mu_c, self.sd_c = mu_c, sd_c
        self.mu_s, self.sd_s = mu_s, sd_s
        self.w_corr = w_corr
        self.regimes: Dict[str, np.ndarray] = regimes     # regime_id -> packed vector
        self.regime_desc = regime_desc or {}

    def pack(self, d: RegimeDescriptor) -> np.ndarray:
        return np.concatenate([(d.center - self.mu_c) / self.sd_c,
                               (d.spread - self.mu_s) / self.sd_s,
                               self.w_corr * d.corr])

    def match(self, d: RegimeDescriptor) -> Tuple[str, float]:
        v = self.pack(d)
        best, bd = None, float("inf")
        for rid, rv in self.regimes.items():
            dist = float(np.linalg.norm(v - rv))
            if dist < bd:
                best, bd = rid, dist
        return best, bd


def fit_regimes(tray_descriptors: Dict[str, RegimeDescriptor], w_corr: float = 1.0,
                link_factor: float = 0.5) -> Tuple[Dict[str, str], RegimeMatcher]:
    """Per-tray regimes: each training tray is its own regime, MERGING only pairs whose
    packed distance is < link_factor * mean pairwise distance. Returns ({tray->regime_id},
    matcher) for nearest-regime cold routing."""
    trays = list(tray_descriptors.keys())
    descs = [tray_descriptors[t] for t in trays]
    C = np.array([d.center for d in descs])
    S = np.array([d.spread for d in descs])
    mu_c, sd_c, mu_s, sd_s = C.mean(0), _safe_sd(C), S.mean(0), _safe_sd(S)

    def pack(d):
        return np.concatenate([(d.center - mu_c) / sd_c, (d.spread - mu_s) / sd_s, w_corr * d.corr])

    packed = {t: pack(tray_descriptors[t]) for t in trays}
    n = len(trays)

    if n >= 2:
        dists = sorted((float(np.linalg.norm(packed[trays[i]] - packed[trays[j]])), i, j)
                       for i in range(n) for j in range(i + 1, n))
        mean_pw = float(np.mean([d for d, _, _ in dists]))
        parent = {t: t for t in trays}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for dist, i, j in dists:
            if dist < link_factor * mean_pw:
                parent[find(trays[i])] = find(trays[j])
        roots, assignment = {}, {}
        for t in trays:
            r = find(t)
            roots.setdefault(r, f"R{len(roots)}")
            assignment[t] = roots[r]
    else:
        assignment = {trays[0]: "R0"}

    members: Dict[str, list] = {}
    for t, r in assignment.items():
        members.setdefault(r, []).append(t)
    regime_desc = {r: aggregate_descriptors([tray_descriptors[t] for t in ms])
                   for r, ms in members.items()}
    regime_packed = {r: pack(d) for r, d in regime_desc.items()}
    matcher = RegimeMatcher(mu_c, sd_c, mu_s, sd_s, w_corr, regime_packed, regime_desc)
    return assignment, matcher
