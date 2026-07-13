"""Auto-detected ANCHOR rules — the regime-AGNOSTIC, cross-tray-consistent layer
(CFGM's 'coarse' tier; really invariant-feature selection from domain generalization).

A feature is an ANCHOR iff its class-direction (sign of single-feature AUC-0.5) AGREES
across the training trays (our finding: PRI, nir_ratio_930_860 are consistent while
CTR2/NDRE/nir_plateau/red_trough invert on the inverted tray). Anchor rules are
single-threshold rules in the agreed direction, with the threshold reconciled by the
MEDIAN of per-tray thresholds (a scalar — privacy-safe) and grounded federated-style.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
from sklearn.metrics import roc_auc_score

from tomato_fl.federated_eval import fed_rule_stat
from tomato_fl.rules import Predicate, Rule, RuleSet


def per_tray_feature_auc(F_tray, y_tray, names, subset) -> Dict[str, float]:
    """Single-feature AUC (diseased=positive) per core feature, on ONE tray's data."""
    y = np.asarray(y_tray)
    if len(set(y.tolist())) < 2:
        return {f: 0.5 for f in subset}
    return {f: float(roc_auc_score(y, F_tray[:, names.index(f)])) for f in subset}


def consistent_features(dual_train: Dict[str, Tuple[np.ndarray, np.ndarray]], names,
                        subset, min_margin: float = 0.05, min_agree: int = None) -> List[str]:
    """Features whose AUC-sign agrees across >= min_agree training trays (each clearing
    the margin). `dual_train` = {tray: (F_full_rows, y)} for the DUAL-class training trays.

    Default min_agree = UNANIMOUS (all training trays). At our n=3-4 trays/fold this is
    the only setting that actually excludes an inverter: an anchor is meant to be safe to
    apply even on a novel tray, so a feature that flips on ANY training regime (Tray1's
    CTR2/NDRE/nir_plateau/red_trough) must NOT be an anchor. (all-but-one would tolerate
    exactly the one inverting tray and admit it — verified on the per-tray AUC table.)"""
    aucs = {t: per_tray_feature_auc(F, y, names, subset) for t, (F, y) in dual_train.items()}
    ntray = len(aucs)
    if min_agree is None:
        min_agree = ntray                           # default: unanimous (see docstring)
    keep = []
    for f in subset:
        signs = [np.sign(aucs[t][f] - 0.5) for t in aucs if abs(aucs[t][f] - 0.5) >= min_margin]
        if not signs:
            continue
        if max(sum(s > 0 for s in signs), sum(s < 0 for s in signs)) >= min_agree:
            keep.append(f)
    return keep


def build_anchor_ruleset(consistent: Sequence[str],
                         dual_train: Dict[str, Tuple[np.ndarray, np.ndarray]],
                         client_vals: Dict[str, Tuple[np.ndarray, np.ndarray]],
                         names, default_cls: int, min_support: int = 5,
                         min_precision: float = 0.5, min_lift: float = 0.05,
                         mode: str = "mean") -> RuleSet:
    """One grounded single-threshold rule per consistent feature, in the agreed
    direction, threshold = median of per-tray (class-median midpoint) thresholds."""
    rules: List[Rule] = []
    for f in consistent:
        col = names.index(f)
        thrs, dirs = [], []
        for _t, (F, y) in dual_train.items():
            x = F[:, col]
            if len(set(y.tolist())) < 2:
                continue
            md, mh = np.median(x[y == 1]), np.median(x[y == 0])
            thrs.append((md + mh) / 2.0)
            dirs.append(np.sign(md - mh))
        if not thrs:
            continue
        thr = float(np.median(thrs))
        # diseased-direction rule: dir>0 => high f indicates diseased; dir<0 => low f
        if np.sign(sum(dirs)) >= 0:
            rule = Rule((Predicate(f, ">", thr),), 1)
        else:
            rule = Rule((Predicate(f, "<=", thr),), 1)
        grounded, prec, _sup = fed_rule_stat(rule, client_vals, names, min_support,
                                             min_precision, min_lift, mode)
        if grounded:
            rules.append(rule)
    return RuleSet(rules, default_cls)
