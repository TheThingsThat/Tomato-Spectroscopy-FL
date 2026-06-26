"""Locked non-LLM baselines -- the bar the federated rule-prompt system must beat.

Two protocols, because they answer different questions:
  * StratifiedKFold (IID)        -> the saturated upper bound (~95% logistic).
  * Leave-one-tray-out (non-IID) -> THE headline metric: cross-client transfer.

Key hypothesis tested here: raw per-tray intensity does NOT transfer across trays
(LOTO collapses, esp. Tray1), but SCALE-INVARIANT engineered features should
transfer better -- directly motivating the feature/rule approach. We also fit a
shallow decision tree and print its rules to set the interpretable-rule bar.

Run:  python -m tomato_fl.baselines        (from the "Tomato Data FL" folder)
"""

from __future__ import annotations

import json
import os
from typing import Dict

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

from tomato_fl import data_spectra, features

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "00_eda")


def _iid_cv(est, X, y, k=5) -> Dict:
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=0)
    scores = cross_val_score(est, X, y, cv=skf, scoring="accuracy")
    est.fit(X, y)
    insample = accuracy_score(y, est.predict(X))
    return {"cv_mean": float(scores.mean()), "cv_std": float(scores.std()),
            "in_sample": float(insample), "gap": float(insample - scores.mean())}


def _loto(make_est, ds: data_spectra.SpectraDataset, X) -> Dict:
    """Leave-one-tray-out with a fresh estimator per fold (no leakage)."""
    per_tray, accs = {}, []
    for held, train, test in ds.leave_one_tray_out():
        est = make_est()
        est.fit(X[train], ds.y[train])
        acc = float(accuracy_score(ds.y[test], est.predict(X[test])))
        per_tray[held] = {"acc": acc, "n_test": int(len(test))}
        accs.append(acc)
    per_tray["MEAN"] = float(np.mean(accs))
    per_tray["STD"] = float(np.std(accs))
    per_tray["MIN"] = float(np.min(accs))
    return per_tray


def _fmt_loto(d: Dict) -> str:
    trays = [k for k in d if k.startswith("Tray")]
    body = "  ".join(f"{t}={d[t]['acc']:.3f}" for t in sorted(trays))
    return f"{body}   | MEAN={d['MEAN']:.3f} MIN={d['MIN']:.3f}"


def main() -> Dict:
    ds = data_spectra.load_dataset(clip_saturation=True)
    print(ds.summary())
    print("notes:", "; ".join(ds.notes))
    print()

    X_raw = ds.X
    F, fnames = features.compute_feature_matrix(ds.X, ds.wavelengths)
    si_cols = [i for i, n in enumerate(fnames) if n in features.SCALE_INVARIANT]
    F_si = F[:, si_cols]
    print(f"Engineered {F.shape[1]} features ({len(si_cols)} scale-invariant).\n")

    report = {"dataset": ds.summary(), "feature_names": fnames,
              "iid_cv": {}, "leave_one_tray_out": {}}

    def logreg():
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))

    def rf():
        return RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1)

    def pca_log():
        return make_pipeline(StandardScaler(), PCA(n_components=0.95, random_state=0),
                             LogisticRegression(max_iter=5000))

    def tree():
        return DecisionTreeClassifier(max_depth=3, random_state=0)

    configs = [
        ("logistic_raw",        logreg,  X_raw),
        ("randomforest_raw",    rf,      X_raw),
        ("pca95_logistic_raw",  pca_log, X_raw),
        ("logistic_features",   logreg,  F),
        ("logistic_features_scale_invariant", logreg, F_si),
        ("tree_d3_features",    tree,    F),
    ]

    print("=== IID StratifiedKFold (k=5) vs LEAVE-ONE-TRAY-OUT ===")
    print(f"{'model':38s} {'IID cv':>10s}  {'LOTO mean':>10s}  {'LOTO min':>9s}")
    for name, make, Xm in configs:
        iid = _iid_cv(make(), Xm, ds.y)
        loto = _loto(make, ds, Xm)
        report["iid_cv"][name] = iid
        report["leave_one_tray_out"][name] = loto
        print(f"{name:38s} {iid['cv_mean']:.3f}±{iid['cv_std']:.2f}  "
              f"{loto['MEAN']:>9.3f}  {loto['MIN']:>9.3f}")
    print()
    for name in ("logistic_raw", "logistic_features_scale_invariant"):
        print(f"  LOTO per-tray [{name}]: {_fmt_loto(report['leave_one_tray_out'][name])}")

    # interpretable-rule bar: print the depth-3 tree as readable rules
    t = tree().fit(F, ds.y)
    rules = export_text(t, feature_names=list(fnames))
    report["tree_rules"] = rules
    print("\n=== Interpretable bar: depth-3 decision tree on engineered features ===")
    print(rules)

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "baselines.json"), "w") as fh:
        json.dump(report, fh, indent=2)
    print(f"Wrote {os.path.join(OUT_DIR, 'baselines.json')}")
    return report


if __name__ == "__main__":
    main()
