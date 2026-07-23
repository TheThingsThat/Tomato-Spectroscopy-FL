"""Milk mastitis (SCC>200) classification baseline — establish the signal ceiling before running
feature discovery. Mastitis is IMBALANCED (20% pos) and (per R32/R34/R36 + the Phase-7 prereg) a
near-NULL NIR task: somatic cell count has no molecular absorption band, so ~0.65 AUC is the wall.
So we report AUC (not accuracy), leave-one-WEEK-out (the milk cold-transfer protocol) + in-fed.

Arms (head fixed = standardised L2 logistic): raw (256 bands) / bspline (10) / known milk NIR
features (the 15 fat/protein/lactose/water/mastitis literature features).

Run: PYTHONPATH=. .venv-nvflare/Scripts/python.exe scripts/run_milk_mastitis.py
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from tomato_fl.bspline_features import compute_bspline_matrix
from tomato_fl.domain import MilkNIRDomain

CSV = r"C:/Users/ziyou.tian/Desktop/Milk Near Infared Data/data_table.csv"


def logistic_auc(Ftr, ytr, Fte, yte):
    if Ftr.shape[1] == 0 or len(np.unique(ytr)) < 2 or len(np.unique(yte)) < 2:
        return None
    sc = StandardScaler().fit(Ftr)
    clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(sc.transform(Ftr), ytr)
    return float(roc_auc_score(yte, clf.predict_proba(sc.transform(Fte))[:, 1]))


def infed_masks(y, groups, seed=0, test_frac=0.3):
    rng = np.random.default_rng(seed)
    test = np.zeros(len(y), dtype=bool)
    for g in np.unique(groups):
        for c in (0, 1):
            idx = np.where((groups == g) & (y == c))[0]
            if len(idx) == 0:
                continue
            k = max(1, int(round(test_frac * len(idx))))
            test[rng.choice(idx, size=min(k, len(idx)), replace=False)] = True
    return ~test, test


def main(seed=0):
    dom = MilkNIRDomain(CSV, group="SET", target="SCC", scc_thresh=200.0, feature_mode="named")
    X, y, groups, meta = dom.load()
    X = np.asarray(X, dtype=float); y = np.asarray(y).astype(int); groups = np.asarray(groups)
    wl = np.asarray(meta["wavelengths"], dtype=float)
    Fk, knames = dom.compute_features(X, meta)                      # 15 milk NIR features
    Fb, _ = compute_bspline_matrix(X, wl, n_basis=10, spectrum_norm="mean")
    reps = {"raw": X, "bspline": Fb, "known_milk(%d)" % Fk.shape[1]: Fk}
    weeks = sorted(np.unique(groups).tolist())

    print("=== Milk mastitis (SCC>200) classification — AUC, head fixed (L2 logistic) ===")
    print("task caveat: NIR has NO band for somatic cells -> ~0.65 AUC is the documented ceiling")
    print("n=%d, %.0f%% mastitis, %d weeks; leave-one-WEEK-out + in-fed\n" % (
        len(y), 100 * y.mean(), len(weeks)))
    tr, te = infed_masks(y, groups, seed=seed)
    print("representation        in-fed AUC   cold (leave-one-week-out) mean AUC")
    out = {}
    for name, F in reps.items():
        infed = logistic_auc(F[tr], y[tr], F[te], y[te])
        cold = [logistic_auc(F[groups != w], y[groups != w], F[groups == w], y[groups == w])
                for w in weeks]
        cold = [c for c in cold if c is not None]
        cm = float(np.mean(cold))
        out[name] = {"in_fed": round(infed, 3), "cold_mean": round(cm, 3)}
        print("  %-20s  %-11s  %.3f" % (name, round(infed, 3), cm))
    return out


if __name__ == "__main__":
    main()
