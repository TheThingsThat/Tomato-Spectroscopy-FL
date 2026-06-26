"""Which compact, interpretable feature set carries the disease signal?

Compares raw spectra vs feature subsets (VIS-only, NIR-only, all) under IID and
leave-one-tray-out, and ranks individual features by single-feature AUC and by
mutual information. Goal: a small NIR-centric feature basis the RULES will use.
"""
import numpy as np
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from tomato_fl import data_spectra, features

ds = data_spectra.load_dataset(clip_saturation=True)
F, names = features.compute_feature_matrix(ds.X, ds.wavelengths)
y = ds.y
print(ds.summary(), "\n")

NIR = ["nir940_depth", "nir_ratio_930_860", "nir_ratio_950_800", "WBI",
       "nir_slope_900_1000", "water970_depth", "nir_plateau_norm",
       "Cl_rededge", "CTR2"]
VIS = [n for n in names if n not in NIR]


def cols(sel):
    return [names.index(n) for n in sel]


def evals(tag, X):
    skf = StratifiedKFold(5, shuffle=True, random_state=0)
    iid = cross_val_score(make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
                          X, y, cv=skf).mean()
    accs, per = [], {}
    for held, tr, te in ds.leave_one_tray_out():
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)).fit(X[tr], y[tr])
        a = accuracy_score(y[te], clf.predict(X[te]))
        per[held] = a
        accs.append(a)
    print(f"{tag:26s} IID={iid:.3f}  LOTO={np.mean(accs):.3f}  Tray1={per['Tray1']:.3f}  min={min(accs):.3f}")


evals("raw spectra (300)", ds.X)
evals(f"all features ({len(names)})", F)
evals(f"VIS features ({len(VIS)})", F[:, cols(VIS)])
evals(f"NIR features ({len(NIR)})", F[:, cols(NIR)])

# per-feature ranking
print("\nfeature                  AUC     MI")
auc = {n: roc_auc_score(y, F[:, i]) for i, n in enumerate(names)}
mi = mutual_info_classif(F, y, random_state=0)
mi = {n: mi[i] for i, n in enumerate(names)}
for n in sorted(names, key=lambda k: abs(auc[k] - 0.5), reverse=True):
    flag = "NIR" if n in NIR else "vis"
    print(f"  {n:22s} {abs(auc[n]-0.5)+0.5:.3f}  {mi[n]:.3f}  [{flag}]")

# best compact set: top-k by AUC
ranked = sorted(names, key=lambda k: abs(auc[k] - 0.5), reverse=True)
for k in (3, 5, 8):
    evals(f"top-{k} by AUC", F[:, cols(ranked[:k])])
print("\ntop-8 by AUC:", ranked[:8])
