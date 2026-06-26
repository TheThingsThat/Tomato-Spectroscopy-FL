"""Probe: which spectral PREPROCESSING transfers best across trays (LOTO)?

Headline metric is leave-one-tray-out (non-IID). Raw-intensity logistic collapses
on Tray1 because absolute brightness differs per tray. Standard chemometric fixes
normalize each spectrum individually BEFORE any cross-tray scaler:
  * SNV  (standard normal variate): (x - mean)/std per spectrum -> removes
          multiplicative+additive scatter / illumination scale.
  * 1st/2nd Savitzky-Golay derivative: removes baseline offset, sharpens shape.
  * SNV + derivative: combine.
We compare LOTO mean and the worst tray (Tray1) for each.
"""
import numpy as np
from scipy.signal import savgol_filter
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from tomato_fl import data_spectra


def snv(X):
    mu = X.mean(axis=1, keepdims=True)
    sd = X.std(axis=1, keepdims=True) + 1e-9
    return (X - mu) / sd


def sg(X, deriv, window=15, poly=2):
    return savgol_filter(X, window_length=window, polyorder=poly, deriv=deriv, axis=1)


def evals(name, X, ds):
    skf = StratifiedKFold(5, shuffle=True, random_state=0)
    iid = cross_val_score(make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
                          X, ds.y, cv=skf).mean()
    accs, per = [], {}
    for held, tr, te in ds.leave_one_tray_out():
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)).fit(X[tr], ds.y[tr])
        a = accuracy_score(ds.y[te], clf.predict(X[te]))
        per[held] = a
        accs.append(a)
    print(f"{name:28s} IID={iid:.3f}  LOTO_mean={np.mean(accs):.3f}  "
          f"Tray1={per['Tray1']:.3f}  min={min(accs):.3f}  "
          f"[{' '.join(f'{k}:{v:.2f}' for k,v in sorted(per.items()))}]")


ds = data_spectra.load_dataset(clip_saturation=True)
X = ds.X
print(ds.summary(), "\n")
evals("raw", X, ds)
evals("SNV", snv(X), ds)
evals("1st-deriv(SG)", sg(X, 1), ds)
evals("2nd-deriv(SG)", sg(X, 2), ds)
evals("SNV+1st-deriv", sg(snv(X), 1), ds)
evals("SNV+2nd-deriv", sg(snv(X), 2), ds)
