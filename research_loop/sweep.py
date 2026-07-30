"""Reusable downstream-classifier sweep over feature representations, under the FROZEN protocol
(md Step 1). One engine, both tasks; every cell reports accuracy AND AUC so tomato (primary=acc)
and milk (primary=AUC) use the same harness. 0-API: feature sets here are classical or
DSL-grammar-enumerable (the representations an LLM feature-generator emits), so this measures the
representational CEILING with the best head before spending any API.

cold-LOTO: leave-one-client-out over dual-class clients (tomato trays {1,3,4,5}; milk weeks).
in-fed:    per-client stratified 70/30. Multi-seed (stochastic heads + in-fed split).

Run: PYTHONPATH=. .venv-nvflare/Scripts/python.exe research_loop/sweep.py <tomato|milk> [featureset,...]
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from tomato_fl import pairwise_features as pw
from tomato_fl.paths import MILK_CSV


# --------------------------------------------------------------------------- data
def load_task(task):
    if task == "milk":
        from tomato_fl.domain import MilkNIRDomain
        dom = MilkNIRDomain(MILK_CSV, group="SET", target="SCC", scc_thresh=200.0, feature_mode="named")
        X, y, g, meta = dom.load()
        primary = "auc"
    else:
        from tomato_fl.domain import TomatoSpectraDomain
        dom = TomatoSpectraDomain(clip_saturation=False)
        X, y, g, meta = dom.load()
        primary = "acc"
    X = np.asarray(X, float); y = np.asarray(y).astype(int); g = np.asarray(g)
    wl = np.asarray(meta["wavelengths"], float)
    return X, y, g, wl, primary


def _band(X, wl, nm):
    return X[:, int(np.argmin(np.abs(wl - nm)))]


def known_features(task, X, wl):
    if task == "milk":
        from tomato_fl import milk_features as mf
        F, n = mf.compute_milk_feature_matrix(X, wl, list(mf.MILK_FEATURES))
        return F, n
    from tomato_fl import features as feat
    return feat.compute_feature_matrix(X, wl)


def dsl_bank(task, X, wl, pw_step=40.0, n_tile=24):
    """A RICH bank of DSL-grammar (row-independent, LLM-emittable) features: known indices +
    enumerated pairwise ratios/NDs + curvatures + continuum-depths tiling the spectrum. This is
    the strongest representation the typed feature-generation grammar can produce."""
    parts, names = [], []
    Fk, kn = known_features(task, X, wl)
    parts.append(Fk); names += ["known:" + n for n in kn]
    specs, _ = pw.enumerate_pairwise(wl, step=pw_step)
    M, mn = pw.materialize(specs, X, wl)
    parts.append(M); names += ["pw:" + n for n in mn]
    lo, hi = float(wl.min()), float(wl.max())
    centers = np.linspace(lo + 45, hi - 45, n_tile)
    cur, dep = [], []
    for c in centers:
        cur.append(_band(X, wl, c - 30) - 2 * _band(X, wl, c) + _band(X, wl, c + 30))
        rc, rl, rh = _band(X, wl, c), _band(X, wl, c - 40), _band(X, wl, c + 40)
        cont = rl + 0.5 * (rh - rl)
        dep.append(1.0 - rc / (cont + 1e-9))
    parts.append(np.column_stack(cur)); names += ["curv@%d" % int(c) for c in centers]
    parts.append(np.column_stack(dep)); names += ["depth@%d" % int(c) for c in centers]
    F = np.nan_to_num(np.column_stack(parts), nan=0.0, posinf=0.0, neginf=0.0)
    return F, names


def bspline_features(X, wl):
    from tomato_fl.bspline_features import compute_bspline_matrix
    F, n = compute_bspline_matrix(X, wl, n_basis=10, spectrum_norm="mean")
    return F, n


def smooth_bank(task, X, wl, n_win=16, hw=25.0, norm=True):
    """A SMOOTH-SHAPE representation the feature grammar could be extended to emit: mean-normalized
    (shape) local window-means tiling the spectrum + their slopes. Row-independent. Tests whether a
    coarse smooth basis (vs B-spline's least-squares fit) transfers as well."""
    Xn = X / (X.mean(axis=1, keepdims=True) + 1e-9) if norm else X
    lo, hi = float(wl.min()), float(wl.max())
    centers = np.linspace(lo + hw, hi - hw, n_win)
    means, names = [], []
    for c in centers:
        m = (wl >= c - hw) & (wl <= c + hw)
        means.append(Xn[:, m].mean(axis=1)); names.append("m@%d" % int(c))
    Wm = np.column_stack(means)
    slopes = np.diff(Wm, axis=1)
    F = np.nan_to_num(np.column_stack([Wm, slopes]), nan=0.0, posinf=0.0, neginf=0.0)
    return F, names + ["sl%d" % i for i in range(slopes.shape[1])]


def gsmooth_bank(task, X, wl, n_win=20, sigma=None):
    """Mean-normalized GAUSSIAN-window projections (exp_009: transfer-robust smooth rep for tomato)."""
    Xn = X / (X.mean(axis=1, keepdims=True) + 1e-9)
    lo, hi = float(wl.min()), float(wl.max())
    centers = np.linspace(lo + 40, hi - 40, n_win)
    sig = sigma if sigma else float(centers[1] - centers[0])
    cols, names = [], []
    for c in centers:
        w = np.exp(-0.5 * ((wl - c) / sig) ** 2); w = w / (w.sum() + 1e-12)
        cols.append(Xn @ w); names.append("g@%d" % int(c))
    F = np.nan_to_num(np.column_stack(cols), nan=0.0, posinf=0.0, neginf=0.0)
    return F, names


def wavelet_bank(task, X, wl, levels=5):
    """Haar DWT multiscale coefficients (mean-normalized): approximation = smooth shape (tomato-friendly),
    details = local structure (milk-friendly). A single multi-resolution rep for both."""
    Xn = X / (X.mean(axis=1, keepdims=True) + 1e-9)
    a = Xn.copy(); cols, names = [], []
    for lvl in range(levels):
        if a.shape[1] < 2:
            break
        n = a.shape[1] // 2
        approx = (a[:, 0:2 * n:2] + a[:, 1:2 * n:2]) / 2.0
        detail = (a[:, 0:2 * n:2] - a[:, 1:2 * n:2]) / 2.0
        cols.append(detail); names += ["d%d_%d" % (lvl, i) for i in range(detail.shape[1])]
        a = approx
    cols.append(a); names += ["a_%d" % i for i in range(a.shape[1])]
    F = np.nan_to_num(np.column_stack(cols), nan=0.0, posinf=0.0, neginf=0.0)
    return F, names


# ------------------------------------------------- standard chemometric preprocessing (B1)
#
# EVERY function below is ROW-INDEPENDENT: the output for row i is a function of X[i] alone. That
# is the invariant that makes `_base_set`'s featurize-all-then-split protocol leakage-clean
# (docs/05). MSC and PCA are deliberately NOT here -- both fit state (a reference spectrum, a
# basis) and must be fitted per fold on training rows only; see `fitted_reps` in the benchmark.
# If you add a rep here, prove it is row-independent first -- tests/test_reps.py checks it.

def snv_bank(task, X, wl):
    """Standard Normal Variate: per-spectrum centre and scale.

    The workhorse NIR scatter correction. Removes multiplicative path-length and additive
    baseline effects one spectrum at a time, which is exactly why it is row-independent.
    """
    mu = X.mean(axis=1, keepdims=True)
    sd = X.std(axis=1, keepdims=True) + 1e-9
    F = np.nan_to_num((X - mu) / sd, nan=0.0, posinf=0.0, neginf=0.0)
    return F, ["snv%d" % i for i in range(F.shape[1])]


def savgol_bank(task, X, wl, deriv=1, window=11, poly=3):
    """Savitzky-Golay smoothed derivative along the wavelength axis.

    1st derivative removes additive baseline, 2nd removes a linear baseline -- the standard
    alternative to SNV/MSC in NIR chemometrics. Applied per row, so row-independent.
    """
    from scipy.signal import savgol_filter
    w = int(window)
    if w % 2 == 0:
        w += 1
    w = max(poly + 2 + (poly % 2), min(w, X.shape[1] - (1 - X.shape[1] % 2)))
    F = savgol_filter(X, window_length=w, polyorder=min(poly, w - 1), deriv=deriv, axis=1)
    F = np.nan_to_num(F, nan=0.0, posinf=0.0, neginf=0.0)
    return F, ["sg%d_%d" % (deriv, i) for i in range(F.shape[1])]


def contrem_bank(task, X, wl):
    """Continuum removal: divide each spectrum by its own upper convex hull.

    Isolates absorption-feature DEPTH from overall brightness. The hull is computed per spectrum,
    so this is row-independent.
    """
    n, m = X.shape
    out = np.empty_like(X, dtype=float)
    for r in range(n):
        y = X[r].astype(float)
        # upper convex hull over (wl, y) by a monotone-chain scan
        hull = []
        for i in range(m):
            while len(hull) >= 2:
                (x1, y1), (x2, y2) = hull[-2], hull[-1]
                # drop the middle point if it lies below the chord -- keeps the UPPER hull
                if (y2 - y1) * (wl[i] - x1) <= (y[i] - y1) * (x2 - x1):
                    hull.pop()
                else:
                    break
            hull.append((float(wl[i]), float(y[i])))
        hx = np.array([p[0] for p in hull]); hy = np.array([p[1] for p in hull])
        cont = np.interp(wl, hx, hy)
        out[r] = y / (cont + 1e-9)
    F = np.nan_to_num(out, nan=1.0, posinf=1.0, neginf=1.0)
    return F, ["cr%d" % i for i in range(F.shape[1])]


def pairwise_brute_bank(task, X, wl, step=18.0):
    """Brute-force enumeration of 2-band ratios and normalized differences.

    The `Br_brute` arm of R41/R43, where dumb enumeration BEAT the LLM's composites on 3/4 trays.
    It belongs in the panel as the control the LLM must clear. Band math is per-row.
    """
    specs, _ = pw.enumerate_pairwise(wl, step=step)
    F, names = pw.materialize(specs, X, wl)
    return np.nan_to_num(F, nan=0.0, posinf=0.0, neginf=0.0), names


_BASE_SETS = {
    "raw": lambda t, X, wl: (X, ["b%d" % i for i in range(X.shape[1])]),
    "wavelet": wavelet_bank,
    "bspline": lambda t, X, wl: bspline_features(X, wl),
    "known": known_features,
    "dsl_bank": dsl_bank,
    "smooth": smooth_bank,
    "gsmooth": gsmooth_bank,
    # --- B1 additions: standard chemometric baselines ---
    "snv": snv_bank,
    "sg1": lambda t, X, wl: savgol_bank(t, X, wl, deriv=1),
    "sg2": lambda t, X, wl: savgol_bank(t, X, wl, deriv=2),
    "contrem": contrem_bank,
    "pairwise_brute": pairwise_brute_bank,
}


def _base_set(task, X, wl, w):
    if w not in _BASE_SETS:
        raise ValueError("unknown feature set %r; known: %s" % (w, sorted(_BASE_SETS)))
    return _BASE_SETS[w](task, X, wl)


def feature_sets(task, X, wl, which):
    """Supports '+' to concatenate base sets, e.g. 'bspline+dsl_bank' (does the LLM band-math ADD
    to the smooth winner?)."""
    cache, out = {}, {}
    def get(p):
        if p not in cache:
            cache[p] = _base_set(task, X, wl, p)
        return cache[p]
    for w in which:
        if "+" in w:
            parts = [get(p) for p in w.split("+")]
            out[w] = (np.column_stack([f for f, _ in parts]),
                      [nm for _, ns in parts for nm in ns])
        else:
            out[w] = get(w)
    return out


# --------------------------------------------------------------------------- classifiers
def make_classifiers(seed):
    return {
        "logistic_l2": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "logistic_l1": make_pipeline(StandardScaler(),
                                     LogisticRegression(penalty="l1", solver="liblinear", C=0.5, max_iter=2000)),
        "svm_linear": make_pipeline(StandardScaler(), SVC(kernel="linear")),
        "svm_rbf": make_pipeline(StandardScaler(), SVC(kernel="rbf", gamma="scale")),
        "rf": RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=-1),
        "hgb": HistGradientBoostingClassifier(random_state=seed),
        "knn": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7)),
        "plsda": PLSRegression(n_components=8),
    }


def _fit_score(clf, name, Ftr, ytr, Fte):
    """Return (pred[int], score[float]) — score is P(y=1)-like for AUC."""
    if name == "plsda":
        clf.fit(Ftr, ytr.astype(float))
        s = clf.predict(Fte).ravel()
        return (s > 0.5).astype(int), s
    clf.fit(Ftr, ytr)
    pred = clf.predict(Fte)
    if hasattr(clf, "predict_proba"):
        s = clf.predict_proba(Fte)[:, 1]
    elif hasattr(clf, "decision_function"):
        s = clf.decision_function(Fte)
    else:
        s = pred.astype(float)
    return pred.astype(int), s


def _metrics(y_te, pred, score):
    acc = accuracy_score(y_te, pred)
    auc = roc_auc_score(y_te, score) if len(np.unique(y_te)) == 2 else float("nan")
    return acc, auc


# --------------------------------------------------------------------------- protocols
def dual_groups(y, g):
    return [c for c in np.unique(g) if len(np.unique(y[g == c])) == 2]


def cold_loto(F, y, g, name, seed):
    accs, aucs = [], []
    for h in dual_groups(y, g):
        tr, te = g != h, g == h
        pred, sc = _fit_score(make_classifiers(seed)[name], name, F[tr], y[tr], F[te])
        a, u = _metrics(y[te], pred, sc)
        accs.append(a); aucs.append(u)
    return float(np.mean(accs)), float(np.nanmean(aucs))


def infed(F, y, g, name, seed, tf=0.3):
    rng = np.random.default_rng(seed); te = np.zeros(len(y), bool)
    for c in np.unique(g):
        for cls in (0, 1):
            idx = np.where((g == c) & (y == cls))[0]
            if len(idx):
                te[rng.choice(idx, max(1, int(round(tf * len(idx)))), replace=False)] = True
    tr = ~te
    pred, sc = _fit_score(make_classifiers(seed)[name], name, F[tr], y[tr], F[te])
    return _metrics(y[te], pred, sc)


# --------------------------------------------------------------------------- driver
def run(task, which_fs, seeds=(0, 1, 2), out_dir=None):
    X, y, g, wl, primary = load_task(task)
    fs = feature_sets(task, X, wl, which_fs)
    clfs = list(make_classifiers(0).keys())
    rows = []
    for fname, (F, _n) in fs.items():
        for cname in clfs:
            cold = np.array([cold_loto(F, y, g, cname, s) for s in seeds])   # (seeds, 2)[acc,auc]
            inf = np.array([infed(F, y, g, cname, s) for s in seeds])
            rows.append({"feature_set": fname, "n_features": F.shape[1], "classifier": cname,
                         "cold_acc": round(float(cold[:, 0].mean()), 4), "cold_acc_std": round(float(cold[:, 0].std()), 4),
                         "cold_auc": round(float(cold[:, 1].mean()), 4), "cold_auc_std": round(float(cold[:, 1].std()), 4),
                         "infed_acc": round(float(inf[:, 0].mean()), 4), "infed_auc": round(float(inf[:, 1].mean()), 4)})
    pkey = "cold_acc" if primary == "acc" else "cold_auc"
    rows.sort(key=lambda r: -r[pkey])
    summary = {"task": task, "primary": primary, "seeds": list(seeds), "n_samples": int(len(y)),
               "feature_sets": {k: v[0].shape[1] for k, v in fs.items()}, "rows": rows}
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "metrics.json"), "w") as f:
            json.dump(summary, f, indent=2)

    print("=== SWEEP %s (primary=%s cold; %d seeds) ===" % (task, primary, len(seeds)))
    print("%-9s %-13s %5s  cold_acc      cold_auc      infed_acc infed_auc" % ("featset", "classifier", "nfeat"))
    for r in rows:
        print("%-9s %-13s %5d  %.3f±%.3f  %.3f±%.3f  %.3f    %.3f" % (
            r["feature_set"], r["classifier"], r["n_features"], r["cold_acc"], r["cold_acc_std"],
            r["cold_auc"], r["cold_auc_std"], r["infed_acc"], r["infed_auc"]))
    return summary


if __name__ == "__main__":
    task = sys.argv[1] if len(sys.argv) > 1 else "tomato"
    which = sys.argv[2].split(",") if len(sys.argv) > 2 else ["raw", "bspline", "known", "dsl_bank"]
    od = os.path.join(os.path.dirname(__file__), "experiments", "exp_001_classifier_sweep_%s" % task)
    run(task, which, out_dir=od)
