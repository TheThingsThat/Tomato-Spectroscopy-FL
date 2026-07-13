"""B-spline representation study: does the lab-standard functional rep change our numbers?

Compares feature REPRESENTATIONS head-to-head on the non-LLM baselines (the exact
comparison the prior lab paper ran), under BOTH protocols:
  * COLD  leave-one-tray-out (headline cross-client transfer), deterministic.
  * IN-FED per-tray 70/30 splits, FedAvg on the full 70% train, multiseed.

Protocol anchors (raw rep, so results are comparable to prior runs):
  * COLD FedAvg raw MEAN=0.735. NOTE: FedAvg standardizes over DUAL-class training trays
    only (as run_conformal does), so this is ~0.003 below evaluation.fedavg_logistic_cold_transfer
    (0.738), which additionally folds single-class Tray2 into gmean/gstd. Every representation
    here uses the identical convention, so cross-representation comparison is exact.
  * IN-FED FedAvg raw MEAN=0.836 == the Arnab in-fed protocol (train on the full 70%). This is
    NOT run_conformal's in-fed FedAvg (~0.80): run_conformal carves a conformal calibration fold
    out of the 70%, training FedAvg on only ~49%. No calibration layer here, so we use all 70%.

Representations: raw 300-band spectrum | 23 named indices | 8 core indices |
B-spline(10) coefficients {spectrum_norm = mean (scale-invariant) and none (paper-literal)}
| B-spline(13). Models: FedAvg-logistic (realizable, privacy-respecting), pooled-logistic
(centralized CEILING, not realizable), depth-3 tree (interpretable bar).

Question answered: (a) does B-spline(10) lift the NORMAL trays toward the paper's
held-out 0.87-0.93, (b) does the concept-inverted Tray1 still collapse (expected: yes,
representation-invariant). Touches no locked runner/JSON. Output -> 00_eda/bspline_compare.json

Usage:  python scripts/run_bspline.py --seeds 3
"""
import argparse
import json
import os
import tempfile

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from tomato_fl import bspline_features, data_spectra, features


# --- FedAvg-logistic helpers, copied verbatim from scripts/run_conformal.py so the
#     numbers are byte-comparable to conformal_full.json (no shared-module refactor). ---
class _FedLogit:
    def __init__(self, gmean, gstd, gcoef, gint):
        self.gmean, self.gstd, self.gcoef, self.gint = gmean, gstd, gcoef, gint

    def _z(self, X):
        return ((X - self.gmean) / self.gstd) @ self.gcoef + self.gint

    def predict(self, X):
        return (self._z(X) > 0).astype(int)


def fit_fedavg_logit(X, y, fit_idx, groups, C=1.0):
    cnt = np.array([len(fit_idx[t]) for t in groups], float)
    means = np.array([X[fit_idx[t]].mean(0) for t in groups])
    vars_ = np.array([X[fit_idx[t]].var(0) for t in groups])
    gmean = np.average(means, 0, weights=cnt)
    gstd = np.sqrt(np.average(vars_, 0, weights=cnt) +
                   np.average((means - gmean) ** 2, 0, weights=cnt)) + 1e-9
    coefs, ints, wts = [], [], []
    for t in groups:
        lr = LogisticRegression(C=C, max_iter=5000).fit((X[fit_idx[t]] - gmean) / gstd, y[fit_idx[t]])
        coefs.append(lr.coef_[0]); ints.append(lr.intercept_[0]); wts.append(len(fit_idx[t]))
    gc = np.average(coefs, 0, weights=np.array(wts, float))
    gi = float(np.average(ints, weights=np.array(wts, float)))
    return _FedLogit(gmean, gstd, gc, gi)


def _sss(idx, y, test_size, rs):
    a, b = next(StratifiedShuffleSplit(1, test_size=test_size, random_state=rs).split(idx, y[idx]))
    return idx[a], idx[b]


def atomic_write(path, obj):
    d = os.path.dirname(path) or "."
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=d, suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def _pooled_logit():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))


def _tree():
    return DecisionTreeClassifier(max_depth=3, random_state=0)


def _summ(per_tray, dual):
    """Attach MEAN, NORMAL_MEAN (non-Tray1), and Tray1 to a per-tray acc dict."""
    accs = [per_tray[t] for t in dual]
    normal = [per_tray[t] for t in dual if t != "Tray1"]
    per_tray["MEAN"] = round(float(np.mean(accs)), 4)
    per_tray["NORMAL_MEAN"] = round(float(np.mean(normal)), 4) if normal else None
    per_tray["Tray1"] = per_tray.get("Tray1")
    return per_tray


def cold_eval(M, y, cidx, dual, all_groups):
    """Deterministic leave-one-tray-out for the 3 models on matrix M."""
    out = {"fedavg_logit": {}, "pooled_logit": {}, "tree_d3": {}}
    for held in dual:
        train_groups = [g for g in all_groups if g != held]
        tr = np.concatenate([cidx[g] for g in train_groups])
        te = cidx[held]
        # realizable FedAvg over the (dual-class) training trays
        fed_groups = [g for g in train_groups if len(set(y[cidx[g]].tolist())) == 2]
        fl = fit_fedavg_logit(M, y, {g: cidx[g] for g in fed_groups}, fed_groups)
        out["fedavg_logit"][held] = round(float((fl.predict(M[te]) == y[te]).mean()), 4)
        out["pooled_logit"][held] = round(float((_pooled_logit().fit(M[tr], y[tr]).predict(M[te]) == y[te]).mean()), 4)
        out["tree_d3"][held] = round(float((_tree().fit(M[tr], y[tr]).predict(M[te]) == y[te]).mean()), 4)
    return {m: _summ(d, dual) for m, d in out.items()}


def infed_eval(M, y, cidx, dual, seeds):
    """Per-tray 70/30 split; FedAvg trained on the FULL 70% of every tray (no calibration
    fold reserved, unlike run_conformal). Averaged over `seeds`. Matches the Arnab in-fed
    anchor (raw MEAN=0.836), not run_conformal's calibration-reduced in-fed FedAvg (~0.80)."""
    acc = {m: {t: [] for t in dual} for m in ("fedavg_logit", "pooled_logit", "tree_d3")}
    for seed in range(seeds):
        tr_i, te_i = {}, {}
        for t in dual:
            tr_i[t], te_i[t] = _sss(cidx[t], y, 0.3, seed)
        tr_pool = np.concatenate([tr_i[t] for t in dual])
        fl = fit_fedavg_logit(M, y, tr_i, dual)
        plog = _pooled_logit().fit(M[tr_pool], y[tr_pool])
        tr = _tree().fit(M[tr_pool], y[tr_pool])
        for t in dual:
            te = te_i[t]
            acc["fedavg_logit"][t].append(float((fl.predict(M[te]) == y[te]).mean()))
            acc["pooled_logit"][t].append(float((plog.predict(M[te]) == y[te]).mean()))
            acc["tree_d3"][t].append(float((tr.predict(M[te]) == y[te]).mean()))
    out = {}
    for m, td in acc.items():
        per = {t: round(float(np.mean(v)), 4) for t, v in td.items()}
        per_sd = {t: round(float(np.std(v)), 4) for t, v in td.items()}
        s = _summ(dict(per), dual)
        s["_sd"] = per_sd
        out[m] = s
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3, help="in-fed split seeds (cold is deterministic)")
    ap.add_argument("--n-basis", type=int, nargs="+", default=[10, 13])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = args.out or os.path.join(os.path.dirname(os.path.dirname(__file__)), "00_eda", "bspline_compare.json")

    ds = data_spectra.load_dataset(clip_saturation=True)
    X, wl, y, trays = ds.X, ds.wavelengths, ds.y, ds.trays
    F, fnames = features.compute_feature_matrix(X, wl)
    core_ci = [fnames.index(n) for n in features.CORE_FEATURES]
    Fc = F[:, core_ci]

    reps = {"raw": X, "indices23": F, "core8": Fc}
    recon = {}
    for nb in args.n_basis:
        for norm in ("mean", "none"):
            Cn, _ = bspline_features.compute_bspline_matrix(X, wl, n_basis=nb, spectrum_norm=norm)
            reps[f"bspline{nb}_{norm}"] = Cn
            recon[f"bspline{nb}_{norm}"] = round(
                bspline_features.reconstruction_error(X, wl, n_basis=nb, spectrum_norm=norm), 4)

    cidx = {g: np.where(trays == g)[0] for g in sorted(set(trays.tolist()))}
    dual = [t for t in sorted(cidx) if len(set(y[cidx[t]].tolist())) == 2]
    all_groups = sorted(cidx)

    state = {"config": {"seeds": args.seeds, "n_basis": args.n_basis,
                        "trays": dual, "n_samples": int(len(y)), "n_bands": int(X.shape[1])},
             "reconstruction_err": recon, "cold": {}, "infed": {}}

    print(f"dataset: {len(y)} spectra, {X.shape[1]} bands, trays={dual}")
    print("reconstruction rel-err:", recon, "\n")
    for rep, M in reps.items():
        state["cold"][rep] = cold_eval(M, y, cidx, dual, all_groups)
        state["infed"][rep] = infed_eval(M, y, cidx, dual, args.seeds)
        atomic_write(out, state)
        c = state["cold"][rep]["fedavg_logit"]; i = state["infed"][rep]["fedavg_logit"]
        print(f"{rep:16s} FedAvg  COLD mean={c['MEAN']:.3f} (norm={c['NORMAL_MEAN']:.3f} T1={c['Tray1']:.3f})  "
              f"INFED mean={i['MEAN']:.3f} (norm={i['NORMAL_MEAN']:.3f} T1={i['Tray1']:.3f})")

    # tidy comparison tables
    for proto in ("cold", "infed"):
        print(f"\n===== {proto.upper()}  FedAvg-logistic per representation (target: normal~0.90) =====")
        print(f"{'representation':16s} | {'Tray1':>6s} {'Tray3':>6s} {'Tray4':>6s} {'Tray5':>6s} | {'MEAN':>6s} {'NORMAL':>6s}")
        for rep in reps:
            d = state[proto][rep]["fedavg_logit"]
            print(f"{rep:16s} | " + " ".join(f"{d[t]:>6.3f}" for t in dual) +
                  f" | {d['MEAN']:>6.3f} {d['NORMAL_MEAN']:>6.3f}")
    print("\nwrote", out)


if __name__ == "__main__":
    main()
