"""E1 — feature-count floor/ceiling: does the in-fed 'more features help' monotonicity REVERSE under
cold transfer? 0-API.

Rank the full index bank by single-feature |AUC-0.5| on the training data (what a naive practitioner
does), take the top-k, fit a federated logistic, and sweep k. In-fed uses the random partition
(per-client 70/30, test_size=0.3); cold uses leave-one-tray-out. Known: more features help in-fed (R45/R49). Novel
question: under cold transfer to the concept-inverted Tray1, does adding features HURT — because each
extra feature lets the model fit the training P(y|x) that is inverted on Tray1 — so accuracy PEAKS at
a small k (a 'less is more under shift' crossing)?

    python scripts/run_featcount.py
Output: 00_eda/featcount.json
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from sklearn.metrics import roc_auc_score

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.dirname(_HERE))
from run_milk import fit_logistic                               # noqa: E402
from run_showwork_eval import _sss                              # noqa: E402

from tomato_fl import features                                  # noqa: E402
from tomato_fl.domain import RandomPartitionDomain, TomatoSpectraDomain   # noqa: E402
from tomato_fl.evaluation import confusion_metrics             # noqa: E402

KS = [1, 2, 4, 8, 16]


def _acc(pred, yt):
    return confusion_metrics(np.asarray(pred), np.asarray(yt))["accuracy"]


def _rank_by_auc(F, y, idx):
    """Feature-column order by descending single-feature |AUC-0.5| on rows `idx`."""
    yv = y[idx]
    if len(set(yv.tolist())) < 2:
        return list(range(F.shape[1]))
    sc = {j: abs(roc_auc_score(yv, F[idx, j]) - 0.5) for j in range(F.shape[1])}
    return sorted(range(F.shape[1]), key=lambda j: -sc[j])


def _fit_score(F, y, tr, clients, ti, order, ks):
    out = {}
    for k in ks:
        cols = order[:k]
        Fk = F[:, cols]
        pf = fit_logistic(Fk, y, tr, clients)
        out[k] = round(_acc(pf(Fk[ti]).argmax(1), y[ti]), 4) if pf is not None else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--n-clients", type=int, default=4)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or os.path.join(os.path.dirname(_HERE), "00_eda", "featcount.json")

    dom = TomatoSpectraDomain()
    X, y, groups, meta = dom.load()
    wl = meta["wavelengths"]; groups = np.asarray(groups)
    F, names = features.compute_feature_matrix(X, wl)
    ks = [k for k in KS if k <= F.shape[1]]
    dual = [t for t in sorted(set(groups.tolist())) if len(set(y[groups == t].tolist())) == 2]
    print(f"[setup] {F.shape[1]} features, ks={ks}, dual trays={dual}", flush=True)

    # ---- in-fed (random partition, per-client 80/20), averaged over seeds ----
    infed = {k: [] for k in ks}
    for seed in a.seeds:
        rgroups = np.asarray(RandomPartitionDomain(n_clients=a.n_clients, seed=seed).load()[2])
        cidx = {g: np.where(rgroups == g)[0] for g in sorted(set(rgroups.tolist()))}
        clients = [c for c in sorted(cidx) if len(set(y[cidx[c]].tolist())) == 2]
        tr, te = {}, {}
        for c in clients:
            tr[c], te[c] = _sss(cidx[c], y, 0.3, seed)
        tp = np.concatenate([tr[c] for c in clients]); ti = np.concatenate([te[c] for c in clients])
        r = _fit_score(F, y, tr, clients, ti, _rank_by_auc(F, y, tp), ks)
        for k in ks:
            if r[k] is not None:
                infed[k].append(r[k])

    # ---- cold LOTO (deterministic), per held tray ----
    cold = {held: {} for held in dual}
    for held in dual:
        train_trays = [t for t in dual if t != held]
        tr = {t: np.where(groups == t)[0] for t in train_trays}
        tp = np.concatenate([tr[t] for t in train_trays]); ti = np.where(groups == held)[0]
        cold[held] = _fit_score(F, y, tr, train_trays, ti, _rank_by_auc(F, y, tp), ks)

    infed_mean = {k: (round(float(np.mean(infed[k])), 4) if infed[k] else None) for k in ks}
    cold_mean = {k: round(float(np.mean([cold[h][k] for h in dual if cold[h][k] is not None])), 4) for k in ks}
    state = {"ks": ks, "features": names, "seeds": a.seeds,
             "infed_mean": infed_mean, "cold_per_tray": cold, "cold_mean": cold_mean}
    json.dump(state, open(out, "w"), indent=2)

    print("\n===== E1: accuracy vs #features (top-k by train |AUC-0.5|) =====")
    hdr = f"{'k':<6}" + "".join(f"{k:<9}" for k in ks)
    print(hdr)
    print(f"{'in-fed':<6}" + "".join(f"{infed_mean[k]!s:<9}" for k in ks))
    print(f"{'cold*':<6}" + "".join(f"{cold_mean[k]!s:<9}" for k in ks) + "  (* mean over held trays)")
    for held in dual:
        tag = held + ("(INV)" if held == "Tray1" else "")
        print(f"{tag:<6}" + "".join(f"{cold[held][k]!s:<9}" for k in ks))
    # crossing readout
    if all(infed_mean[k] is not None for k in ks):
        im = [infed_mean[k] for k in ks]
        print(f"\nin-fed argmax-k = {ks[int(np.argmax(im))]} (monotone up = more helps);")
    if "Tray1" in cold:
        cm = [cold["Tray1"][k] for k in ks]
        print(f"cold-Tray1 argmax-k = {ks[int(np.argmax(cm))]} "
              f"(small k = 'less is more under shift'); curve={cm}")
    print(f"\nwrote {out}", flush=True)


if __name__ == "__main__":
    main()
