"""Build per-fold, per-site CSVs for the NVFlare federated SVM on the all-engines 28-feature rep.

Cross-tray LOTO: for each held-out tray H (dual-class Tray1/3/4/5), the other 3 trays are the federated
clients (site-1/2/3). NVFlare's sklearn client reads ONE headerless CSV per site (col0=label, cols1..28
=features) and slices a train range + a valid range. So per fold, per training tray T we write a CSV =
[T rows | H rows]: train range = T's block, valid (shared, = held tray) range = H's block. Features are
standardized with a StandardScaler fit on the 3 TRAINING trays only (held tray unseen; NVFlare's client
does no scaling, and our 28 features span very different magnitudes so the RBF kernel needs it).

    <venv>/python nvflare_svm/prep_data.py
Writes nvflare_svm/data/fold_<H>_site-<i>.csv + nvflare_svm/folds_manifest.json
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tomato_fl.domain import Custom28Domain

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")


def _write_csv(path, X, y):
    # headerless, col0 = label, cols1.. = features (NVFlare data_loader: header=None, iloc[:,0]=y)
    df = pd.DataFrame(np.column_stack([y.astype(float), X.astype(float)]))
    df.to_csv(path, header=False, index=False)


def main():
    os.makedirs(DATA, exist_ok=True)
    dom = Custom28Domain()
    F, y, groups, _ = dom.load()
    y = y.astype(int)
    trays = [t for t in sorted(set(groups.tolist())) if len(set(y[groups == t].tolist())) == 2]  # Tray1/3/4/5
    manifest = {"n_feat": int(F.shape[1]), "trays": trays, "folds": {}}

    for held in trays:
        train_trays = [t for t in trays if t != held]
        tr_rows = np.concatenate([np.where(groups == t)[0] for t in train_trays])
        scaler = StandardScaler().fit(F[tr_rows])                 # fit on the 3 training trays only
        h_idx = np.where(groups == held)[0]
        Xh, yh = scaler.transform(F[h_idx]), y[h_idx]             # shared validation block = held tray
        sites = {}
        for i, t in enumerate(train_trays, start=1):
            t_idx = np.where(groups == t)[0]
            Xt, yt = scaler.transform(F[t_idx]), y[t_idx]
            csv = os.path.join(DATA, f"fold_{held}_site-{i}.csv")
            _write_csv(csv, np.vstack([Xt, Xh]), np.concatenate([yt, yh]))
            nT, nH = len(t_idx), len(h_idx)
            sites[f"site-{i}"] = {"data_path": csv, "tray": t,
                                  "train_start": 0, "train_end": nT,
                                  "valid_start": nT, "valid_end": nT + nH}
        manifest["folds"][held] = {"held_tray": held, "n_held": int(len(h_idx)),
                                   "held_pos_frac": round(float(yh.mean()), 4), "sites": sites}
        print(f"[prep] held={held}: train trays={train_trays} "
              f"sites={ {s: v['tray'] for s, v in sites.items()} } n_held={len(h_idx)}", flush=True)

    with open(os.path.join(HERE, "folds_manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=2)
    print(f"[prep] wrote {len(trays)} folds x 3 sites -> {DATA}  + folds_manifest.json", flush=True)


if __name__ == "__main__":
    main()
