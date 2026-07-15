"""NVFlare federated-SVM client (support-vector aggregation) for the all-engines 28-feature rep.

Matches NVFlare 2.7 sklearn-svm contract + SVMAssembler:
  round 0 (train): fit local SVC(kernel) on this site's train range -> send {support_x, support_y}
  round 1 (valid): receive GLOBAL support vectors -> refit SVC(kernel) -> validate on the shared
                   held-tray range -> send metrics {AUC, accuracy}.
Only addition vs the stock example: report ACCURACY alongside AUC, and compute AUC from
decision_function margins (the stock roc_auc_score on hard 0/1 preds is degenerate). The federation
(local fit -> support vectors -> server union -> global fit) is entirely NVFlare's.
"""
import argparse
import json
import os

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.svm import SVC

import nvflare.client as flare
from nvflare.app_opt.sklearn.data_loader import load_data_for_range


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_path", type=str)
    p.add_argument("--train_start", type=int, default=0)
    p.add_argument("--train_end", type=int, default=0)
    p.add_argument("--valid_start", type=int, default=0)
    p.add_argument("--valid_end", type=int, default=0)
    a = p.parse_args()

    flare.init()
    site = flare.get_site_name()
    Xtr, ytr, _ = load_data_for_range(a.data_path, a.train_start, a.train_end)
    Xva, yva, _ = load_data_for_range(a.data_path, a.valid_start, a.valid_end)
    ytr, yva = ytr.astype(int), yva.astype(int)

    while flare.is_running():
        inp = flare.receive()
        rnd = inp.current_round
        params = inp.params or {}
        kernel = params.get("kernel", "rbf")

        if rnd == 0:
            clf = SVC(kernel=kernel)
            clf.fit(Xtr, ytr)
            sv = clf.support_
            print(f"[{site}] round0: n_train={len(ytr)} n_support={len(sv)}", flush=True)
            out = flare.FLModel(params={"support_x": Xtr[sv], "support_y": ytr[sv]},
                                params_type=flare.ParamsType.FULL, metrics={"AUC": 0.0, "accuracy": 0.0})
            flare.send(out)
        else:
            sx, sy = np.asarray(params["support_x"]), np.asarray(params["support_y"]).astype(int)
            gsvm = SVC(kernel=kernel)
            gsvm.fit(sx, sy)
            pred = gsvm.predict(Xva)
            acc = float((pred == yva).mean())
            try:
                auc = float(roc_auc_score(yva, gsvm.decision_function(Xva))) if len(set(yva.tolist())) > 1 else 0.0
            except Exception:
                auc = 0.0
            print(f"[{site}] round1 VALIDATE on held block: n_valid={len(yva)} acc={acc:.4f} auc={auc:.4f} "
                  f"(global n_support={len(sy)})", flush=True)
            # persist the fold's held-tray metrics (NVFlare's assembled global model, validated here) so
            # collect.py can aggregate without depending on the simulator's result-extraction API
            base = os.path.splitext(os.path.basename(a.data_path))[0]     # e.g. fold_Tray3_site-1
            rdir = os.path.join(os.path.dirname(os.path.dirname(a.data_path)), "results")
            os.makedirs(rdir, exist_ok=True)
            with open(os.path.join(rdir, base + ".json"), "w") as fh:
                json.dump({"site": site, "csv": base, "n_valid": int(len(yva)),
                           "n_global_support": int(len(sy)), "acc": acc, "auc": auc}, fh, indent=2)
            # echo global support vectors back so SVMAssembler.get_model_params finds support_x/support_y
            flare.send(flare.FLModel(params={"support_x": sx, "support_y": sy},
                                     params_type=flare.ParamsType.FULL, metrics={"AUC": auc, "accuracy": acc}))


if __name__ == "__main__":
    main()
