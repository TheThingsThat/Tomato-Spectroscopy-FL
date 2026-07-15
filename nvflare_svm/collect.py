"""Aggregate the NVFlare federated-SVM per-fold results into the cross-tray table + compare to R45."""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
OUT = os.path.join(os.path.dirname(HERE), "00_eda", "allengines_nvflare_svm.json")

# R45 reference (scripts/run_allengines_fed.py), cross-tray LOTO on the same 28-feature rep
R45 = {"centralized_svm_random_split": 0.966,
       "fedavg_logistic": {"MEAN": 0.834, "Tray1": 0.575},
       "nn_fedprox": {"MEAN": 0.799, "Tray1": 0.558},
       "centralized_svc_rbf_crosstray": {"MEAN": 0.747, "Tray1": 0.517}}


def main():
    manifest = json.load(open(os.path.join(HERE, "folds_manifest.json")))
    per_tray = {}
    for held in manifest["folds"]:
        accs, aucs, nsv = [], [], []
        for site in manifest["folds"][held]["sites"]:
            p = os.path.join(RESULTS, f"fold_{held}_{site}.json")
            if os.path.exists(p):
                r = json.load(open(p))
                accs.append(r["acc"]); aucs.append(r["auc"]); nsv.append(r["n_global_support"])
        if accs:
            # all sites validate the SAME global model on the SAME held block -> identical; mean is safe
            per_tray[held] = {"acc": round(float(np.mean(accs)), 4), "auc": round(float(np.mean(aucs)), 4),
                              "n_global_support": int(np.max(nsv)), "n_sites_reporting": len(accs)}
    mean_acc = round(float(np.mean([per_tray[t]["acc"] for t in per_tray])), 4) if per_tray else None
    mean_auc = round(float(np.mean([per_tray[t]["auc"] for t in per_tray])), 4) if per_tray else None
    out = {"method": "nvflare_svm_supportvector_aggregation", "kernel": "rbf",
           "per_tray": per_tray, "MEAN_acc": mean_acc, "MEAN_auc": mean_auc, "r45_reference": R45}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT, "w"), indent=2)

    print("\n===== NVFlare FEDERATED RBF-SVM (support-vector aggregation) — cross-tray LOTO =====")
    print(f"{'held tray':<12}{'acc':<9}{'auc':<9}{'global #SV':<12}")
    for t in ["Tray1", "Tray3", "Tray4", "Tray5"]:
        if t in per_tray:
            r = per_tray[t]
            print(f"{t:<12}{str(r['acc']):<9}{str(r['auc']):<9}{str(r['n_global_support']):<12}")
    print(f"{'MEAN':<12}{str(mean_acc):<9}{str(mean_auc):<9}")
    print("\n-- vs R45 (same 28-feature rep, cross-tray) --")
    print(f"  centralized RBF-SVM (random split):     0.966")
    print(f"  NVFlare fed RBF-SVM (this, cross-tray):  {mean_acc}  Tray1={per_tray.get('Tray1', {}).get('acc')}")
    print(f"  centralized RBF-SVM (cross-tray):        0.747  Tray1=0.517")
    print(f"  fedavg_logistic (federated linear):      0.834  Tray1=0.575")
    print(f"  nn_fedprox (federated nonlinear):        0.799  Tray1=0.558")
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
