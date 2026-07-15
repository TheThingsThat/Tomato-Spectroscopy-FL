"""Cross-tray LOTO driver for the REAL NVFlare federated SVM (support-vector aggregation).

For each held-out tray, run NVFlare's SVMFedAvgRecipe with 3 tray-clients (site-1/2/3), kernel=rbf.
Each site trains on its own tray and validates the assembled GLOBAL SVM on the shared held-tray block;
the client writes the held-tray acc/auc to nvflare_svm/results/. Run prep_data.py first.

    <venv>/python nvflare_svm/job_allengines_svm.py [--held Tray3] [--kernel rbf]
"""
import argparse
import json
import os

from nvflare.app_opt.sklearn import SVMFedAvgRecipe
from nvflare.recipe import SimEnv

HERE = os.path.dirname(os.path.abspath(__file__))
CLIENT = os.path.join(HERE, "client.py")
WORKSPACE = os.path.join(HERE, "workspace")


def run_fold(held, fold, kernel):
    per_site_config = {}
    for site, cfg in fold["sites"].items():
        per_site_config[site] = {"train_args":
            f"--data_path {cfg['data_path']} "
            f"--train_start {cfg['train_start']} --train_end {cfg['train_end']} "
            f"--valid_start {cfg['valid_start']} --valid_end {cfg['valid_end']}"}
    recipe = SVMFedAvgRecipe(
        name=f"svm_{held}",
        min_clients=len(per_site_config),
        kernel=kernel,
        train_script=CLIENT,
        per_site_config=per_site_config,
        key_metric="AUC",
    )
    # per_site_config already registers the sites via to(); pass explicit client NAMES (not num_clients)
    env = SimEnv(clients=list(per_site_config), workspace_root=os.path.join(WORKSPACE, held))
    print(f"\n===== NVFlare federated SVM — held={held} sites={list(per_site_config)} kernel={kernel} =====", flush=True)
    run = recipe.execute(env)
    try:
        print(f"[{held}] run result:", run.get_result(), flush=True)
    except Exception as e:
        print(f"[{held}] (run.get_result unavailable: {type(e).__name__}: {e})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--held", default=None, help="run ONE fold (e.g. Tray3); default = all folds")
    ap.add_argument("--kernel", default="rbf", choices=["linear", "poly", "rbf", "sigmoid"])
    a = ap.parse_args()
    manifest = json.load(open(os.path.join(HERE, "folds_manifest.json")))
    folds = manifest["folds"]
    targets = [a.held] if a.held else list(folds)
    for held in targets:
        run_fold(held, folds[held], a.kernel)
    print("\n[done] ran folds:", targets, "-> metrics in nvflare_svm/results/", flush=True)


if __name__ == "__main__":
    main()
