"""MILK COMPOSITION DIFFICULTY-GRADIENT: run the federated stack over B-spline for a binary split of each
milk compound (Fat / Prot / Lact / Urea), plus SCC (median) and SCC>200 (mastitis) as the hard anchors.

Motivation: mastitis (SCC) caps at ~0.65 AUC not because our method is weak but because NIR barely encodes
somatic cells. The honest way to SHOW that is the same pipeline, same samples, same clients, sweeping targets
across NIR's full predictability range. NIR sees FAT strongly (C-H overtones), protein/lactose moderately,
urea/SCC weakly — so recovering the ordering fat > protein > lactose > urea > SCC turns the mastitis "failure"
into the hard end of a systematic gradient, and proves the ceiling is the SIGNAL, not the stack.

B-spline features are target-independent (they come from the spectrum, not the label), so we compute them ONCE
and swap the label per target. Every method/protocol/scoring function is reused verbatim from run_milk.py.
Balanced (median) splits -> recall/precision/AUC are all honest (no 20%-positive floor except SCC>200).
Confusion (tp/fp/tn/fn + recall/spec/precision) stored per cell per the standing rule. CPU, 0-API.

    python scripts/run_milk_gradient.py                         # SET weeks, all methods
    python scripts/run_milk_gradient.py --methods fedavg_logistic   # fast linear-only gradient
Output: 00_eda/milk_gradient.json
"""
import argparse
import json
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)                                     # scripts/  (sibling modules)
sys.path.insert(0, os.path.dirname(_HERE))                   # repo root (tomato_fl package)
from run_showwork_eval import atomic_write                    # noqa: E402
from run_milk import in_fed, cross_client, _ms, ALL           # noqa: E402  (reuse the whole federated stack)

from tomato_fl.domain import MilkNIRDomain                    # noqa: E402
from tomato_fl.evaluation import _core_matrix                 # noqa: E402
from tomato_fl.paths import MILK_CSV                       # noqa: E402

# (label, compound-column, threshold) — None threshold => class-balancing median split.
TARGETS = [
    ("Fat",     "Fat",  None),
    ("Prot",    "Prot", None),
    ("Lact",    "Lact", None),
    ("Urea",    "Urea", None),
    ("SCC_med", "SCC",  None),      # SCC as a balanced target (median split) — isolates NIR<->SCC signal
    ("SCC>200", "SCC",  200.0),     # the clinical mastitis framing (imbalanced) — continuity with prior work
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=MILK_CSV)
    ap.add_argument("--group", default="SET", choices=["SET", "Cow_ID"])
    ap.add_argument("--cow-clients", type=int, default=0)
    ap.add_argument("--n-basis", type=int, default=10)
    ap.add_argument("--methods", nargs="+", default=ALL, choices=ALL)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--targets", nargs="+", default=[t[0] for t in TARGETS],
                    help="which target labels to run (subset of: " + ", ".join(t[0] for t in TARGETS) + ")")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "00_eda", "milk_gradient.json")

    # B-spline features computed ONCE (target-independent); labels swapped per target below.
    dom = MilkNIRDomain(a.csv, group=a.group, cow_clients=a.cow_clients, n_basis=a.n_basis)
    F, names, subset, Fc, y0, groups, ci = _core_matrix(dom)
    cidx = {g: np.where(groups == g)[0] for g in sorted(set(groups.tolist()))}
    print(f"[milk-gradient] n={len(y0)} bands={dom.X.shape[1]} B-spline={F.shape[1]} "
          f"group={a.group} clients={len(cidx)} methods={a.methods}", flush=True)

    wanted = set(a.targets)                                  # a.targets is already a list of target labels
    state = {"cells": {}, "config": vars(a), "meta": {"n": int(len(y0)), "group": a.group}}
    for label, col, thr in TARGETS:
        if label not in wanted:
            continue
        tv = dom.targets[col]
        t = float(np.median(tv)) if thr is None else float(thr)
        y = (tv > t).astype(int)
        clients = [c for c in sorted(cidx) if len(set(y[cidx[c]].tolist())) == 2]
        pos = float(y.mean())
        print(f"\n--- target {label}: {col}>{t:.3g}  pos={pos:.3f}  clients={len(clients)} ---", flush=True)
        for method in a.methods:
            t0 = time.time()
            infs = [in_fed(method, F, subset, y, cidx, clients, s) for s in a.seeds]
            cross = cross_client(method, F, subset, y, cidx, clients, a.seeds[0])
            cell = {"target": label, "col": col, "thresh": t, "pos_frac": round(pos, 4),
                    "n_clients": len(clients), "dur_s": round(time.time() - t0, 1),
                    "in_fed": {k: _ms(infs, k) for k in ("acc", "recall", "specificity", "precision", "auc", "sel_acc")},
                    "in_fed_seeds": infs, "cross_client": cross}
            state["cells"][f"{label}|{method}"] = cell
            atomic_write(out, state)
            i, cx = cell["in_fed"], (cross or {})
            print(f"  [{method:16s}] IN-FED auc={i['auc']['mean'] if i['auc'] else None} "
                  f"rec={i['recall']['mean'] if i['recall'] else None} | "
                  f"CROSS auc={cx.get('auc')} rec={cx.get('recall')} acc={cx.get('acc')}", flush=True)

    # ---------- gradient table: target x method -> in-fed AUC / cross-client AUC ----------
    print("\n===== MILK COMPOSITION DIFFICULTY GRADIENT (federated over B-spline; in-fed mean±seeds) =====")
    hdr = f"{'target':<9}{'col>thr':<12}{'pos%':<7}"
    for m in a.methods:
        hdr += f"{m[:14]:<16}"
    print(hdr + "   (each cell: in-fed AUC / cross AUC)")
    for label, col, thr in TARGETS:
        if label not in wanted:
            continue
        any_cell = state["cells"].get(f"{label}|{a.methods[0]}")
        if not any_cell:
            continue
        row = f"{label:<9}{col + '>' + format(any_cell['thresh'], '.3g'):<12}{100 * any_cell['pos_frac']:<7.1f}"
        for m in a.methods:
            c = state["cells"].get(f"{label}|{m}", {})
            ia = (c.get("in_fed", {}).get("auc") or {}).get("mean")
            xa = (c.get("cross_client") or {}).get("auc")
            row += f"{str(ia) + ' / ' + str(xa):<16}"
        print(row)
    print("\nExpected ordering (NIR predictability): fat > protein > lactose > urea > SCC. "
          "SCC>200 is the imbalanced mastitis task (~0.65 ceiling). Balanced splits => AUC honest.")
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
