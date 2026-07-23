"""E2 — transfer-safety GATE robustness under degradation. 0-API.

The project's selection signal is cross-tray AUC-sign consistency (anchors.consistent_features), NOT
in-fed AUC or literature relevance. This asks: how much training-data corruption before the gate
stops isolating Tray1's inversion — before it DROPS a true anchor (false negative) or ADMITS a
Tray1-inverting feature into the "safe" set (false positive, the dangerous failure)? Degrade every
dual-class tray, recompute the core indices, recompute the gate, and compare to the clean reference
anchor set.

    python scripts/run_gate_robustness.py
Output: 00_eda/gate_robustness.json
"""
import argparse
import json
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.dirname(_HERE))
from tomato_fl import degrade as DG, features                    # noqa: E402
from tomato_fl.anchors import consistent_features                # noqa: E402
from tomato_fl.domain import TomatoSpectraDomain                 # noqa: E402

AXES = {"noise": [0.0, 0.05, 0.1, 0.2], "label": [0.0, 0.1, 0.2, 0.3],
        "band_drop": [0.0, 0.2, 0.4, 0.6], "few_data": [1.0, 0.5, 0.25, 0.125]}


def _core(X, wl):
    F30, names = features.compute_feature_matrix(X, wl)
    core = list(features.CORE_FEATURES)
    return F30[:, [names.index(n) for n in core]], core


def _gate(Fc, y, groups, core, dual):
    dual_train = {t: (Fc[groups == t], y[groups == t]) for t in dual}
    return set(consistent_features(dual_train, core, core))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or os.path.join(os.path.dirname(_HERE), "00_eda", "gate_robustness.json")

    dom = TomatoSpectraDomain()
    X, y, groups, meta = dom.load()
    wl = meta["wavelengths"]; groups = np.asarray(groups)
    Fc0, core = _core(X, wl)
    dual = [t for t in sorted(set(groups.tolist())) if len(set(y[groups == t].tolist())) == 2]
    ref = _gate(Fc0, y, groups, core, dual)                       # clean reference anchor set
    inverters = [f for f in core if f not in ref]                 # features the clean gate excludes
    print(f"[clean] dual trays={dual}  ANCHORS(consistent)={sorted(ref)}  excluded={inverters}", flush=True)

    cells = {}
    for axis, levels in AXES.items():
        for li, lv in enumerate(levels):
            recs = []
            for seed in a.seeds:
                # axis offset must be DETERMINISTIC: hash(str) is per-process salted, so
                # rerunning the same command gave different saved cells (audit). Use a fixed map.
                rng = np.random.default_rng(seed * 1000 + li + _AXIS_OFF[axis])
                if axis == "few_data":
                    keep = np.concatenate([DG.subsample_balanced(np.where(groups == t)[0], y, lv, rng)
                                           for t in dual])
                    Fc, gg, yy = Fc0[keep], groups[keep], y[keep]
                else:
                    if axis == "noise":
                        Xd = DG.add_spectral_noise(X, np.arange(len(y)), lv, rng)
                    elif axis == "band_drop":
                        Xd = DG.mask_contiguous_bands(X, np.arange(len(y)), lv, rng)
                    else:                                          # label
                        Xd = X
                    yy = DG.flip_labels(y, np.arange(len(y)), lv, rng) if axis == "label" else y
                    Fc, _ = _core(Xd, wl); gg = groups
                C = _gate(Fc, yy, gg, core, dual)
                recs.append({"anchors_kept": len(C & ref), "admitted": sorted(C - ref),
                             "pri": "PRI" in C, "size": len(C)})
            cells[f"{axis}|L{li}"] = {"level": lv, "recs": recs}

    state = {"clean_anchors": sorted(ref), "excluded": inverters, "n_ref": len(ref),
             "axes": AXES, "seeds": a.seeds, "cells": cells}
    json.dump(state, open(out, "w"), indent=2)

    print(f"\n===== E2: gate reliability under degradation (ref anchors = {sorted(ref)}) =====")
    print("kept = mean # true anchors retained / {n}; admit = mean # excluded features let in (leakage); "
          "PRI% = PRI kept\n".format(n=len(ref)))
    for axis, levels in AXES.items():
        print(f"#### {axis}   levels={levels}")
        print(f"{'metric':<8}" + "".join(f"L{i:<8}" for i in range(len(levels))))
        kept = [np.mean([r["anchors_kept"] for r in cells[f'{axis}|L{i}']["recs"]]) for i in range(len(levels))]
        admit = [np.mean([len(r["admitted"]) for r in cells[f'{axis}|L{i}']["recs"]]) for i in range(len(levels))]
        pri = [np.mean([r["pri"] for r in cells[f'{axis}|L{i}']["recs"]]) for i in range(len(levels))]
        print(f"{'kept':<8}" + "".join(f"{k:<9.2f}" for k in kept))
        print(f"{'admit':<8}" + "".join(f"{k:<9.2f}" for k in admit))
        print(f"{'PRI%':<8}" + "".join(f"{k:<9.2f}" for k in pri) + "\n")
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
