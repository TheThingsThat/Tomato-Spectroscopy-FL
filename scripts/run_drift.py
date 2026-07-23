"""Induced covariate-drift foil — the mirror image of the Tray1 CONCEPT shift (0-API).

Apply a synthetic cross-instrument drift (`tomato_fl/drift.py`) to the TEST rows only — a different
target instrument measuring the same biology, so P(x) changes but P(y|x) is intact — then train a
federated logistic on the CLEAN train rows and measure per-representation retention = acc(drift)/
acc(clean) for three representations:
  Fc  = scale-invariant NAMED indices (PRI, NDRE, ...)          (narrow-band ratios/NDs)
  Cbs = mean-normalized B-spline(10) coefficients               (whole-spectrum SHAPE)
  Fsc = SDAAP literature composites
and report the transfer-safety AUC-sign gate's flip-count on the drifted instrument. The thesis to
test: under a COVARIATE drift the gate does NOT fire (signs preserved, unlike Tray1) and the
scale-invariant indices retain more accuracy than the shape-coding B-splines. Decomposed by drift
component (gain is a mean-norm-absorbed CONTROL; tilt/baseline/warp are shape-distorting).

    python scripts/run_drift.py                          # all modes, 5 seeds
    python scripts/run_drift.py --modes combined tilt --seeds 0 1 2 --resume
Output: 00_eda/drift_curves.json  (resumable; atomic write per cell)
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
from run_milk import fit_logistic                                  # noqa: E402
from run_robustness import build_ctx                               # reuse clean ctx + split + reps
from run_showwork_eval import atomic_write                         # noqa: E402

from tomato_fl import bspline_features, drift as DR, features       # noqa: E402
from tomato_fl.anchors import per_tray_feature_auc                 # noqa: E402
from tomato_fl.domain import SDAAPDomain                           # noqa: E402
from tomato_fl.evaluation import confusion_metrics                 # noqa: E402

REPS = ["Fc", "Cbs", "Fsc"]
LEVELS = [0.0, 0.33, 0.66, 1.0]                                     # severity ladder; L0 = clean


def _acc(pred, yt):
    return confusion_metrics(np.asarray(pred), np.asarray(yt))["accuracy"]


def _reps_from_spectrum(Xr, wl, ctx, sdom):
    """Recompute the 3 representations from a (possibly drifted) spectrum."""
    Cbs, _ = bspline_features.compute_bspline_matrix(Xr, wl, n_basis=10, spectrum_norm="mean")
    F30, _names = features.compute_feature_matrix(Xr, wl)
    Fs, _snames = sdom.compute_features(Xr, {"wavelengths": wl})
    return {"Cbs": Cbs, "Fc": F30[:, ctx["core_idx"]], "Fsc": Fs[:, ctx["ssidx"]]}


def _gate_flips(Fc_drift, ctx, auc_tr):
    """Core features whose diseased-direction single-feature AUC SIGN flips on the drifted test
    instrument vs the pooled clean training clients (both clearing a 0.05 margin). This is the
    transfer-safety signal: a covariate drift should leave it ~unchanged (few/no flips), unlike the
    Tray1 concept inversion which flips CTR2/NDRE/nir_plateau/red_trough."""
    core = ctx["core"]
    auc_te = per_tray_feature_auc(Fc_drift[ctx["test_idx"]], ctx["yte"], core, core)
    return [f for f in core
            if abs(auc_tr[f] - 0.5) >= 0.05 and abs(auc_te[f] - 0.5) >= 0.05
            and np.sign(auc_tr[f] - 0.5) != np.sign(auc_te[f] - 0.5)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", nargs="+", default=list(DR.modes()), choices=list(DR.modes()))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--n-clients", type=int, default=4)
    ap.add_argument("--rag", default=os.path.join(os.path.dirname(_HERE), "00_eda", "sdaap_rag.json"))
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or os.path.join(os.path.dirname(_HERE), "00_eda", "drift_curves.json")
    sdom = SDAAPDomain(a.rag)

    state = {"config": vars(a), "levels": LEVELS, "reps": REPS, "cells": {}}
    if a.resume and os.path.exists(out):
        state = json.load(open(out)); print(f"[resume] {len(state['cells'])} cells", flush=True)
    cells = state["cells"]

    t0 = time.time()
    for seed in a.seeds:
        ctx = build_ctx(seed, a.n_clients, sdom)
        wl, ti, yte = ctx["wl"], ctx["test_idx"], ctx["yte"]
        ref = float(np.median(np.abs(ctx["X"])))
        clean = {"Fc": ctx["Fc"], "Cbs": ctx["Cbs"], "Fsc": ctx["Fsc"]}
        # one federated logistic per representation, fit ONCE on CLEAN train (reused across cells)
        pfs = {R: fit_logistic(clean[R], ctx["y"], ctx["tr"], ctx["clients"]) for R in REPS}
        base = {R: (_acc(pfs[R](clean[R][ti]).argmax(1), yte) if pfs[R] else None) for R in REPS}
        auc_tr = per_tray_feature_auc(ctx["Fc"][ctx["train_pool"]], ctx["y"][ctx["train_pool"]],
                                      ctx["core"], ctx["core"])
        print(f"[seed {seed}] clients={ctx['clients']} n_test={len(ti)} ref={ref:.3g} "
              f"base acc Fc={base['Fc']} Cbs={base['Cbs']} Fsc={base['Fsc']}", flush=True)
        for mode in a.modes:
            for li, lv in enumerate(LEVELS):
                key = f"{mode}|L{li}|s{seed}"
                if key in cells:
                    continue
                spec = DR.drift_spec(mode, lv, ref)
                Xd = DR.apply_drift(ctx["X"], wl, ti, **spec)
                repd = _reps_from_spectrum(Xd, wl, ctx, sdom)
                rec = {"spec": spec, "base": {R: (round(base[R], 4) if base[R] else None) for R in REPS},
                       "acc": {}, "ret": {}}
                for R in REPS:
                    if pfs[R] is None:
                        continue
                    ad = _acc(pfs[R](repd[R][ti]).argmax(1), yte)
                    rec["acc"][R] = round(ad, 4)
                    rec["ret"][R] = round(ad / base[R], 4) if base[R] else None
                rec["gate_flips"] = _gate_flips(repd["Fc"], ctx, auc_tr)
                cells[key] = rec
                atomic_write(out, state)
                print(f"  [{mode:<9} L{li}({lv:.2f})] ret Fc={rec['ret'].get('Fc')} "
                      f"Cbs={rec['ret'].get('Cbs')} Fsc={rec['ret'].get('Fsc')} "
                      f"gate_flips={rec['gate_flips']}", flush=True)

    # ---- summary: retention (rep x level) + gate flips, mean over seeds ----
    def agg_ret(mode, li, R):
        vs = [cells[f"{mode}|L{li}|s{s}"]["ret"].get(R) for s in a.seeds
              if f"{mode}|L{li}|s{s}" in cells]
        vs = [v for v in vs if v is not None]
        return round(float(np.mean(vs)), 3) if vs else None

    def agg_flips(mode, li):
        vs = [len(cells[f"{mode}|L{li}|s{s}"]["gate_flips"]) for s in a.seeds
              if f"{mode}|L{li}|s{s}" in cells]
        return round(float(np.mean(vs)), 2) if vs else None

    print("\n===== DRIFT retention = acc(drift)/acc(clean), mean over seeds "
          "(gain = mean-norm-absorbed CONTROL) =====")
    for mode in a.modes:
        print(f"\n#### mode={mode}   levels={LEVELS}")
        print(f"{'rep':<7}" + "".join(f"L{i:<8}" for i in range(len(LEVELS))))
        for R in REPS:
            print(f"{R:<7}" + "".join(f"{str(agg_ret(mode, i, R)):<9}" for i in range(len(LEVELS))))
        print(f"{'gate#':<7}" + "".join(f"{str(agg_flips(mode, i)):<9}" for i in range(len(LEVELS)))
              + "  <- AUC-sign flips on drifted instrument (low = gate stays 'safe')")
    print(f"\nwrote {out}  ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
