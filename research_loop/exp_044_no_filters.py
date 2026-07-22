"""exp_044 - the structural filters, and what sampling temperature does once they are off.

Part 1 (T=0.8) asked whether the three label-free filters do any work:
    1. exact duplicate    dsc in seen
    2. constant column    np.std(c) < 1e-12
    3. row-independence   f(X)[i] == f(x_i)
plus the parser's requirement that every band fall in the instrument window. Answer: no. Turning all
of them off moved cold accuracy by +0.0045, while two draws of the IDENTICAL prompt differed by 0.0245.

Part 2 keeps the filters off and varies temperature. Because the draw-to-draw spread is larger than
any filter effect, a single draw cannot settle an accuracy question, so each temperature gets DRAWS
independent 6x16 generations and the spread is reported rather than a point estimate. The proposal
diagnostics (parse yield, duplicate rate, form mix, band spread) are measured on ~96 proposals per
draw and are far better resolved than the accuracy.

All arms: tomato, cold leave-one-tray-out, calibrated SVM, seed 0, no physics block (physics="").

Run: PYTHONPATH=. .venv-nvflare/Scripts/python.exe research_loop/exp_044_no_filters.py [temp] [draws]
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from research_loop.exp_020_model_benchmark import dual_groups, fit_score      # noqa: E402
from research_loop.models import make_all_models                             # noqa: E402
from research_loop.sweep import load_task                                    # noqa: E402
from tomato_fl.black_box_llm import BlackBoxLLM                              # noqa: E402
from tomato_fl.discovery.ledger import RunLedger                             # noqa: E402
from tomato_fl.discovery.llm_operator import LLMOperator, parse_programs     # noqa: E402
from tomato_fl.discovery.program import column, is_row_independent           # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "experiments", "exp_044_no_filters")
HEAD, SEED, NCALLS, NPER = "calibrated_svm", 0, 6, 16
WIDE = np.array([0.0, 1e9])          # a window so wide the parser's band check cannot fire
FORMS = {"Ratio": "ratio", "NormDiff": "norm_diff", "Continuum": "continuum",
         "Curvature": "curvature", "Combine": "combine"}


def build(raw, X, wl, dedup=True, constant=True, rowindep=True):
    """Apply whichever of the three filters are switched on. Returns (programs, per-filter drop counts)."""
    seen, keep = set(), []
    cut = {"duplicate": 0, "constant": 0, "row_dependent": 0, "error": 0}
    for p in raw:
        d = p.describe()
        if d in seen:
            cut["duplicate"] += 1
            if dedup:
                continue
        try:
            c = column(p, X, wl)
            if np.std(c) < 1e-12:
                cut["constant"] += 1
                if constant:
                    continue
            if not is_row_independent(p, X, wl):
                cut["row_dependent"] += 1
                if rowindep:
                    continue
        except Exception:
            cut["error"] += 1
            continue
        seen.add(d)
        keep.append(p)
    return keep, cut


def matrix(progs, X, wl):
    if not progs:
        return np.zeros((X.shape[0], 0))
    F = np.column_stack([column(p, X, wl) for p in progs])
    return np.nan_to_num(np.asarray(F, float), nan=0.0, posinf=0.0, neginf=0.0)


def loto(F, y, g):
    """Cold leave-one-tray-out, per tray as well as the mean (same protocol as exp_020.cold_loto)."""
    per, accs, aucs = {}, [], []
    for h in dual_groups(y, g):
        tr, te = g != h, g == h
        pred, s = fit_score(make_all_models(SEED)[HEAD], HEAD, F[tr], y[tr], F[te])
        a = float(accuracy_score(y[te], pred))
        per[str(h)] = round(a, 4)
        accs.append(a)
        aucs.append(float(roc_auc_score(y[te], s)) if len(np.unique(y[te])) == 2 else float("nan"))
    return round(float(np.mean(accs)), 4), round(float(np.nanmean(aucs)), 4), per


def proposal_stats(raw):
    """What the generator emitted, before any of it is scored."""
    if not raw:
        return {}
    forms, bands = {}, []
    for p in raw:
        forms[FORMS.get(type(p).__name__, type(p).__name__)] = \
            forms.get(FORMS.get(type(p).__name__, type(p).__name__), 0) + 1
        bands += [float(b) for b in p.bands()]
    dsc = [p.describe() for p in raw]
    return {"n_parsed": len(raw),
            "frac_unique": round(len(set(dsc)) / len(raw), 4),
            "n_band_tokens": len(bands),
            "n_distinct_bands": len(set(round(b, 1) for b in bands)),
            "band_sd_nm": round(float(np.std(bands)), 1),
            "form_pct": {k: int(round(100.0 * v / len(raw))) for k, v in sorted(forms.items())}}


def one_draw(X, y, g, wl, temp, i, tag):
    llm = BlackBoxLLM(mock=False, model="gpt-oss-120b", temperature=temp, max_tokens=6000, timeout=150)
    led = RunLedger(os.path.join(OUT, "ledger_T%s_d%d.jsonl" % (tag, i)),
                    meta={"temperature": temp, "draw": i, "model": llm.model, "seed": SEED})
    op = LLMOperator(llm, physics="", ledger=led)      # no physics block, matching exp_042 no_physics
    replies = []
    for _ in range(NCALLS):
        prompt = op._prompt(NPER, [], {})
        try:
            txt = llm.complete(prompt)
        except Exception:
            txt = ""
        replies.append(txt)
        led.log_call(prompt=prompt, reply=txt, parsed=parse_programs(txt, wl), fallback=[],
                     model=llm.model)

    raw = [p for t in replies for p in parse_programs(t, wl)]
    raw_wide = [p for t in replies for p in parse_programs(t, WIDE)]
    d = {"temperature": temp, "draw": i, "llm_calls": int(llm.n_calls),
         "n_asked": NCALLS * NPER, "n_window_drops": len(raw_wide) - len(raw),
         "proposals": proposal_stats(raw), "arms": {}}

    for name, kw in (("all_filters", dict(dedup=True, constant=True, rowindep=True)),
                     ("no_dedup", dict(dedup=False, constant=True, rowindep=True)),
                     ("no_constant", dict(dedup=True, constant=False, rowindep=True)),
                     ("no_rowindep", dict(dedup=True, constant=True, rowindep=False)),
                     ("none", dict(dedup=False, constant=False, rowindep=False))):
        progs, cut = build(raw, X, wl, **kw)
        acc, auc, per = loto(matrix(progs, X, wl), y, g)
        d["arms"][name] = {"n_features": len(progs), "cold_acc": acc, "cold_auc": auc,
                           "per_tray": per, "would_have_cut": cut}
    a = d["arms"]
    print("  draw %d: parsed %3d (%d%% unique, %d distinct bands)  none acc=%.4f auc=%.4f  "
          "all_filters acc=%.4f" % (i, d["proposals"]["n_parsed"],
                                    int(100 * d["proposals"]["frac_unique"]),
                                    d["proposals"]["n_distinct_bands"],
                                    a["none"]["cold_acc"], a["none"]["cold_auc"],
                                    a["all_filters"]["cold_acc"]))
    return d


def main(temp=1.0, draws=3):
    os.makedirs(OUT, exist_ok=True)
    X, y, g, wl, _ = load_task("tomato")
    tag = ("%.1f" % temp).replace(".", "")
    print("T=%.1f, %d independent draws of %dx%d, filters OFF" % (temp, draws, NCALLS, NPER))

    ds = [one_draw(X, y, g, wl, temp, i, tag) for i in range(draws)]
    accs = [d["arms"]["none"]["cold_acc"] for d in ds]
    aucs = [d["arms"]["none"]["cold_auc"] for d in ds]
    res = {"temperature": temp, "n_draws": draws, "head": HEAD, "seed": SEED,
           "prompt": "no physics block (physics=''), identical to exp_042 no_physics",
           "protocol": "cold leave-one-tray-out, seed 0; each draw is a fresh 6x16 generation",
           "filters": "off (no dedup, no constant-column drop, no row-independence check)",
           "draws": ds,
           "none_acc_mean": round(float(np.mean(accs)), 4),
           "none_acc_sd": round(float(np.std(accs, ddof=1)), 4) if draws > 1 else None,
           "none_acc_all": accs,
           "none_auc_mean": round(float(np.mean(aucs)), 4),
           "none_auc_all": aucs}
    print("\nT=%.1f  filters off:  acc %.4f +/- %s  (draws %s)"
          % (temp, res["none_acc_mean"], res["none_acc_sd"], accs))
    print("               auc %.4f  (draws %s)" % (res["none_auc_mean"], aucs))

    p = os.path.join(OUT, "metrics_T%s.json" % tag)
    with open(p, "w") as f:
        json.dump(res, f, indent=2)
    print("JSON ->", p)
    return res


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 1.0,
         int(sys.argv[2]) if len(sys.argv) > 2 else 3)
