"""exp_041 — client-level confidence intervals on the "matches, never beats" gaps.

Adversarial review (Critical): the title claim rests on differences of 0.01-0.03 over 4-8 clients, reported
as point estimates. The honest sampling unit is the CLIENT (the paper says so), so this scores every
held-out client under both arms with the SAME fixed head (linear SVM) and paired-bootstraps the per-client
difference. A CI that excludes 0 means the gap is real at client-level resolution; a CI straddling 0 means
"matches" is the correct reading and no beat can be claimed either way.

Arms (same grammar / same head, only the representation differs):
  milk   — LLM band-math bank  vs  enumerated band-math bank (dsl_bank)   [AUC]
  tomato — LLM band-math bank  vs  B-spline basis                          [accuracy]

Run: PYTHONPATH=. .venv-nvflare/Scripts/python.exe research_loop/exp_041_gap_ci.py [nboot]
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from research_loop.exp_006_classifiers_on_llm_feats import reconstruct_bank     # noqa: E402
from research_loop.sweep import feature_sets, load_task                         # noqa: E402
from tomato_fl.discovery.program import column                                  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "experiments", "exp_041_gap_ci")


def per_client_scores(F, y, g, primary):
    """Cold leave-one-client-out with a fixed linear-SVM head; one score per held-out client."""
    out = {}
    for h in [c for c in np.unique(g) if len(np.unique(y[g == c])) == 2]:
        tr, te = g != h, g == h
        clf = make_pipeline(StandardScaler(), SVC(kernel="linear"))
        clf.fit(F[tr], y[tr])
        if primary == "auc":
            out[str(h)] = float(roc_auc_score(y[te], clf.decision_function(F[te])))
        else:
            out[str(h)] = float(accuracy_score(y[te], clf.predict(F[te])))
    return out


def paired_bootstrap(diffs, nboot=10000, seed=0):
    """Resample CLIENTS with replacement; percentile CI on the mean per-client difference."""
    rng = np.random.default_rng(seed)
    d = np.asarray(diffs, float)
    means = np.array([rng.choice(d, size=len(d), replace=True).mean() for _ in range(nboot)])
    return (float(d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def run(task, other_rep, nboot):
    X, y, g, wl, primary = load_task(task)
    progs = reconstruct_bank(task, X, wl)
    F_llm = np.nan_to_num(np.column_stack([column(p, X, wl) for p in progs]), nan=0.0, posinf=0.0, neginf=0.0)
    F_cls = np.nan_to_num(np.asarray(feature_sets(task, X, wl, [other_rep])[other_rep][0], float),
                          nan=0.0, posinf=0.0, neginf=0.0)

    s_llm = per_client_scores(F_llm, y, g, primary)
    s_cls = per_client_scores(F_cls, y, g, primary)
    clients = sorted(s_llm)
    diffs = [s_llm[c] - s_cls[c] for c in clients]
    mean, lo, hi = paired_bootstrap(diffs, nboot=nboot)

    verdict = ("LLM significantly BELOW" if hi < 0 else
               "LLM significantly ABOVE" if lo > 0 else
               "indistinguishable (CI straddles 0)")
    res = {"task": task, "metric": primary, "llm_rep": "llm_bandmath(%d feats)" % F_llm.shape[1],
           "classical_rep": "%s(%d feats)" % (other_rep, F_cls.shape[1]),
           "head": "linear SVM (fixed for both arms)", "n_clients": len(clients),
           "per_client": {c: {"llm": round(s_llm[c], 4), "classical": round(s_cls[c], 4),
                              "diff": round(s_llm[c] - s_cls[c], 4)} for c in clients},
           "llm_mean": round(float(np.mean([s_llm[c] for c in clients])), 4),
           "classical_mean": round(float(np.mean([s_cls[c] for c in clients])), 4),
           "mean_diff": round(mean, 4), "ci95": [round(lo, 4), round(hi, 4)],
           "nboot": nboot, "verdict": verdict}
    print("[%s] LLM %.4f vs %s %.4f | mean diff %+.4f, 95%% CI [%+.4f, %+.4f] over %d clients -> %s" % (
        task, res["llm_mean"], other_rep, res["classical_mean"], mean, lo, hi, len(clients), verdict))
    print("    per-client diffs:", {c: round(d, 3) for c, d in zip(clients, diffs)})
    return res


def main(nboot=10000):
    os.makedirs(OUT, exist_ok=True)
    res = {"milk": run("milk", "dsl_bank", nboot), "tomato": run("tomato", "bspline", nboot)}
    p = os.path.join(OUT, "metrics.json")
    with open(p, "w") as f:
        json.dump(res, f, indent=2)
    print("JSON ->", p)
    return res


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 10000)
