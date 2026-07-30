"""B3 re-analysis on the correct replication unit (R100/N1, N2). 0-API.

WHY. R93 reported a +0.0107 milk AUC gap at k=10 as settling the dimensionality question, having
identified the tray/week (n=8) as the replication unit in the same breath and then never computed
it. The paired fold test gives p=0.415 and the sign splits 5/8 -- a coin flip. R93 also asserted
the LLM bank "never leads at ANY matched budget", which its own artifact disproves at k=5.

Cold-LOTO folds and the head are deterministic, so seeds contribute NO variance (every cold std in
the artifact is exactly 0.0000). The only uncertainty that exists is across folds, and comparisons
must be PAIRED on the held-out client -- the folds differ enormously in difficulty, so an unpaired
test would be badly underpowered.

Reports, for every rep-vs-rep comparison at every matched budget:
  mean delta, SD, SEM, win count, paired-t, Wilcoxon signed-rank, and an exact sign test.

Run:  PYTHONPATH=. .venv/bin/python research_loop/analyze_b3_paired.py
Out:  00_eda/b3_paired_stats.json
"""
from __future__ import annotations

import json
import os

import numpy as np

from tomato_fl.run_io import atomic_write

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EDA = os.path.join(REPO, "00_eda")


def _folds(row, metric):
    pf = row.get("per_fold") or {}
    keys = sorted(pf)
    return keys, np.array([(pf[k] or {}).get(metric) for k in keys], dtype=float)


def paired(a, b):
    """Paired stats for delta = a - b over folds. Returns None if fewer than 3 usable pairs."""
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3:
        return None
    d = a[m] - b[m]
    n = len(d)
    out = {"n_folds": int(n), "mean_delta": round(float(d.mean()), 4),
           "sd": round(float(d.std(ddof=1)), 4),
           "sem": round(float(d.std(ddof=1) / np.sqrt(n)), 4),
           "wins_a": int((d > 0).sum()), "wins_b": int((d < 0).sum())}
    try:
        from scipy.stats import binomtest, ttest_rel, wilcoxon
        out["paired_t_p"] = round(float(ttest_rel(a[m], b[m]).pvalue), 4)
        try:
            out["wilcoxon_p"] = round(float(wilcoxon(a[m], b[m]).pvalue), 4)
        except Exception:
            out["wilcoxon_p"] = None
        nz = int((d != 0).sum())
        out["sign_p"] = (round(float(binomtest(int((d > 0).sum()), nz, 0.5).pvalue), 4)
                         if nz else None)
        lo, hi = (d.mean() - 1.96 * d.std(ddof=1) / np.sqrt(n),
                  d.mean() + 1.96 * d.std(ddof=1) / np.sqrt(n))
        out["ci95"] = [round(float(lo), 4), round(float(hi), 4)]
        out["significant_at_05"] = bool(out["paired_t_p"] is not None and out["paired_t_p"] < 0.05)
    except Exception as exc:
        out["error"] = str(exc)[:120]
    return out


def analyze(task):
    path = os.path.join(EDA, "b3_matched_k_%s.json" % task)
    if not os.path.exists(path):
        return None
    d = json.load(open(path))
    metric = "auc" if d.get("primary") == "auc" else "acc"
    rows = {(r["rep"], r["k"]): r for r in d["rows"] if r.get("per_fold")}
    ks = sorted({k for _, k in rows})
    reps = sorted({r for r, _ in rows})

    # --- N2: who actually leads at each budget, on BOTH metrics ---
    leaders = {}
    for k in ks:
        for met, field in (("auc", "cold_auc"), ("acc", "cold_acc")):
            rank = sorted(((rows[(r, k)][field], r) for r in reps if (r, k) in rows), reverse=True)
            leaders.setdefault(str(k), {})[met] = [{"rep": r, "value": round(v, 4)}
                                                   for v, r in rank]

    # --- the headline comparison R93 made, tested properly ---
    head = {}
    for k in ks:
        if ("llm_bandmath", k) in rows and ("bspline", k) in rows:
            _, a = _folds(rows[("llm_bandmath", k)], metric)
            _, b = _folds(rows[("bspline", k)], metric)
            head[str(k)] = {"comparison": "llm_bandmath - bspline", "metric": metric,
                            **(paired(a, b) or {})}

    # --- N8: the WITHIN-bank dimensionality test, which is what actually has support ---
    within = {}
    if ("llm_bandmath", min(ks)) in rows:
        base_k = 10 if ("llm_bandmath", 10) in rows else min(ks)
        _, base = _folds(rows[("llm_bandmath", base_k)], metric)
        for k in ks:
            if k <= base_k or ("llm_bandmath", k) not in rows:
                continue
            _, hi = _folds(rows[("llm_bandmath", k)], metric)
            within["llm@%d - llm@%d" % (k, base_k)] = paired(hi, base)

    return {"task": task, "metric": metric, "k_values": ks,
            "headline_llm_vs_bspline": head, "within_bank_dimensionality": within,
            "leaderboard_per_k": leaders}


def main():
    out = {"exp": "b3_paired_stats",
           "why": "R93 reported a fold-mean difference without testing it on the fold, its own "
                  "stated replication unit (R100/N1). Cold-LOTO is seed-deterministic, so folds "
                  "are the only source of variance and comparisons must be paired.",
           "tasks": {}}
    for t in ("tomato", "milk"):
        r = analyze(t)
        if r:
            out["tasks"][t] = r

    atomic_write(os.path.join(EDA, "b3_paired_stats.json"), out)

    for t, r in out["tasks"].items():
        print("\n=== %s (paired on %d folds, metric=%s) ===" % (
            t, next(iter(r["headline_llm_vs_bspline"].values()), {}).get("n_folds", 0), r["metric"]))
        print("  llm_bandmath - bspline, at each matched budget:")
        print("    %-5s %9s %8s %8s %7s  %-9s %s" % ("k", "delta", "sd", "sem", "wins", "paired-t", "verdict"))
        for k, v in r["headline_llm_vs_bspline"].items():
            if not v.get("n_folds"):
                continue
            verdict = "SIGNIFICANT" if v.get("significant_at_05") else "not significant"
            print("    %-5s %+9.4f %8.4f %8.4f %3d/%-3d  p=%-7s %s" % (
                k, v["mean_delta"], v["sd"], v["sem"], v["wins_a"], v["n_folds"],
                v.get("paired_t_p"), verdict))
        if r["within_bank_dimensionality"]:
            print("  WITHIN the LLM bank (the real dimensionality test):")
            for name, v in r["within_bank_dimensionality"].items():
                if not v:
                    continue
                print("    %-22s %+.4f  sd %.4f  %d/%d  p=%s%s" % (
                    name, v["mean_delta"], v["sd"], v["wins_a"], v["n_folds"],
                    v.get("paired_t_p"), "  <-- SIGNIFICANT" if v.get("significant_at_05") else ""))
        for k, L in r["leaderboard_per_k"].items():
            top = L[r["metric"]][0]
            print("  k=%-4s leader by %s: %-16s %.4f" % (k, r["metric"], top["rep"], top["value"]))
    print("\nJSON -> 00_eda/b3_paired_stats.json")


if __name__ == "__main__":
    main()
