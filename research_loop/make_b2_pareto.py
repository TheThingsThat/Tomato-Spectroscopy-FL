"""B2 — the accuracy-vs-dimensionality Pareto frontier. 0-API, figure + table.

Claim B is a PARITY-AT-LOWER-DIMENSION claim, so dimensionality is an axis of the result, not a
footnote. Reporting only "best score per representation" hides the entire argument -- and worse, it
hides the objection, because the LLM bank's milk lead comes with 89 features against B-spline's 10.

This produces the single Claim-B figure (5-page budget: one figure, one table per claim):
accuracy/AUC against feature count, both modalities, every representation, with the Pareto frontier
marked. A representation is on the frontier if nothing is both smaller AND better.

Reads the artifacts written by `run_b1_panel.py` (via exp_020) plus exp_038's LLM-bank sweep, so it
is pure analysis -- no refitting, nothing to get out of sync with the numbers already committed.

Run:  PYTHONPATH=. .venv/bin/python research_loop/make_b2_pareto.py
Out:  00_eda/b2_pareto.json  +  figures/b2_pareto.png
"""
from __future__ import annotations

import glob
import json
import os

from tomato_fl.run_io import atomic_write

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.join(HERE, "experiments", "exp_020_model_benchmark")
LLMSWEEP = os.path.join(HERE, "experiments", "exp_038_llm_model_sweep")
REPO = os.path.dirname(HERE)

#: reps that ARE the LLM's output, for figure emphasis
LLM_REPS = {"llm_bandmath"}


def _best(rows, key):
    """Best non-failed row for `key`. Failed models carry None and must not win by accident."""
    vals = [r for r in rows if r.get(key) is not None and not r.get("failed")]
    if not vals:
        return None, None
    b = max(vals, key=lambda r: r[key])
    return b[key], b["model"]


def collect():
    out = []
    for path in sorted(glob.glob(os.path.join(BENCH, "bench_*.json"))
                       + glob.glob(os.path.join(LLMSWEEP, "bench_*.json"))):
        d = json.load(open(path))
        rows = d.get("rows", [])
        n_failed = sum(1 for r in rows if r.get("failed"))
        rec = {"task": d.get("task"), "rep": d.get("rep"), "n_features": d.get("n_features"),
               "n_models": len(rows), "n_failed": n_failed,
               "seeds": d.get("seeds"), "artifact": os.path.basename(path)}
        for key in ("cold_acc", "cold_auc", "infed_acc", "infed_auc"):
            v, m = _best(rows, key)
            rec["best_" + key] = v
            rec["best_" + key + "_model"] = m
        out.append(rec)
    return out


def pareto(recs, key):
    """Frontier over (n_features ASC, score DESC): keep a rep if nothing is smaller AND better."""
    pts = [r for r in recs if r.get(key) is not None and r.get("n_features")]
    front = []
    for r in pts:
        dominated = any(o is not r and o["n_features"] <= r["n_features"] and o[key] >= r[key]
                        and (o["n_features"] < r["n_features"] or o[key] > r[key]) for o in pts)
        if not dominated:
            front.append(r)
    return sorted(front, key=lambda r: r["n_features"])


def make_figure(recs, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print("  (no figure: %s)" % exc)
        return None

    tasks = [t for t in ("tomato", "milk") if any(r["task"] == t for r in recs)]
    fig, axes = plt.subplots(1, len(tasks), figsize=(5.6 * len(tasks), 4.3), squeeze=False)
    for ax, task in zip(axes[0], tasks):
        key = "best_cold_acc" if task == "tomato" else "best_cold_auc"
        sub = [r for r in recs if r["task"] == task and r.get(key) is not None]
        if not sub:
            continue
        for r in sub:
            is_llm = r["rep"] in LLM_REPS
            ax.scatter(r["n_features"], r[key], s=90 if is_llm else 46,
                       marker="*" if is_llm else "o",
                       color="#c0392b" if is_llm else "#34495e",
                       zorder=3, edgecolors="white", linewidths=0.6)
            ax.annotate(r["rep"], (r["n_features"], r[key]), fontsize=7,
                        xytext=(4, 4), textcoords="offset points")
        fr = pareto(sub, key)
        if len(fr) > 1:
            ax.plot([r["n_features"] for r in fr], [r[key] for r in fr],
                    "--", color="#7f8c8d", lw=1.1, zorder=2, label="Pareto frontier")
            ax.legend(fontsize=7, loc="lower right")
        ax.set_xscale("log")
        ax.set_xlabel("feature count (log)")
        ax.set_ylabel("cold-LOTO " + ("accuracy" if task == "tomato" else "AUC") + " (best head)")
        ax.set_title(task)
        ax.grid(alpha=0.25, zorder=0)
    fig.suptitle("Claim B: accuracy vs dimensionality (LLM band-math marked ★)", fontsize=10)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=200)
    return path


def main():
    recs = collect()
    if not recs:
        print("no benchmark artifacts found -- run research_loop/run_b1_panel.py first")
        return
    summary = {"exp": "b2_pareto",
               "note": "best head per representation; failed models excluded from the max",
               "records": recs,
               "pareto_tomato_cold_acc": [r["rep"] for r in
                                          pareto([r for r in recs if r["task"] == "tomato"],
                                                 "best_cold_acc")],
               "pareto_milk_cold_auc": [r["rep"] for r in
                                        pareto([r for r in recs if r["task"] == "milk"],
                                               "best_cold_auc")]}
    out = os.path.join(REPO, "00_eda", "b2_pareto.json")
    atomic_write(out, summary)

    for task in ("tomato", "milk"):
        key = "best_cold_acc" if task == "tomato" else "best_cold_auc"
        sub = sorted([r for r in recs if r["task"] == task and r.get(key) is not None],
                     key=lambda r: -r[key])
        if not sub:
            continue
        metric = key.replace("best_", "")
        front = {r["rep"] for r in pareto(sub, key)}
        print("\n=== %s (ranked by %s) ===" % (task, metric))
        print("  %-16s %7s %9s  %-18s %-8s" % ("rep", "nfeat", metric, "best head", "models"))
        for r in sub:
            failed = ("  (%d failed)" % r["n_failed"]) if r["n_failed"] else ""
            print("  %-16s %7d %9.4f  %-18s %-8s%s%s" % (
                r["rep"], r["n_features"], r[key], r.get(key + "_model") or "-",
                r["n_models"], failed, "   <- Pareto" if r["rep"] in front else ""))
    fig = make_figure(recs, os.path.join(REPO, "figures", "b2_pareto.png"))
    print("\nJSON ->", out)
    if fig:
        print("FIG  ->", fig)


if __name__ == "__main__":
    main()
