"""afe.analyze - the final comparison step.

Reads the SQLite ledger + metrics.json and emits:
  1. a comparison table (markdown + LaTeX): best cold-transfer accuracy, delta vs the B-spline
     baseline and vs knowledge-only, resource cost (LLM calls, candidates, wall time), and a
     genuine-improvement / parity / worse flag per strategy;
  2. a convergence view: best-so-far fitness vs LLM-call index, averaged over the outer folds,
     one line per strategy (best_so_far is read from the decisions table);
  3. a per-head breakdown so a single lucky/unlucky head cannot masquerade as a representation effect.

Run: PYTHONPATH=. .venv-nvflare/Scripts/python.exe -m research_loop.afe.analyze [--out <dir>]
"""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict

import numpy as np

from research_loop.afe.common import EVAL_HEADS, MARGIN
from research_loop.afe.ledger import Ledger

OUT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "experiments",
                                   "afe_strategy_comparison"))
ORDER = ["knowledge_only", "caafe", "octree", "llm_fe", "drsr"]
NICE = {"knowledge_only": "Knowledge-only (Family A)", "caafe": "CAAFE (Family B)",
        "octree": "OCTree (Family B)", "llm_fe": "LLM-FE (Family C)", "drsr": "DrSR (Family D)"}


def _mean_over_folds(ledger, strategy):
    rows = ledger.query("SELECT mean_acc FROM results WHERE strategy=? AND mean_acc IS NOT NULL", (strategy,))
    vals = [r[0] for r in rows]
    return (float(np.mean(vals)), float(np.std(vals)), len(vals)) if vals else (float("nan"), float("nan"), 0)


def _cost(ledger, strategy):
    r = ledger.query("SELECT COALESCE(SUM(n_calls),0), COALESCE(SUM(n_candidates),0), "
                     "COALESCE(SUM(wall_s),0) FROM runs WHERE strategy=?", (strategy,))
    return r[0] if r else (0, 0, 0.0)


def _per_head(ledger, strategy):
    rows = ledger.query("SELECT per_head FROM results WHERE strategy=?", (strategy,))
    acc = defaultdict(list)
    for (blob,) in rows:
        d = json.loads(blob)
        for h in EVAL_HEADS:
            if h in d and d[h] == d[h]:
                acc[h].append(d[h])
    return {h: float(np.mean(v)) for h, v in acc.items() if v}


def _convergence(ledger, strategy, grid):
    """Average best-so-far over folds onto a common call grid (step interpolation)."""
    folds = ledger.query("SELECT DISTINCT fold FROM decisions WHERE strategy=?", (strategy,))
    curves = []
    for (fold,) in folds:
        pts = ledger.query("SELECT call_ix,best_so_far FROM decisions WHERE strategy=? AND fold=? "
                           "AND best_so_far IS NOT NULL ORDER BY call_ix", (strategy, fold))
        if not pts:
            continue
        xs = np.array([p[0] for p in pts], float)
        ys = np.maximum.accumulate(np.array([p[1] for p in pts], float))  # monotone best-so-far
        curves.append(np.array([ys[np.searchsorted(xs, gx, "right") - 1] if gx >= xs[0] else np.nan
                                for gx in grid]))
    if not curves:
        return None
    return np.nanmean(np.vstack(curves), axis=0)


def _fmt(x, nd=4):
    return "--" if x is None or (isinstance(x, float) and x != x) else ("%.*f" % (nd, x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    led = Ledger(os.path.join(args.out, "afe_runs.sqlite"))
    meta = {}
    mpath = os.path.join(args.out, "metrics.json")
    if os.path.exists(mpath):
        meta = json.load(open(mpath))

    bspline, _, _ = _mean_over_folds(led, "bspline")
    raw, _, _ = _mean_over_folds(led, "raw")
    ko, _, _ = _mean_over_folds(led, "knowledge_only")

    # ---------------- comparison table
    header = ["strategy", "cold acc", "fold sd", "d vs B-spline", "d vs know-only",
              "LLM calls", "cands", "wall s", "verdict"]
    rows = []
    for s in ORDER:
        mean, sd, n = _mean_over_folds(led, s)
        calls, cands, wall = _cost(led, s)
        dv = None if mean != mean else mean - bspline
        dk = None if (mean != mean or ko != ko) else mean - ko
        verdict = "--" if dv is None else ("improves" if dv > MARGIN else "worse" if dv < -MARGIN else "parity")
        rows.append([NICE.get(s, s), _fmt(mean), _fmt(sd), _fmt(dv, 4) if dv is None else "%+.4f" % dv,
                     "--" if dk is None else "%+.4f" % dk, str(int(calls)), str(int(cands)),
                     "%.0f" % wall, verdict])

    md = ["## AFE strategy comparison (tomato, nested LOTO, %s, single seed)"
          % meta.get("backbone", "?"),
          "",
          "Baselines under the identical protocol: **B-spline %s**, raw spectrum %s. "
          "Budget %s LLM calls/fold. Genuine improvement = beats B-spline by >%.2f; parity = within +/-%.2f."
          % (_fmt(bspline), _fmt(raw), meta.get("budget_calls", "?"), MARGIN, MARGIN),
          "",
          "| " + " | ".join(header) + " |",
          "|" + "|".join(["---"] * len(header)) + "|"]
    md += ["| " + " | ".join(r) + " |" for r in rows]
    md += ["", "Every number is the mean tomato accuracy across the 10 held-out heads, meaned over the "
           "4 outer folds. Strategies B-D use training labels for their fitness signal and so, unlike "
           "knowledge-only, are not data-independent / federated-legal."]
    md_txt = "\n".join(md)
    print(md_txt)
    open(os.path.join(args.out, "comparison_table.md"), "w").write(md_txt)

    # ---------------- LaTeX
    tex = ["% auto-generated by research_loop/afe/analyze.py",
           "\\begin{tabular}{lrrrrrrl}", "\\toprule",
           "Strategy & Acc & $\\Delta$B-spl & $\\Delta$KO & Calls & Cands & Verdict \\\\", "\\midrule"]
    for s in ORDER:
        mean, sd, n = _mean_over_folds(led, s)
        calls, cands, wall = _cost(led, s)
        dv = None if mean != mean else mean - bspline
        dk = None if (mean != mean or ko != ko) else mean - ko
        verdict = "--" if dv is None else ("improves" if dv > MARGIN else "worse" if dv < -MARGIN else "parity")
        tex.append("%s & %s & %s & %s & %d & %d & %s \\\\" % (
            NICE.get(s, s).split(" (")[0], _fmt(mean, 3),
            "--" if dv is None else "%+.3f" % dv, "--" if dk is None else "%+.3f" % dk,
            int(calls), int(cands), verdict))
    tex += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(args.out, "comparison_table.tex"), "w").write("\n".join(tex))

    # ---------------- per-head breakdown
    ph_lines = ["", "### Per-head cold-transfer accuracy (mean over folds)", "",
                "| head | " + " | ".join(NICE.get(s, s).split(" (")[0] for s in ORDER) + " | B-spline |",
                "|" + "|".join(["---"] * (len(ORDER) + 2)) + "|"]
    ph = {s: _per_head(led, s) for s in ORDER + ["bspline"]}
    for h in EVAL_HEADS:
        cells = [_fmt(ph[s].get(h), 3) for s in ORDER] + [_fmt(ph["bspline"].get(h), 3)]
        ph_lines.append("| %s | %s |" % (h, " | ".join(cells)))
    open(os.path.join(args.out, "per_head_table.md"), "w").write("\n".join(ph_lines))

    # ---------------- convergence figure
    try:
        _plot_convergence(led, args.out, bspline, ko)
    except Exception as e:                                # noqa: BLE001
        print("convergence plot skipped:", e)

    led.close()
    print("\nwrote: comparison_table.md/.tex, per_head_table.md, convergence.png/pdf in\n  %s" % args.out)


def _plot_convergence(led, out, bspline, ko):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                         "font.size": 9, "figure.dpi": 200, "savefig.bbox": "tight", "pdf.fonttype": 42})
    grid = np.arange(1, 21)
    colors = {"knowledge_only": "#9aa0a6", "caafe": "#2f8f9d", "octree": "#3f7cac",
              "llm_fe": "#d9646a", "drsr": "#a83a41"}
    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    xend = grid[-1]
    for s in ORDER:
        c = _convergence(led, s, grid)
        if c is None:
            continue
        col = colors.get(s, "#333")
        ax.plot(grid, c, marker="o", ms=3, lw=1.4, color=col, label=NICE.get(s, s).split(" (")[0])
        held, _, _ = _mean_over_folds(led, s)          # held-out accuracy the dev curve actually delivered
        if held == held and np.isfinite(c[-1]):
            ax.plot([xend + 0.6], [held], marker="*", ms=11, color=col, zorder=5,
                    markeredgecolor="white", markeredgewidth=0.6)
            ax.annotate("", xy=(xend + 0.6, held), xytext=(xend, c[-1]),
                        arrowprops=dict(arrowstyle="->", color=col, lw=0.8, alpha=0.7))
    if bspline == bspline:
        ax.axhline(bspline, ls=(0, (5, 3)), lw=1.1, color="#333", label="B-spline (held-out)")
    if ko == ko:
        pass
    ax.set_xlabel("LLM call index within a fold  →  final held-out ($\\bigstar$)")
    ax.set_ylabel("tomato accuracy")
    ax.set_title("Strategies climb the dev-fitness curve, but it does not transfer\n"
                 "(line = best dev cross-validation fitness; star = mean held-out accuracy)", fontsize=8.5)
    ax.set_xlim(0.5, xend + 2.0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(axis="y", alpha=0.25, lw=0.5); ax.legend(frameon=False, fontsize=7, loc="lower right")
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, "convergence.%s" % ext))
    plt.close(fig)


if __name__ == "__main__":
    main()
