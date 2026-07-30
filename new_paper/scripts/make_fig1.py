"""Figure 1 -- the four paired contrasts as a forest plot. 0-API, no live LLM call, milk only.

WHY THIS FIGURE EXISTS. Section V reports four paired contrasts of the LLM band-math bank against
the two representations it beats: B-splines and the hand-curated literature index set, under both
protocols. Three of the four intervals exclude zero and one does not. A table of four rows would
let a reader skim past that asymmetry; a forest plot cannot, because the one interval that crosses
zero visibly crosses the zero line. The figure is therefore the honest presentation of the evidence,
not decoration -- it is the reason the body says "the interval contains zero" for the in-fed
B-spline contrast instead of claiming significance on both protocols.

WHY IT RECOMPUTES INSTEAD OF READING A NUMBER OFF AN ARTIFACT. The committed benchmark artifacts
(`research_loop/experiments/exp_020_model_benchmark/bench_milk_*.json`) store only the MEAN and the
standard deviation of each cell. A paired contrast needs the individual replicates -- the per-fold
AUCs under cold-LOTO and the per-seed AUCs in-fed -- and no committed artifact stores them. So this
script refits the three representations with the exact committed protocol functions
(`exp_020_model_benchmark.cold_loto` / `.infed`, via the same `fit_score` and the same ambient-RNG
pin) and keeps every replicate. The replicates are written next to the figure so any claim in the
paper can be checked against them without rerunning anything.

REPLICATION UNITS ARE NOT THE SAME ON THE TWO PROTOCOLS, and conflating them is the easiest way to
misreport this result. cold-LOTO replicates over the 8 WEEK FOLDS; the folds are fixed and every
head used here is seed-deterministic, so the seed-to-seed spread of a cold mean is exactly 0 and
"5 seeds" is not a cold-LOTO sample size. This script asserts that spread is 0 rather than assuming
it. in-fed replicates over 5 SEEDS, which redraw the stratified 70/30 split.

WHY THE COMPARATOR HEADS DIFFER FROM THE BANK'S. Each representation is scored at its own best
deterministic head, which is the convention Table I uses, so the contrast is against the strongest
version of the comparator rather than a handicapped one. That convention favours the comparators
here: their best heads carry more nested head-selection optimism than the bank's, which is 0.0000.

STALENESS IS CHECKED, NOT ASSUMED. The cached replicates carry `exp_020_model_benchmark.env_stamp()`
and are discarded when a load-bearing library moved, because a stale in-fed cell on exactly this
representation (`bspline`, `svm_rbf`) is a defect that already occurred in this repo.

Grayscale by construction: nothing in the figure is encoded by colour. Significance is encoded by
marker fill and stated in text, so the figure survives a black-and-white print of the proceedings.

Re-running is idempotent -- same replicates, same PDF bytes (the PDF carries no creation date).

Run:  PYTHONPATH=. .venv/bin/python new_paper/scripts/make_fig1.py [--recompute]
Out:  new_paper/figures/fig1_contrasts.pdf   (vector, single IEEE column, 3.4 in, 8 pt text)
      new_paper/figures/fig1_contrasts.json  (every replicate and every plotted value)
"""
from __future__ import annotations

import json
import os
import sys
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.dirname(HERE)
REPO = os.path.dirname(PAPER)
if REPO not in sys.path:                       # so the script also runs without PYTHONPATH=.
    sys.path.insert(0, REPO)

from sklearn.metrics import roc_auc_score                                    # noqa: E402
from scipy import stats                                                      # noqa: E402

from research_loop.sweep import load_task, feature_sets                      # noqa: E402
from research_loop.models import make_all_models                             # noqa: E402
from research_loop.exp_020_model_benchmark import (                          # noqa: E402
    fit_score, dual_groups, env_stamp, env_drift)
from research_loop import make_figbench as MFB                               # noqa: E402
from tomato_fl.run_io import atomic_write                                    # noqa: E402

FIGDIR = os.path.join(PAPER, "figures")
PDF = os.path.join(FIGDIR, "fig1_contrasts.pdf")
CACHE = os.path.join(FIGDIR, "fig1_contrasts.json")

#: Committed artifacts whose MEANS this script must reproduce. It cannot read the replicates from
#: them -- they store only mean and sd -- but the means are a checkable contract, and one of these
#: cells is known to be stale (bench_milk_bspline, svm_rbf, infed_auc: committed 0.6942, current
#: 0.6960, from a library-stack change and not from the RNG pin). Table I must carry the recomputed
#: value, because the plotted in-fed B-spline contrast of +0.0539 is the difference against 0.6960.
#: Silently agreeing with a stale artifact, or silently disagreeing with a sound one, are both
#: failures, so every cell is compared and printed.
COMMITTED = {
    "llm": os.path.join(REPO, "00_eda", "figbench_gptoss_milk.json"),
    "bspline": os.path.join(REPO, "research_loop", "experiments", "exp_020_model_benchmark",
                            "bench_milk_bspline.json"),
    "known": os.path.join(REPO, "research_loop", "experiments", "exp_020_model_benchmark",
                          "bench_milk_known.json"),
}

#: The LLM bank under test: 89 programs, hash e420795d852a8a51, built from the committed registry.
BANK_KEY = "gptoss_milk"

#: in-fed replicates. cold-LOTO replicates over folds instead -- see the module docstring.
SEEDS = (0, 1, 2, 3, 4)

#: Best DETERMINISTIC head per (representation, protocol), the same convention as Table I. Written
#: out per protocol because they genuinely differ: `bspline` peaks at `plsda` cold and `svm_rbf`
#: in-fed. Picking one head for both protocols would silently weaken one of the two comparisons.
HEADS = {
    "cold":  {"llm": "lda", "bspline": "plsda",   "known": "lda"},
    "infed": {"llm": "lda", "bspline": "svm_rbf", "known": "lda"},
}

#: Rows of the forest plot, TOP to BOTTOM. Grouped by protocol, and within a group the literature
#: set precedes B-splines so that the ONE contrast whose interval crosses zero (in-fed vs B-spline)
#: lands on the bottom row, where there is clear space below it for the explicit "-0.0025" callout.
ROWS = [
    ("cold",  "known",   "vs literature", "cold transfer"),
    ("cold",  "bspline", "vs B-spline",   "cold transfer"),
    ("infed", "known",   "vs literature", "within session"),
    ("infed", "bspline", "vs B-spline",   "within session"),
]


# --------------------------------------------------------------------------- measurement
def cold_perfold(F, y, g, head, seed):
    """Per-fold cold-LOTO AUC. Same loop as `exp_020_model_benchmark.cold_loto`, replicates kept."""
    out = []
    for h in dual_groups(y, g):
        tr, te = g != h, g == h
        _, s = fit_score(make_all_models(seed)[head], head, F[tr], y[tr], F[te])
        out.append((str(h), float(roc_auc_score(y[te], s))))
    return out


def infed_auc(F, y, g, head, seed, tf=0.3):
    """One in-fed AUC. Byte-for-byte the split and scoring of `exp_020_model_benchmark.infed`."""
    rng = np.random.default_rng(seed)
    te = np.zeros(len(y), bool)
    for c in np.unique(g):
        for cls in (0, 1):
            idx = np.where((g == c) & (y == cls))[0]
            if len(idx):
                te[rng.choice(idx, max(1, int(round(tf * len(idx)))), replace=False)] = True
    _, s = fit_score(make_all_models(seed)[head], head, F[~te], y[~te], F[te])
    return float(roc_auc_score(y[te], s))


def measure():
    """Every replicate this figure needs, plus the provenance a reader would ask for.

    `make_all_models(seed)` constructs the WHOLE 23-head roster on every call and is called once per
    fold, because that is exactly what the committed protocol functions do and matching them is what
    makes these replicates the same numbers Table I reports. The side effect is one sklearn
    deprecation warning per construction -- hundreds of lines that would bury the printed values
    this script exists to expose -- so that one warning class is muted for the measurement only.
    Nothing else is suppressed: a warning about the numerics would still surface.
    """
    warnings.filterwarnings("ignore", category=FutureWarning, module=r"sklearn\.utils\.deprecation")
    X, y, g, wl, primary = load_task("milk")
    fs = feature_sets("milk", X, wl, ["bspline", "known"])
    F = {k: np.nan_to_num(np.asarray(fs[k][0], float), nan=0.0, posinf=0.0, neginf=0.0)
         for k in ("bspline", "known")}
    F["llm"], _, bhash, bsrc = MFB.build_bank(BANK_KEY, X, wl)

    rec = {"dataset": {"n_rows": int(X.shape[0]), "n_bands": int(X.shape[1]),
                       "wl_nm": [float(wl.min()), float(wl.max())],
                       "folds": [str(c) for c in dual_groups(y, g)],
                       "positive_rate": round(float(y.mean()), 4), "primary": primary},
           "bank": {"key": BANK_KEY, "hash": bhash, "source": bsrc,
                    "n_features": int(F["llm"].shape[1])},
           "n_features": {k: int(F[k].shape[1]) for k in F},
           "heads": HEADS, "seeds": list(SEEDS), "env": env_stamp(),
           "cold": {}, "infed": {}}

    for rep in ("llm", "bspline", "known"):
        # COLD: run all 5 seeds only to PROVE the cold mean is seed-invariant, then keep seed 0's
        # per-fold vector as the replicates. If a head ever stopped being deterministic this asserts
        # rather than quietly turning 8 folds into 40 correlated pseudo-replicates.
        head = HEADS["cold"][rep]
        per_seed = []
        for s in SEEDS:
            np.random.seed(s)                                  # the exp_020 ambient-RNG pin
            per_seed.append([v for _, v in cold_perfold(F[rep], y, g, head, s)])
        arr = np.asarray(per_seed, float)                      # (seeds, folds)
        spread = float(np.abs(arr - arr[0]).max())
        if spread != 0.0:
            raise AssertionError(
                "cold head %r on %r is NOT seed-deterministic (max |seed - seed0| = %.3g); the "
                "cold replication unit is the fold and this figure's n=8 would be wrong" % (head, rep, spread))
        rec["cold"][rep] = {"head": head, "per_fold": [round(float(v), 6) for v in arr[0]],
                            "mean": round(float(arr[0].mean()), 6), "seed_spread": spread}

        head = HEADS["infed"][rep]
        vals = []
        for s in SEEDS:
            np.random.seed(s)                                  # the exp_020 ambient-RNG pin
            vals.append(infed_auc(F[rep], y, g, head, s))
        rec["infed"][rep] = {"head": head, "per_seed": [round(v, 6) for v in vals],
                             "mean": round(float(np.mean(vals)), 6),
                             "std": round(float(np.std(vals)), 6)}
    return rec


# --------------------------------------------------------------------------- statistics
def paired(a, b):
    """Paired contrast `a - b`: mean, t-based CI95, paired-t p, Wilcoxon p, win count.

    The CI uses the t quantile, NOT 1.96. At n=5 the difference is not cosmetic -- t(.975, 4) is
    2.776 against 1.96, so a normal interval would be 30% too narrow and would report the in-fed
    B-spline contrast as excluding zero when it does not.

    Wilcoxon is reported because the reader will ask, but at n=5 its two-sided exact p cannot go
    below 2/2**5 = 0.0625 whatever the data, so it can never reach 0.05 in-fed. That is a property
    of the test, not evidence about the bank.
    """
    d = np.asarray(a, float) - np.asarray(b, float)
    n = len(d)
    mean, sd = float(d.mean()), float(d.std(ddof=1))
    half = float(stats.t.ppf(0.975, n - 1)) * sd / np.sqrt(n)
    return {"n": n, "delta": mean, "sd": sd, "lo": mean - half, "hi": mean + half,
            "p_t": float(stats.ttest_rel(a, b).pvalue),
            "p_wilcoxon": float(stats.wilcoxon(d).pvalue),
            "wilcoxon_floor": 2.0 / 2 ** n,
            "wins": int((d > 0).sum()), "crosses_zero": bool((mean - half) <= 0.0 <= (mean + half))}


def crosscheck(rec):
    """Recomputed mean vs the mean stored in the committed artifact, for all six plotted cells."""
    out = []
    for rep, path in COMMITTED.items():
        rows = {r["model"]: r for r in json.load(open(path)).get("rows", [])}
        for proto, key in (("cold", "cold_auc"), ("infed", "infed_auc")):
            head = rec[proto][rep]["head"]
            stored = rows.get(head, {}).get(key)
            here = rec[proto][rep]["mean"]
            d = None if stored is None else round(here - stored, 4) + 0.0
            out.append({"rep": rep, "protocol": proto, "head": head,
                        "committed": stored, "recomputed": round(here, 4),
                        "delta": 0.0 if d == 0 else d,        # collapse -0.0, which reads as drift
                        "artifact": os.path.relpath(path, REPO)})
    return out


def contrasts(rec):
    """The four plotted contrasts, TOP row first, each carrying its own replicate vectors."""
    out = []
    for proto, rep, lab1, lab2 in ROWS:
        key = "per_fold" if proto == "cold" else "per_seed"
        a, b = rec[proto]["llm"][key], rec[proto][rep][key]
        c = paired(a, b)
        c.update({"protocol": proto, "comparator": rep, "label_1": lab1, "label_2": lab2,
                  "unit": "week fold" if proto == "cold" else "seed",
                  "head_llm": rec[proto]["llm"]["head"], "head_comparator": rec[proto][rep]["head"],
                  "mean_llm": rec[proto]["llm"]["mean"], "mean_comparator": rec[proto][rep]["mean"],
                  "replicates_llm": a, "replicates_comparator": b})
        out.append(c)
    return out


# --------------------------------------------------------------------------- figure
def make_figure(cs, path):
    """Forest plot, single IEEE column. Monochrome, 8 pt floor, nothing encoded by colour."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # fonttype 42 embeds TrueType outlines rather than Type-3, which IEEE PDF-eXpress requires.
    matplotlib.rcParams.update({
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 0.0, "lines.solid_capstyle": "butt",
    })

    # Fixed geometry, NOT `bbox_inches="tight"`: the paper includes this at `width=\columnwidth`,
    # so a tight box of unpredictable size would rescale the figure and with it every font, and the
    # 8 pt floor the venue requires would stop being a property of the file. The margins are checked
    # below instead.
    fig = plt.figure(figsize=(3.4, 2.38))
    ax = fig.add_axes((0.305, 0.239, 0.670, 0.730))

    ys = list(range(len(cs) - 1, -1, -1))                       # cs[0] is the TOP row
    xlo, xhi = -0.018, 0.136

    # Half-plane favouring the comparator. Grey, not coloured: the whisker of the one contrast
    # whose interval contains zero visibly ENTERS this band, which is the point of the figure.
    ax.axvspan(xlo, 0.0, facecolor="0.90", edgecolor="none", zorder=0)
    ax.axvline(0.0, color="0.15", lw=0.9, ls=(0, (3, 2)), zorder=1)

    for c, yy in zip(cs, ys):
        sig = not c["crosses_zero"]
        ax.plot([c["lo"], c["hi"]], [yy, yy], color="black", lw=1.0, zorder=3)
        for xcap in (c["lo"], c["hi"]):                          # explicit end caps
            ax.plot([xcap, xcap], [yy - 0.13, yy + 0.13], color="black", lw=1.0, zorder=3)
        ax.plot([c["delta"]], [yy], marker="s", ms=4.2, mew=0.9, color="black",
                mfc="black" if sig else "white", zorder=4)
        # Right-aligned numeric column, ABOVE each interval so it can never overlap a whisker and
        # can never be clipped by the right spine.
        ax.text(xhi - 0.004, yy + 0.27, "%+.4f   p = %.4f" % (c["delta"], c["p_t"]),
                ha="right", va="center", fontsize=8, color="black", zorder=5)

    # The crossing is 0.0025 AUC wide -- about 2.5 pt on the page. Say it in words too, below the
    # bottom row, so the fact does not depend on a reader resolving a 2.5 pt overhang in print.
    bot = cs[-1]
    if bot["crosses_zero"]:
        ax.annotate("interval reaches %+.4f" % bot["lo"], xy=(bot["lo"], ys[-1] - 0.14),
                    xytext=(0.006, ys[-1] - 0.45), fontsize=8, color="black", va="center",
                    ha="left", zorder=5,
                    arrowprops=dict(arrowstyle="-", lw=0.6, color="0.35",
                                    shrinkA=1.5, shrinkB=1.5))

    ax.axhline(1.5, color="0.75", lw=0.6, zorder=1)              # cold-LOTO above, in-fed below
    ax.set_yticks(ys)
    ax.set_yticklabels(["%s\n%s" % (c["label_1"], c["label_2"]) for c in cs], linespacing=1.25)
    ax.set_xticks([0.00, 0.05, 0.10])
    ax.set_xticklabels(["0.00", "0.05", "0.10"])
    ax.set_xlim(xlo, xhi)
    ax.set_ylim(-0.70, len(cs) - 1 + 0.58)
    ax.tick_params(axis="y", pad=2.0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("0.15")

    # The axis caption is centred on the FIGURE, not on the axes: the axes start 25% in to leave
    # room for the row labels, so an `xlabel` long enough to be informative would run off the right
    # edge of the page. (It did, until this was changed.)
    fig.text(0.5, 0.118, "Paired difference in AUC (bank minus comparator)",
             ha="center", va="center", fontsize=8)
    fig.text(0.5, 0.048, "filled marker: 95% interval excludes zero",
             ha="center", va="center", fontsize=8)

    # CLIPPING IS CHECKED, NOT EYEBALLED. A y label one character too long is invisible in a
    # thumbnail and fatal in print -- "cold-LOTO" silently rendered as "old-LOTO" during drafting.
    # The tight bbox of everything drawn must sit inside the canvas, with a real margin.
    fig.canvas.draw()
    tb = fig.get_tightbbox(fig.canvas.get_renderer())
    w, h = fig.get_size_inches()
    margins = {"left": float(tb.x0), "bottom": float(tb.y0),
               "right": float(w - tb.x1), "top": float(h - tb.y1)}
    if min(margins.values()) < 0.005:
        raise AssertionError("figure content is clipped or flush with the canvas edge; "
                             "margins (in) = %s" % {k: round(v, 4) for k, v in margins.items()})

    os.makedirs(os.path.dirname(path), exist_ok=True)
    # CreationDate=None keeps the bytes identical across runs, so "idempotent" is checkable with
    # a checksum rather than by eye.
    fig.savefig(path, format="pdf",
                metadata={"Title": "Figure 1 - paired differences", "Creator": __file__,
                          "Producer": "matplotlib", "CreationDate": None})
    fig.savefig(path[:-4] + ".png", format="png", dpi=600)       # proof copy, not the paper's figure
    plt.close(fig)
    # Reported from the figure itself, never retyped: a stated size that drifted from the real one
    # would be a false compliance claim about a venue requirement.
    return {"pdf": os.path.relpath(path, REPO), "size_in": [round(float(w), 3), round(float(h), 3)],
            "min_font_pt": 8, "monochrome": True,
            "margins_in": {k: round(v, 4) for k, v in margins.items()}}


# --------------------------------------------------------------------------- driver
def load_or_measure(recompute=False):
    """Cached replicates when the library stack has not moved, fresh measurement otherwise."""
    if not recompute and os.path.exists(CACHE):
        rec = json.load(open(CACHE))
        drift = env_drift(rec.get("env"))
        if not drift:
            print("cache HIT  %s (env matches)" % os.path.relpath(CACHE, REPO))
            return rec
        print("cache STALE %s -- recomputing:" % os.path.relpath(CACHE, REPO))
        for k, old, new in drift:
            print("     %-14s cached=%s  current=%s" % (k, old, new))
    print("measuring replicates (refit, ~1 min) ...")
    return measure()


def main(recompute=False):
    rec = load_or_measure(recompute)
    cs = contrasts(rec)
    rec["contrasts"] = cs
    rec["crosscheck_vs_committed"] = crosscheck(rec)
    rec["figure"] = make_figure(cs, PDF)
    atomic_write(CACHE, rec)

    d = rec["dataset"]
    print("\nmilk: %d rows x %d bands (%.0f-%.0f nm), positive rate %.4f, folds %s"
          % (d["n_rows"], d["n_bands"], d["wl_nm"][0], d["wl_nm"][1], d["positive_rate"],
             ",".join(d["folds"])))
    print("bank %s  hash %s  %d features  <- %s"
          % (rec["bank"]["key"], rec["bank"]["hash"], rec["bank"]["n_features"], rec["bank"]["source"]))
    print("n_features: " + "  ".join("%s=%d" % (k, v) for k, v in sorted(rec["n_features"].items())))

    print("\nreplicate AUCs (the numbers every plotted interval is computed from)")
    for proto, key, unit in (("cold", "per_fold", "week fold"), ("infed", "per_seed", "seed")):
        print("  %s  (unit = %s)" % ("cold-LOTO" if proto == "cold" else "in-fed   ", unit))
        for rep in ("llm", "known", "bspline"):
            r = rec[proto][rep]
            print("    %-8s %-10s mean=%.4f  %s"
                  % (rep, r["head"], r["mean"], [round(v, 4) for v in r[key]]))

    print("\nPLOTTED VALUES (top row first)")
    print("  %-32s %8s %8s %9s %20s %8s %8s %5s"
          % ("row", "AUC bank", "AUC cmp", "delta", "CI95 (t)", "p_t", "p_wilc", "wins"))
    for c in cs:
        print("  %-32s %8.4f %8.4f %+9.4f  [%+.4f,%+.4f] %8.4f %8.4f  %d/%d%s"
              % ("%s, %s" % (c["label_1"], c["label_2"]), c["mean_llm"], c["mean_comparator"],
                 c["delta"], c["lo"], c["hi"], c["p_t"], c["p_wilcoxon"], c["wins"], c["n"],
                 "   <- INTERVAL CONTAINS ZERO" if c["crosses_zero"] else ""))
    print("  Wilcoxon two-sided exact floor: n=8 -> %.4f, n=5 -> %.4f (a test property, not evidence)"
          % (2 / 2 ** 8, 2 / 2 ** 5))

    print("\nCROSS-CHECK against the committed artifacts (mean of the same replicates)")
    stale = [x for x in rec["crosscheck_vs_committed"] if x["delta"] not in (0.0, None)]
    for x in rec["crosscheck_vs_committed"]:
        print("  %-8s %-6s %-10s committed=%s  recomputed=%.4f  delta=%+.4f%s"
              % (x["rep"], x["protocol"], x["head"],
                 "n/a" if x["committed"] is None else "%.4f" % x["committed"],
                 x["recomputed"], x["delta"] or 0.0,
                 "   <- ARTIFACT IS STALE, use the recomputed value" if x in stale else ""))
    print("  %d of %d cells reproduce exactly." % (len(rec["crosscheck_vs_committed"]) - len(stale),
                                                   len(rec["crosscheck_vs_committed"])))

    f = rec["figure"]
    print("\nfigure %.2f x %.2f in, all text %d pt, monochrome; unclipped margins (in): "
          % (f["size_in"][0], f["size_in"][1], f["min_font_pt"])
          + "  ".join("%s=%.3f" % (k, v) for k, v in sorted(f["margins_in"].items())))
    print("PDF  -> %s" % PDF)
    print("PNG  -> %s   (proof copy for eyeballing, not the paper's figure)" % (PDF[:-4] + ".png"))
    print("JSON -> %s" % CACHE)
    return rec


if __name__ == "__main__":
    main(recompute="--recompute" in sys.argv[1:])
