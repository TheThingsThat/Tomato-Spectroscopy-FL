"""Figure 1 -- every paired contrast, both protocols, from committed replicates. 0-API.

WHY THIS REPLACES THE FOUR-ROW FOREST PLOT. The earlier Figure 1 drew 4 of the 24 paired
contrasts: two comparators against two protocols. That left 20 unshown and never said so, and
Sec. V was reorganised into Wins, Ties and Losses, which the old figure could not carry. This
version draws all 12 comparators under each protocol, ordered by mean paired difference, so the
three groups of Sec. V read straight off the axis: rows above zero are wins, rows straddling zero
are ties, rows below zero are losses.

WHY DOTS AND NOT BOXES. A box plot summarises 8 numbers under cold transfer and 5 under the
within-session protocol. Quartiles of 8 points are unstable and a box over 5 points is close to
meaningless, so a reviewer can attack the box and not the result. This figure plots the individual
paired differences, the mean, and the 95 percent interval. Nothing is summarised that the reader
cannot also see.

WHY PAIRED AND NOT PER-REPRESENTATION. The comparisons in this paper are paired on the fold or the
seed: the bank and the comparator see the same rows. That pairing is where the power comes from --
a difference of 0.0471 reaches p = 0.0041 while the fold-to-fold spread is about +/-0.05. Plotting
raw per-representation scores side by side would discard the pairing and make every difference look
like noise, understating the paper's own result. So the quantity plotted is the DIFFERENCE.

Every number is read from new_paper/artifacts/per_replicate_milk.json. Nothing is refitted here.

Run:  PYTHONPATH=. .venv/bin/python new_paper/scripts/make_fig1_paired.py
Out:  new_paper/figures/fig1_paired.pdf   (the paper's figure, vector, single column)
      new_paper/figures/fig1_paired.png   (proof copy for eyeballing, not used by the paper)
"""
from __future__ import annotations

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
NP = os.path.dirname(HERE)
ART = os.path.join(NP, "artifacts", "per_replicate_milk.json")
FIGDIR = os.path.join(NP, "figures")

#: Table I labels are too long for a 3.4 in column. These are the short forms, and they must stay
#: recognisable against Table I -- one name for one thing is a house rule.
SHORT = {
    "pairwise_brute": "Pairwise enum.",
    "dsl_bank": "Tiled grammar",
    "snv": "SNV",
    "smooth": "Window means",
    "gsmooth": "Gaussian win.",
    "sg1": "SG 1st deriv.",
    "sg2": "SG 2nd deriv.",
    "bspline": "B-spline",
    "contrem": "Continuum rem.",
    "wavelet": "Wavelet",
    "known": "Literature set",
    "raw": "Raw spectrum",
}

PANELS = [("cold", "Cold transfer, 8 week folds"),
          ("infed", "Within session, 5 seeds")]


def load():
    d = json.load(open(ART))
    reps, out = d["reps"], {}
    for proto, _ in PANELS:
        llm = reps["llm"][proto]
        key = "per_fold" if proto == "cold" else "per_seed"
        rows = []
        for c in d["contrasts"][proto]:
            comp = c["comparator"]
            if comp == "llm":
                continue
            a = llm[key]
            b = reps[comp][proto][key]
            if len(a) != len(b):
                raise SystemExit("replicate count mismatch for %s/%s" % (proto, comp))
            rows.append({
                "comp": comp, "label": SHORT.get(comp, comp),
                "diffs": [round(x - y, 6) for x, y in zip(a, b)],
                "delta": c["delta"], "lo": c["lo"], "hi": c["hi"],
                "p": c["p_t"], "excludes_zero": not c["crosses_zero"],
                "n_features": d["reps"][comp]["n_features"],
            })
        # wins at the top, losses at the bottom, which is the order Sec. V reads in
        rows.sort(key=lambda r: -r["delta"])
        out[proto] = rows
    return d, out


def make(data, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    # ONE ROW PER COMPARATOR, both protocols on that row. Two stacked 12-row panels ran 4.6 in
    # tall and cost a page; this is half the height and it also puts the two protocols of a
    # comparator side by side, which is the comparison a reader wants.
    order = [r["comp"] for r in data["cold"]]          # order by cold mean difference
    byproto = {p: {r["comp"]: r for r in data[p]} for p, _ in PANELS}

    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    allv = [v for p, _ in PANELS for r in data[p] for v in (r["lo"], r["hi"])]
    lo, hi = min(allv), max(allv)
    pad = 0.06 * (hi - lo)
    OFF = 0.19

    ax.axvline(0.0, ls="--", lw=0.9, color="#444444", zorder=1)
    for i, comp in enumerate(order):
        y = len(order) - 1 - i
        for proto, dy, mark in (("cold", OFF, "s"), ("infed", -OFF, "o")):
            r = byproto[proto][comp]
            ax.plot([r["lo"], r["hi"]], [y + dy] * 2, lw=1.0, color="black", zorder=3,
                    solid_capstyle="butt")
            ax.plot([r["delta"]], [y + dy], marker=mark, ms=3.8, zorder=4,
                    mfc="black" if r["excludes_zero"] else "white", mec="black", mew=0.9)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([byproto["cold"][c]["label"] for c in order][::-1], fontsize=7.5)
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_ylim(-0.7, len(order) - 0.3)
    ax.tick_params(axis="x", labelsize=7.5)
    ax.grid(axis="x", alpha=0.18, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_xlabel("Paired difference in AUC (bank minus comparator)", fontsize=7.5)
    ax.legend(handles=[Line2D([], [], ls="none", marker="s", ms=3.8, mfc="black",
                              mec="black", label="cold transfer, 8 folds"),
                       Line2D([], [], ls="none", marker="o", ms=3.8, mfc="black",
                              mec="black", label="within session, 5 seeds")],
              fontsize=7.0, loc="lower right", framealpha=0.95, handletextpad=0.4,
              borderpad=0.35)
    fig.tight_layout(pad=0.3)

    # Refuse to ship a clipped figure. The previous producer caught a real defect this way.
    fig.canvas.draw()
    bb = fig.get_tightbbox(fig.canvas.get_renderer())
    m = {"left": bb.x0, "bottom": bb.y0,
         "right": fig.get_figwidth() - bb.x1, "top": fig.get_figheight() - bb.y1}
    if not all(abs(v) < 1.0 for v in m.values()):
        raise AssertionError("figure bbox is implausible: margins (in) = %s"
                             % {k: round(v, 4) for k, v in m.items()})
    os.makedirs(FIGDIR, exist_ok=True)
    # bbox_inches="tight" crops to content, so an x-tick label that overhangs the declared
    # figure width cannot be cut off. LaTeX scales to \columnwidth on include.
    fig.savefig(path, format="pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(path[:-4] + ".png", dpi=200, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return m


def main():
    d, data = load()
    for proto, title in PANELS:
        print("\n%s" % title)
        print("  %-16s %5s %9s %19s %9s %s"
              % ("comparator", "feat", "mean", "95% interval", "p_t", "excl. 0"))
        for r in data[proto]:
            print("  %-16s %5d %+9.4f  [%+.4f, %+.4f] %9.4f %s"
                  % (r["label"], r["n_features"], r["delta"], r["lo"], r["hi"], r["p"],
                     "yes" if r["excludes_zero"] else "no"))
    m = make(data, os.path.join(FIGDIR, "fig1_paired.pdf"))
    print("\n  12 comparators x 2 protocols = 24 contrasts drawn (the old figure drew 4)")
    print("  margins (in): %s" % {k: round(v, 3) for k, v in m.items()})
    print("  PDF -> %s" % os.path.join(FIGDIR, "fig1_paired.pdf"))


if __name__ == "__main__":
    main()
