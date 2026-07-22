"""Schematic: the LLM feature-proposal pipeline.

Clean card idiom, but carrying the mechanism rather than just the sequence:
  - a boundary the data never crosses (the model sees no spectrum, label or score)
  - proposals visibly accepted or rejected, with the reason each one was cut
  - the bank descending across the boundary as programs only, to be compiled client-side

Layout rules, so labels cannot land on top of artwork:
  - square units (aspect equal, figsize matched to the limits), so a circle is a circle and text
    width can actually be reasoned about
  - one card band per lane, y 36-52 and 5.5-15.5; nothing is drawn outside its band except the one
    arrow that is meant to cross
  - every annotation lives INSIDE its card, or in a reserved empty strip; the boundary caption sits
    in a deliberate gap in the dashed rule rather than on top of it

Counts read from exp_003 / exp_030 at draw time, never hardcoded.
Run: PYTHONPATH=. .venv-nvflare/Scripts/python.exe research_loop/plot_llm_pipeline.py [outdir]
"""
from __future__ import annotations

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP3 = os.path.join(ROOT, "research_loop", "experiments", "exp_003_milk_llm", "metrics.json")
WOV = os.path.join(ROOT, "research_loop", "experiments", "exp_030_interpret", "wavelength_overlap.json")
FIGS = os.path.join(ROOT, "paper", "figures")

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "stixsans", "font.size": 9,
    "figure.dpi": 240, "savefig.bbox": "tight", "savefig.pad_inches": 0.08, "pdf.fonttype": 42,
})
DARK, MID, FILL = "#6b1e2a", "#a83a41", "#f7e9ea"          # knowledge side
SLATE, SLATE_F = "#2f5d7c", "#e9f0f6"                       # data side
OK, CUT, BODY, MUT = "#2e7d54", "#b3272d", "#3a3a3a", "#7a6a6b"

W, H = 100.0, 64.0                       # canvas; figsize below is matched so units stay square
BAND_TOP, BAND_BOT = 52.0, 36.0          # the proposal lane's single card band
DEP_TOP, DEP_BOT = 15.5, 5.5             # the deployment lane's single card band
RULE_Y = 26.0                            # the boundary


def card(ax, x, y, w, h, fc=FILL, ec=DARK, lw=1.7, r=0.9, z=2, pad=0.35):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle="round,pad=%.2f,rounding_size=%.2f" % (pad, r),
                                facecolor=fc, edgecolor=ec, lw=lw, zorder=z))


def num(ax, x, y, n, col=DARK, z=6):
    ax.add_patch(Circle((x, y), 1.45, facecolor=col, edgecolor="none", zorder=z))
    ax.text(x, y, str(n), ha="center", va="center", fontsize=8.6, color="white",
            fontweight="bold", zorder=z + 1)


def arr(ax, p, q, col=MID, lw=2.0, z=4):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=13, linewidth=lw,
                                 color=col, zorder=z))


def spectrum(ax, cx, cy, s, col=DARK, ticks=True, z=5):
    t = np.linspace(0, 1, 140)
    c = (0.28 + 0.55 / (1 + np.exp(-12 * (t - 0.55)))
         - 0.16 * np.exp(-((t - 0.80) ** 2) / 0.004)
         - 0.10 * np.exp(-((t - 0.33) ** 2) / 0.006))
    ax.plot(cx - s + t * 2 * s, cy - s * 0.5 + c * s * 1.1, color=col, lw=1.7, zorder=z)
    if ticks:
        for mx in (0.33, 0.62, 0.80):
            ax.plot([cx - s + mx * 2 * s] * 2, [cy - s * 0.55, cy + s * 0.68], color=MID,
                    lw=1.0, ls=(0, (2, 2)), zorder=z)


def main(outdir=FIGS):
    m = json.load(open(EXP3))
    wv = json.load(open(WOV))["milk"]
    req, kept = int(m["llm_calls"]) * int(m["n_per"]), int(m["n_llm_features"])
    hit = int(round(wv["frac_near_known"] * 100))
    cutn = req - kept

    fig, ax = plt.subplots(figsize=(11.6, 11.6 * H / W))
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off"); ax.set_aspect("equal")

    # ---------------- lanes. Card band 36-52 sits inside 30-62 with 4 units of air top and bottom.
    card(ax, 1.5, 30.0, 97, 32.0, "#fbf5f5", "#e3cdcf", lw=1.2, r=1.2, z=1)
    card(ax, 1.5, 2.0, 97, 20.0, SLATE_F, "#cfdeea", lw=1.2, r=1.2, z=1)
    ax.text(3.6, 59.0, "PROPOSAL", fontsize=9.4, color=DARK, fontweight="bold")
    ax.text(3.6, 19.0, "DEPLOYMENT", fontsize=9.4, color=SLATE, fontweight="bold")

    # ---------------- 1 prompt
    card(ax, 3.5, BAND_BOT, 14.5, 16.0)
    num(ax, 5.9, 50.0, 1)
    spectrum(ax, 10.75, 46.2, 2.5)
    ax.text(10.75, 41.5, "Physics prompt", ha="center", fontsize=9.8, color=DARK, fontweight="bold")
    ax.text(10.75, 38.8, "bands + grammar", ha="center", fontsize=8.0, color=BODY)

    # ---------------- 2 LLM
    card(ax, 21.5, BAND_BOT, 14.5, 16.0, MID, DARK, lw=1.9)
    num(ax, 23.9, 50.0, 2, col="#4d1119")
    card(ax, 26.9, 44.2, 3.7, 4.4, "white", "#4d1119", lw=1.5, r=0.2, z=5, pad=0.12)
    for i, wf in enumerate((2.4, 1.7, 2.1)):
        ax.plot([27.5, 27.5 + wf], [47.5 - i * 1.05] * 2, color=MID, lw=1.5, zorder=6)
    ax.text(28.75, 41.5, "LLM proposes", ha="center", fontsize=9.8, color="white", fontweight="bold")
    ax.text(28.75, 38.8, "T = 0.8,  %d x %d" % (m["llm_calls"], m["n_per"]), ha="center",
            fontsize=8.0, color="#ffe6e7")
    arr(ax, (18.5, 44.0), (21.0, 44.0))

    # ---------------- 3 proposals. Program left, verdict right-aligned to the card's inner edge,
    # so the two text columns cannot meet whatever the string lengths turn out to be.
    arr(ax, (36.5, 44.0), (38.5, 44.0))
    props = [("norm_diff(1210,970)", True, ""), ("curvature(1420,1450,1480)", True, ""),
             ("ratio(1500,1450)", False, "duplicate"), ("continuum(1450;1400,1500)", True, "")]
    probe = []
    for i, (t, ok, why) in enumerate(props):
        yy = 48.3 - i * 3.9
        card(ax, 39.0, yy, 25.0, 3.2, "white", OK if ok else CUT, lw=1.3, r=0.4, z=5, pad=0.12)
        probe.append((ax.text(40.0, yy + 1.6, t, ha="left", va="center", fontsize=6.0,
                              family="monospace", color=BODY, zorder=6),
                      ax.text(63.0, yy + 1.6,
                              ("accept" if ok else "reject") + (u" · " + why if why else ""),
                              ha="right", va="center", fontsize=6.4,
                              color=OK if ok else CUT, fontweight="bold", zorder=6)))
    ax.text(51.5, 53.6, "every proposal is checked", ha="center", fontsize=8.0, color=MUT)
    ax.text(51.5, 32.8, "%d asked,  %d cut,  %d kept" % (req, cutn, kept), ha="center",
            fontsize=8.4, color=DARK)

    # ---------------- 4 gates. "never scored" sits inside the card, under a hairline.
    arr(ax, (64.5, 44.0), (66.0, 44.0))
    card(ax, 66.5, BAND_BOT, 14.0, 16.0, "#f2dede", DARK, lw=1.6)
    num(ax, 68.9, 50.0, 3)
    ax.text(74.8, 50.0, "Gates", ha="center", fontsize=9.4, color=DARK, fontweight="bold")
    for j, g in enumerate(["parses", "bands in window", "not a duplicate",
                           "not constant", "row-independent"]):
        ax.text(73.5, 46.8 - j * 1.75, g, ha="center", fontsize=7.0, color=BODY, zorder=5)
    ax.plot([68.5, 78.5], [38.9, 38.9], color=DARK, lw=0.6, alpha=0.45, zorder=5)
    ax.text(73.5, 37.5, "never scored", ha="center", fontsize=7.4, color=CUT, style="italic",
            zorder=5)

    # ---------------- 5 bank
    arr(ax, (81.0, 44.0), (82.5, 44.0))
    card(ax, 83.0, BAND_BOT, 14.0, 16.0)
    num(ax, 85.4, 50.0, 4)
    for k, sh in enumerate((0.7, 0.0, -0.7)):
        card(ax, 87.2 + sh, 44.4 - sh, 5.6, 2.8, ["#eccfd1", "#dda7ab", MID][k], DARK, lw=1.1,
             r=0.3, z=5 + k, pad=0.12)
    ax.text(90.0, 41.0, "Feature bank", ha="center", fontsize=9.8, color=DARK, fontweight="bold")
    ax.text(90.0, 38.5, "%d kept,  %d%% known" % (kept, hit), ha="center", fontsize=7.6, color=BODY)

    # ---------------- boundary: the rule is broken so the caption sits in a gap, not on the line.
    # The gap is sized from the caption's MEASURED width below, not from a guess.
    cap = ax.text(36.0, RULE_Y, "no spectrum, label or score ever crosses upward", ha="center",
                  va="center", fontsize=8.6, color=CUT, zorder=9)
    seg = [ax.plot([1.5, 20.0], [RULE_Y] * 2, color=CUT, lw=1.8, ls=(0, (6, 3.5)), zorder=8)[0],
           ax.plot([52.0, 98.5], [RULE_Y] * 2, color=CUT, lw=1.8, ls=(0, (6, 3.5)), zorder=8)[0]]
    arr(ax, (90.0, 35.5), (90.0, 16.6), col=DARK, lw=2.0, z=9)
    ax.text(88.3, 28.6, "programs only", ha="right", va="center", fontsize=7.6, color=DARK)

    # ---------------- deployment lane
    for i in range(3):
        cx = 4.0 + i * 11.5
        card(ax, cx, DEP_BOT, 9.5, 10.0, "white", SLATE, lw=1.5, r=0.7)
        spectrum(ax, cx + 4.75, 11.2, 2.4, col=SLATE, ticks=False)
        ax.text(cx + 4.75, 7.4, "client %d" % (i + 1), ha="center", fontsize=7.6, color=SLATE)
    ax.text(20.0, 3.4, "raw spectra never leave the client", ha="center", fontsize=7.8, color=SLATE,
            style="italic")

    arr(ax, (37.0, 10.5), (39.5, 10.5), col=SLATE)
    card(ax, 40.0, DEP_BOT, 22.0, 10.0, "white", SLATE, lw=1.6, r=0.8)
    num(ax, 42.4, 13.5, 5, col=SLATE)
    ax.text(51.0, 10.4, "Compile locally", ha="center", fontsize=9.4, color=SLATE, fontweight="bold")
    ax.text(51.0, 7.6, "$f(X)_i = f(x_i)$", ha="center", fontsize=8.4, color=OK)

    arr(ax, (62.5, 10.5), (65.0, 10.5), col=SLATE)
    card(ax, 65.5, DEP_BOT, 27.5, 10.0, "white", SLATE, lw=1.6, r=0.8)
    num(ax, 67.9, 13.5, 6, col=SLATE)
    ax.text(79.2, 10.4, "Linear SVM", ha="center", fontsize=9.4, color=SLATE, fontweight="bold")
    ax.text(79.2, 7.6, "standardised on train split", ha="center", fontsize=7.8, color=BODY)

    # ---------------- measured layout pass. Guessing text widths is what broke this figure before,
    # so the rule is cut to the caption's real extent and every row is checked for overlap.
    fig.canvas.draw()
    inv = ax.transData.inverted()

    def span(t):
        bb = t.get_window_extent(renderer=fig.canvas.get_renderer())
        (x0, _), (x1, _) = inv.transform([(bb.x0, bb.y0), (bb.x1, bb.y1)])
        return x0, x1

    c0, c1 = span(cap)
    seg[0].set_xdata([1.5, c0 - 1.6])
    seg[1].set_xdata([c1 + 1.6, 98.5])
    bad = 0
    for k, (lt, rt) in enumerate(probe):
        l1, r0 = span(lt)[1], span(rt)[0]
        if r0 - l1 < 0.4:
            bad += 1
            print("  OVERLAP row %d: program ends %.2f, verdict starts %.2f" % (k, l1, r0))
    print("caption spans %.1f-%.1f, rule cut to [1.5,%.1f] + [%.1f,98.5]; %d row overlaps"
          % (c0, c1, c0 - 1.6, c1 + 1.6, bad))

    os.makedirs(outdir, exist_ok=True)
    for ext in ("pdf", "png"):
        p = os.path.join(outdir, "fig_llm_feature_pipeline.%s" % ext)
        fig.savefig(p); print("wrote", p)
    plt.close(fig)
    print("requested %d, cut %d, kept %d | %d%% on known bands" % (req, cutn, kept, hit))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else FIGS)
