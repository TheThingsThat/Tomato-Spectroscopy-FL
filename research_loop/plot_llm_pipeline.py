"""Schematic: the LLM feature-proposal pipeline.

Clean card idiom, but carrying the mechanism rather than just the sequence:
  - a boundary the data never crosses (the model sees no spectrum, label or score)
  - proposals visibly accepted or rejected, with the reason each one was cut
  - the bank descending across the boundary as programs only, to be compiled client-side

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
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon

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


def card(ax, x, y, w, h, fc=FILL, ec=DARK, lw=1.7, r=0.9, z=2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.35,rounding_size=%.2f" % r,
                                facecolor=fc, edgecolor=ec, lw=lw, zorder=z))


def num(ax, x, y, n, col=DARK, z=6):
    ax.add_patch(Circle((x, y), 1.45, facecolor=col, edgecolor="none", zorder=z))
    ax.text(x, y, str(n), ha="center", va="center", fontsize=8.6, color="white",
            fontweight="bold", zorder=z + 1)


def arr(ax, p, q, col=MID, lw=2.0, z=4, style="-|>", rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=13, linewidth=lw,
                                 color=col, zorder=z, connectionstyle="arc3,rad=%.2f" % rad))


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

    fig, ax = plt.subplots(figsize=(11.6, 6.4))
    ax.set_xlim(0, 100); ax.set_ylim(0, 64); ax.axis("off")

    # ---------------- lanes
    card(ax, 1.5, 29.5, 97, 32.5, "#fbf5f5", "#e3cdcf", lw=1.2, r=1.2, z=1)
    card(ax, 1.5, 2.6, 97, 22.0, SLATE_F, "#cfdeea", lw=1.2, r=1.2, z=1)
    ax.text(3.6, 59.4, "PROPOSAL", fontsize=9.4, color=DARK, fontweight="bold")
    ax.text(3.6, 22.2, "DEPLOYMENT", fontsize=9.4, color=SLATE, fontweight="bold")

    # ---------------- 1 prompt
    card(ax, 4, 38.5, 15.5, 15.0)
    num(ax, 6.6, 51.4, 1)
    spectrum(ax, 11.8, 48.0, 2.5)
    ax.text(11.8, 43.4, "Physics prompt", ha="center", fontsize=9.8, color=DARK, fontweight="bold")
    ax.text(11.8, 40.4, "bands + grammar", ha="center", fontsize=8.0, color=BODY)

    # ---------------- 2 LLM
    card(ax, 23, 38.5, 15.5, 15.0, MID, DARK, lw=1.9)
    num(ax, 25.6, 51.4, 2, col="#4d1119")
    ax.add_patch(FancyBboxPatch((28.9, 45.4), 3.7, 4.4, boxstyle="round,pad=0.12,rounding_size=0.2",
                                facecolor="white", edgecolor="#4d1119", lw=1.5, zorder=5))
    for i, wf in enumerate((2.4, 1.7, 2.1)):
        ax.plot([29.5, 29.5 + wf], [48.7 - i * 1.05] * 2, color=MID, lw=1.5, zorder=6)
    ax.text(30.8, 43.4, "LLM proposes", ha="center", fontsize=9.8, color="white", fontweight="bold")
    ax.text(30.8, 40.4, "T = 0.8,  %d x %d" % (m["llm_calls"], m["n_per"]), ha="center",
            fontsize=8.0, color="#ffe6e7")
    arr(ax, (19.9, 46.0), (22.6, 46.0))

    # ---------------- 3 proposals, accepted / rejected
    arr(ax, (38.9, 46.0), (39.6, 46.0))
    props = [("norm_diff(1210,970)", True, ""), ("curvature(1420,1450,1480)", True, ""),
             ("ratio(1500,1450)", False, "duplicate"), ("continuum(1450;1400,1500)", True, "")]
    for i, (t, ok, why) in enumerate(props):
        yy = 52.2 - i * 4.0
        card(ax, 40, yy, 19.0, 3.2, "white", OK if ok else CUT, lw=1.3, r=0.4, z=5)
        ax.text(49.5, yy + 1.6, t, ha="center", va="center", fontsize=6.4, family="monospace",
                color=BODY, zorder=6)
        ax.text(60.3, yy + 1.6, "accept" if ok else "reject", ha="left", va="center", fontsize=6.8,
                color=OK if ok else CUT, fontweight="bold", zorder=6)
        if why:
            ax.text(60.3, yy - 0.5, why, ha="left", va="center", fontsize=6.0, color=CUT,
                    style="italic", zorder=6)
    ax.text(49.5, 56.6, "every proposal is checked", ha="center", fontsize=8.0, color=MUT)
    ax.text(49.5, 34.6, "%d asked,  %d cut,  %d kept" % (req, cutn, kept), ha="center",
            fontsize=8.4, color=DARK)

    # gates: a card rather than a funnel, so nothing clips at the taper
    card(ax, 68.5, 38.5, 14.0, 15.0, "#f2dede", DARK, lw=1.6)
    num(ax, 71.1, 51.4, 3)
    ax.text(75.5, 51.4, "Gates", ha="center", fontsize=9.4, color=DARK, fontweight="bold")
    for j, g in enumerate(["parses", "bands in window", "not a duplicate",
                           "not constant", "row-independent"]):
        ax.text(75.5, 47.6 - j * 2.1, g, ha="center", fontsize=7.0, color=BODY, zorder=5)
    ax.text(75.5, 36.4, "never scored", ha="center", fontsize=7.4, color=CUT, style="italic")

    # ---------------- 4 bank
    card(ax, 85, 38.5, 13.5, 15.0)
    num(ax, 87.4, 51.4, 4)
    for k, sh in enumerate((0.7, 0.0, -0.7)):
        card(ax, 88.8 + sh, 45.4 - sh, 5.6, 2.8, ["#eccfd1", "#dda7ab", MID][k], DARK, lw=1.1,
             r=0.3, z=5 + k)
    ax.text(91.7, 42.2, "Feature bank", ha="center", fontsize=9.8, color=DARK, fontweight="bold")
    ax.text(91.7, 39.6, "%d kept,  %d%% known" % (kept, hit), ha="center", fontsize=7.6,
            color=BODY)
    arr(ax, (83.0, 46.0), (84.6, 46.0))

    # ---------------- boundary
    ax.plot([1.5, 98.5], [27.0, 27.0], color=CUT, lw=1.8, ls=(0, (6, 3.5)), zorder=8)
    ax.text(31, 28.1, "no spectrum, label or score ever crosses upward", fontsize=8.6, color=CUT,
            zorder=9)
    arr(ax, (91.7, 38.0), (91.7, 22.6), col=DARK, lw=2.0, z=9)
    ax.text(93.1, 30.6, "programs only", fontsize=7.6, color=DARK, rotation=90, va="center")

    # ---------------- deployment lane
    for i in range(3):
        cx = 5 + i * 12.0
        card(ax, cx, 6.5, 10.5, 10.5, "white", SLATE, lw=1.5, r=0.7)
        spectrum(ax, cx + 5.25, 11.4, 2.4, col=SLATE, ticks=False)
        ax.text(cx + 5.25, 8.0, "client %d" % (i + 1), ha="center", fontsize=7.6, color=SLATE)
    ax.text(20.5, 4.2, "raw spectra never leave the client", ha="center", fontsize=7.8, color=SLATE,
            style="italic")

    card(ax, 45, 6.5, 20, 10.5, "white", SLATE, lw=1.6, r=0.8)
    num(ax, 47.6, 14.6, 5, col=SLATE)
    ax.text(55, 12.0, "Compile locally", ha="center", fontsize=9.4, color=SLATE, fontweight="bold")
    ax.text(55, 8.8, "$f(X)_i = f(x_i)$", ha="center", fontsize=8.4, color=OK)
    arr(ax, (41.2, 11.7), (44.6, 11.7), col=SLATE)

    card(ax, 70, 6.5, 26.5, 10.5, "white", SLATE, lw=1.6, r=0.8)
    num(ax, 72.6, 14.6, 6, col=SLATE)
    ax.text(83.5, 12.0, "Linear SVM", ha="center", fontsize=9.4, color=SLATE, fontweight="bold")
    ax.text(83.5, 8.8, "standardised on train split", ha="center", fontsize=7.8, color=BODY)
    arr(ax, (65.4, 11.7), (69.6, 11.7), col=SLATE)

    os.makedirs(outdir, exist_ok=True)
    for ext in ("pdf", "png"):
        p = os.path.join(outdir, "fig_llm_feature_pipeline.%s" % ext)
        fig.savefig(p); print("wrote", p)
    plt.close(fig)
    print("requested %d, cut %d, kept %d | %d%% on known bands" % (req, cutn, kept, hit))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else FIGS)
