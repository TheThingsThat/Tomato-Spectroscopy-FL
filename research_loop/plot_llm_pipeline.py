"""Schematic: the LLM feature-proposal pipeline, as five numbered cards.

Deliberately plain: one icon, one title and one short caption per step, with the federated
guarantee on a single footer line. Counts read from exp_003 / exp_030, never hardcoded.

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
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP3 = os.path.join(ROOT, "research_loop", "experiments", "exp_003_milk_llm", "metrics.json")
WOV = os.path.join(ROOT, "research_loop", "experiments", "exp_030_interpret", "wavelength_overlap.json")
FIGS = os.path.join(ROOT, "paper", "figures")

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "stixsans", "font.size": 9,
    "figure.dpi": 240, "savefig.bbox": "tight", "savefig.pad_inches": 0.08, "pdf.fonttype": 42,
})
DARK, MID, FILL = "#6b1e2a", "#a83a41", "#f7e9ea"
BODY, MUT = "#3a3a3a", "#7a6a6b"


# ------------------------------------------------------------------ icons
def ic_spectrum(ax, cx, cy, s):
    t = np.linspace(0, 1, 140)
    c = (0.28 + 0.55 / (1 + np.exp(-12 * (t - 0.55)))
         - 0.16 * np.exp(-((t - 0.80) ** 2) / 0.004)
         - 0.10 * np.exp(-((t - 0.33) ** 2) / 0.006))
    ax.plot(cx - s + t * 2 * s, cy - s * 0.55 + c * s * 1.2, color=DARK, lw=2.0, zorder=4)
    for mx in (0.33, 0.62, 0.80):
        ax.plot([cx - s + mx * 2 * s] * 2, [cy - s * 0.6, cy + s * 0.72], color=MID, lw=1.1,
                ls=(0, (2, 2)), zorder=4)


def ic_code(ax, cx, cy, s):
    ax.add_patch(FancyBboxPatch((cx - s * 0.72, cy - s * 0.8), s * 1.44, s * 1.6,
                                boxstyle="round,pad=0.06,rounding_size=0.10",
                                facecolor="white", edgecolor=DARK, lw=1.8, zorder=4))
    for i, wfrac in enumerate((0.78, 0.55, 0.68, 0.42)):
        ax.plot([cx - s * 0.5, cx - s * 0.5 + s * wfrac], [cy + s * 0.42 - i * s * 0.36] * 2,
                color=MID, lw=1.7, solid_capstyle="round", zorder=5)


def ic_funnel(ax, cx, cy, s):
    ax.add_patch(Polygon([[cx - s * 0.85, cy + s * 0.8], [cx + s * 0.85, cy + s * 0.8],
                          [cx + s * 0.16, cy - s * 0.1], [cx + s * 0.16, cy - s * 0.72],
                          [cx - s * 0.16, cy - s * 0.72], [cx - s * 0.16, cy - s * 0.1]],
                         closed=True, facecolor=MID, edgecolor=DARK, lw=1.4, zorder=4))


def ic_stack(ax, cx, cy, s):
    for k, sh in enumerate((0.30, 0.0, -0.30)):
        ax.add_patch(FancyBboxPatch((cx - s * 0.75 + sh * s, cy - s * 0.62 - sh * s),
                                    s * 1.25, s * 1.15,
                                    boxstyle="round,pad=0.05,rounding_size=0.10",
                                    facecolor=["#e8c4c7", "#d79aa0", MID][k],
                                    edgecolor=DARK, lw=1.3, zorder=4 + k))


def ic_check(ax, cx, cy, s):
    ax.add_patch(Circle((cx, cy), s * 0.86, facecolor=MID, edgecolor=DARK, lw=1.6, zorder=4))
    ax.plot([cx - s * 0.40, cx - s * 0.10, cx + s * 0.44],
            [cy + s * 0.04, cy - s * 0.30, cy + s * 0.38],
            color="white", lw=3.0, solid_capstyle="round", solid_joinstyle="round", zorder=5)


def main(outdir=FIGS):
    m = json.load(open(EXP3))
    wv = json.load(open(WOV))["milk"]
    req, kept = int(m["llm_calls"]) * int(m["n_per"]), int(m["n_llm_features"])
    hit = int(round(wv["frac_near_known"] * 100))

    steps = [
        (ic_spectrum, "Physics prompt", ["Named chromophore bands", "and a grammar. No data."]),
        (ic_code, "LLM proposes", ["%s at T = 0.8." % m["model"], "%d calls, %d asked each."
                                   % (m["llm_calls"], m["n_per"])]),
        (ic_funnel, "Validate & filter", ["Parse, drop duplicates,", "check row-independence."]),
        (ic_stack, "Feature bank", ["%d programs kept." % kept, "%d%% on known bands." % hit]),
        (ic_check, "Compile & classify", ["Run on each client's own", "spectra, then a linear SVM."]),
    ]

    fig, ax = plt.subplots(figsize=(11.4, 4.6))
    ax.set_xlim(0, 100); ax.set_ylim(0, 42); ax.axis("off")
    ax.text(50, 39.6, "How the LLM proposes spectral features", ha="center", fontsize=15,
            color=DARK, fontweight="bold")

    w, gap, y, h = 17.2, 3.5, 6.6, 26.0
    x0 = (100 - (5 * w + 4 * gap)) / 2
    for i, (icon, title, lines) in enumerate(steps):
        x = x0 + i * (w + gap)
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.0",
                                    facecolor=FILL, edgecolor=DARK, lw=1.8, zorder=2))
        ax.add_patch(Circle((x + 2.9, y + h - 2.9), 1.65, facecolor=DARK, edgecolor="none", zorder=5))
        ax.text(x + 2.9, y + h - 2.9, str(i + 1), ha="center", va="center", fontsize=9.5,
                color="white", fontweight="bold", zorder=6)
        icon(ax, x + w / 2, y + h - 8.6, 2.7)
        ax.text(x + w / 2, y + 9.6, title, ha="center", fontsize=11, color=DARK,
                fontweight="bold", zorder=5)
        for j, ln in enumerate(lines):
            ax.text(x + w / 2, y + 6.0 - j * 2.5, ln, ha="center", fontsize=8.2, color=BODY,
                    zorder=5)
        if i < 4:
            ax.add_patch(FancyArrowPatch((x + w + 0.35, y + h / 2), (x + w + gap - 0.35, y + h / 2),
                                         arrowstyle="-|>", mutation_scale=15, linewidth=2.2,
                                         color=MID, zorder=3))

    ax.text(50, 1.6, "Steps 1 to 4 never see a spectrum, a label or a score. Only the programs "
                     "travel; the data stays on the client.",
            ha="center", fontsize=9.0, color=MUT, style="italic")

    os.makedirs(outdir, exist_ok=True)
    for ext in ("pdf", "png"):
        p = os.path.join(outdir, "fig_llm_feature_pipeline.%s" % ext)
        fig.savefig(p); print("wrote", p)
    plt.close(fig)
    print("requested %d -> kept %d | %d%% on known bands" % (req, kept, hit))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else FIGS)
