"""Schematic: how the LLM proposes spectral features, drawn as two lanes that never touch.

  A  KNOWLEDGE LANE  physics prompt -> LLM -> candidate programs -> gates -> feature bank.
                     Carries no spectra, no labels, no scores.
  B  DATA LANE       each client's spectra stay put; the bank is compiled against them locally.

The two lanes meet at exactly one point (compile), which is the whole reason the pipeline is legal
in a federated setting: what crosses the network is a few lines of JSON, never a spectrum.

Counts are read from exp_003 (milk, seed 0) and exp_030, not hardcoded.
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
    "font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8,
    "figure.dpi": 240, "savefig.bbox": "tight", "savefig.pad_inches": 0.06, "pdf.fonttype": 42,
})
INK, MUT = "#2b2b2b", "#6f6f6f"
ACC, ACC_E = "#d9646a", "#a83a41"          # the LLM: the one stochastic step
BLU, BLU_E = "#5f96c8", "#356f9e"          # data lane
GRN, RED = "#2e8b57", "#c0392b"
LANE_K, LANE_D = "#f4f1ee", "#eef4fa"


def box(ax, x, y, w, h, fc, ec, lw=1.0, r=1.0, z=2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=%.2f" % r,
                                linewidth=lw, edgecolor=ec, facecolor=fc, zorder=z))


def arrow(ax, p, q, color=INK, lw=1.2, rad=0.0, z=3, style="-|>"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=11, linewidth=lw,
                                 color=color, zorder=z,
                                 connectionstyle="arc3,rad=%.2f" % rad))


def spectrum(ax, x, y, w, h, marks, color=BLU_E, z=4):
    """A tiny reflectance curve with the named bands ticked."""
    t = np.linspace(0, 1, 160)
    curve = (0.30 + 0.55 * (1 / (1 + np.exp(-12 * (t - 0.55))))
             - 0.16 * np.exp(-((t - 0.80) ** 2) / 0.004)
             - 0.10 * np.exp(-((t - 0.33) ** 2) / 0.006))
    ax.plot(x + t * w, y + curve * h, color=color, lw=1.1, zorder=z)
    for mx, lab in marks:
        ax.plot([x + mx * w, x + mx * w], [y, y + h], color=RED, lw=0.7, ls=(0, (2, 2)), zorder=z)
        ax.text(x + mx * w, y + h + 0.6, lab, ha="center", fontsize=5.4, color=RED, zorder=z)


def prog_card(ax, x, y, w, h, text, ok, z=5):
    ec = GRN if ok else RED
    box(ax, x, y, w, h, "white", ec, lw=1.0, r=0.5, z=z)
    ax.text(x + w / 2, y + h / 2 + 0.35, text, ha="center", va="center", fontsize=5.2,
            family="monospace", color=INK, zorder=z + 1)
    ax.text(x + w - 0.9, y + 0.75, "OK" if ok else "cut", ha="center", va="center",
            fontsize=5.0, color=ec, zorder=z + 1)


def badge(ax, x, y, letter, z=8):
    ax.add_patch(Circle((x, y), 1.55, facecolor="#3a3a3a", edgecolor="none", zorder=z))
    ax.text(x, y, letter, ha="center", va="center", fontsize=8.6, color="white",
            fontweight="bold", zorder=z + 1)


def main(outdir=FIGS):
    m = json.load(open(EXP3))
    wv = json.load(open(WOV))["milk"]
    req, kept = int(m["llm_calls"]) * int(m["n_per"]), int(m["n_llm_features"])
    hit, null = int(round(wv["frac_near_known"] * 100)), int(round(wv["null_known_mean"] * 100))

    fig, ax = plt.subplots(figsize=(10.2, 5.6))
    ax.set_xlim(0, 122); ax.set_ylim(0, 66); ax.axis("off")

    # ---------------------------------------------------------------- lanes
    box(ax, 1, 34.5, 120, 30, LANE_K, "#ddd6cd", lw=1.0, r=1.4, z=1)
    box(ax, 1, 3.0, 120, 26.5, LANE_D, "#cfe0ef", lw=1.0, r=1.4, z=1)
    ax.text(3.2, 61.4, "A   KNOWLEDGE LANE", fontsize=8.6, color="#8a6d4b", fontweight="bold")
    ax.text(3.2, 58.6, "physics in, programs out. No spectra, no labels, no scores.",
            fontsize=6.9, color="#8a6d4b")
    ax.text(3.2, 26.0, "B   DATA LANE", fontsize=8.6, color=BLU_E, fontweight="bold")
    ax.text(3.2, 23.2, "every client's spectra stay on that client", fontsize=6.9, color=BLU_E)
    badge(ax, 3.9, 62.0, "A"); badge(ax, 3.9, 26.6, "B")

    # ---------------------------------------------------------------- A: prompt
    box(ax, 5, 40.5, 21, 16.5, "white", "#c3b7a6", r=0.9)
    ax.text(15.5, 54.6, "Physics prompt", ha="center", fontsize=8.2, fontweight="bold", color=INK)
    spectrum(ax, 7.5, 44.0, 16, 6.2, [(0.33, "protein"), (0.62, "fat"), (0.80, "water")])
    ax.text(15.5, 42.0, "named chromophores + grammar", ha="center", fontsize=6.2, color=MUT)
    ax.text(15.5, 39.0, "(written once, never sees data)", ha="center", fontsize=6.0, color=MUT,
            style="italic")

    # ---------------------------------------------------------------- A: LLM
    box(ax, 31, 41.5, 17, 14.5, ACC, ACC_E, lw=1.6, r=0.9)
    ax.text(39.5, 52.9, m["model"], ha="center", fontsize=8.4, color="white", fontweight="bold")
    ax.text(39.5, 49.6, "temperature 0.8", ha="center", fontsize=6.6, color="white")
    ax.text(39.5, 47.0, "%d calls, %d asked each" % (m["llm_calls"], m["n_per"]),
            ha="center", fontsize=6.6, color="white")
    ax.text(39.5, 44.0, "the only stochastic step", ha="center", fontsize=6.2, color="#ffe2e3",
            style="italic")
    arrow(ax, (26.6, 48.7), (30.6, 48.7))

    # ---------------------------------------------------------------- A: candidate programs
    cards = [("norm_diff(1210,970)", True), ("curvature(1420,1450,1480)", True),
             ("ratio(1500,1450)", False), ("continuum(1450;1400,1500)", True)]
    for i, (t, ok) in enumerate(cards):
        prog_card(ax, 52, 53.0 - i * 4.1, 21.5, 3.3, t, ok)
    ax.text(62.7, 57.6, "candidate programs (JSON trees)", ha="center", fontsize=6.6, color=MUT)
    arrow(ax, (48.6, 48.7), (51.6, 48.7))

    # ---------------------------------------------------------------- A: gates funnel
    ax.add_patch(Polygon([[77, 55.4], [90, 51.4], [90, 45.0], [77, 41.0]], closed=True,
                         facecolor="#f7e7c9", edgecolor="#c9a961", linewidth=1.0, zorder=2))
    for j, g in enumerate(["parse to a tree", "bands in window", "no duplicate",
                           "not constant", "row-independent"]):
        ax.text(83.5, 53.2 - j * 2.5, g, ha="center", fontsize=5.8, color="#7a5c18", zorder=3)
    ax.text(83.5, 57.6, "structural gates", ha="center", fontsize=6.6, color="#7a5c18",
            fontweight="bold")
    ax.text(83.5, 38.2, "none of them looks at score", ha="center", fontsize=6.0, color=RED,
            style="italic")
    arrow(ax, (73.8, 48.2), (76.6, 48.2))

    # ---------------------------------------------------------------- A: bank
    box(ax, 95, 41.5, 22, 14.5, "white", "#c3b7a6", r=0.9)
    for k in range(3):
        box(ax, 98.5 + k * 1.1, 44.4 - k * 0.7, 12.5, 4.6, "#fbf7f1", "#b9a98f", lw=0.8, r=0.4,
            z=3 + k)
    ax.text(106, 53.6, "Feature bank", ha="center", fontsize=8.2, fontweight="bold", color=INK)
    ax.text(106, 50.8, "%d programs kept" % kept, ha="center", fontsize=6.8, color=INK)
    ax.text(104, 39.6, "%d%% of emitted bands hit known" % hit, ha="center", fontsize=6.0, color=GRN)
    ax.text(104, 37.4, "chromophores (random null %d%%)" % null, ha="center", fontsize=6.0, color=GRN)
    arrow(ax, (90.4, 48.2), (94.6, 48.2))
    ax.text(59, 36.6, "%d proposals requested,  %d kept" % (req, kept), ha="center",
            fontsize=7.4, color="#8a6d4b")

    # ---------------------------------------------------------------- firewall
    ax.plot([1, 121], [31.9, 31.9], color=RED, lw=1.3, ls=(0, (5, 3)), zorder=6)
    ax.text(61, 32.9, "nothing crosses downward: the model never receives a spectrum, a label or a score",
            ha="center", fontsize=6.8, color=RED, zorder=7)

    # ---------------------------------------------------------------- B: clients
    for i in range(3):
        cx = 5 + i * 17.5
        box(ax, cx, 8.0, 15, 12.0, "white", BLU_E, r=0.8)
        spectrum(ax, cx + 1.6, 10.6, 11.8, 5.0, [], color=BLU_E)
        ax.text(cx + 7.5, 17.6, "client %d" % (i + 1), ha="center", fontsize=6.8, color=BLU_E)
        ax.text(cx + 7.5, 8.9, "spectra stay here", ha="center", fontsize=5.6, color=MUT)
    ax.text(31, 5.0, "raw spectra never move", ha="center", fontsize=6.4, color=BLU_E, style="italic")

    # bank descends into the data lane at exactly one point
    arrow(ax, (114, 41.6), (114, 27.0), color="#8a6d4b", lw=1.4, z=7)
    ax.text(117.6, 34.6, "JSON only", fontsize=6.2, color="#8a6d4b", rotation=90,
            va="center", ha="center")

    # ---------------------------------------------------------------- B: compile + head
    box(ax, 60, 8.0, 20, 12.0, "white", BLU_E, r=0.8)
    ax.text(70, 17.6, "compile locally", ha="center", fontsize=7.6, fontweight="bold", color=INK)
    ax.text(70, 14.4, "run each program on\nthis client's spectra", ha="center", fontsize=6.2,
            color=MUT)
    ax.text(70, 9.6, "$f(X)_i = f(x_i)$", ha="center", fontsize=6.8, color=GRN)
    arrow(ax, (54.6, 14.0), (59.6, 14.0), color=BLU_E)

    box(ax, 86, 8.0, 31, 12.0, "white", BLU_E, r=0.8)
    ax.text(101.5, 17.6, "feature matrix  $\\rightarrow$  linear SVM", ha="center", fontsize=7.6,
            fontweight="bold", color=INK)
    ax.text(101.5, 14.0, "standardised on the training split only", ha="center", fontsize=6.2,
            color=MUT)
    ax.text(101.5, 10.4, "prediction", ha="center", fontsize=6.8, color=INK)
    arrow(ax, (80.4, 14.0), (85.6, 14.0), color=BLU_E)

    # ---------------------------------------------------------------- legend
    ax.add_patch(FancyBboxPatch((1, 0.2), 120, 2.4, boxstyle="round,pad=0.2,rounding_size=0.5",
                                linewidth=0, facecolor="#fafafa", zorder=1))
    for i, (c, t) in enumerate([(GRN, "program kept"), (RED, "program cut / firewall"),
                                (ACC, "LLM (stochastic)"), (BLU_E, "client-side data")]):
        ax.add_patch(Circle((6 + i * 27, 1.4), 0.62, facecolor=c, edgecolor="none", zorder=3))
        ax.text(7.4 + i * 27, 1.4, t, va="center", fontsize=6.6, color=INK, zorder=3)

    os.makedirs(outdir, exist_ok=True)
    for ext in ("pdf", "png"):
        p = os.path.join(outdir, "fig_llm_feature_pipeline.%s" % ext)
        fig.savefig(p); print("wrote", p)
    plt.close(fig)
    print("requested %d -> kept %d | band hit %d%% vs null %d%%" % (req, kept, hit, null))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else FIGS)
