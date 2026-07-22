"""Schematic: how the LLM proposes spectral features, drawn as two lanes that never touch.

  A  KNOWLEDGE  physics prompt -> LLM -> candidates -> gates -> feature bank. Carries no data.
  B  DATA       each client's spectra stay put and are compiled locally.

They meet at one point, and only JSON crosses. Counts read from exp_003 / exp_030.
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
    "mathtext.fontset": "stixsans", "font.size": 8,
    "figure.dpi": 240, "savefig.bbox": "tight", "savefig.pad_inches": 0.06, "pdf.fonttype": 42,
})
INK, MUT = "#2b2b2b", "#6f6f6f"
ACC, ACC_E = "#d9646a", "#a83a41"
BLU_E = "#356f9e"
GRN, RED = "#2e8b57", "#c0392b"
GOLD = "#8a6d4b"


def box(ax, x, y, w, h, fc, ec, lw=1.0, r=1.0, z=2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=%.2f" % r,
                                linewidth=lw, edgecolor=ec, facecolor=fc, zorder=z))


def arrow(ax, p, q, color=INK, lw=1.2, z=3):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=11, linewidth=lw,
                                 color=color, zorder=z))


def spectrum(ax, x, y, w, h, marks, color=BLU_E, z=4):
    t = np.linspace(0, 1, 160)
    c = (0.30 + 0.55 / (1 + np.exp(-12 * (t - 0.55)))
         - 0.16 * np.exp(-((t - 0.80) ** 2) / 0.004)
         - 0.10 * np.exp(-((t - 0.33) ** 2) / 0.006))
    ax.plot(x + t * w, y + c * h, color=color, lw=1.1, zorder=z)
    for mx, lab in marks:
        ax.plot([x + mx * w] * 2, [y, y + h], color=RED, lw=0.7, ls=(0, (2, 2)), zorder=z)
        ax.text(x + mx * w, y + h + 0.6, lab, ha="center", fontsize=5.6, color=RED, zorder=z)


def card(ax, x, y, w, h, text, ok, z=5):
    ec = GRN if ok else RED
    box(ax, x, y, w, h, "white", ec, lw=1.0, r=0.5, z=z)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=5.6,
            family="monospace", color=INK, zorder=z + 1)


def badge(ax, x, y, letter, z=8):
    ax.add_patch(Circle((x, y), 1.5, facecolor="#3a3a3a", edgecolor="none", zorder=z))
    ax.text(x, y, letter, ha="center", va="center", fontsize=8.4, color="white",
            fontweight="bold", zorder=z + 1)


def main(outdir=FIGS):
    m = json.load(open(EXP3))
    wv = json.load(open(WOV))["milk"]
    req, kept = int(m["llm_calls"]) * int(m["n_per"]), int(m["n_llm_features"])
    hit, null = int(round(wv["frac_near_known"] * 100)), int(round(wv["null_known_mean"] * 100))

    fig, ax = plt.subplots(figsize=(10.0, 5.2))
    ax.set_xlim(0, 122); ax.set_ylim(0, 62); ax.axis("off")

    box(ax, 1, 32.0, 120, 28.5, "#f4f1ee", "#ddd6cd", r=1.4, z=1)
    box(ax, 1, 3.0, 120, 24.0, "#eef4fa", "#cfe0ef", r=1.4, z=1)
    badge(ax, 4.2, 57.4, "A"); badge(ax, 4.2, 24.0, "B")
    ax.text(7.2, 57.4, "KNOWLEDGE", fontsize=9.0, color=GOLD, fontweight="bold", va="center")
    ax.text(24.5, 57.4, "no data enters", fontsize=7.0, color=GOLD, va="center", style="italic")
    ax.text(7.2, 24.0, "DATA", fontsize=9.0, color=BLU_E, fontweight="bold", va="center")
    ax.text(16.0, 24.0, "stays on each client", fontsize=7.0, color=BLU_E, va="center", style="italic")

    # ---- prompt
    box(ax, 5, 37.0, 20, 15.5, "white", "#c3b7a6", r=0.9)
    ax.text(15, 50.0, "Physics prompt", ha="center", fontsize=8.6, fontweight="bold", color=INK)
    spectrum(ax, 7.5, 40.5, 15, 5.8, [(0.33, "protein"), (0.62, "fat"), (0.80, "water")])
    ax.text(15, 38.4, "chromophores + grammar", ha="center", fontsize=6.6, color=MUT)

    # ---- LLM
    box(ax, 30, 38.5, 16, 12.5, ACC, ACC_E, lw=1.6, r=0.9)
    ax.text(38, 47.8, m["model"], ha="center", fontsize=8.6, color="white", fontweight="bold")
    ax.text(38, 44.6, "T = 0.8", ha="center", fontsize=7.2, color="white")
    ax.text(38, 41.8, "%d calls $\\times$ %d" % (m["llm_calls"], m["n_per"]), ha="center",
            fontsize=7.2, color="white")
    arrow(ax, (25.6, 44.7), (29.6, 44.7))

    # ---- candidates
    for i, (t, ok) in enumerate([("norm_diff(1210,970)", True), ("curvature(1420,1450,1480)", True),
                                 ("ratio(1500,1450)", False), ("continuum(1450;1400,1500)", True)]):
        card(ax, 50, 48.4 - i * 3.6, 21, 2.9, t, ok)
    ax.text(60.5, 53.0, "candidates", ha="center", fontsize=7.2, color=MUT)
    arrow(ax, (46.6, 44.7), (49.6, 44.7))

    # ---- gates
    ax.add_patch(Polygon([[75, 51.0], [88, 47.4], [88, 41.6], [75, 38.0]], closed=True,
                         facecolor="#f7e7c9", edgecolor="#c9a961", lw=1.0, zorder=2))
    for j, g in enumerate(["parse", "in window", "no duplicate", "not constant", "row-independent"]):
        ax.text(81.5, 49.0 - j * 2.4, g, ha="center", fontsize=6.2, color="#7a5c18", zorder=3)
    ax.text(81.5, 53.0, "gates", ha="center", fontsize=7.2, color="#7a5c18", fontweight="bold")
    ax.text(81.5, 35.4, "never scored", ha="center", fontsize=6.6, color=RED, style="italic")
    arrow(ax, (71.6, 44.5), (74.6, 44.5))

    # ---- bank
    box(ax, 93, 38.5, 22, 12.5, "white", "#c3b7a6", r=0.9)
    for k in range(3):
        box(ax, 96.5 + k * 1.1, 40.6 - k * 0.7, 12.5, 4.4, "#fbf7f1", "#b9a98f", lw=0.8, r=0.4,
            z=3 + k)
    ax.text(104, 48.0, "Feature bank", ha="center", fontsize=8.6, fontweight="bold", color=INK)
    ax.text(101, 35.4, "%d%% hit known bands, null %d%%" % (hit, null), ha="center",
            fontsize=6.6, color=GRN)
    arrow(ax, (88.4, 44.5), (92.6, 44.5))
    ax.text(60, 32.9, "%d asked  $\\rightarrow$  %d kept" % (req, kept), ha="center",
            fontsize=7.4, color=GOLD)

    # ---- firewall
    ax.plot([1, 121], [29.4, 29.4], color=RED, lw=1.4, ls=(0, (5, 3)), zorder=6)
    ax.text(61, 30.4, "no spectra  $\\cdot$  no labels  $\\cdot$  no scores", ha="center",
            fontsize=7.4, color=RED, zorder=7)
    arrow(ax, (117, 38.0), (117, 24.5), color=GOLD, lw=1.4, z=7)
    ax.text(119.3, 31.3, "JSON only", fontsize=6.6, color=GOLD, rotation=90, va="center",
            ha="center")

    # ---- clients
    for i in range(3):
        cx = 5 + i * 16.5
        box(ax, cx, 8.0, 14, 10.5, "white", BLU_E, r=0.8)
        spectrum(ax, cx + 1.5, 9.6, 11, 4.6, [], color=BLU_E)
        ax.text(cx + 7, 16.2, "client %d" % (i + 1), ha="center", fontsize=7.0, color=BLU_E)

    # ---- compile + head
    box(ax, 58, 8.0, 20, 10.5, "white", BLU_E, r=0.8)
    ax.text(68, 16.2, "compile locally", ha="center", fontsize=7.8, fontweight="bold", color=INK)
    ax.text(68, 12.2, "$f(X)_i = f(x_i)$", ha="center", fontsize=7.4, color=GRN)
    arrow(ax, (52.6, 13.2), (57.6, 13.2), color=BLU_E)

    box(ax, 84, 8.0, 31, 10.5, "white", BLU_E, r=0.8)
    ax.text(99.5, 16.2, "matrix  $\\rightarrow$  linear SVM", ha="center", fontsize=7.8,
            fontweight="bold", color=INK)
    ax.text(99.5, 12.2, "prediction", ha="center", fontsize=7.2, color=MUT)
    arrow(ax, (78.4, 13.2), (83.6, 13.2), color=BLU_E)

    # ---- legend
    for i, (c, t) in enumerate([(GRN, "kept"), (RED, "cut"), (ACC, "LLM"), (BLU_E, "client data")]):
        ax.add_patch(Circle((7 + i * 20, 5.0), 0.6, facecolor=c, edgecolor="none", zorder=3))
        ax.text(8.4 + i * 20, 5.0, t, va="center", fontsize=6.8, color=INK, zorder=3)

    os.makedirs(outdir, exist_ok=True)
    for ext in ("pdf", "png"):
        p = os.path.join(outdir, "fig_llm_feature_pipeline.%s" % ext)
        fig.savefig(p); print("wrote", p)
    plt.close(fig)
    print("requested %d -> kept %d | band hit %d%% vs null %d%%" % (req, kept, hit, null))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else FIGS)
