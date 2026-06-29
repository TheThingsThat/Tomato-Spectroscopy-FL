"""Presentation figure: mean healthy vs diseased VIS/NIR spectrum, with the
disease-discriminative 928-953 nm NIR window highlighted as the focal point.

Run:  PYTHONPATH=<project root> python scripts/make_spectrum_figure.py
Outputs: figures/healthy_vs_diseased_spectrum.{png,svg}
"""
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

from tomato_fl import data_spectra

# -- deck palette --
HEALTHY, DISEASED, MOSS = "#2D6A4F", "#C0392B", "#52B788"
MUTED, INK, SPINE = "#5E6E64", "#243029", "#DCE7E0"

matplotlib.rcParams["font.family"] = "sans-serif"
matplotlib.rcParams["font.sans-serif"] = ["Calibri", "Carlito", "DejaVu Sans"]
matplotlib.rcParams["svg.fonttype"] = "none"          # keep SVG text editable
matplotlib.rcParams["axes.unicode_minus"] = False
print("resolved font:", os.path.basename(font_manager.findfont("Calibri")))

# -- data: mean +/- 1 SD per class on the common wavelength grid --
ds = data_spectra.load_dataset(clip_saturation=True)
wl = ds.wavelengths
Xh, Xd = ds.X[ds.y == 0], ds.X[ds.y == 1]
mh, sh = Xh.mean(0), Xh.std(0)
md, sd = Xd.mean(0), Xd.std(0)
print(f"healthy n={len(Xh)} diseased n={len(Xd)}; "
      f"@933nm healthy={mh[np.argmin(abs(wl-933))]:.0f} diseased={md[np.argmin(abs(wl-933))]:.0f}")

fig, ax = plt.subplots(figsize=(5, 5))
fig.patch.set_alpha(0.0)
ax.set_facecolor("none")

# focal NIR window 928-953 nm (crisp edges so it reads as the focal point)
ax.axvspan(928, 953, color=MOSS, alpha=0.16, lw=0, zorder=0)
for _xb in (928, 953):
    ax.axvline(_xb, color=MOSS, alpha=0.55, lw=0.8, zorder=0)

# +/-1 SD bands, then mean lines
ax.fill_between(wl, mh - sh, mh + sh, color=HEALTHY, alpha=0.15, lw=0, zorder=1)
ax.fill_between(wl, md - sd, md + sd, color=DISEASED, alpha=0.15, lw=0, zorder=1)
ax.plot(wl, mh, color=HEALTHY, lw=2.2, zorder=3, label="Healthy", solid_capstyle="round")
ax.plot(wl, md, color=DISEASED, lw=2.2, zorder=3, label="Diseased", solid_capstyle="round")

# axis ranges (headroom top for region labels, bottom for the callout)
lo = min((mh - sh).min(), (md - sd).min())
hi = max((mh + sh).max(), (md + sd).max())
rng = hi - lo
ax.set_xlim(380, 1021)
ax.set_ylim(lo - 0.15 * rng, hi + 0.08 * rng)

# VIS | NIR divider near 700 nm
ax.axvline(700, ls=(0, (4, 3)), lw=0.9, color=MUTED, alpha=0.85, zorder=2)
xt = ax.get_xaxis_transform()
ax.text(690, 0.965, "VIS", transform=xt, ha="right", va="top", fontsize=9, color=MUTED)
ax.text(710, 0.965, "NIR", transform=xt, ha="left", va="top", fontsize=9, color=MUTED)

# focal-region callout (lower-right empty area, arrow up into the span)
ax.annotate("disease signal · 928–953 nm",
            xy=(940.5, 0.58), xycoords=("data", "axes fraction"),
            xytext=(958, 0.10), textcoords=("data", "axes fraction"),
            ha="right", va="bottom", fontsize=8.5, color=MUTED,
            arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=0.9, shrinkA=1, shrinkB=2))

# labels, ticks
ax.set_xlabel("Wavelength (nm)", fontsize=11, color=INK)
ax.set_ylabel("Reflectance (a.u.)", fontsize=11, color=INK)
ax.set_xticks([400, 500, 600, 700, 800, 900, 1000])
ax.tick_params(axis="both", labelcolor=INK, color=SPINE, labelsize=9, length=3, width=0.8)

# minimal frame + faint y-grid
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
for s in ("left", "bottom"):
    ax.spines[s].set_color(SPINE)
    ax.spines[s].set_linewidth(0.9)
ax.grid(axis="y", color=SPINE, lw=0.5, alpha=0.9)
ax.set_axisbelow(True)

# legend in the empty upper-left (VIS reflectance is low there)
leg = ax.legend(loc="upper left", frameon=False, fontsize=10, handlelength=1.6,
                borderaxespad=0.5, labelcolor=INK)

fig.tight_layout(pad=0.6)
out_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "figures")
os.makedirs(out_dir, exist_ok=True)
png = os.path.join(out_dir, "healthy_vs_diseased_spectrum.png")
svg = os.path.join(out_dir, "healthy_vs_diseased_spectrum.svg")
fig.savefig(png, dpi=300, transparent=True)
fig.savefig(svg, transparent=True)
print("wrote", png)
print("wrote", svg)
