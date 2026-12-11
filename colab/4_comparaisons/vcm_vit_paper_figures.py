# Figures of draft 2 (Sect. comparison with token-selection methods): accuracy against bitrate, and accuracy against
# measured laptop energy at equal bitrate, for the full ViT, V_drop, V_drop + ROI cache, DynamicViT, CodecSight, Arena.
# Data: results_colab/vit_20261207 (same loader as vcm_vit_compare.py); the table is compare_equal_bitrate.csv.
# Usage: .venv/bin/python colab/4_comparaisons/vcm_vit_paper_figures.py
# Output: results_colab/vit_20261207/paper_figures/
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import NullFormatter  # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vcm_vit_compare as C  # noqa: E402

OUT = os.path.join(C.NEW, "paper_figures")
os.makedirs(OUT, exist_ok=True)

# (model, test) -> English label, colour (Okabe-Ito), marker, ours?
STYLE = {
    ("V_full", "uniform_full"): ("Full ViT, uniform stream", "#555555", "o", False),
    ("V_drop", "roi_roimask"): ("$V_{drop}$ (ours)", "#0072B2", "s", True),
    ("V_drop", "roi_cache"): ("$V_{drop}$ + ROI cache (ours)", "#56B4E9", "D", True),
    ("D_rho07", "uniform_dynamic"): ("DynamicViT ($\\rho$ = 0.7)", "#CC79A7", "v", False),
    ("V_full", "codecsight_mv_reuse"): ("CodecSight (MV rule + reuse)", "#E69F00", "^", False),
    ("V_full", "arena_cl_reuse"): ("Arena, F on 0–255 (closed loop + reuse)", "#009E73", "P", False),
    ("V_full", "arena_rgb01_cl_reuse"): ("Arena, F on RGB 0–1 (closed loop + reuse)", "#D55E00", "X", False),
}
PANELS = [("all", "All heads"), ("inside", "Heads inside the sender ROI")]

plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False})
e = C.load()
table = pd.read_csv(os.path.join(C.NEW, "compare_equal_bitrate.csv"))
french = {lab: key for key, (lab, _) in C.METHODS.items()}
table["key"] = table.method.map(french)

# 1) accuracy against bitrate
fig, axs = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
for ax, (heads, title) in zip(axs, PANELS):
    for key, (label, color, marker, ours) in STYLE.items():
        g = e[(e.model == key[0]) & (e.test == key[1]) & (e.heads == heads)].sort_values("kbps")
        ax.plot(g.kbps, g.ap, marker=marker, color=color, lw=2.4 if ours else 1.4, ms=6 if ours else 5,
                ls="-" if ours else "--", label=label)
    ax.axvline(130, color="#999999", lw=0.8, ls=":")
    ax.set_xscale("log")
    ax.set_xticks([30, 50, 100, 200, 500], ["30", "50", "100", "200", "500"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Bitrate (kb/s, log scale)")
    ax.set_title(title, fontsize=10.5)
    ax.grid(alpha=0.3)
axs[0].set_ylabel("AP@[.5:.95]")
fig.tight_layout(rect=(0, 0.13, 1, 1))
h, lab = axs[0].get_legend_handles_labels()
fig.legend(h, lab, frameon=False, fontsize=8.5, loc="lower center", ncol=4)
out1 = os.path.join(OUT, "compare_ap_vs_bitrate.png")
fig.savefig(out1, dpi=220, bbox_inches="tight")

# 2) accuracy against measured energy, at 130 kb/s
fig, axs = plt.subplots(1, 2, figsize=(11, 4.6), sharex=True)
for ax, (heads, title) in zip(axs, PANELS):
    for _, r in table.iterrows():
        label, color, marker, ours = STYLE[r.key]
        ax.scatter(r.energy_mj, r[f"ap_{heads}_130kbps"], s=90 if ours else 60, marker=marker, color=color,
                   edgecolor="white", linewidth=1.2, zorder=3, label=label)
    a = {r.key: (r.energy_mj, r[f"ap_{heads}_130kbps"]) for _, r in table.iterrows()}
    ax.annotate("", xy=a[("V_drop", "roi_cache")], xytext=a[("V_drop", "roi_roimask")],
                arrowprops=dict(arrowstyle="->", color="#0072B2", lw=1.2), zorder=2)
    ax.set_xlabel("Measured ViT energy on the laptop CPU (mJ/frame)")
    ax.set_title(title, fontsize=10.5)
    ax.grid(alpha=0.3)
axs[0].set_ylabel("AP@[.5:.95] at 130 kb/s")
fig.tight_layout(rect=(0, 0.13, 1, 1))
h, lab = axs[0].get_legend_handles_labels()
fig.legend(h, lab, frameon=False, fontsize=8.5, loc="lower center", ncol=4)
out2 = os.path.join(OUT, "compare_ap_vs_energy.png")
fig.savefig(out2, dpi=220, bbox_inches="tight")
print(out1, out2, sep="\n")
