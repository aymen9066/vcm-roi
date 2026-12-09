# Fichier : colab/2_yolo_carte_qp/vcm_qp_figures.py
# Figures du test CNN « YOLO qui lit la carte de QP » (Colab, 2026-11-21), à partir de eval.csv et split.csv.
#   1 : mAP50-95 contre débit, toutes les têtes, 640 et 320 (B, C, D, E sur RoI ; B sur uniforme)
#   2 : têtes dans la RoI de l'émetteur et hors RoI, 640 et 320
#   3 : contrôle de la carte : D avec sa vraie carte, D avec une carte plate (E)
#   gain_equal_bitrate.csv : mAP du flux RoI moins mAP du flux uniforme interpolé au même débit (log)
# Usage : python colab/2_yolo_carte_qp/vcm_qp_figures.py results_colab/qp_yolo_20261121
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RUN = sys.argv[1]
OUT = os.path.join(RUN, "figures")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": .3, "figure.dpi": 130, "savefig.bbox": "tight"})
# Okabe-Ito, sûr pour daltoniens ; uniforme en tirets et marqueurs creux, RoI en trait plein
CURVES = [("B_uniform", "B_uniform", "B (fine-tuned uniform) on uniform", dict(color="#555555", ls="--", marker="o", mfc="white")),
          ("B_uniform", "C_roi", "B (fine-tuned uniform) on ROI", dict(color="#0072B2", ls="-", marker="o")),
          ("C_roi", "C_roi", "C (fine-tuned ROI, RGB) on ROI", dict(color="#E69F00", ls="-", marker="s")),
          ("D_roi_qp", "D_roi_qp", "D (ROI + QP map) on ROI", dict(color="#009E73", ls="-", marker="^")),
          ("D_roi_qp", "E_roi_flatmap", "D with a flat map (E)", dict(color="#009E73", ls=":", marker="^", mfc="white"))]

e, sp = pd.read_csv(os.path.join(RUN, "eval.csv")), pd.read_csv(os.path.join(RUN, "split.csv"))


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".png"))
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    plt.close(fig)


def curve(ax, df, arm, test, value, label, style):
    x = df[(df.arm == arm) & (df.test == test)].sort_values("kbps")
    ax.plot(x.kbps, x[value], label=label, lw=1.8, ms=6, **style)


def axes_rate(ax):
    ax.set_xscale("log")
    ax.set_xticks([30, 50, 100, 200, 500])
    ax.set_xticklabels(["30", "50", "100", "200", "500"])
    ax.minorticks_off()
    ax.set_xlabel("bitrate (kb/s, log)")


# 1 : toutes les têtes
fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
for ax, size in zip(axs, (640, 320)):
    for arm, test, label, style in CURVES:
        curve(ax, e[e["size"] == size], arm, test, "map", label, style)
    ax.set_title(f"receiver input {size} px")
    axes_rate(ax)
axs[0].set_ylabel("mAP50-95, all heads")
axs[0].legend(fontsize=8, loc="lower right")
fig.suptitle("HollywoodHeads test films 14-15, YOLOv8n fine-tuned, seed 0", fontsize=10)
save(fig, "1_map_vs_bitrate")

# 2 : dans / hors RoI
fig, axs = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
for col, size in enumerate((640, 320)):
    for row, group in enumerate(("inside", "outside")):
        ax = axs[row, col]
        x = sp[(sp["size"] == size) & (sp.heads == group)]
        for arm, test, label, style in CURVES[:4]:
            curve(ax, x, arm, test, "ap", label, style)
        n = int(x.n_heads.iloc[0])
        ax.set_title(f"{size} px, heads {group} the sender ROI ({n} heads)", fontsize=9)
        axes_rate(ax)
        if col == 0:
            ax.set_ylabel("AP50-95")
axs[0, 0].legend(fontsize=8, loc="lower right")
fig.suptitle("Heads inside the ROI (at least half the box at base QP) vs heads the sender missed (base QP + 12)",
             fontsize=10)
save(fig, "2_inside_outside_roi")

# 3 : contrôle de la carte (QP 37), toutes les têtes et dans la RoI
rows = []
for size in (640, 320):
    for test, label in (("D_roi_qp", "real map"), ("E_roi_flatmap", "flat map")):
        a = e[(e["size"] == size) & (e.arm == "D_roi_qp") & (e.test == test) & (e.qp == 37)]["map"].item()
        b = sp[(sp["size"] == size) & (sp.arm == "D_roi_qp") & (sp.test == test) & (sp.qp == 37) &
               (sp.heads == "inside")]["ap"].item()
        rows.append((f"{size} px\n{label}", a, b))
fig, ax = plt.subplots(figsize=(6, 3.2))
pos = np.arange(len(rows))
ax.bar(pos - .18, [r[1] for r in rows], .34, color="#009E73", label="all heads")
ax.bar(pos + .18, [r[2] for r in rows], .34, color="#56B4E9", label="heads inside ROI")
for p, r in zip(pos, rows):
    ax.text(p - .18, r[1] + .4, f"{r[1]:.1f}", ha="center", fontsize=8)
    ax.text(p + .18, r[2] + .4, f"{r[2]:.1f}", ha="center", fontsize=8)
ax.set_xticks(pos, [r[0] for r in rows], fontsize=8)
ax.set_ylabel("AP50-95, ROI stream QP 37")
ax.set_ylim(0, 50)
ax.legend(fontsize=8, loc="upper center", ncol=2, frameon=False)
ax.set_title("Model D tested with its real QP map vs a flat map", fontsize=10)
save(fig, "3_qp_map_control")

# Gain à débit égal : chaque point RoI contre la courbe uniforme de B interpolée en log-débit
out = []
for size in (640, 320):
    for name, df, value, group in (("all", e, "map", None), ("inside", sp, "ap", "inside"), ("outside", sp, "ap", "outside")):
        x = df[df["size"] == size]
        if group:
            x = x[x.heads == group]
        ref = x[(x.arm == "B_uniform") & (x.test == "B_uniform")].sort_values("kbps")
        for arm, test, label, _ in CURVES[1:]:
            for _, r in x[(x.arm == arm) & (x.test == test)].iterrows():
                if ref.kbps.min() <= r.kbps <= ref.kbps.max():
                    base = np.interp(np.log(r.kbps), np.log(ref.kbps), ref[value])
                    out.append(dict(size=size, heads=name, receiver=label, qp=r.qp, kbps=round(r.kbps, 1),
                                    roi=round(r[value], 1), uniform_B=round(base, 1), gain=round(r[value] - base, 1)))
pd.DataFrame(out).to_csv(os.path.join(OUT, "gain_equal_bitrate.csv"), index=False)
print(pd.DataFrame(out).pivot_table(index=["size", "heads", "qp"], columns="receiver", values="gain").round(1).to_string())
