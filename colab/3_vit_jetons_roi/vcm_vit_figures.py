# Fichier : colab/3_vit_jetons_roi/vcm_vit_figures.py
# Figures du test ViT « le récepteur ne calcule que la RoI » (Colab, 2026-11-22), à partir de vit/eval_all.csv.
#   1 : AP50-95 contre débit, toutes les têtes / dans la RoI / hors RoI
#   2 : AP contre GFLOPs par image, à débit égal (~65 kb/s : uniforme QP 42, RoI QP 37)
#   3 : contrôles : masque RoI contre masque aléatoire de même taille, et uniforme + masque RoI
#   4 : AP contre énergie mesurée sur le portable (laptop_energy) : ViT normal contre nos versions
#   gain_equal_bitrate.csv : AP RoI moins AP de V_full sur uniforme interpolé au même débit (log), avec GFLOPs
# Usage : python colab/3_vit_jetons_roi/vcm_vit_figures.py results_colab/vit_20261122 [dossier_de_sortie]
#   Sans dossier de sortie : <run>/figures. Avec : les figures y sont écrites avec le préfixe « vit_hh_ » (rapport nuit 3).
import glob
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RUN = sys.argv[1]
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(RUN, "figures")
PREFIX = "vit_hh_" if len(sys.argv) > 2 else ""
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": .3, "figure.dpi": 130, "savefig.bbox": "tight"})
e = pd.read_csv(os.path.join(RUN, "eval_all.csv"))
# Okabe-Ito ; uniforme en tirets et marqueurs creux, RoI en trait plein
CURVES = [("V_full", "uniform_full", "full ViT on uniform (baseline)", dict(color="#555555", ls="--", marker="o", mfc="white")),
          ("V_full", "roi_full", "full ViT on ROI", dict(color="#56B4E9", ls="-", marker="o")),
          ("V_drop", "roi_roimask", "ROI tokens only (V_drop)", dict(color="#0072B2", ls="-", marker="s")),
          ("V_mix", "roi_mix", "ROI + coarse background (V_mix)", dict(color="#009E73", ls="-", marker="^"))]
CONTROLS = [("V_drop", "roi_randommask", "V_drop, random mask (same size)", dict(color="#D55E00", ls=":", marker="x")),
            ("V_drop", "uniform_roimask", "V_drop on uniform + ROI mask", dict(color="#CC79A7", ls="--", marker="d", mfc="white"))]


def save(fig, name):
    fig.savefig(os.path.join(OUT, PREFIX + name + ".png"))
    fig.savefig(os.path.join(OUT, PREFIX + name + ".pdf"))
    plt.close(fig)


def axes_rate(ax):
    ax.set_xscale("log")
    ax.set_xticks([30, 50, 100, 200, 500])
    ax.set_xticklabels(["30", "50", "100", "200", "500"])
    ax.minorticks_off()
    ax.set_xlabel("bitrate (kb/s, log)")


def sel(model, test, heads):
    return e[(e.model == model) & (e.test == test) & (e.heads == heads)].sort_values("kbps")


def gf(model, test):
    return e[(e.model == model) & (e.test == test)].gflops.mean()


# 1 : AP contre débit
fig, axs = plt.subplots(1, 3, figsize=(14, 4))
for ax, heads in zip(axs, ("all", "inside", "outside")):
    for model, test, label, style in CURVES:
        x = sel(model, test, heads)
        ax.plot(x.kbps, x.ap, label=f"{label}, {gf(model, test):.1f} GFLOPs", lw=1.8, ms=6, **style)
    n = int(sel("V_full", "uniform_full", heads).n_heads.iloc[0])
    ax.set_title({"all": "all heads", "inside": "heads inside the sender ROI",
                  "outside": "heads the sender missed"}[heads] + f" ({n})", fontsize=9)
    axes_rate(ax)
axs[0].set_ylabel("AP50-95")
axs[0].legend(fontsize=7.5, loc="lower right")
fig.suptitle("YOLOS-Tiny on HollywoodHeads test films 14-15: compute only where the QP map says detail exists",
             fontsize=10)
save(fig, "1_ap_vs_bitrate")

# 2 : AP contre GFLOPs à débit égal (~65 kb/s)
points = [("V_full", "uniform_full", 42), ("V_full", "roi_full", 37), ("V_drop", "roi_roimask", 37),
          ("V_mix", "roi_mix", 37), ("V_drop", "roi_randommask", 37)]
fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharex=True)
for ax, heads in zip(axs, ("all", "inside")):
    for model, test, qp in points:
        r = e[(e.model == model) & (e.test == test) & (e.qp == qp) & (e.heads == heads)].iloc[0]
        style = dict((CURVES + CONTROLS)[[c[:2] for c in CURVES + CONTROLS].index((model, test))][3])
        style.pop("ls")
        label = [c[2] for c in CURVES + CONTROLS if c[:2] == (model, test)][0]
        ax.plot(r.gflops, r.ap, ms=9, ls="none", label=f"{label} ({r.kbps:.0f} kb/s)", **style)
    ax.set_title("all heads" if heads == "all" else "heads inside the sender ROI", fontsize=9)
    ax.set_xlabel("receiver GFLOPs per frame")
    ax.set_xlim(0, 17)
axs[0].set_ylabel("AP50-95")
axs[0].legend(fontsize=7.5, loc="center right")
fig.suptitle("Equal bitrate (~65 kb/s: uniform QP 42 vs ROI QP 37): accuracy against receiver compute", fontsize=10)
save(fig, "2_ap_vs_gflops_equal_bitrate")

# 3 : contrôles, à chaque QP sur la RoI
fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
for ax, heads in zip(axs, ("all", "inside")):
    for model, test, label, style in [CURVES[2]] + CONTROLS:
        x = sel(model, test, heads)
        ax.plot(x.kbps, x.ap, label=label, lw=1.8, ms=6, **style)
    ax.set_title("all heads" if heads == "all" else "heads inside the sender ROI", fontsize=9)
    axes_rate(ax)
axs[0].set_ylabel("AP50-95")
axs[1].legend(fontsize=8, loc="lower right")
fig.suptitle("Controls: is it the sender's ROI that matters, and what does ROI coding add over sending the mask?",
             fontsize=10)
save(fig, "3_controls")

# Gain à débit égal contre la référence V_full sur uniforme
rows = []
for heads in ("all", "inside", "outside"):
    ref = sel("V_full", "uniform_full", heads)
    for model, test, label, _ in CURVES[1:] + CONTROLS:
        for _, r in sel(model, test, heads).iterrows():
            if ref.kbps.min() <= r.kbps <= ref.kbps.max():
                base = np.interp(np.log(r.kbps), np.log(ref.kbps), ref.ap)
                rows.append(dict(heads=heads, receiver=label, qp=r.qp, kbps=round(r.kbps, 1), gflops=round(r.gflops, 2),
                                 ap=round(r.ap, 1), baseline_ap=round(base, 1), gain=round(r.ap - base, 1)))
g = pd.DataFrame(rows)
g.to_csv(os.path.join(OUT, PREFIX + "gain_equal_bitrate.csv"), index=False)
print(g.pivot_table(index=["heads", "qp"], columns="receiver", values="gain").round(1).to_string())
print(e.groupby(["model", "test"]).agg(gflops=("gflops", "mean"), kept=("kept_patches", "mean"),
                                       coarse=("coarse_tokens", "mean")).round(2).to_string())
print(e[e.heads != "outside"].pivot_table(index="qp", columns=["heads", "model", "test"], values="ap").round(1).to_string())

# 4 : précision contre énergie mesurée sur le portable (si la mesure existe), au même QP et à débit égal, ViT seulement :
# le modèle normal contre nos modifications. Le ViT complet sur flux RoI calcule les mêmes 720 jetons que sur uniforme,
# donc la même énergie mesurée.
runs = sorted(d for d in glob.glob(os.path.join(RUN, "laptop_energy", "2*")) if not d.endswith("_dry"))
if runs:
    en = pd.read_csv(os.path.join(runs[-1], "energy.csv")).groupby("config").net_mj.median()

    def vit_ap(model, test, qp, heads):
        return e[(e.model == model) & (e.test == test) & (e.qp == qp) & (e.heads == heads)].ap.item()

    full = en["vit_full_uniform"]
    # Deux lectures : même QP (37 partout ; l'uniforme coûte alors ~2x plus de débit) et débit égal (uniforme QP 42)
    rows_cmp = {"same QP (37): uniform 122 kb/s, ROI 69 kb/s": 37, "equal bitrate: uniform QP 42 (64 kb/s), ROI QP 37 (69 kb/s)": 42}
    fig, axs = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True)
    for row, (title, uqp) in enumerate(rows_cmp.items()):
        pts = [("normal ViT, uniform stream", full, ("V_full", "uniform_full", uqp),
                dict(color="#555555", marker="o", mfc="white")),
               ("normal ViT, ROI stream", full, ("V_full", "roi_full", 37), dict(color="#56B4E9", marker="o")),
               ("ROI tokens only (V_drop), ROI stream", en["vit_drop_roi"], ("V_drop", "roi_roimask", 37),
                dict(color="#0072B2", marker="s")),
               ("ROI + coarse background (V_mix), ROI stream", en["vit_mix_roi"], ("V_mix", "roi_mix", 37),
                dict(color="#009E73", marker="^"))]
        for col, heads in enumerate(("all", "inside")):
            ax = axs[row, col]
            for label, mj, key, style in pts:
                ap = vit_ap(*key, heads)
                ax.plot(mj, ap, ms=10, ls="none", label=label, **style)
                if mj < full:
                    ax.annotate(f"{100 * (mj / full - 1):.0f} % energy", (mj, ap), textcoords="offset points",
                                xytext=(9, -3), fontsize=8)
            ax.set_xlim(0, 1200)
            ax.set_title(f"{title}\n" + ("all heads" if heads == "all" else "heads inside the sender ROI"), fontsize=9)
            if row == 1:
                ax.set_xlabel("receiver energy per frame (mJ, laptop CPU)")
            if col == 0:
                ax.set_ylabel("AP50-95")
    handles, labels = axs[1, 1].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=8, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("YOLOS-Tiny: normal ViT against our token-dropping versions", fontsize=10)
    fig.tight_layout()
    save(fig, "4_ap_vs_energy_laptop")
