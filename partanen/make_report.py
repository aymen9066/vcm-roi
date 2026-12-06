# Fichier : partanen/make_report.py
# Résume les résultats en tableaux CSV et trace la comparaison avec la figure 4 du papier.
# Usage : python partanen/make_report.py
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_eval import RESULTS, SUPPLIED

# Lu à l'œil sur la figure 4(a, b) du papier : à ne pas citer comme des valeurs exactes
INTERVALS = [32, 64, 96, 128, 160, 192, 224, 256]
PAPER_IOU = {"proposed": [92, 87, 82.5, 79.5, 77, 73.5, 72.5, 72],
             "mean": [87, 78, 72, 67, 64, 62, 60.5, 60.5],
             "no_tracking": [69, 57, 50, 45, 41, 39, 38, 38]}
PAPER_CENTER = {"proposed": [12, 20, 33, 45, 57, 68, 73, 72],
                "mean": [12, 25, 42, 58, 76, 83, 90, 88],
                "no_tracking": [70, 122, 170, 218, 265, 277, 290, 285]}
METHODS = {"proposed": ("Proposé", "#2a78d6"), "mean": ("Moyenne", "#eb6834"), "no_tracking": ("Sans suivi", "#1baf7a")}
INK, MUTED, SURFACE = "#0b0b0b", "#52514e", "#fcfcfb"


def supplied_summary():
    """Moyenne par graine sur les vidéos, puis moyenne et écart-type entre graines."""
    rows = pd.concat(pd.read_csv(p) for p in glob.glob(os.path.join(SUPPLIED, "per_video_seed*.csv")))
    by_seed = rows.groupby(["method", "interval", "seed"])[["iou", "center_error"]].mean().reset_index()
    summary = by_seed.groupby(["method", "interval"]).agg(
        iou=("iou", "mean"), iou_std=("iou", "std"), center_error=("center_error", "mean"),
        center_error_std=("center_error", "std")).reset_index()
    summary["paper_iou_by_eye"] = [dict(zip(INTERVALS, PAPER_IOU.get(m, [None] * 8)))[i]
                                   for m, i in zip(summary["method"], summary["interval"])]
    summary["paper_center_by_eye"] = [dict(zip(INTERVALS, PAPER_CENTER.get(m, [None] * 8)))[i]
                                      for m, i in zip(summary["method"], summary["interval"])]
    summary.to_csv(os.path.join(SUPPLIED, "summary.csv"), index=False)
    return summary


def plot_panel(axis, summary, column, paper, scale, ylabel):
    for method, (label, color) in METHODS.items():
        ours = summary[summary["method"] == method].sort_values("interval")
        axis.plot(ours["interval"], ours[column] * scale, color=color, lw=2, marker="o", ms=5, label=f"{label} : nous")
        axis.plot(INTERVALS, paper[method], color=color, lw=1.5, ls="--", marker="o", ms=4, mfc=SURFACE,
                  label=f"{label} : papier")
    axis.set_xticks(INTERVALS)
    axis.set_xlabel("Intervalle de détection (images)", color=MUTED)
    axis.set_ylabel(ylabel, color=MUTED)
    axis.grid(axis="y", color="#e6e5e1", lw=0.8)
    axis.set_axisbelow(True)
    axis.tick_params(colors=MUTED, length=0)
    axis.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        axis.spines[side].set_visible(False)
    axis.spines["bottom"].set_color("#c9c8c2")


def plot_figure(summary):
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.4), facecolor=SURFACE)
    plot_panel(axes[0], summary, "iou", PAPER_IOU, 100, "IoU moyenne (%)")
    plot_panel(axes[1], summary, "center_error", PAPER_CENTER, 1, "Erreur de centre moyenne (pixels)")
    axes[0].set_ylim(20, 100)
    axes[0].set_title("IoU contre les détections image par image", loc="left", color=INK, fontsize=11)
    axes[1].set_title("Erreur de centre", loc="left", color=INK, fontsize=11)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, ncol=3, loc="lower center", frameon=False, fontsize=9, labelcolor=INK)
    figure.text(0.99, 0.02, "Valeurs du papier lues à l'œil sur sa figure 4.\nNous : moyenne de 3 graines, a48 à a85.",
                ha="right", color=MUTED, fontsize=8)
    figure.tight_layout(rect=(0, 0.13, 1, 1))
    path = os.path.join(RESULTS, "figures", "fig4_comparison.png")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    figure.savefig(path, dpi=170)
    print("Figure :", path)


def kvazaar_summary():
    path = os.path.join(RESULTS, "2_kvazaar_vectors", "per_video.csv")
    if not os.path.exists(path):
        return
    rows = pd.read_csv(path)
    videos = rows["seq"].nunique()
    summary = rows.groupby(["vectors", "qp", "method", "interval"], dropna=False)[["iou", "center_error"]].mean().reset_index()
    summary["videos"] = videos
    summary.to_csv(os.path.join(RESULTS, "2_kvazaar_vectors", "summary.csv"), index=False)
    print(f"{videos} vidéos encodées")
    print(summary[summary["interval"].isin([32, 64, 128, 256])].round(3).to_string(index=False))


if __name__ == "__main__":
    table = supplied_summary()
    print(table.round(3).to_string(index=False))
    plot_figure(table)
    kvazaar_summary()
