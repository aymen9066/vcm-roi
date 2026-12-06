# Fichier : partanen/well_known.py
# Figure 4(c, d) du papier : les 5 vidéos Xiph (Johnny, KristenAndSara, vidyo1, vidyo3, vidyo4).
#   1. agrandit chaque vidéo 720p en 1080p (le suiveur est entraîné à cette taille) et l'envoie à Kvazaar, qui écrit
#      les vecteurs (mêmes réglages que 2_kvazaar_vectors) ;
#   2. suit chaque tête séparément (sans suivi, moyenne, proposé avec 3 graines) contre les boîtes de clean_heads.py ;
#   3. moyenne par vidéo puis sur les vidéos, et trace la figure au format du papier.
# Usage : python partanen/well_known.py   (environ 10 minutes)
import os
import subprocess
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tracker as lib
from clean_heads import PEOPLE, ROOT
from kvazaar_eval import KVAZAAR
from paper_format import STYLE, style
from train_eval import RESULTS, load_net

OUT = os.path.join(RESULTS, "5_well_known")
MOTION = os.path.join(ROOT, "motion")
SCALE = 1.5  # 1280x720 -> 1920x1080
QP = 37
SEEDS = range(3)
# Valeurs lues à l'œil sur la figure 4(c, d) du papier (±1 point d'IoU, ±2 px environ)
PAPER = {"iou": {"proposed": [92, 89, 87, 84, 85, 81, 83, 81], "mean": [92, 88, 86, 83, 81, 80, 80, 80.5],
                 "no_tracking": [88, 80, 77, 74.5, 74, 70, 72, 72]},
         "center_error": {"proposed": [8, 11, 14, 18, 16, 23, 18, 19], "mean": [9, 13, 16, 20, 22, 24, 23, 22],
                          "no_tracking": [18, 34, 41, 49, 49, 60, 51, 51]}}


def motion_vectors(video):
    """Agrandissement Lanczos par ffmpeg, envoyé directement à Kvazaar : rien n'est écrit en 1080p sur le disque."""
    path = os.path.join(MOTION, f"{video}.mv")
    if not os.path.exists(path):
        os.makedirs(MOTION, exist_ok=True)
        start = time.time()
        scale = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-i", os.path.join(ROOT, f"{video}.y4m"),
                                  "-vf", "scale=1920:1080:flags=lanczos", "-pix_fmt", "yuv420p", "-f", "rawvideo", "-"],
                                 stdout=subprocess.PIPE)
        subprocess.run([KVAZAAR, "-i", "-", "--input-res", "1920x1080", "--input-fps", "60", "--preset", "ultrafast",
                        "--gop", "0", "--qp", str(QP), "-o", os.devnull], stdin=scale.stdout, check=True,
                       capture_output=True, env={**os.environ, "KVZ_MV_DUMP": path + ".part"})
        assert scale.wait() == 0, video
        os.rename(path + ".part", path)
        print(f"{video} : vecteurs en {time.time() - start:.0f} s", flush=True)
    return np.memmap(path, lib.MV_RECORD, "r")["mv"]


def heads(video, person):
    """Boîtes de référence de clean_heads.py, passées en coordonnées 1080p."""
    rows = np.loadtxt(os.path.join(ROOT, "detections", f"{video}_p{person}.txt"), delimiter=",", ndmin=2)
    return (rows[:, 1:5] * SCALE).astype(np.float32)


def evaluate():
    nets = {seed: lib.StepNet(load_net(seed)) for seed in SEEDS}
    rows = []
    for video, count in PEOPLE.items():
        motion = motion_vectors(video)
        for person in range(count):
            boxes = heads(video, person)
            assert len(boxes) == len(motion), video
            methods = [("no_tracking", "", lib.step_none), ("mean", "", lib.step_mean)]
            methods += [("proposed", seed, nets[seed]) for seed in SEEDS]
            for method, seed, step in methods:
                for interval in lib.INTERVALS:
                    estimate = lib.track(motion, boxes, step, interval)
                    rows.append(dict(video=video, person=person, method=method, seed=seed, interval=interval,
                                     iou=float(lib.box_iou(estimate, boxes).mean()),
                                     center_error_1080p=float(lib.center_error(estimate, boxes).mean())))
        print(f"{video} : {count} tête(s) suivie(s)", flush=True)
    table = pd.DataFrame(rows)
    # Pixels 1080p : ×1,5 de nos erreurs 720p redonne celles du papier sans suivi (18, 34, 41, 49 px), donc le papier
    # a lui aussi agrandi ces vidéos en 1080p
    table["center_error"] = table["center_error_1080p"]
    table["center_error_720p"] = table["center_error_1080p"] / SCALE
    return table


def summarize(table):
    """Moyenne des graines et des têtes dans chaque vidéo, puis des 5 vidéos : chaque vidéo pèse autant."""
    per_video = table.groupby(["method", "video", "interval"])[["iou", "center_error"]].mean().reset_index()
    summary = per_video.groupby(["method", "interval"])[["iou", "center_error"]].mean().reset_index()
    summary["iou"] *= 100
    for metric in ("iou", "center_error"):
        for method, values in PAPER[metric].items():
            summary.loc[summary["method"] == method, f"paper_{metric}"] = values
    return per_video, summary


def figure(summary):
    """Même disposition et mêmes échelles que la figure 4(c, d) du papier ; les points creux sont le papier."""
    figure_, axes = plt.subplots(2, 1, figsize=(5.6, 4.4), facecolor="white")
    for method, (label, color, marker) in STYLE.items():
        line = summary[summary["method"] == method].sort_values("interval")
        for axis, metric in zip(axes, ("iou", "center_error")):
            axis.plot(line["interval"], line[metric], color=color, lw=0.9, ls="--", marker=marker, ms=4, label=label)
            axis.plot(line["interval"], line[f"paper_{metric}"], color=color, lw=0, marker="o", ms=5, mfc="none",
                      mew=0.9)
    axes[0].plot([], [], color="#555555", lw=0, marker="o", ms=5, mfc="none", label="Paper (read off its chart)")
    axes[0].set_ylim(60, 100)
    axes[0].set_ylabel("IoU (%)")
    axes[0].legend(ncol=2, frameon=False, loc="lower left", fontsize=7.5)
    axes[0].set_title("(c) IoU, well-known test videos", fontsize=9)
    axes[1].set_ylim(0, 100)
    axes[1].set_ylabel("ROI center error (px)")
    axes[1].set_title("(d) ROI center error, well-known test videos (1080p pixels)", fontsize=9)
    style(axes[0])
    style(axes[1], "Detection interval")
    figure_.tight_layout()
    figure_.savefig(os.path.join(OUT, "fig4_cd.png"), dpi=200)


def main():
    os.makedirs(OUT, exist_ok=True)
    table = evaluate()
    table.round(4).to_csv(os.path.join(OUT, "per_head.csv"), index=False)
    per_video, summary = summarize(table)
    per_video.round(4).to_csv(os.path.join(OUT, "per_video.csv"), index=False)
    summary.round(2).to_csv(os.path.join(OUT, "fig4_cd.csv"), index=False)
    figure(summary)
    print(summary.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
