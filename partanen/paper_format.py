# Fichier : partanen/paper_format.py
# Nos résultats dans le format du papier : tableau II (mesuré), figure 4(a, b) et figure 5.
# Usage : python partanen/paper_format.py   (environ 2 minutes, à lancer sur une machine calme)
import csv
import os
import statistics
import sys
import time

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tracker as lib
from train_eval import PROJECT, RESULTS, SUPPLIED, load_net

OUT = os.path.join(RESULTS, "4_paper_format")
INTERVALS = [32, 64, 96, 128, 160, 192, 224, 256]
ROI_COUNTS = [1, 5, 10]
ROUNDS = 7  # médiane de plusieurs passes : le portable n'est pas forcément au repos
PAPER = {"yolo_flops": 8.7e9, "tracker_flops": 0.47e6, "yolo_1core": 97.0, "yolo_multi": 53.0, 1: 0.43, 5: 1.68, 10: 3.16}
# Mêmes teintes et marqueurs que les figures du papier
STYLE = {"proposed": ("Proposed", "#1a8a1a", "D"), "mean": ("Mean", "#1f3fbf", "D"), "no_tracking": ("No-tracking", "#e02020", "D")}
ROI_MARKERS = {1: "D", 5: "x", 10: "+"}


def median_ms(run, count):
    """Médiane du temps par appel sur plusieurs passes, et écart entre la plus rapide et la plus lente."""
    times = []
    for _ in range(ROUNDS):
        start = time.perf_counter()
        for _ in range(count):
            run()
        times.append((time.perf_counter() - start) / count * 1000)
    return statistics.median(times), max(times) - min(times)


def tracker_times():
    """Temps par image sur un cœur : chaque RoI est traitée à la suite des autres, comme dans le papier."""
    torch.set_num_threads(1)
    step = lib.StepNet(load_net(0))
    motion, boxes = lib.load_motion("a48"), lib.load_boxes("a48")
    raw, state = motion[50], lib.to_center(boxes[49])
    results = {}
    for rois in ROI_COUNTS:
        run = lambda: [step(raw, state) for _ in range(rois)]
        for _ in range(100):
            run()
        results[rois] = median_ms(run, 2000 // rois)
    return results


def yolo_model():
    from ultralytics import YOLO
    return YOLO(os.path.join(PROJECT, "yolov8n.pt")).model.eval()


def yolo_flops(net):
    from thop import profile
    picture = torch.zeros(1, 3, 640, 640)
    macs, _ = profile(net, inputs=(picture,), verbose=False)
    return macs * 2  # convention d'ultralytics et du chiffre de 8,7 G : 1 multiplication-addition = 2 FLOPs


def yolo_times():
    """Propagation avant de YOLOv8n sur une vraie image de a48, sans pré- ni post-traitement."""
    net = yolo_model()
    luma = np.fromfile(os.path.join(PROJECT, "data", "head_tracking", "videos", "a48.yuv"), np.uint8, 1920 * 1080).reshape(1080, 1920)
    tensor = torch.from_numpy(cv2.resize(luma, (640, 640)).astype(np.float32) / 255).expand(3, -1, -1).unsqueeze(0)

    @torch.inference_mode()
    def run():
        net(tensor)

    results = {}
    for name, threads in (("multi", os.cpu_count() // 2), ("1core", 1)):
        torch.set_num_threads(threads)
        for _ in range(5):
            run()
        results[name] = median_ms(run, 10)
    return results


def write_table(tracker, yolo):
    """Tableau II : mêmes lignes que le papier, avec ses valeurs à côté des nôtres."""
    base = yolo["1core"][0]
    rows = [["FLOPs, YOLOv8n", f"{yolo['flops'] / 1e9:.1f}G", "8.7G"],
            ["FLOPs, proposed", f"{lib.count_macs() / 1e6:.2f}M (multiplications, by hand)", "0.47M"],
            ["YOLOv8n single-core (ms)", f"{base:.0f} (×1)", "97 (×1)"],
            ["YOLOv8n multi-core (ms)", f"{yolo['multi'][0]:.0f} (×{base / yolo['multi'][0]:.1f})", "53 (×2)"]]
    for rois in ROI_COUNTS:
        ours = tracker[rois][0]
        rows.append([f"Proposed, {rois} ROI{'s' if rois > 1 else ''} (ms)", f"{ours:.2f} (×{base / ours:.0f})",
                     f"{PAPER[rois]} (×{PAPER['yolo_1core'] / PAPER[rois]:.0f})"])
    with open(os.path.join(OUT, "table2.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["item", "ours", "paper"])
        writer.writerows(rows)
    spread = {"yolo_1core_ms": yolo["1core"][1], "yolo_multi_ms": yolo["multi"][1], **{f"tracker_{r}_ms": tracker[r][1] for r in ROI_COUNTS}}
    pd.Series(spread).round(3).to_csv(os.path.join(OUT, "table2_spread_ms.csv"), header=["fastest_to_slowest_ms"])
    return rows


def style(axis, xlabel=None):
    axis.set_xticks(INTERVALS)
    axis.grid(color="#d9d9d9", lw=0.7)
    axis.set_axisbelow(True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    if xlabel:
        axis.set_xlabel(xlabel)


def figure_4():
    """Figure 4(a, b) : IoU au-dessus, erreur de centre en dessous, mêmes échelles que le papier."""
    rows = pd.concat(pd.read_csv(os.path.join(SUPPLIED, f"per_video_seed{seed}.csv")) for seed in range(3))
    summary = rows.groupby(["method", "interval"])[["iou", "center_error"]].mean().reset_index()
    figure, axes = plt.subplots(2, 1, figsize=(5.6, 4.4), facecolor="white")
    for method, (label, color, marker) in STYLE.items():
        line = summary[summary["method"] == method].sort_values("interval")
        axes[0].plot(line["interval"], line["iou"] * 100, color=color, lw=0.9, ls="--", marker=marker, ms=4, label=label)
        axes[1].plot(line["interval"], line["center_error"], color=color, lw=0.9, ls="--", marker=marker, ms=4, label=label)
    axes[0].set_ylim(20, 100)
    axes[0].set_ylabel("IoU (%)")
    axes[0].legend(ncol=3, frameon=False, loc="upper right", fontsize=8)
    axes[0].set_title("(a) IoU, test videos a48–a85", fontsize=9)
    axes[1].set_ylim(0, 300)
    axes[1].set_ylabel("ROI center error (px)")
    axes[1].set_title("(b) ROI center error, test videos a48–a85", fontsize=9)
    style(axes[0])
    style(axes[1], "Detection interval")
    figure.tight_layout()
    figure.savefig(os.path.join(OUT, "fig4_ab.png"), dpi=200)
    table = summary[summary["method"].isin(STYLE)].round(3)
    table.to_csv(os.path.join(OUT, "fig4_ab.csv"), index=False)


def figure_5(tracker, yolo):
    """Figure 5 : temps de YOLOv8n seul / temps moyen par image avec une détection toutes les N images."""
    base = yolo["1core"][0]
    rows = []
    figure, axis = plt.subplots(figsize=(5.6, 2.2), facecolor="white")
    for rois in ROI_COUNTS:
        ours = [base / (base / n + tracker[rois][0]) for n in INTERVALS]
        paper = [PAPER["yolo_1core"] / (PAPER["yolo_1core"] / n + PAPER[rois]) for n in INTERVALS]
        rows += [dict(rois=rois, interval=n, ours=round(o, 1), paper_computed=round(p, 1)) for n, o, p in zip(INTERVALS, ours, paper)]
        axis.plot(INTERVALS, ours, color="#1a8a1a", lw=0.9, ls="--", marker=ROI_MARKERS[rois], ms=5,
                  label=f"{rois} ROI{'s' if rois > 1 else ''}")
    axis.set_ylim(bottom=0)
    axis.yaxis.set_major_formatter(lambda value, _: f"{value:.0f}×")
    axis.set_ylabel("Practical speedup")
    axis.legend(ncol=3, frameon=False, loc="upper center", fontsize=8)
    style(axis, "Detection interval")
    figure.tight_layout()
    figure.savefig(os.path.join(OUT, "fig5.png"), dpi=200)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "fig5.csv"), index=False)
    return rows


def main():
    os.makedirs(OUT, exist_ok=True)
    print("Charge moyenne :", os.getloadavg())
    figure_4()
    tracker = tracker_times()
    yolo = yolo_times()
    yolo["flops"] = yolo_flops(yolo_model())
    for row in write_table(tracker, yolo):
        print(row)
    for row in figure_5(tracker, yolo):
        if row["interval"] in (64, 256):
            print(row)
    print("Charge moyenne :", os.getloadavg())
    print(OUT)


if __name__ == "__main__":
    main()
