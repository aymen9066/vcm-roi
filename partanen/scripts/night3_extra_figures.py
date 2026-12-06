# Fichier : partanen/scripts/night3_extra_figures.py
# Trois figures du rapport de la nuit 3 qui reprennent, avec les données de la nuit 3, des figures de la synthèse :
#   11_sender_energy        : énergie de l'émetteur + décodage par étape, par résolution, QP 32 et 37 (mesurée)
#   12_trackers             : tâche une image sur K, trois façons de remplir les images intermédiaires (suiveur de
#                             Partanen, vecteur de mouvement moyen, boîtes laissées en place) ; REJOUÉ sur les détections
#                             réelles enregistrées pendant la nuit (collect/), aucune nouvelle inférence
#   13_models_equal_bitrate : à débit égal, mAP de chaque modèle de tâche sur flux uniforme et sur flux RoI
# Usage : python partanen/scripts/night3_extra_figures.py results_partanen/6_vcm/20261130_225701 [night3]
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vcm.data import load_labels, sequence  # noqa: E402
from vcm.receiver import key_indices, receiver_predictions  # noqa: E402
from vcm.task import mean_average_precision  # noqa: E402
from vcm.tracking import BoxTracker  # noqa: E402

RUN = sys.argv[1]
CONFIG = sys.argv[2] if len(sys.argv) > 2 else "night3"
DATA = os.path.join(RUN, CONFIG)
OUT = os.path.join(DATA, "night3_figures")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": .3, "figure.dpi": 140, "savefig.bbox": "tight"})
MODELS = {"head_n": "YOLOv8n", "head_s": "YOLOv8s", "head_m": "YOLOv8m"}
SENDERS = {"uniform": "Uniform", "yolo_k64_track_qpmap": "ROI (conf 0.25)", "yolo_k64_track_c05_qpmap": "ROI (conf 0.05)"}
STAGES = [("E_roi", "E_roi (sender detector + tracker)", "#CC79A7"), ("E_alloc", "E_alloc (QP map)", "#F0E442"),
          ("E_enc", "E_enc (Kvazaar encoding)", "#0072B2"), ("E_dec", "E_dec (FFmpeg decoding)", "#56B4E9")]


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".png"))
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    plt.close(fig)


def fig11_sender_energy():
    e = pd.read_csv(os.path.join(DATA, "summary", "energy_qp32_37.csv"))
    g = e.groupby(["resolution", "method", "qp"])[[s for s, _, _ in STAGES] + ["E_sender"]].mean().reset_index()
    g["E_chain"] = g[[s for s, _, _ in STAGES]].sum(axis=1)
    g.round(2).to_csv(os.path.join(OUT, "11_sender_energy.csv"), index=False)
    fig, axs = plt.subplots(2, 3, figsize=(10.5, 7))
    for row, qp in enumerate((32, 37)):
        for ax, res in zip(axs[row], ("360p", "720p", "1080p")):
            part = g[(g.resolution == res) & (g.qp == qp)].set_index("method")
            uni = part.loc["uniform", "E_chain"]
            for x, method in enumerate(SENDERS):
                r, bottom = part.loc[method], 0
                for s, _, color in STAGES:
                    ax.bar(x, r[s], bottom=bottom, color=color, width=.7, edgecolor="white", linewidth=.6)
                    bottom += r[s]
                text = f"{bottom:.0f}" + ("" if method == "uniform" else f"\n{100 * (bottom / uni - 1):+.0f}%")
                ax.text(x, bottom, text, ha="center", va="bottom", fontsize=9)
            ax.set_xticks(range(len(SENDERS)), ["Uniform", "ROI\nconf 0.25", "ROI\nconf 0.05"], fontsize=9)
            ax.set_ylim(0, part.E_chain.max() * 1.3)
            ax.set_title(f"{res}, QP {qp}", fontsize=10, loc="left", fontweight="bold")
            if res == "360p":
                ax.set_ylabel("energy per frame (mJ)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in STAGES]
    fig.legend(handles, [n for _, n, _ in STAGES], loc="lower center", ncol=2, fontsize=9, frameon=False,
               bbox_to_anchor=(.5, -.06))
    fig.suptitle("Night 3, measured: sender + decoding energy per frame (task excluded), mean of the videos of each "
                 "resolution.\nAbove each bar: total, and change against uniform", fontsize=10, x=.01, ha="left")
    fig.tight_layout()
    save(fig, "11_sender_energy")


def unpack(a, frames):
    return [a[a[:, 0] == i, 1:] for i in range(frames)]


def fig12_trackers(qp=37):
    path = os.path.join(OUT, f"12_trackers_qp{qp}.csv")
    cfg = yaml.safe_load(open(os.path.join(RUN, f"{CONFIG}.yaml")))
    frames, weights = cfg["frames"], cfg["tracker_weights"]
    if not os.path.exists(path):  # le rejeu prend quelques minutes : on garde le CSV
        rows = []
        for seq_name in cfg["sequences"]:
            seq = sequence(seq_name)
            labels, W, H = load_labels(seq, frames), seq.width, seq.height
            for sender in ("uniform", "yolo_k64_track_qpmap"):
                d = np.load(os.path.join(DATA, "collect", f"{seq_name}_{sender}_qp{qp}.npz"))
                for model in MODELS:
                    every = unpack(d[model], frames)
                    rows.append(dict(seq=seq_name, sender=sender, model=model, K=1, tracker="every",
                                     map=mean_average_precision(labels, every, W, H)[0]))
                    trackers = {"partanen": BoxTracker(W, H, "proposed", 0, weights), "mean": BoxTracker(W, H, "mean"),
                                "hold": lambda motion, boxes: boxes}
                    for k in (8, 16, 32):
                        keys = {i: every[i] for i in key_indices(frames, k)}
                        for name, tracker in trackers.items():
                            preds = receiver_predictions(keys, d["motions"], k, set(range(frames)), tracker)
                            rows.append(dict(seq=seq_name, sender=sender, model=model, K=k, tracker=name,
                                             map=mean_average_precision(labels, preds, W, H)[0]))
                print(seq_name, sender, flush=True)
        pd.DataFrame(rows).to_csv(path, index=False)
    t = pd.read_csv(path).groupby(["sender", "model", "K", "tracker"]).map.mean().reset_index()
    t.round(2).to_csv(os.path.join(OUT, f"12_trackers_qp{qp}_mean.csv"), index=False)
    styles = {"partanen": ("Partanen tracker", "#D55E00", "-"), "mean": ("mean motion vector", "#0072B2", "--"),
              "hold": ("hold boxes (no tracking)", "#999999", ":")}
    fig, axs = plt.subplots(1, 3, figsize=(11, 4.2), sharey=True)
    for ax, (model, mname) in zip(axs, MODELS.items()):
        for sender, marker, mfc in (("uniform", "o", "white"), ("yolo_k64_track_qpmap", "s", None)):
            p = t[(t.model == model) & (t.sender == sender)]
            k1 = p[p.K == 1]["map"].item()
            for name, (label, color, ls) in styles.items():
                q = p[p.tracker == name].sort_values("K")
                ax.plot([1] + list(q.K), [k1] + list(q["map"]), color=color, ls=ls, marker=marker, mfc=mfc or color, ms=6,
                        lw=1.6, label=f"{label}, {'uniform' if sender == 'uniform' else 'ROI'} stream")
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 8, 16, 32], ["K = 1", "K = 8", "K = 16", "K = 32"])
        ax.set_title(mname, loc="left", fontweight="bold")
    axs[0].set_ylabel("mAP@[.5:.95], all 240 frames")
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8.5, frameon=False, bbox_to_anchor=(.5, -.1))
    fig.suptitle(f"Task on 1 frame in K, QP {qp}, mean of the 7 videos (night 3 detections, replayed): "
                 "how the frames in between are filled", fontsize=10, x=.01, ha="left")
    fig.tight_layout()
    save(fig, f"12_trackers_qp{qp}")


def fig13_models_equal_bitrate():
    q = pd.read_csv(os.path.join(DATA, "quality.csv"))
    g = q.groupby(["method", "qp"])[["bitrate_kbps"] + [f"map_{m}" for m in MODELS]].mean().reset_index().set_index(
        ["method", "qp"])
    e = pd.read_csv(os.path.join(DATA, "summary", "energy_qp32_37.csv"))
    task = {m: e[e.qp == 37][f"E_task_{m}"].mean() for m in MODELS}
    pairs = [(37, 32), (42, 37)]
    rows = []
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.3), sharey=True)
    colors = ["#0072B2", "#E69F00", "#009E73"]
    for ax, (uqp, rqp) in zip(axs, pairs):
        u, r = g.loc[("uniform", uqp)], g.loc[("yolo_k64_track_qpmap", rqp)]
        for i, (m, mname) in enumerate(MODELS.items()):
            for dx, row, hatch, alpha in ((-.19, u, "//", .45), (.19, r, None, 1)):
                ax.bar(i + dx, row[f"map_{m}"], width=.36, color=colors[i], alpha=alpha, hatch=hatch, edgecolor="white")
                ax.text(i + dx, row[f"map_{m}"] + .3, f"{row[f'map_{m}']:.1f}", ha="center", va="bottom", fontsize=9)
            rows.append(dict(uniform_qp=uqp, roi_qp=rqp, uniform_kbps=u.bitrate_kbps, roi_kbps=r.bitrate_kbps, model=m,
                             map_uniform=u[f"map_{m}"], map_roi=r[f"map_{m}"], E_task_mj=task[m]))
        ax.set_xticks(range(3), [f"{n}\n{task[m]:,.0f} mJ" for m, n in MODELS.items()])
        ax.set_ylim(60, 97)
        ax.set_title(f"About {r.bitrate_kbps:.0f} kb/s\nuniform QP {uqp} ({u.bitrate_kbps:.0f} kb/s) vs ROI QP {rqp} "
                     f"({r.bitrate_kbps:.0f} kb/s)", fontsize=9.5, loc="left")
    axs[0].set_ylabel("mAP@[.5:.95], task on every frame")
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor="#bbbbbb", hatch="//", alpha=.6, edgecolor="white"),
               plt.Rectangle((0, 0), 1, 1, facecolor="#555555")]
    fig.legend(handles, ["light, hatched = uniform coding", "solid = ROI coding"], loc="lower center", ncol=2,
               frameon=False, bbox_to_anchor=(.5, -.06))
    fig.suptitle("Night 3, same bandwidth: accuracy of each task model on uniform and ROI streams "
                 "(under each model: its measured energy per frame)", fontsize=10, x=.01, ha="left")
    fig.tight_layout()
    save(fig, "13_models_equal_bitrate")
    pd.DataFrame(rows).round(2).to_csv(os.path.join(OUT, "13_models_equal_bitrate.csv"), index=False)


if __name__ == "__main__":
    fig11_sender_energy()
    fig13_models_equal_bitrate()
    fig12_trackers()
