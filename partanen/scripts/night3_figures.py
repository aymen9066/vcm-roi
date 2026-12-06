# Fichier : partanen/scripts/night3_figures.py
# Figures et tableaux de night3 (nuit finale, tête seulement), en plus de make_figures.py. Chaque figure est faite à
# part : si une donnée manque, les autres sortent quand même. Sortie : <run>/<config>/night3_figures/
#   1 mAP contre débit (3 modèles de tâche) : on lit le même QP (points d'un même QP) et le débit égal (courbes)
#   2 tableau des écarts RoI - uniforme : au même QP, et à débit égal (interpolation en log-débit)
#   3 énergie par étape (barres empilées), QP 32 et 37 : émetteur, encodage, décodage, tâche (3 modèles), suivi K = 8
#   4 machine à machine par zone : PSNR RoI / hors RoI, écart des caractéristiques (image, têtes), fidélité
#   5 seuil de l'émetteur 0,25 contre 0,05, et fond +12 contre +16 : débit, mAP, fidélité
#   6 ViT sur Xiph (précision) : toutes les têtes / dans la RoI, contre le débit
#   7 récepteur une image sur K (8, 16) sur les trois émetteurs
#   8 PSNR et SSIM (qualité pour l'humain) : image entière, têtes de référence, fond ; RoI / hors RoI (frames/*.npz)
#   9 énergie du ViT sur les images Xiph (PyTorch, même nuit) : normal contre jetons RoI seulement
# Usage : python partanen/scripts/night3_figures.py <dossier du run> [night3]
import glob
import os
import sys
import traceback

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

RUN = sys.argv[1]
CONFIG = sys.argv[2] if len(sys.argv) > 2 else "night3"
BG = CONFIG.replace("night3", "night3_bg")
DATA = os.path.join(RUN, CONFIG)
OUT = os.path.join(DATA, "night3_figures")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": .3, "figure.dpi": 130, "savefig.bbox": "tight"})
# Okabe-Ito ; uniforme en tirets et marqueurs creux
STYLE = {"uniform": dict(color="#555555", ls="--", marker="o", mfc="white"),
         "yolo_k64_track_qpmap": dict(color="#0072B2", ls="-", marker="s"),
         "yolo_k64_track_c05_qpmap": dict(color="#009E73", ls="-", marker="^"),
         "yolo_k64_track_bg16_qpmap": dict(color="#D55E00", ls=":", marker="d")}
LABEL = {"uniform": "uniform", "yolo_k64_track_qpmap": "ROI (sender conf 0.25)",
         "yolo_k64_track_c05_qpmap": "ROI (sender conf 0.05)", "yolo_k64_track_bg16_qpmap": "ROI, background +16"}
SHORT = {"uniform": "uniform", "yolo_k64_track_qpmap": "ROI 0.25", "yolo_k64_track_c05_qpmap": "ROI 0.05"}
MODELS = ["head_n", "head_s", "head_m"]


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".png"))
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    plt.close(fig)


def quality():
    q = pd.read_csv(os.path.join(DATA, "quality.csv"))
    bg = os.path.join(RUN, BG, "quality.csv")
    if os.path.exists(bg):
        q = pd.concat([q, pd.read_csv(bg)], ignore_index=True)
    return q


def mean_by(q, cols):
    """Moyenne sur les vidéos (même poids pour chaque vidéo)."""
    return q.groupby(["method", "qp"])[cols].mean(numeric_only=True).reset_index()


def log_rate(ax):
    from matplotlib.ticker import FuncFormatter, LogLocator
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.minorticks_off()
    ax.set_xlabel("bitrate (kb/s, log; mean of the videos)")


def fig1_map_vs_bitrate():
    q = mean_by(quality(), ["bitrate_kbps"] + [f"map_{m}" for m in MODELS])
    fig, axs = plt.subplots(1, 3, figsize=(14, 4), sharey=False)
    for ax, model in zip(axs, MODELS):
        for method, g in q.groupby("method"):
            g = g.sort_values("bitrate_kbps")
            ax.plot(g.bitrate_kbps, g[f"map_{model}"], label=LABEL.get(method, method), lw=1.8, ms=6, **STYLE.get(method, {}))
            for _, r in g.iterrows():
                if method == "uniform":
                    ax.annotate(f"QP{r.qp}", (r.bitrate_kbps, r[f"map_{model}"]), fontsize=6, xytext=(3, 3),
                                textcoords="offset points", color="#555555")
        ax.set_title(f"task model {model}", fontsize=9)
        log_rate(ax)
    axs[0].set_ylabel("mAP@[.5:.95] (labels: cleaned YOLOv8m boxes)")
    axs[0].legend(fontsize=8)
    fig.suptitle("Accuracy against bitrate: same QP = same marker label; equal bitrate = vertical line", fontsize=10)
    save(fig, "1_map_vs_bitrate")


def fig2_gap_table():
    """Écart RoI − uniforme, calculé PAR VIDÉO puis moyenné (relecture du code du 01/12 : moyenner les débits des trois
    résolutions avant le calcul pondérait le 1080p et gonflait l'écart à débit égal). À débit égal : interpolation en
    log-débit sur la courbe uniforme de la MÊME vidéo ; n_in_range = vidéos dont le débit RoI tombe dans cette courbe."""
    q = quality()
    rows = []
    for method in [m for m in q.method.unique() if m != "uniform"]:
        for qp in sorted(q[q.method == method].qp.unique()):
            per_video = []
            for seq, g in q[q.method.isin([method, "uniform"])].groupby("sequence"):
                uni = g[g.method == "uniform"].sort_values("bitrate_kbps")
                r = g[(g.method == method) & (g.qp == qp)]
                u_same = uni[uni.qp == qp]
                if r.empty or u_same.empty:
                    continue
                r = r.iloc[0]
                v = dict(rate_pct=100 * (r.bitrate_kbps / u_same.bitrate_kbps.item() - 1), kbps=r.bitrate_kbps)
                for m in MODELS:
                    v[f"{m}_same_qp"] = r[f"map_{m}"] - u_same[f"map_{m}"].item()
                    if uni.bitrate_kbps.min() <= r.bitrate_kbps <= uni.bitrate_kbps.max():
                        v[f"{m}_equal_bitrate"] = r[f"map_{m}"] - np.interp(np.log(r.bitrate_kbps), np.log(uni.bitrate_kbps),
                                                                           uni[f"map_{m}"])
                per_video.append(v)
            pv = pd.DataFrame(per_video)
            row = dict(method=method, qp=qp, n_videos=len(pv), kbps_mean=round(pv.kbps.mean(), 1),
                       bitrate_vs_uniform_same_qp_pct=round(pv.rate_pct.mean(), 1))
            for m in MODELS:
                row[f"{m}_same_qp"] = round(pv[f"{m}_same_qp"].mean(), 2)
                eq = pv.get(f"{m}_equal_bitrate")
                row[f"{m}_equal_bitrate"] = round(eq.mean(), 2) if eq is not None and eq.notna().any() else np.nan
                row["n_in_range"] = int(eq.notna().sum()) if eq is not None else 0
            rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(OUT, "2_roi_minus_uniform.csv"), index=False)
    print(t.to_string(index=False))


def net(e, stage):
    return e[f"{stage}_gross_mj"] - e["idle_w"] * e[f"{stage}_ms"]


def fig3_energy():
    e = pd.read_csv(os.path.join(DATA, "energy.csv"))
    stages = [("roi", "E_roi (sender)"), ("alloc", "E_alloc"), ("enc", "E_enc"), ("dec", "E_dec")]
    for stage, _ in stages:
        e[f"net_{stage}"] = net(e, stage)
    for m in MODELS:
        e[f"net_task_{m}"] = e[f"task_gross_mj_{m}"] - e.idle_w * e[f"task_ms_{m}"]
        if f"track_gross_mj_rx8_{m}" in e:
            e[f"net_rx8_{m}"] = e[f"task_gross_mj_{m}"] / 8 + e[f"track_gross_mj_rx8_{m}"] - e.idle_w * (
                e[f"task_ms_{m}"] / 8 + e[f"track_ms_rx8_{m}"])
    cols = [c for c in e if c.startswith("net_")]
    mean = e.groupby(["method", "qp"])[cols].mean().reset_index()
    mean.to_csv(os.path.join(OUT, "3_energy_net_mj_per_frame.csv"), index=False)
    qps = sorted(mean.qp.unique())
    fig, axs = plt.subplots(1, len(qps), figsize=(6 * len(qps), 4.5), sharey=True, squeeze=False)
    colors = ["#E69F00", "#F0E442", "#56B4E9", "#0072B2", "#CC79A7"]
    for ax, qp in zip(axs[0], qps):
        g = mean[mean.qp == qp].set_index("method")
        labels, x = [], 0
        for method in g.index:
            for receiver in [f"task_{m}" for m in MODELS] + ([f"rx8_{m}" for m in MODELS] if "net_rx8_head_n" in g else []):
                bottom = 0
                for (stage, name), color in zip(stages + [(receiver, "task")], colors):
                    value = max(g.loc[method, f"net_{stage}"], 0)
                    ax.bar(x, value, bottom=bottom, color=color, width=.8,
                           label=name if (x == 0 and receiver == "task_head_n") or (x == 0 and stage == receiver) else None)
                    bottom += value
                labels.append(f"{SHORT.get(method, method)}, {receiver.replace('task_', '').replace('rx8_', '1/8 ')}")
                x += 1
        ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=7)
        ax.set_yscale("log")
        ax.set_title(f"QP {qp}", fontsize=9)
    axs[0][0].set_ylabel("net energy per frame (mJ, log)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors]
    fig.legend(handles, [n for _, n in stages] + ["task (or 1-in-8 + tracking)"], loc="center left", fontsize=8,
               frameon=False, bbox_to_anchor=(1.0, 0.6))
    fig.suptitle("Energy per frame by stage (turbo off, laptop CPU); ROI 0.25 / 0.05 = sender confidence threshold",
                 fontsize=10)
    save(fig, "3_energy_by_stage")


def frame_dumps():
    rows = []
    for path in glob.glob(os.path.join(RUN, "*", "frames", "*.npz")):
        d = np.load(path)
        stem = os.path.basename(path)[:-4]
        seq_method, qp = stem.rsplit("_qp", 1)
        cols = list(d["quality_columns"])
        quality_mean = dict(zip(cols, np.nanmean(d["quality"], axis=0)))
        row = dict(file=seq_method, qp=int(qp), **quality_mean)  # sans le suffixe _qpXX : la méthode se lit à la fin
        for m in MODELS:
            if f"features_{m}" in d:
                fc = list(d[f"features_{m}_columns"])
                row |= {f"{m}_{c}": v for c, v in zip(fc, np.nanmean(d[f"features_{m}"], axis=0))}
        rows.append(row)
    return pd.DataFrame(rows)


def fig4_machine_to_machine():
    q = quality()
    cols = ["bitrate_kbps", "psnr_heads", "psnr_background"] + [f"self_{m}_map" for m in MODELS] + \
           [f"self_{m}_feat_err" for m in MODELS] + [f"self_{m}_feat_err_heads" for m in MODELS]
    g = mean_by(q, [c for c in cols if c in q])
    g.to_csv(os.path.join(OUT, "4_machine_to_machine_by_method_qp.csv"), index=False)
    f = frame_dumps()
    if len(f):
        f.to_csv(os.path.join(OUT, "4_frame_dumps_means.csv"), index=False)
    fig, axs = plt.subplots(1, 3, figsize=(14, 4))
    panels = [("self_head_n_map", "fidelity: head_n decoded vs head_n original (mAP)"),
              ("self_head_n_feat_err_heads", "feature error in the heads (%), head_n"),
              ("self_head_n_feat_err", "feature error, whole image (%), head_n")]
    for ax, (col, title) in zip(axs, panels):
        if col not in g:
            continue
        for method, h in g.groupby("method"):
            h = h.sort_values("bitrate_kbps")
            ax.plot(h.bitrate_kbps, h[col], label=LABEL.get(method, method), lw=1.8, ms=6, **STYLE.get(method, {}))
        ax.set_title(title, fontsize=9)
        log_rate(ax)
    axs[0].legend(fontsize=8)
    fig.suptitle("Machine-to-machine measures (levels 2 and 3), mean of the videos", fontsize=10)
    save(fig, "4_machine_to_machine")


def fig5_variants():
    q = mean_by(quality(), ["bitrate_kbps", "protected_share", "map_head_n", "map_head_m", "self_head_n_map"])
    t = q[q.method != "uniform"].sort_values(["qp", "method"])
    t.to_csv(os.path.join(OUT, "5_sender_variants.csv"), index=False)
    print(t.round(2).to_string(index=False))


# Sur Xiph, les deux seuils de l'émetteur (0,25 et 0,05) donnent presque les mêmes courbes (écart <= 0,2 point) : la
# courbe 0,05 est tracée en marqueurs creux par-dessus la 0,25 pour rester visible.
OVER = {"yolo_k64_track_c05_qpmap": dict(mfc="white", ms=7, mew=1.5, lw=1.2, zorder=4)}


def fig6_vit():
    path = os.path.join(DATA, "vit_xiph.csv")
    v = pd.read_csv(path)
    v = v[v.sender != "original"].groupby(["test", "qp", "heads"])[["ap", "kbps", "kept_share"]].mean().reset_index()
    v.to_csv(os.path.join(OUT, "6_vit_xiph.csv"), index=False)
    # Sur Xiph, aucune tête n'est hors de la RoI de l'émetteur : « toutes les têtes » = « têtes dans la RoI », un seul panneau
    fig, ax = plt.subplots(figsize=(7, 4.3))
    for test, h in v[v.heads == "all"].groupby("test"):
        h = h.sort_values("kbps")
        sender = test.rsplit("_", 1)[0]
        style = dict(STYLE.get(sender, {}), lw=1.8, ms=6)
        if test.endswith("_full") and sender != "uniform":
            style.update(ls=":", alpha=.8)
        style.update(OVER.get(sender, {}))
        if test.endswith("_full") and sender != "uniform":
            style["ls"] = ":"
        ax.plot(h.kbps, h.ap, label=f"{LABEL.get(sender, sender)}, {'normal ViT' if test.endswith('full') else 'ROI tokens only'}",
                **style)
    ax.set_title("all heads (on Xiph every head is inside the sender ROI, so this is also the in-ROI AP)", fontsize=9)
    log_rate(ax)
    ax.set_ylabel("AP50-95 (ViT trained on HollywoodHeads)")
    ax.legend(fontsize=8)
    fig.suptitle("YOLOS-Tiny on the Xiph videos: normal ViT vs ROI tokens only (open markers: sender conf 0.05)", fontsize=10)
    save(fig, "6_vit_xiph")


def fig7_receiver():
    q = quality()
    cols = [c for c in q if c.startswith("map_rx") or c in [f"map_{m}" for m in MODELS]] + ["bitrate_kbps"]
    g = mean_by(q[q.method.isin(["uniform", "yolo_k64_track_qpmap", "yolo_k64_track_c05_qpmap"])], cols)
    g = g.rename(columns=lambda c: c.replace("map_rx", "map_K"))  # notation K du rapport : rx8 -> K8
    g.to_csv(os.path.join(OUT, "7_receiver_one_in_k.csv"), index=False)
    fig, axs = plt.subplots(1, 3, figsize=(11, 4), sharey=True)
    for ax, (col, title) in zip(axs, (("map_head_s", "K = 1 (task on every frame)"),
                                      ("map_K8_head_s", "K = 8 (task on 1 frame in 8 + tracking)"),
                                      ("map_K16_head_s", "K = 16 (task on 1 frame in 16 + tracking)"))):
        for method, h in g.groupby("method"):
            h = h.sort_values("bitrate_kbps")
            style = dict(STYLE.get(method, {}), lw=1.8, ms=6)
            style.update(OVER.get(method, {}))
            ax.plot(h.bitrate_kbps, h[col], label=LABEL.get(method, method), **style)
        ax.set_title(title, fontsize=9.5)
        log_rate(ax)
    axs[0].set_ylabel("mAP@[.5:.95], YOLOv8s")
    axs[0].legend(fontsize=8.5)
    fig.suptitle("Receiver task every frame (K = 1) vs 1 frame in K with motion-vector tracking (mean of the 7 videos); "
                 "open markers: sender conf 0.05, on top of 0.25", fontsize=10)
    fig.tight_layout()
    save(fig, "7_receiver_one_in_k")


def fig8_psnr_ssim():
    q = quality()
    g = mean_by(q, ["bitrate_kbps", "psnr", "ssim", "psnr_heads", "ssim_heads", "psnr_background", "ssim_background"])
    f = frame_dumps()
    if len(f) and "psnr_roi" in f:  # RoI / hors RoI de la carte de QP, moyenne des images par fichier
        f["method"] = f.file.str.replace(r"^.*?_(uniform|yolo_.*)$", r"\1", regex=True)
        roi = f.groupby(["method", "qp"])[["psnr_roi", "psnr_nonroi", "ssim_roi", "ssim_nonroi"]].mean().reset_index()
        g = g.merge(roi, on=["method", "qp"], how="left")
    g.to_csv(os.path.join(OUT, "8_psnr_ssim.csv"), index=False)
    fig, axs = plt.subplots(2, 3, figsize=(14, 7.5), sharex=True)
    for row, metric in enumerate(("psnr", "ssim")):
        for ax, zone, title in zip(axs[row], ("", "_heads", "_background"), ("whole frame", "reference heads", "background")):
            for method, h in g.groupby("method"):
                h = h.sort_values("bitrate_kbps")
                ax.plot(h.bitrate_kbps, h[metric + zone], label=LABEL.get(method, method),
                        **(dict(STYLE.get(method, {}), lw=1.8, ms=6) | OVER.get(method, {})))
            ax.set_title(f"{metric.upper()}, {title}", fontsize=9)
            ax.set_ylabel("dB" if metric == "psnr" else "SSIM")
            if row == 1:
                log_rate(ax)
    axs[0][0].legend(fontsize=8)
    fig.suptitle("Image quality for humans (luma), mean of the videos; ROI / non-ROI split in 8_psnr_ssim.csv", fontsize=10)
    save(fig, "8_psnr_ssim")


def fig9_vit_energy():
    """Précision contre énergie mesurée, comme la figure HollywoodHeads (vit_hh_4) : au même QP (37) et à débit égal
    (uniforme QP 42 contre RoI QP 37). Le ViT normal sur le flux RoI calcule les mêmes 576 jetons (512x288) : même énergie."""
    e = pd.read_csv(os.path.join(DATA, "vit_xiph_energy.csv"))
    g = e.groupby("config").agg(net_mj=("net_mj", "median"), q1=("net_mj", lambda x: x.quantile(.25)),
                                q3=("net_mj", lambda x: x.quantile(.75)), ms=("wall_ms", "median"),
                                kept=("kept_share", "mean")).reset_index()
    g.to_csv(os.path.join(OUT, "9_vit_energy_xiph.csv"), index=False)
    en = g.set_index(g.config.str.split("_").str[:2].str.join("_")).net_mj  # vit_full, vit_drop
    v = pd.read_csv(os.path.join(DATA, "vit_xiph.csv"))
    v = v[(v.sender != "original") & (v.heads == "all")].groupby(["test", "qp"])[["ap", "kbps"]].mean()
    full = en["vit_full"]
    readings = {"same QP (37)": 37, "about equal bitrate: uniform at QP 42": 42}
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, (title, uqp) in zip(axs, readings.items()):
        pts = [("normal ViT, uniform stream", full, ("uniform_full", uqp), dict(color="#555555", marker="o", mfc="white")),
               ("normal ViT, ROI stream", full, ("yolo_k64_track_qpmap_full", 37), dict(color="#56B4E9", marker="o")),
               ("ROI tokens only (V_drop), ROI stream", en["vit_drop"], ("yolo_k64_track_qpmap_drop", 37),
                dict(color="#0072B2", marker="s"))]
        for label, mj, key, style in pts:
            r = v.loc[key]
            ax.plot(mj, r.ap, ms=11, ls="none", label=label, **style)
            ax.annotate(f"{r.ap:.1f} AP" + (f", {100 * (mj / full - 1):.0f} % energy" if mj < full else ""), (mj, r.ap),
                        textcoords="offset points", xytext=(10, -4), fontsize=9)
        ax.set_xlim(0, 1100)
        kb = v.loc[("uniform_full", uqp)].kbps, v.loc[("yolo_k64_track_qpmap_drop", 37)].kbps
        ax.set_title(f"{title}\nuniform {kb[0]:.0f} kb/s, ROI QP 37 {kb[1]:.0f} kb/s", fontsize=9.5)
        ax.set_xlabel("receiver energy per frame (mJ, laptop CPU)")
    axs[0].set_ylim(55, 63)
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=9, frameon=False, bbox_to_anchor=(.5, -.08))
    axs[0].set_ylabel("AP50-95, all heads (= inside the ROI on Xiph)")
    fig.suptitle("YOLOS-Tiny on the Xiph videos: accuracy against measured energy (night 3, tokens really removed)", fontsize=10)
    fig.tight_layout()
    save(fig, "9_vit_energy_xiph")


if __name__ == "__main__":
    failed = 0
    for step in (fig1_map_vs_bitrate, fig2_gap_table, fig3_energy, fig4_machine_to_machine, fig5_variants, fig6_vit,
                 fig7_receiver, fig8_psnr_ssim, fig9_vit_energy):
        try:
            step()
            print("ok", step.__name__, flush=True)
        except Exception:
            failed += 1
            print("FAILED", step.__name__, flush=True)
            traceback.print_exc()
    sys.exit(1 if failed else 0)
