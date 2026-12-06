# Fichier : partanen/scripts/make_figures.py
# Graphiques d'une exécution, dans <run>/figures/ : débit, précision, machine à machine, énergie, qualité, résolution.
# Usage : python partanen/scripts/make_figures.py night   (après summarize.py)
#
# Couleurs Okabe-Ito (sûres pour les daltoniens), toujours doublées d'un tracé et d'un marqueur : la couleur suit
# l'intervalle de détection K, le trait plein le suivi, le trait tireté les boîtes tenues sans suivi.
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullFormatter
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from run_experiment import load_config
from vcm.paths import RESULTS_DIR

INK, MUTED, SURFACE, GRID = "#111111", "#4a4a4a", "#ffffff", "#e3e3e3"
STYLE = {  # nom, couleur, tracé, marqueur
    "uniform": ("Uniform", "#111111", "-", "o"),
    "oracle_qpmap": ("Oracle boxes", "#7a7a7a", ":", "*"),
    "yolo_k1_qpmap": ("K=1 (detect every frame)", "#CC79A7", "-", "v"),
    "yolo_k8_qpmap": ("K=8, boxes held", "#0072B2", "--", "s"),
    "yolo_k8_track_qpmap": ("K=8 + tracker", "#0072B2", "-", "s"),
    "yolo_k32_qpmap": ("K=32, boxes held", "#D55E00", "--", "D"),
    "yolo_k32_track_qpmap": ("K=32 + tracker", "#D55E00", "-", "D"),
    "yolo_k32_trackmean_qpmap": ("K=32 + mean step", "#D55E00", ":", "d"),
    "yolo_k64_qpmap": ("K=64, boxes held", "#009E73", "--", "^"),
    "yolo_k64_track_qpmap": ("K=64 + tracker", "#009E73", "-", "^"),
    "yolo_k8_gaussian": ("K=8 + background blur", "#B8860B", "-.", "P"),
}
# Courbes : l'uniforme, la borne haute, et les méthodes qui montrent l'effet du suivi
MAIN = ["uniform", "oracle_qpmap", "yolo_k8_qpmap", "yolo_k32_qpmap", "yolo_k32_track_qpmap", "yolo_k64_track_qpmap"]
MODELS = {"head_n": ("Head YOLOv8n", "#0072B2", "o"), "head_s": ("Head YOLOv8s", "#009E73", "^"),
          "head_m": ("Head YOLOv8m", "#D55E00", "s")}
RECEIVER_MARKERS = {"all": "o", "rx8": "s", "rx16": "D", "rx32": "^"}
STAGES = {"E_roi": ("ROI", "#0072B2"), "E_alloc": ("Allocation", "#E69F00"), "E_enc": ("Encode", "#009E73"),
          "E_dec": ("Decode", "#CC79A7")}
RESOLUTIONS = ["360p", "720p", "1080p"]


def style_of(method):
    return STYLE.get(method, (method, "#999999", "-", "x"))


def axis_style(axis, grid="y"):
    axis.set_facecolor(SURFACE)
    axis.grid(axis=grid, color=GRID, lw=0.8)
    axis.set_axisbelow(True)
    axis.tick_params(colors=MUTED, length=0, labelsize=8)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color("#b5b5b5")


def log_x(axis):
    axis.set_xscale("log")
    axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    axis.xaxis.set_minor_formatter(NullFormatter())


def log_rate_axis(axis):
    log_x(axis)
    axis.set_xlabel("Bitrate (kb/s, log scale)", color=MUTED, fontsize=8)


def panels(count, width=3.3, height=2.9, rows=1):
    columns = int(np.ceil(count / rows))
    figure, axes = plt.subplots(rows, columns, figsize=(width * columns, height * rows + 0.8), facecolor=SURFACE, squeeze=False)
    for axis in axes.flat[count:]:
        axis.set_visible(False)
    return figure, axes


def finish(figure, axes, path, title, legend_axis=None, ncol=4):
    handles, labels = (legend_axis or axes.flat[0]).get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    figure.legend(unique.values(), unique.keys(), ncol=ncol, loc="lower center", frameon=False, fontsize=8, labelcolor=INK)
    figure.suptitle(title, x=0.01, ha="left", color=INK, fontsize=11)
    rows = int(np.ceil(len(unique) / ncol))
    figure.tight_layout(rect=(0, 0.03 + 0.035 * rows, 1, 0.97))
    figure.savefig(path, dpi=170)
    plt.close(figure)


def sequences_in(table):
    order = {r: i for i, r in enumerate(RESOLUTIONS)}
    seqs = table[["sequence", "video", "resolution"]].drop_duplicates()
    return seqs.assign(o=seqs["resolution"].map(order)).sort_values(["o", "video"])["sequence"].tolist()


def curves(table, original, out, value, model, title, ylabel, name, baseline=None, baseline_label="No compression"):
    """Une courbe par méthode principale, un panneau par vidéo : `value` selon le débit."""
    sequences = sequences_in(table)
    figure, axes = panels(len(sequences), rows=2 if len(sequences) > 4 else 1)
    for axis, sequence in zip(axes.flat, sequences):
        data = table[(table["sequence"] == sequence) & (table["task_model"] == model)]
        for method in MAIN:
            line = data[data["method"] == method].sort_values("bitrate_kbps")
            if len(line):
                label, color, dash, marker = style_of(method)
                axis.plot(line["bitrate_kbps"], line[value], color=color, ls=dash, marker=marker, lw=2, ms=5, label=label)
        if baseline is not None:
            level = original.loc[original["sequence"] == sequence, baseline]
            if len(level) and pd.notna(level.iloc[0]):
                axis.axhline(level.iloc[0], color=MUTED, lw=1, ls=(0, (4, 3)), label=baseline_label)
        log_rate_axis(axis)
        axis.set_title(sequence.replace("_", " "), loc="left", color=INK, fontsize=9)
        axis.set_ylabel(ylabel, color=MUTED, fontsize=8)
        axis_style(axis)
    finish(figure, axes, os.path.join(out, f"{name}.png"), title)


def by_resolution(frame):
    present = [r for r in RESOLUTIONS if r in set(frame["resolution"])]
    return present


def bd_bars(bd, methods, out):
    """BD-rate de chaque méthode contre l'uniforme : barres pour les deux modèles, moyenne des vidéos par résolution."""
    metrics = {"map": "mAP vs reference heads", "fidelity_map": "machine fidelity"}
    resolutions = by_resolution(bd)
    figure, axes = panels(len(resolutions) * len(metrics), width=4.2, height=3.6, rows=len(metrics))
    shown = [m for m in methods if m in bd]
    for row, (metric, label) in enumerate(metrics.items()):
        for col, resolution in enumerate(resolutions):
            axis = axes[row, col]
            data = bd[(bd["metric"] == metric) & (bd["resolution"] == resolution)]
            y = np.arange(len(shown))
            models = [m for m in MODELS if m in set(bd["task_model"])]
            height = 0.8 / len(models)
            for i, model in enumerate(models):
                model_label, color, _ = MODELS[model]
                values = [data.loc[data["task_model"] == model, m].mean() for m in shown]
                axis.barh(y + (i - (len(models) - 1) / 2) * height, values, height=height * 0.95, color=color,
                          label=model_label, edgecolor=SURFACE, linewidth=1)
            axis.set_yticks(y, [style_of(m)[0] for m in shown], fontsize=7)
            axis.invert_yaxis()
            axis.axvline(0, color=INK, lw=0.8)
            axis.set_title(f"{resolution}: {label}", loc="left", color=INK, fontsize=8)
            axis.set_xlabel("BD-rate vs uniform (%, negative = fewer bits)", color=MUTED, fontsize=7)
            axis_style(axis, grid="x")
    finish(figure, axes, os.path.join(out, "bd_rate.png"), "Bitrate saved at equal accuracy (BD-rate)", ncol=2)


def energy_charts(table, energy_qp, methods, out):
    """Énergie par image au QP de la passe d'énergie : détail émetteur + décodeur, puis total avec la tâche."""
    data = table[(table["qp"] == energy_qp) & table["E_total"].notna()]
    if data.empty:
        return
    resolutions = by_resolution(data)
    shown = [m for m in methods if m in set(data["method"])]
    # (1) Émetteur et décodeur, empilés
    figure, axes = panels(len(resolutions), width=4.4, height=3.8)
    for axis, resolution in zip(axes.flat, resolutions):
        part = data[(data["resolution"] == resolution) & (data["task_model"] == data["task_model"].iloc[0])]
        means = part.groupby("method")[list(STAGES) + ["E_sender_ci95"]].mean().reindex(shown)
        left = np.zeros(len(shown))
        for stage, (label, color) in STAGES.items():
            values = means[stage].clip(lower=0).fillna(0).values
            axis.barh(range(len(shown)), values, left=left, color=color, label=label, edgecolor=SURFACE, linewidth=1.5, height=0.62)
            left += values
        axis.errorbar(means[["E_roi", "E_alloc", "E_enc"]].sum(axis=1), range(len(shown)), xerr=means["E_sender_ci95"],
                      fmt="none", ecolor=INK, elinewidth=1, capsize=2)
        axis.set_yticks(range(len(shown)), [style_of(m)[0] for m in shown], fontsize=7)
        axis.invert_yaxis()
        axis.set_title(resolution, loc="left", color=INK, fontsize=9)
        axis.set_xlabel("Net energy (mJ per frame)", color=MUTED, fontsize=8)
        axis_style(axis, grid="x")
    finish(figure, axes, os.path.join(out, "energy_sender_decoder.png"),
           f"Where the energy goes before the task (QP {energy_qp}; bars: sender 95% interval)")
    # (2) Total par modèle de tâche
    figure, axes = panels(len(resolutions), width=4.4, height=3.8)
    for axis, resolution in zip(axes.flat, resolutions):
        part = data[data["resolution"] == resolution]
        y = np.arange(len(shown))
        models = [m for m in MODELS if m in set(part["task_model"])]
        height = 0.76 / len(models)
        for offset, model in zip(np.linspace(-0.38 + height / 2, 0.38 - height / 2, len(models)), models):
            label, color, _ = MODELS[model]
            means = part[part["task_model"] == model].groupby("method")[["E_total", "E_total_ci95"]].mean().reindex(shown)
            axis.barh(y + offset, means["E_total"], xerr=means["E_total_ci95"], height=height, color=color, label=f"{label} as task",
                      edgecolor=SURFACE, linewidth=1, error_kw=dict(ecolor=INK, elinewidth=1, capsize=2))
        axis.set_yticks(y, [style_of(m)[0] for m in shown], fontsize=7)
        axis.invert_yaxis()
        axis.set_title(resolution, loc="left", color=INK, fontsize=9)
        axis.set_xlabel("Total net energy (mJ per frame)", color=MUTED, fontsize=8)
        axis_style(axis, grid="x")
    finish(figure, axes, os.path.join(out, "energy_total.png"),
           f"Total energy per frame: ROI + allocation + encode + decode + task (QP {energy_qp})", ncol=2)


def pareto(table, energy_qp, methods, out):
    """Énergie totale contre précision : en bas à droite = meilleur compromis. Le cœur de l'allègement de la tâche."""
    data = table[(table["qp"] == energy_qp) & table["E_total"].notna()]
    if data.empty:
        return
    resolutions = by_resolution(data)
    figure, axes = panels(len(resolutions), width=4.2, height=3.4)
    for axis, resolution in zip(axes.flat, resolutions):
        part = data[data["resolution"] == resolution].groupby(["method", "task_model"])[["E_total", "map"]].mean().reset_index()
        for _, row in part.iterrows():
            label, color, _, marker = style_of(row["method"])
            model_label, _, model_marker = MODELS[row["task_model"]]
            axis.scatter(row["E_total"], row["map"], color=color, marker=model_marker, s=46, edgecolor=SURFACE, linewidth=1,
                         label=label, zorder=3)
        for model in [m for m in MODELS if m in set(part["task_model"])]:
            axis.scatter([], [], color=MUTED, marker=MODELS[model][2], s=40, label=MODELS[model][0])
        log_x(axis)
        axis.set_xlabel("Total net energy (mJ per frame, log)", color=MUTED, fontsize=8)
        axis.set_ylabel("mAP@[.5:.95] (%)", color=MUTED, fontsize=8)
        axis.set_title(resolution, loc="left", color=INK, fontsize=9)
        axis_style(axis, grid="both")
    finish(figure, axes, os.path.join(out, "energy_vs_accuracy.png"),
           f"Energy against accuracy (QP {energy_qp}): marker shape = task model")


def receiver_tracking(full, energy_qp, out):
    """Suivi côté récepteur : coût de la tâche contre fidélité, la tâche sur chaque image puis une image sur K.
    Une ligne par méthode et modèle ; en haut à gauche = moins d'énergie sans perte de fidélité."""
    if "receiver" not in full or (full["receiver"] == "all").all():
        return
    methods = full.loc[full["receiver"] != "all", "method"].unique()
    dashes = dict(zip(methods, ["-", "--", ":", "-."]))  # un trait par méthode d'émission
    data = full[(full["qp"] == energy_qp) & full["method"].isin(methods)]
    cost, unit = ("E_task", "Task net energy (mJ per frame, log)") if data["E_task"].notna().any() else \
        ("task_cpu_ms", "Task CPU time (ms per frame, log)")
    resolutions = by_resolution(data)
    order = list(RECEIVER_MARKERS)
    figure, axes = panels(len(resolutions), width=4.2, height=3.6)
    for axis, resolution in zip(axes.flat, resolutions):
        part = data[data["resolution"] == resolution].groupby(["method", "task_model", "receiver"])[[cost, "fidelity_map"]].mean()
        for (method, model), rows in part.groupby(level=[0, 1]):
            rows = rows.droplevel([0, 1]).reindex([r for r in order if r in rows.index.get_level_values(-1)])
            _, color, _ = MODELS[model]
            line = dashes[method]
            axis.plot(rows[cost], rows["fidelity_map"], color=color, linestyle=line, lw=1.6, zorder=2)
            for receiver, row in rows.iterrows():
                axis.scatter(row[cost], row["fidelity_map"], color=color, marker=RECEIVER_MARKERS[receiver], s=40,
                             edgecolor=SURFACE, linewidth=1, zorder=3)
        for model in data["task_model"].unique():
            axis.plot([], [], color=MODELS[model][1], lw=2, label=MODELS[model][0])
        for method in methods:
            axis.plot([], [], color=MUTED, linestyle=dashes[method], lw=1.6, label=f"Sender: {style_of(method)[0]}")
        for receiver in order:
            if receiver in set(data["receiver"]):
                axis.scatter([], [], color=MUTED, marker=RECEIVER_MARKERS[receiver], s=36,
                             label="task every frame" if receiver == "all" else f"task every {receiver[2:]} frames + tracker")
        log_x(axis)
        axis.set_xlabel(unit, color=MUTED, fontsize=8)
        axis.set_ylabel("Fidelity mAP vs same model on original (%)", color=MUTED, fontsize=7)
        axis.set_title(resolution, loc="left", color=INK, fontsize=9)
        axis_style(axis, grid="both")
    finish(figure, axes, os.path.join(out, "receiver_tracking.png"),
           f"Receiver-side tracking: run the task on one frame in K, move its boxes with the stream's vectors (QP {energy_qp})",
           ncol=4)


def tracking_tradeoff(table, bd, energy_qp, out):
    """Partanen : coût des RoI contre gain de débit, selon K, avec et sans suivi (YOLOv8n en tâche)."""
    e_roi = table[(table["qp"] == energy_qp)].groupby(["resolution", "method"])["E_roi"].mean()
    if e_roi.dropna().empty:
        return
    gain = bd[(bd["metric"] == "map") & (bd["task_model"] == "head_n")]
    resolutions = by_resolution(gain)
    families = {"Boxes held": ["yolo_k1_qpmap", "yolo_k8_qpmap", "yolo_k32_qpmap", "yolo_k64_qpmap"],
                "Tracker": ["yolo_k1_qpmap", "yolo_k8_track_qpmap", "yolo_k32_track_qpmap", "yolo_k64_track_qpmap"]}
    figure, axes = panels(len(resolutions), width=4.0, height=3.4)
    for axis, resolution in zip(axes.flat, resolutions):
        part = gain[gain["resolution"] == resolution]
        for family, members in families.items():
            points = [(e_roi.get((resolution, m), np.nan), part[m].mean() if m in part else np.nan, m) for m in members]
            points = [p for p in points if np.isfinite(p[0]) and np.isfinite(p[1])]
            if not points:
                continue
            axis.plot([p[0] for p in points], [p[1] for p in points], color=INK if family == "Tracker" else MUTED,
                      ls="-" if family == "Tracker" else "--", lw=1.5, zorder=1, label=family)
            for x, y, m in points:
                label, color, _, marker = style_of(m)
                held = family != "Tracker" and m != "yolo_k1_qpmap"  # tenues : marqueur creux ; suivies : plein
                axis.scatter(x, y, facecolor=SURFACE if held else color, edgecolor=color, linewidth=1.5, marker=marker,
                             s=50, zorder=3)
                axis.annotate(label.split(",")[0].split(" +")[0].split(" (")[0], (x, y), textcoords="offset points",
                              xytext=(5, 4), fontsize=7, color=MUTED)
        log_x(axis)
        axis.set_xlabel("E_roi (mJ per frame, log)", color=MUTED, fontsize=8)
        axis.set_ylabel("BD-rate, YOLOv8n task (%)", color=MUTED, fontsize=8)
        axis.set_title(resolution, loc="left", color=INK, fontsize=9)
        axis_style(axis, grid="both")
    finish(figure, axes, os.path.join(out, "tracking_tradeoff.png"),
           "ROI energy vs bitrate saved (lower = better; hollow = held, filled = tracker)",
           ncol=2)


def quality_bars(table, energy_qp, methods, out):
    """PSNR et SSIM dans les têtes et dans le fond : la RoI garde sa qualité, le fond la perd."""
    data = table[(table["qp"] == energy_qp) & (table["task_model"] == table["task_model"].iloc[0])]
    shown = [m for m in methods if m in set(data["method"])]
    figure, axes = panels(2, width=5.0, height=3.8)
    for axis, metric, unit in zip(axes.flat, ("psnr", "ssim"), ("PSNR (dB)", "SSIM")):
        means = data.groupby("method")[[f"{metric}_heads", f"{metric}_background"]].mean().reindex(shown)
        y = np.arange(len(shown))
        axis.barh(y - 0.2, means[f"{metric}_heads"], height=0.38, color="#0072B2", label="Inside the heads")
        axis.barh(y + 0.2, means[f"{metric}_background"], height=0.38, color="#E69F00", label="Background")
        axis.set_yticks(y, [style_of(m)[0] for m in shown], fontsize=7)
        axis.invert_yaxis()
        low = np.nanmin(means.values)
        axis.set_xlim(low - (2 if metric == "psnr" else 0.05), None)
        axis.set_xlabel(f"{unit}, mean of all videos", color=MUTED, fontsize=8)
        axis_style(axis, grid="x")
    finish(figure, axes, os.path.join(out, "quality_psnr_ssim.png"),
           f"Image quality for humans at QP {energy_qp}: heads vs background", ncol=2)


def bitrate_saving(table, out):
    """Écart de débit à l'uniforme, au même QP : ce que la RoI fait gagner selon la qualité demandée."""
    data = table[table["task_model"] == table["task_model"].iloc[0]]
    pivot = data.pivot_table(index=["resolution", "sequence", "qp"], columns="method", values="bitrate_kbps")
    change = ((pivot.div(pivot["uniform"], axis=0) - 1) * 100).groupby(["resolution", "qp"]).mean()
    resolutions = [r for r in RESOLUTIONS if r in change.index.get_level_values(0)]
    figure, axes = panels(len(resolutions), width=3.6, height=3.1)
    for axis, resolution in zip(axes.flat, resolutions):
        part = change.loc[resolution]
        for method in MAIN[1:]:
            if method in part:
                label, color, dash, marker = style_of(method)
                axis.plot(part.index, part[method], color=color, ls=dash, marker=marker, lw=2, ms=5, label=label)
        axis.axhline(0, color=INK, lw=0.8)
        axis.set_xlabel("QP", color=MUTED, fontsize=8)
        axis.set_ylabel("Bitrate vs uniform (%)", color=MUTED, fontsize=8)
        axis.set_title(resolution, loc="left", color=INK, fontsize=9)
        axis_style(axis)
    finish(figure, axes, os.path.join(out, "bitrate_saving.png"), "Bitrate change against uniform at the same QP", ncol=3)


def resolution_effect(table, bd, energy_qp, out):
    """Vidéos présentes à plusieurs résolutions : gain de débit, BD-rate et énergie de l'émetteur selon la résolution."""
    videos = table.groupby("video")["resolution"].nunique()
    videos = videos[videos > 1].index
    if not len(videos):
        return
    data = table[table["video"].isin(videos) & (table["task_model"] == "head_n")]
    at_qp = data[data["qp"] == energy_qp]
    uniform = at_qp[at_qp["method"] == "uniform"].set_index("sequence")["bitrate_kbps"]
    rows = []
    for _, row in at_qp.iterrows():
        rows.append(dict(resolution=row["resolution"], method=row["method"],
                         saving=(row["bitrate_kbps"] / uniform[row["sequence"]] - 1) * 100, E_sender=row.get("E_sender", np.nan)))
    frame = pd.DataFrame(rows).groupby(["resolution", "method"]).mean()
    gains = bd[bd["sequence"].str.split("_").str[0].isin(videos) & (bd["metric"] == "map") & (bd["task_model"] == "head_n")]
    gains = gains.groupby("resolution").mean(numeric_only=True)
    present = [r for r in RESOLUTIONS if r in frame.index.get_level_values(0)]
    figure, axes = panels(3, width=3.8, height=3.2)
    for method in MAIN:
        label, color, dash, marker = style_of(method)
        series = [(r, frame.loc[(r, method)] if (r, method) in frame.index else None) for r in present]
        x = [r for r, s in series if s is not None]
        if method != "uniform":
            axes[0, 0].plot(x, [frame.loc[(r, method), "saving"] for r in x], color=color, ls=dash, marker=marker, lw=2, label=label)
            axes[0, 1].plot(present, [gains.loc[r, method] if method in gains else np.nan for r in present],
                            color=color, ls=dash, marker=marker, lw=2, label=label)
        axes[0, 2].plot(x, [frame.loc[(r, method), "E_sender"] for r in x], color=color, ls=dash, marker=marker, lw=2, label=label)
    titles = (f"Bitrate vs uniform at QP {energy_qp} (%)", "BD-rate, YOLOv8n task (%)", f"Sender energy at QP {energy_qp} (mJ/frame)")
    for axis, title in zip(axes.flat, titles):
        axis.set_title(title, loc="left", color=INK, fontsize=8)
        axis_style(axis)
    finish(figure, axes, os.path.join(out, "resolution_effect.png"),
           f"Same content at three resolutions ({', '.join(videos)}, mean)", legend_axis=axes[0, 2], ncol=3)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", nargs="?", default="night")
    args = parser.parse_args()
    name, config = load_config(f"configs/{args.run}.yaml")
    folder = os.path.join(RESULTS_DIR, name)
    out = os.path.join(folder, "figures")
    os.makedirs(out, exist_ok=True)
    table = pd.read_csv(os.path.join(folder, "summary", "all_results.csv"))
    bd = pd.read_csv(os.path.join(folder, "summary", "bd_rate_percent_vs_uniform.csv"))
    original = pd.read_csv(os.path.join(folder, "original.csv"))
    methods = [m["name"] for m in config["methods"]]
    energy_qps = config.get("energy", {}).get("qps", [37])
    energy_qp = 37 if 37 in energy_qps else energy_qps[0]  # comme summarize.py
    if "E_total" not in table:
        table["E_total"] = table["E_roi"] = table["E_sender"] = table["E_task"] = np.nan
    full = table
    if "receiver" in table:  # les graphiques habituels : la tâche sur chaque image
        table = table[table["receiver"] == "all"]

    for model in config["task_models"]:
        label = MODELS[model][0]
        curves(table, original, out, "map", model, f"Accuracy against bitrate, {label} as task",
               "mAP@[.5:.95] (%)", f"rate_accuracy_{model}", baseline=f"map_{model}")
        curves(table, original, out, "fidelity_map", model, f"Machine fidelity: {label} on decoded vs on original video",
               "Fidelity mAP (%)", f"machine_fidelity_{model}")
        if "feature_err_heads" in table and table["feature_err_heads"].notna().any():
            curves(table, original, out, "feature_err_heads", model,
                   f"Feature distortion in the heads: {label}'s internal maps, decoded vs original",
                   "Feature error in heads (%, lower = closer)", f"feature_distortion_{model}")
    cross = config.get("cross")
    if cross:
        light, heavy = MODELS[cross["light"]][0], MODELS[cross["heavy"]][0]
        curves(table, original, out, "vs_heavy_map", cross["light"],
               f"Can the light model replace the heavy one? {light} on decoded vs {heavy} on original",
               f"mAP vs {heavy} (%)", "light_vs_heavy", baseline=f"cross_{cross['light']}_vs_{cross['heavy']}_map",
               baseline_label=f"{light} on original")
    bd_bars(bd, [m for m in methods if m != "uniform"], out)
    bitrate_saving(table, out)
    quality_bars(table, energy_qp, methods, out)
    energy_charts(table, energy_qp, methods, out)
    pareto(table, energy_qp, methods, out)
    tracking_tradeoff(table, bd, energy_qp, out)
    resolution_effect(table, bd, energy_qp, out)
    receiver_tracking(full, energy_qp, out)
    print(out)


if __name__ == "__main__":
    main()
