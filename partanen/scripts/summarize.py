# Fichier : partanen/scripts/summarize.py
# Tableaux de synthèse d'une exécution : un tableau complet et quelques extraits courts, dans <run>/summary/.
# Usage : python partanen/scripts/summarize.py night
#
# Précision, qualité et temps CPU viennent de la passe de précision (tous les QP). L'énergie vient de la passe
# d'énergie (QP répétés) : énergie nette = brute − puissance de repos × durée, moyenne des répétitions.
#
# Suivi côté récepteur (colonne receiver = rx{K}) : la tâche tourne sur une image sur K, donc
#   E_task_rx = E_task × (images clés / images) + E_track (suivi mesuré seul, par image).
# Transmission : simulée à part, par scripts/transmission_model.py (pas dans ces tableaux).
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from run_experiment import load_config
from vcm.metrics import bd_rate
from vcm.receiver import key_indices
from vcm.paths import RESULTS_DIR

KEYS = ["sequence", "video", "resolution", "method", "qp"]
STAGES = ["roi", "alloc", "enc", "dec"]
SENDER = ["roi", "alloc", "enc"]
RESOLUTION_ORDER = {"360p": 0, "720p": 1, "1080p": 2}
# Mesures par modèle de tâche dans quality.csv : préfixe de colonne -> nom dans le tableau long
MODEL_COLUMNS = {"map_{m}": "map", "map50_{m}": "map50", "task_cpu_ms_{m}": "task_cpu_ms",
                 "self_{m}_map": "fidelity_map", "self_{m}_f1": "fidelity_f1", "self_{m}_recall": "fidelity_recall",
                 "self_{m}_precision": "fidelity_precision", "self_{m}_matched_iou": "fidelity_iou",
                 "self_{m}_score_drift": "fidelity_score_drift", "self_{m}_count_error": "fidelity_count_error",
                 # niveau 3 : écart des caractéristiques internes (%), toute l'image et têtes seules
                 "self_{m}_feat_err": "feature_err", "self_{m}_feat_err_heads": "feature_err_heads"}
SHARED = ["bitrate_kbps", "protected_share", "roi_boxes", "psnr", "ssim", "psnr_heads", "ssim_heads", "psnr_background",
          "ssim_background", "roi_cpu_ms", "alloc_cpu_ms", "enc_cpu_ms", "dec_cpu_ms"]


def half_width(values):
    """Demi-largeur de l'intervalle à 95 % : loi de Student, car 1,96 sous-estime avec peu de répétitions."""
    values = values.dropna()
    return stats.t.ppf(0.975, len(values) - 1) * values.std() / len(values) ** 0.5 if len(values) > 1 else float("nan")


def receiver_tags(config):
    """Variantes de la tâche : "all" (chaque image) et rx{K} (suivi côté récepteur)."""
    return ["all"] + [f"rx{k}" for k in (config.get("receiver_tracking") or {}).get("intervals", [])]


def tagged(model, receiver):
    return model if receiver == "all" else f"{receiver}_{model}"


def net_energy(energy, models, receivers=("all",)):
    """mJ par image, nets du repos. Une étape vide (uniforme : pas de RoI) vaut 0."""
    out = energy[KEYS + ["repeat"]].copy()
    for stage in STAGES:
        value = energy[f"{stage}_gross_mj"] - energy["idle_w"] * energy[f"{stage}_ms"]
        out[f"E_{stage}"] = value.mask(value.abs() <= 0.01, 0.0)
    out["E_sender"] = out[[f"E_{s}" for s in SENDER]].sum(axis=1)
    for model in models:
        out[f"E_task_{model}"] = energy[f"task_gross_mj_{model}"] - energy["idle_w"] * energy[f"task_ms_{model}"]
        out[f"E_total_{model}"] = out["E_sender"] + out["E_dec"] + out[f"E_task_{model}"]
        for receiver in receivers[1:]:  # NaN pour les méthodes sans suivi côté récepteur
            interval, tag = int(receiver[2:]), tagged(model, receiver)
            share = energy["frames"].map(lambda n: len(key_indices(int(n), interval)) / int(n))
            out[f"E_track_{tag}"] = energy[f"track_gross_mj_{tag}"] - energy["idle_w"] * energy[f"track_ms_{tag}"]
            out[f"E_task_{tag}"] = out[f"E_task_{model}"] * share + out[f"E_track_{tag}"]
            out[f"E_total_{tag}"] = out["E_sender"] + out["E_dec"] + out[f"E_task_{tag}"]
    return out


def energy_table(energy, models, receivers=("all",)):
    """Moyenne des répétitions par vidéo, méthode et QP, avec l'intervalle à 95 % des totaux."""
    receivers = [r for r in receivers if r == "all" or f"track_ms_{tagged(models[0], r)}" in energy]
    net = net_energy(energy, models, receivers)
    columns = [c for c in net if c.startswith("E_")]
    grouped = net.groupby(KEYS, sort=False)
    table = grouped[columns].mean()
    for column in ["E_sender"] + [f"E_total_{tagged(m, r)}" for m in models for r in receivers]:
        table[f"{column}_ci95"] = grouped[column].agg(half_width)
    table["energy_repeats"] = grouped["E_sender"].count()
    return table.reset_index()


def long_table(quality, energy, models, cross, receivers=("all",)):
    """Une ligne par vidéo, méthode, QP, modèle de tâche et variante côté récepteur (chaque image ou rx{K})."""
    rows = []
    for model in models:
        for receiver in receivers:
            tag = tagged(model, receiver)
            if f"map_{tag}" not in quality:
                continue
            data = quality[quality[f"map_{tag}"].notna()]  # rx{K} : seulement les méthodes concernées
            part = data[KEYS + SHARED].copy()
            part["task_model"], part["receiver"] = model, receiver
            for pattern, name in MODEL_COLUMNS.items():
                column = pattern.format(m=tag)
                part[name] = data[column] if column in data else np.nan
            if receiver != "all":  # temps CPU de la tâche : détection sur les images clés, plus le suivi
                share = data["frames"].map(lambda n: len(key_indices(int(n), int(receiver[2:]))) / int(n))
                part["task_cpu_ms"] = data[f"task_cpu_ms_{model}"] * share + data[f"track_cpu_ms_{tag}"]
            # Machine à machine : ce modèle contre le gros modèle sur la vidéo d'origine (seulement pour le petit)
            prefix = f"cross_{tag}_vs_{cross['heavy']}" if cross and model == cross["light"] else None
            part["vs_heavy_map"] = data[f"{prefix}_map"] if prefix else np.nan
            part["vs_heavy_f1"] = data[f"{prefix}_f1"] if prefix else np.nan
            if energy is not None and f"E_total_{tag}" in energy:  # seulement aux QP de la passe d'énergie
                shared = [f"E_{s}" for s in STAGES] + ["E_sender", "E_sender_ci95", "energy_repeats"]
                own = {f"E_task_{tag}": "E_task", f"E_total_{tag}": "E_total", f"E_total_{tag}_ci95": "E_total_ci95"}
                part = part.merge(energy[KEYS + shared + list(own)].rename(columns=own), on=KEYS, how="left")
            rows.append(part)
    table = pd.concat(rows)
    order = table["resolution"].map(RESOLUTION_ORDER)
    return table.assign(_r=order).sort_values(["video", "_r", "method", "qp", "task_model", "receiver"]).drop(columns="_r")


def bd_rate_table(table, methods):
    """BD-rate (%) contre l'uniforme, à précision égale ; négatif = moins de bits. Trois mesures de précision :
    mAP contre les têtes de référence, fidélité (le modèle contre lui-même sur l'original) et, pour le petit modèle,
    mAP contre le gros modèle sur l'original."""
    rows = []
    table = table[table["receiver"] == "all"]
    for (name, resolution, model), data in table.groupby(["sequence", "resolution", "task_model"], sort=False):
        anchor = data[data["method"] == "uniform"].sort_values("qp")
        for metric in ("map", "fidelity_map", "vs_heavy_map"):
            if anchor[metric].isna().all():
                continue
            row = dict(sequence=name, resolution=resolution, task_model=model, metric=metric)
            for method in methods:
                test = data[data["method"] == method].sort_values("qp")
                if len(test) >= 4 and len(anchor) >= 4:
                    row[method] = bd_rate(anchor["bitrate_kbps"].values, anchor[metric].values,
                                          test["bitrate_kbps"].values, test[metric].values)
            rows.append(row)
    return pd.DataFrame(rows).round(1)


def bitrate_change(table):
    """Écart de débit à l'uniforme au même QP (%), moyenne des vidéos de chaque résolution."""
    data = table[(table["task_model"] == table["task_model"].iloc[0]) & (table["receiver"] == "all")]
    pivot = data.pivot_table(index=["resolution", "sequence", "qp"], columns="method", values="bitrate_kbps")
    change = (pivot.div(pivot["uniform"], axis=0) - 1) * 100
    return change.groupby(["resolution", "qp"]).mean().drop(columns="uniform").round(1)


def headline(table, bd, energy_qp, methods):
    """Le résumé à lire d'abord : par résolution et méthode, moyenne des vidéos."""
    out = []
    for resolution, data in table[table["receiver"] == "all"].groupby("resolution", sort=False):
        at_qp = data[data["qp"] == energy_qp]
        uniform_rate = at_qp[at_qp["method"] == "uniform"].groupby("sequence")["bitrate_kbps"].first()
        for method in methods:
            rows = at_qp[at_qp["method"] == method]
            if rows.empty:
                continue
            rate = rows.groupby("sequence")["bitrate_kbps"].first()
            row = dict(resolution=resolution, method=method,
                       bitrate_vs_uniform=float(((rate / uniform_rate) - 1).mean() * 100),
                       psnr_heads=rows["psnr_heads"].mean(), psnr_background=rows["psnr_background"].mean())
            for model, part in rows.groupby("task_model"):
                row[f"map_{model}"] = part["map"].mean()
                row[f"E_total_{model}"] = part["E_total"].mean() if "E_total" in part else np.nan
                bd_rows = bd[(bd["resolution"] == resolution) & (bd["task_model"] == model) & (bd["metric"] == "map")]
                row[f"bd_{model}"] = bd_rows[method].mean() if method in bd_rows else np.nan
            row["E_roi"] = rows["E_roi"].mean() if "E_roi" in rows else np.nan
            out.append(row)
    frame = pd.DataFrame(out)
    if frame.empty:  # QP de l'énergie absent de la passe de précision (essai rapide) : tableau vide, pas d'erreur
        return frame
    return frame.assign(_r=frame["resolution"].map(RESOLUTION_ORDER)).sort_values(["_r"], kind="stable").drop(columns="_r").round(1)


def receiver_summary(table, energy_qp):
    """Suivi côté récepteur contre la tâche sur chaque image, au QP de la passe d'énergie, moyenne des vidéos."""
    methods = table.loc[table["receiver"] != "all", "method"].unique()
    data = table[(table["qp"] == energy_qp) & table["method"].isin(methods)]
    columns = ["map", "fidelity_map", "fidelity_recall", "vs_heavy_map", "task_cpu_ms", "E_task", "E_total",
               "E_total_tx_wifi"]
    columns = [c for c in columns if c in data]
    frame = data.groupby(["resolution", "method", "task_model", "receiver"], sort=False)[columns].mean().reset_index()
    return frame.assign(_r=frame["resolution"].map(RESOLUTION_ORDER)).sort_values(
        ["_r", "method", "task_model", "receiver"], kind="stable").drop(columns="_r").round(1)


def machine_summary(table, energy_qp):
    """Mesures machine à machine au QP de la passe d'énergie, moyenne des vidéos : sorties (niveau 2) et
    caractéristiques internes (niveau 3) de chaque modèle, vidéo décodée contre originale."""
    columns = ["fidelity_map", "fidelity_f1", "fidelity_iou", "feature_err", "feature_err_heads"]
    data = table[(table["receiver"] == "all") & (table["qp"] == energy_qp)]
    columns = [c for c in columns if c in data and data[c].notna().any()]
    frame = data.groupby(["resolution", "method", "task_model"], sort=False)[columns].mean().reset_index()
    return frame.assign(_r=frame["resolution"].map(RESOLUTION_ORDER)).sort_values(
        ["_r", "method", "task_model"], kind="stable").drop(columns="_r").round(1)


def markdown(frame):
    cells = frame.map(lambda v: f"{v:.1f}" if isinstance(v, (float, np.floating)) else str(v))
    lines = ["| " + " | ".join(map(str, frame.columns)) + " |", "|" + "---|" * len(frame.columns)]
    return "\n".join(lines + ["| " + " | ".join(r) + " |" for r in cells.values.tolist()]).replace("nan", "–")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", nargs="?", default="night")
    args = parser.parse_args()
    name, config = load_config(f"configs/{args.run}.yaml")
    folder = os.path.join(RESULTS_DIR, name)
    out = os.path.join(folder, "summary")
    os.makedirs(out, exist_ok=True)
    models, cross = config["task_models"], config.get("cross")
    methods = [m["name"] for m in config["methods"]]
    quality = pd.read_csv(os.path.join(folder, "quality.csv"))
    energy_path = os.path.join(folder, "energy.csv")
    receivers = receiver_tags(config)
    energy = energy_table(pd.read_csv(energy_path), models, receivers) if os.path.exists(energy_path) else None
    energy_qps = config.get("energy", {}).get("qps", [37])
    energy_qp = 37 if 37 in energy_qps else energy_qps[0]  # night3 mesure 32 et 37 ; les résumés lisent 37 (QP du papier)

    table = long_table(quality, energy, models, cross, receivers)
    bd = bd_rate_table(table, [m for m in methods if m != "uniform"])
    head = headline(table, bd, energy_qp, methods)
    table.round(3).to_csv(os.path.join(out, "all_results.csv"), index=False)
    bd.to_csv(os.path.join(out, "bd_rate_percent_vs_uniform.csv"), index=False)
    bitrate_change(table).to_csv(os.path.join(out, "bitrate_change_percent_vs_uniform.csv"))
    head.to_csv(os.path.join(out, "headline.csv"), index=False)
    if energy is not None:
        tag = f"qp{energy_qp}" if len(energy_qps) == 1 else "qp" + "_".join(map(str, energy_qps))
        energy.round(2).to_csv(os.path.join(out, f"energy_{tag}.csv"), index=False)
    receiver = receiver_summary(table, energy_qp) if len(receivers) > 1 else None
    if receiver is not None:
        receiver.to_csv(os.path.join(out, "receiver_tracking.csv"), index=False)

    machine = machine_summary(table, energy_qp)
    machine.to_csv(os.path.join(out, "machine_to_machine.csv"), index=False)

    report = [f"# Partanen extended to a VCM pipeline: {name}\n",
              "Per resolution, mean over the videos. Bitrate change and PSNR at QP "
              f"{energy_qp}. BD-rate over QPs {config['qps']} against uniform, on mAP against the reference heads "
              "(negative = fewer bits for the same accuracy). Energy in mJ per frame, net of idle power, at QP "
              f"{energy_qp}. Charts are in `figures/`; full data in `summary/all_results.csv`.\n",
              markdown(head)]
    if receiver is not None:
        report += ["\n## Receiver-side task tracking\n",
                   f"Task model on one frame in K, boxes moved by the stream's motion vectors; QP {energy_qp}. "
                   "E_task = detection share + measured tracking. E_total_tx_wifi adds the estimated Wi-Fi uplink "
                   "energy of the bits (283.17 nJ/bit, Huang et al. 2012).\n", markdown(receiver)]
    report += ["\n## Machine-to-machine measures\n",
               f"Each task model on the decoded video against itself on the original, QP {energy_qp}. Fidelity mAP, F1 "
               "and IoU compare the boxes; feature error compares the maps entering the detection head (P3, P4, P5): "
               "||decoded - original||^2 / ||original||^2 in %, on the whole frame and in the heads only "
               "(lower = closer).\n", markdown(machine)]
    with open(os.path.join(folder, "REPORT.md"), "w") as f:
        f.write("\n".join(report) + "\n")
    print(head.to_string(index=False))


if __name__ == "__main__":
    main()
