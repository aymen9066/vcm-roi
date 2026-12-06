# Fichier : partanen/scripts/export_professor_data.py
# Données de la nuit 3 pour le professeur : les fichiers bruts tels quels (brut/) et des tableaux lisibles, au format
# long, avec des noms de colonnes clairs et l'unité dans le nom. Aucune valeur n'est recalculée autrement que dans le
# rapport : l'énergie nette vient de la même fonction que les tableaux de synthèse (summarize.net_energy).
# Usage : python partanen/scripts/export_professor_data.py results_partanen/6_vcm/<date_heure> <dossier de sortie> [night3]
import os
import shutil
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.summarize import half_width, net_energy  # noqa: E402

RUN, OUT = sys.argv[1], sys.argv[2]
CONFIG = sys.argv[3] if len(sys.argv) > 3 else "night3"
DATA, BG = os.path.join(RUN, CONFIG), os.path.join(RUN, CONFIG.replace("night3", "night3_bg"))
FIGS = os.path.join(DATA, "night3_figures")
METHODS = {"uniform": "uniforme", "yolo_k64_track_qpmap": "roi_seuil_0.25", "yolo_k64_track_c05_qpmap": "roi_seuil_0.05",
           "yolo_k64_track_bg16_qpmap": "roi_fond_plus16"}
MODELS = {"head_n": "YOLOv8n", "head_s": "YOLOv8s", "head_m": "YOLOv8m"}
KEYS = ["sequence", "video", "resolution", "method", "qp"]
RES_ORDER = {"360p": 0, "720p": 1, "1080p": 2}


def tidy(df, by):
    """Noms de méthode en clair, tri par vidéo, résolution, méthode, QP."""
    df = df.copy()
    if "method" in df:
        df["method"] = df["method"].map(METHODS).fillna(df["method"])
    df = df.rename(columns={"sequence": "sequence", "method": "methode"})
    order = df["resolution"].map(RES_ORDER) if "resolution" in df else 0
    return df.assign(_o=order).sort_values(["video", "_o"] + by).drop(columns="_o").reset_index(drop=True)


def raw_copies():
    raw = os.path.join(OUT, "brut")
    os.makedirs(raw, exist_ok=True)
    for src, dst in [(os.path.join(DATA, f), f) for f in ("energy.csv", "quality.csv", "original.csv", "vit_xiph.csv",
                                                          "vit_xiph_energy.csv")] + [(os.path.join(BG, "quality.csv"),
                                                                                       "quality_fond16.csv")]:
        shutil.copy2(src, os.path.join(raw, dst))


def energy_by_stage():
    """Une ligne par vidéo, méthode, QP et étape : énergie nette par image, moyenne des 3 répétitions ± IC 95 %."""
    e = pd.read_csv(os.path.join(DATA, "energy.csv"))
    net = net_energy(e, list(MODELS), ("all", "rx8", "rx16"))
    stages = [("E_roi", "trouver_les_tetes", "", 0), ("E_alloc", "carte_de_qp", "", 0), ("E_enc", "encodage", "", 0),
              ("E_dec", "decodage", "", 0)]
    for m, name in MODELS.items():
        stages.append((f"E_task_{m}", "modele_de_tache", name, 0))
        for k in (8, 16):
            stages.append((f"E_track_rx{k}_{m}", "suivi_recepteur", name, k))
    rows = []
    for col, stage, model, k in stages:
        g = net.groupby(KEYS, sort=False)[col]
        part = g.mean().rename("energie_mJ_par_image").to_frame()
        part["ic95_mJ"] = g.agg(half_width)
        part["repetitions"] = g.count()
        part = part.reset_index()
        part.insert(5, "etape", stage)
        part.insert(6, "modele", model)
        part.insert(7, "K", k if k else "")
        rows.append(part)
    t = pd.concat(rows)
    t["_etape"] = t.etape.map({s: i for i, s in enumerate(
        ["trouver_les_tetes", "carte_de_qp", "encodage", "decodage", "modele_de_tache", "suivi_recepteur"])})
    t["_modele"] = t.modele.map({"": 0, "YOLOv8n": 1, "YOLOv8s": 2, "YOLOv8m": 3})
    t = tidy(t, ["methode", "qp", "_etape", "_modele", "K"]).drop(columns=["_etape", "_modele"])
    t.round(3).to_csv(os.path.join(OUT, "energie_par_etape.csv"), index=False)
    return net


def energy_total(net):
    """Énergie totale par image (sans transmission) : émetteur + décodage + tâche ÷ K + suivi du récepteur."""
    rows = []
    for m, name in MODELS.items():
        for k, col in ((1, f"E_total_{m}"), (8, f"E_total_rx8_{m}"), (16, f"E_total_rx16_{m}")):
            g = net.groupby(KEYS, sort=False)
            part = pd.DataFrame({"emetteur_mJ": g["E_sender"].mean(), "decodage_mJ": g["E_dec"].mean(),
                                 "energie_totale_mJ_par_image": g[col].mean(), "ic95_mJ": g[col].agg(half_width)})
            part["modele_tache_et_suivi_mJ"] = part.energie_totale_mJ_par_image - part.emetteur_mJ - part.decodage_mJ
            part = part.reset_index()
            part.insert(5, "modele", name)
            part.insert(6, "K", k)
            rows.append(part)
    t = tidy(pd.concat(rows), ["methode", "qp", "modele", "K"])
    t = t[["sequence", "video", "resolution", "methode", "qp", "modele", "K", "emetteur_mJ", "decodage_mJ",
           "modele_tache_et_suivi_mJ", "energie_totale_mJ_par_image", "ic95_mJ"]]
    t.round(2).to_csv(os.path.join(OUT, "energie_totale.csv"), index=False)


def accuracy():
    """Une ligne par flux (vidéo, méthode, QP), modèle de tâche et K : débit, mAP, fidélité machine à machine."""
    q = pd.concat([pd.read_csv(os.path.join(DATA, "quality.csv")), pd.read_csv(os.path.join(BG, "quality.csv"))])
    rows = []
    for m, name in MODELS.items():
        for k, tag in ((1, m), (8, f"rx8_{m}"), (16, f"rx16_{m}")):
            if f"map_{tag}" not in q:
                continue
            d = q[q[f"map_{tag}"].notna()]
            part = d[KEYS + ["bitrate_kbps"]].rename(columns={"bitrate_kbps": "debit_kbps"}).copy()
            part["modele"], part["K"] = name, k
            part["mAP"], part["mAP50"] = d[f"map_{tag}"], d[f"map50_{tag}"]
            part["fidelite_mAP"], part["fidelite_F1"] = d[f"self_{tag}_map"], d[f"self_{tag}_f1"]
            part["fidelite_IoU"] = d[f"self_{tag}_matched_iou"]
            part["ecart_caracteristiques_pct"] = d[f"self_{tag}_feat_err"] if f"self_{tag}_feat_err" in d else float("nan")
            part["ecart_caracteristiques_tetes_pct"] = (d[f"self_{tag}_feat_err_heads"] if f"self_{tag}_feat_err_heads" in d
                                                        else float("nan"))
            rows.append(part)
    t = tidy(pd.concat(rows), ["methode", "qp", "modele", "K"])
    t.round(3).to_csv(os.path.join(OUT, "precision.csv"), index=False)
    img = q[KEYS + ["bitrate_kbps", "protected_share", "psnr", "ssim", "psnr_heads", "ssim_heads", "psnr_background",
                    "ssim_background"]].rename(columns={
        "bitrate_kbps": "debit_kbps", "protected_share": "part_image_protegee", "psnr": "psnr_image_dB",
        "ssim": "ssim_image", "psnr_heads": "psnr_tetes_dB", "ssim_heads": "ssim_tetes",
        "psnr_background": "psnr_fond_dB", "ssim_background": "ssim_fond"})
    tidy(img, ["methode", "qp"]).round(4).to_csv(os.path.join(OUT, "qualite_image.csv"), index=False)
    o = pd.read_csv(os.path.join(DATA, "original.csv"))
    ref = []
    for m, name in MODELS.items():
        ref.append(pd.DataFrame({"sequence": o.sequence, "video": o.video, "resolution": o.resolution, "modele": name,
                                 "mAP": o[f"map_{m}"], "mAP50": o[f"map50_{m}"]}))
    r = pd.concat(ref)
    r.assign(_o=r.resolution.map(RES_ORDER)).sort_values(["video", "_o", "modele"]).drop(columns="_o").round(3).to_csv(
        os.path.join(OUT, "reference_video_non_compressee.csv"), index=False)


def vit():
    v = pd.read_csv(os.path.join(DATA, "vit_xiph.csv"))
    v = v[(v.heads != "outside") & (v.sender != "original")].copy()  # aucune tête hors RoI sur Xiph : lignes à 0
    v["version"] = v.model.map({"V_full": "vit_normal", "V_drop": "vit_jetons_roi"})
    v["methode"] = v.sender.map(METHODS)
    v["tetes"] = v.heads.map({"all": "toutes", "inside": "dans_la_roi"})
    v["resolution"] = v.sequence.str.rsplit("_", n=1).str[1]
    v["video"] = v.sequence.str.rsplit("_", n=1).str[0]
    t = v[["sequence", "video", "resolution", "methode", "qp", "version", "kbps", "kept_share", "tetes", "n_heads", "ap",
           "ap50", "recall", "precision"]].rename(columns={"kbps": "debit_kbps", "kept_share": "part_jetons_gardes",
                                                          "n_heads": "nb_tetes", "ap": "AP", "ap50": "AP50",
                                                          "recall": "rappel"})
    t.assign(_o=t.resolution.map(RES_ORDER)).sort_values(["video", "_o", "methode", "qp", "version", "tetes"]).drop(
        columns="_o").round(3).to_csv(os.path.join(OUT, "vit_precision.csv"), index=False)
    e = pd.read_csv(os.path.join(DATA, "vit_xiph_energy.csv"))
    e["version"] = e.config.map(lambda c: "vit_normal" if c.startswith("vit_full") else "vit_jetons_roi")
    e["flux"] = e.config.map(lambda c: "uniforme QP 37" if "uniform" in c else "roi_seuil_0.25 QP 37")
    e = e[["version", "flux", "round", "frames", "wall_ms", "idle_w", "gross_mj", "net_mj", "kept_share"]].rename(columns={
        "round": "tour", "frames": "images_par_tour", "wall_ms": "duree_ms_par_image", "idle_w": "puissance_repos_W",
        "gross_mj": "energie_brute_mJ_par_image", "net_mj": "energie_nette_mJ_par_image",
        "kept_share": "part_jetons_gardes"})
    e.round(3).to_csv(os.path.join(OUT, "vit_energie.csv"), index=False)


def derived():
    t = pd.read_csv(os.path.join(FIGS, "12_trackers_qp37.csv"))
    t["methode"] = t.sender.map(METHODS)
    t["modele"] = t.model.map(MODELS)
    t["remplissage"] = t.tracker.map({"every": "modele_sur_chaque_image", "partanen": "suivi_partanen",
                                      "mean": "vecteur_moyen", "hold": "boites_immobiles"})
    t = t[["seq", "methode", "modele", "K", "remplissage", "map"]].rename(columns={"seq": "sequence", "map": "mAP_240_images"})
    t.round(3).to_csv(os.path.join(OUT, "suivi_recepteur_qp37.csv"), index=False)
    b = pd.read_csv(os.path.join(FIGS, "transmission_breakeven.csv"))
    b["method"] = b.method.map(METHODS)
    links = {c: "ecart_pct_" + c[len("change_pct_"):].replace(" ", "_").replace("*", "").replace("-", "_")
             for c in b if c.startswith("change_pct_")}
    b = b.rename(columns={"method": "methode", "E_chain_uniform": "emetteur_decodage_uniforme_mJ",
                          "E_chain_roi": "emetteur_decodage_roi_mJ", "kbit_uniform": "kbit_par_image_uniforme",
                          "kbit_roi": "kbit_par_image_roi", "breakeven_nj_per_bit": "seuil_rentabilite_nJ_par_bit",
                          **links})
    b.round(2).to_csv(os.path.join(OUT, "transmission_simulee.csv"), index=False)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    raw_copies()
    energy_total(energy_by_stage())
    accuracy()
    vit()
    derived()
    for f in sorted(os.listdir(OUT)):
        p = os.path.join(OUT, f)
        if f.endswith(".csv"):
            d = pd.read_csv(p)
            print(f"{f}: {len(d)} lignes, {len(d.columns)} colonnes")
