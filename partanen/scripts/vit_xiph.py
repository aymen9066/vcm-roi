# Fichier : partanen/scripts/vit_xiph.py
# night3, dernière étape (précision seulement, après toutes les mesures d'énergie) : les ViT YOLOS-Tiny entraînés sur
# HollywoodHeads (Colab, 22/11, results_colab/vit_20261122/weights) sur les vidéos Xiph de la nuit.
#   V_full sur l'original (référence), sur le flux uniforme et sur les flux RoI ; V_drop sur les flux RoI avec les
#   jetons hors RoI retirés (carte de QP du flux, lue dans frames/*.npz). Mêmes images évaluées que quality.csv.
# Entrée 512x288 (32x18 patchs) : le 16:9 de Xiph sans déformation (HollywoodHeads était à 640x288).
# AP toutes les têtes / dans la RoI / hors RoI (même calcul que sur Colab, colab/2_yolo_carte_qp/vcm_qp_split.py, score), contre les
# étiquettes du projet (boîtes YOLOv8m nettoyées). L'énergie du ViT est celle mesurée le 22/11 (PyTorch, portable).
# Énergie (--energy) : comme colab/3_vit_jetons_roi/vcm_vit_energy.py (22/11), mais sur les images Xiph de la nuit, QP 37 : V_full sur le
# flux uniforme, V_drop sur le flux RoI (jetons retirés). 105 images (15 par vidéo), 8 tours de 40 images, ordre
# alterné, énergie nette = RAPL - repos x durée. Décodage et préparation hors mesure.
# Usage : VCM_RESULTS=... python partanen/scripts/vit_xiph.py configs/night3.yaml [--energy]  (sous plafond mémoire 2 Go)
import os
import sys

import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "partanen"))
sys.path[:0] = [os.path.join(ROOT, "colab", d) for d in sorted(os.listdir(os.path.join(ROOT, "colab"))) if d[:1].isdigit()]
from run_experiment import load_config  # noqa: E402
from vcm.data import load_labels, read_clip, sequence  # noqa: E402
from vcm.encoder import decode_frames  # noqa: E402
from vcm.experiment import stream_path_for, to_bgr  # noqa: E402
from vcm.paths import RESULTS_DIR  # noqa: E402
import vcm_vit_tokens as vt  # noqa: E402
from vcm_qp_split import score  # noqa: E402
from vcm_vit_energy import DroppedVit, load_vit  # noqa: E402

# Grille 16:9 : 512x288 -> 32x18 patchs (les fonctions de vt lisent ces valeurs à l'appel)
vt.W, vt.H = 512, 288
vt.GW, vt.GH = vt.W // vt.P, vt.H // vt.P
vt.CW, vt.CH = vt.GW // 2, vt.GH // 2


def vit_input(bgr):
    import cv2
    im = cv2.resize(bgr[..., ::-1], (vt.W, vt.H), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255
    return torch.from_numpy(((im - vt.MEAN) / vt.STD).transpose(2, 0, 1).copy())[None]


def predict(runner, images, masks=None):
    """Boîtes normalisées (x0, y0, x1, y1, score) par image ; masks : grilles de patchs gardés (jetons retirés)."""
    out = []
    with torch.inference_mode():
        for k, image in enumerate(images):
            keep = None if masks is None else torch.from_numpy(np.where(masks[k].reshape(-1))[0])
            logits, boxes = runner(vit_input(image), keep)
            conf = logits[0].softmax(-1)[:, 0].numpy()
            cx, cy, bw, bh = boxes[0].numpy().T
            out.append(np.column_stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2, conf]))
    return out


def protected(qp_map, w, h):
    return np.repeat(np.repeat(qp_map == 0, 64, 0), 64, 1)[:h, :w]


def main():
    name, config = load_config(sys.argv[1])
    folder = os.path.join(RESULTS_DIR, name)
    quality = pd.read_csv(os.path.join(folder, "quality.csv"))
    methods = {m["name"]: m for m in config["methods"]}
    out_path = os.path.join(folder, "vit_xiph.csv")
    rows = pd.read_csv(out_path).to_dict("records") if os.path.exists(out_path) else []
    done = {(r["sequence"], r["test"], r["qp"]) for r in rows}
    runners = {arm: DroppedVit(load_vit(arm)) for arm in ("V_full", "V_drop")}
    ref_sender = [m for m in config["vit"]["methods"] if m != "uniform"][0]  # partition dans / hors RoI pour l'uniforme
    for seq_name in config["sequences"]:
        seq = sequence(seq_name)
        idx = list(range(config.get("evaluate_offset", 0), config["frames"], config["evaluate_every"]))
        labels = load_labels(seq, config["frames"])
        scale = np.array([seq.width, seq.height] * 2, np.float32)
        tests = [("original", None, None, "V_full", 0)]
        for qp in config["vit"]["qps"]:
            for sender in config["vit"]["methods"]:
                tests.append((f"{sender}_full", sender, qp, "V_full", qp))
                if sender != "uniform":
                    tests.append((f"{sender}_drop", sender, qp, "V_drop", qp))
        for test, sender, qp, arm, qp_key in tests:
            if (seq_name, test, qp_key) in done:
                continue
            if sender is None:
                images = to_bgr(read_clip(seq, config["frames"])[idx])
                maps_from = os.path.join(folder, "frames", f"{seq_name}_{ref_sender}_qp{37 if 37 in config['vit']['qps'] else config['vit']['qps'][0]}.npz")
            else:
                images = to_bgr(decode_frames(stream_path_for(os.path.join(folder, "streams"), seq, methods[sender], qp), seq, idx))
                maps_from = os.path.join(folder, "frames", f"{seq_name}_{sender if sender != 'uniform' else ref_sender}_qp{qp}.npz")
            qmaps = np.load(maps_from)["qp_maps"]
            masks = [vt.patch_mask(qmaps[i], seq.width, seq.height) for i in idx] if arm == "V_drop" else None
            preds = predict(runners[arm], images, masks)
            gt = {}
            for k, i in enumerate(idx):
                b = labels[i][:, :4]
                prot = protected(qmaps[i], seq.width, seq.height)
                inside = np.array([prot[int(y0):int(np.ceil(y1)), int(x0):int(np.ceil(x1))].mean() >= .5
                                   for x0, y0, x1, y1 in b], bool)
                gt[k] = (b / scale, inside, 1, 1)
            preds = dict(enumerate(preds))
            everyone = {k: (b, np.ones(len(b), bool), w, h) for k, (b, _, w, h) in gt.items()}
            kbps = float("nan") if sender is None else float(quality[(quality.sequence == seq_name) & (quality.method == sender)
                                                                     & (quality.qp == qp)].bitrate_kbps.iloc[0])
            kept = float(np.mean([m.mean() for m in masks])) if masks else 1.0
            for heads, g, group in (("all", everyone, True), ("inside", gt, True), ("outside", gt, False)):
                rows.append(dict(sequence=seq_name, test=test, model=arm, sender=sender or "original", qp=qp_key,
                                 kbps=kbps, kept_share=kept, heads=heads, **score(g, preds, group)))
            print(seq_name, test, qp_key, {k: round(v, 1) for k, v in rows[-3].items() if k in ("ap", "ap50", "kbps")},
                  flush=True)
            pd.DataFrame(rows).to_csv(out_path, index=False)


def energy():
    import time
    from vcm.measure import IdleMeter, Stage, machine_load
    name, config = load_config(sys.argv[1])
    folder = os.path.join(RESULTS_DIR, name)
    methods = {m["name"]: m for m in config["methods"]}
    sender = [m for m in config["vit"]["methods"] if m != "uniform"][0]
    qp = 37 if 37 in config["vit"]["qps"] else config["vit"]["qps"][0]
    runners = {arm: DroppedVit(load_vit(arm)) for arm in ("V_full", "V_drop")}
    uni, roi, keeps = [], [], []
    for seq_name in config["sequences"]:
        seq = sequence(seq_name)
        idx = list(range(config.get("evaluate_offset", 0), config["frames"], config["evaluate_every"]))[::2]
        streams = os.path.join(folder, "streams")
        uni += [vit_input(b) for b in to_bgr(decode_frames(stream_path_for(streams, seq, methods["uniform"], qp), seq, idx))]
        roi += [vit_input(b) for b in to_bgr(decode_frames(stream_path_for(streams, seq, methods[sender], qp), seq, idx))]
        qmaps = np.load(os.path.join(folder, "frames", f"{seq_name}_{sender}_qp{qp}.npz"))["qp_maps"]
        keeps += [torch.from_numpy(np.where(vt.patch_mask(qmaps[i], seq.width, seq.height).reshape(-1))[0]) for i in idx]
    n, block, rounds = len(uni), 40, 8
    configs = {f"vit_full_uniform_qp{qp}": (lambda i: runners["V_full"](uni[i]), 1.0),
               f"vit_drop_{sender}_qp{qp}": (lambda i: runners["V_drop"](roi[i], keeps[i]),
                                              float(np.mean([len(k) for k in keeps])) / (vt.GW * vt.GH))}
    rows, idle = [], IdleMeter(windows=3, window_s=1.0, settle_s=1.0)
    with torch.inference_mode():
        for run, _ in configs.values():  # préchauffage
            for i in range(10):
                run(i % n)
        for r in range(rounds):
            for name_ in (list(configs) if r % 2 == 0 else list(configs)[::-1]):
                run, kept = configs[name_]
                start = (r * block) % n
                power = idle.measure()
                with Stage(energy=True) as stage:
                    for i in range(start, start + block):
                        run(i % n)
                u = stage.usage
                rows.append(dict(config=name_, round=r, frames=block, wall_ms=u.wall_s / block * 1000,
                                 gross_mj=u.gross_j / block * 1000, idle_w=power[0],
                                 net_mj=(u.gross_j - power[0] * u.wall_s) / block * 1000, kept_share=kept,
                                 load=machine_load()))
                print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
                time.sleep(min(u.wall_s, 5))
    pd.DataFrame(rows).to_csv(os.path.join(folder, "vit_xiph_energy.csv"), index=False)


if __name__ == "__main__":
    if "--energy" in sys.argv:
        energy()
    else:
        main()
