# Fichier : colab/2_yolo_carte_qp/vcm_qp_train.py
# Test CNN « YOLO qui lit la carte de QP » : entraînement des bras sur Colab (données de vcm_qp_prep.py).
#   B_uniform : YOLOv8n affiné sur les images décodées du flux uniforme
#   C_roi     : même chose sur le flux RoI (RVB seulement)
#   D_roi_qp  : flux RoI + carte de QP en 4e canal. La première couche reprend les poids COCO pour R, V, B et part de
#               zéro pour le canal QP : au départ, D calcule exactement la même chose que C.
# Tous les bras : mêmes clips, même départ (yolov8n.pt COCO), mêmes réglages, même graine. Augmentation de couleur
# (HSV) coupée partout, car elle suppose 3 canaux. Résultats : Drive, vcm_roi_colab/runs/<bras>_<taille>_s<graine>.
# Usage : python vcm_qp_train.py --arms B_uniform C_roi D_roi_qp --sizes 640 320 --seeds 0 [--epochs 20]
import argparse
import os
import shutil

LOCAL = "/content/qp_data"
RUNS = "/content/drive/MyDrive/vcm_roi_colab/runs"


def data_yaml(arm):
    path = os.path.join(LOCAL, f"{arm}.yaml")
    channels = 4 if arm.startswith("D") else 3
    open(path, "w").write(f"path: {LOCAL}/{arm}\ntrain: train/images\nval: val/images\nnames: {{0: head}}\n"
                          f"channels: {channels}\n")
    return path


def zero_qp_channel(trainer):
    """Première convolution : poids COCO pour R, V, B ; zéro pour le canal QP (modèle et sa moyenne glissante)."""
    import torch
    reference = torch.load("yolov8n.pt", weights_only=False)["model"].float().state_dict()["model.0.conv.weight"]
    for model in (trainer.model, getattr(trainer.ema, "ema", None)):
        if model is None:
            continue
        weight = model.model[0].conv.weight
        with torch.no_grad():
            weight.zero_()
            weight[:, :3] = reference.to(weight.device, weight.dtype)
    print("first conv: COCO RGB weights, QP channel = 0", tuple(weight.shape), flush=True)


def train(arm, size, seed, epochs, batch):
    from ultralytics import YOLO
    name = f"{arm}_{size}_s{seed}"
    if os.path.exists(os.path.join(RUNS, name, "weights", "best.pt")):
        print("déjà fait :", name)
        return
    model = YOLO("yolov8n.pt")
    if arm.startswith("D"):
        model.add_callback("on_pretrain_routine_end", zero_qp_channel)
    model.train(data=data_yaml(arm), imgsz=size, epochs=epochs, batch=batch, seed=seed, deterministic=True,
                workers=10, cache="ram", project="/content/runs", name=name, exist_ok=True, plots=True,
                hsv_h=0, hsv_s=0, hsv_v=0, patience=0, verbose=False)
    shutil.copytree(os.path.join("/content/runs", name), os.path.join(RUNS, name), dirs_exist_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--arms", nargs="+", default=["B_uniform", "C_roi", "D_roi_qp"])
    parser.add_argument("--sizes", nargs="+", type=int, default=[640, 320])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch", type=int, default=64)
    args = parser.parse_args()
    os.chdir("/content")
    for seed in args.seeds:
        for size in args.sizes:
            for arm in args.arms:
                train(arm, size, seed, args.epochs, args.batch)
