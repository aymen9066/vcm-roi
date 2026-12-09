# Fichier : colab/3_vit_jetons_roi/vcm_vit_energy.py   (tourne sur le portable, pas sur Colab)
# Énergie du récepteur pour le test ViT : YOLOS-Tiny entraîné sur Colab, ici sur le CPU du portable (PyTorch fp32,
# image par image), avec les jetons hors RoI vraiment retirés (pas un masque) : seuls les patchs gardés passent par la
# projection de patch et par les 12 couches. Énergie RAPL nette = brute - puissance de repos x durée, comme le projet.
#   vit_full_uniform : V_full, flux uniforme QP 42 (~64 kb/s), 720 jetons
#   vit_drop_roi     : V_drop, flux RoI QP 37 (~69 kb/s), jetons de la RoI seulement
#   vit_mix_roi      : V_mix, flux RoI QP 37, jetons de la RoI + jetons grossiers du fond
#   yolov8n_640/320  : YOLOv8n affiné (test YOLO du 21/11, bras B) sur le flux RoI QP 37, même PyTorch, référence CNN
# Précision : celle de Colab (vit/eval_all.csv) ; ici on vérifie seulement que retirer = masquer (mêmes sorties).
# Usage : .venv/bin/python colab/3_vit_jetons_roi/vcm_vit_energy.py [--frames 96] [--rounds 8] [--dry]
import argparse
import datetime
import glob
import os
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # racine du dépôt
sys.path[:0] = [os.path.join(ROOT, "colab", d) for d in sorted(os.listdir(os.path.join(ROOT, "colab"))) if d[:1].isdigit()]
sys.path.insert(0, os.path.join(ROOT, "partanen"))
import vcm_vit_tokens as vt  # noqa: E402
from vcm.measure import IdleMeter, Stage, machine_load  # noqa: E402

NPZ = os.path.join(ROOT, "data", "hh_vit", "npz")
VIT = os.path.join(ROOT, "results_colab", "vit_20261122")
YOLO_RUNS = os.path.join(ROOT, "results_colab", "qp_yolo_20261121", "runs")


def decode(stream, w, h):
    with tempfile.NamedTemporaryFile(suffix=".hevc") as f:
        f.write(stream.tobytes())
        f.flush()
        raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "hevc", "-i", f.name, "-f", "rawvideo",
                              "-pix_fmt", "yuv420p", "-"], capture_output=True, check=True).stdout
    size = w * h * 3 // 2
    return [cv2.cvtColor(np.frombuffer(raw[i:i + size], np.uint8).reshape(h * 3 // 2, w), cv2.COLOR_YUV2RGB_I420)
            for i in range(0, len(raw) - size + 1, size)]


def frames(qp, stream, count):
    """Images RVB décodées (et cartes de QP du flux RoI), clips de test dans l'ordre, jusqu'à `count` images."""
    # Peu d'images en mémoire (le portable n'a que ~5 Go libres) : 4 images par clip, clips répartis sur tout le jeu de
    # test (la taille de la RoI varie par film). On boucle ensuite sur ces images pendant la mesure.
    out = []
    paths = sorted(glob.glob(os.path.join(NPZ, f"*_qp{qp}.npz")))
    step = max(1, len(paths) * 4 // count)
    for path in paths[::step]:
        d = np.load(path)
        w, h = int(d["width"]), int(d["height"])
        decoded = decode(d[f"{stream}_stream"], w, h)
        for i in (0, 10, 20, 30):
            out.append((decoded[i], vt.patch_mask(d["qp_maps"][i], w, h)))
        del decoded
        if len(out) >= count:
            return out[:count]
    return out


def vit_input(rgb):
    im = cv2.resize(rgb, (vt.W, vt.H), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255
    return torch.from_numpy(((im - vt.MEAN) / vt.STD).transpose(2, 0, 1).copy())[None]


class DroppedVit:
    """YOLOS qui ne calcule que les jetons gardés : projection de patch sur ces patchs seulement, 12 couches sur la
    séquence réduite. Positions interpolées une fois (taille fixe)."""

    def __init__(self, model):
        self.m, e = model.eval(), model.vit.embeddings
        proj = e.patch_embeddings.projection
        self.w, self.b = proj.weight.reshape(proj.out_channels, -1).T.contiguous(), proj.bias
        with torch.no_grad():
            pos = e.interpolation(e.position_embeddings, (vt.H, vt.W))
            self.cls = e.cls_token + pos[:, :1]
            self.pos = pos[0, 1:1 + vt.GH * vt.GW]
            self.det = e.detection_tokens + pos[:, -vt.NDET:]
            if hasattr(model, "coarse_embed"):
                small = e.interpolation(e.position_embeddings, (vt.H // 2, vt.W // 2))
                self.pos_c = small[0, 1:1 + vt.CH * vt.CW] + model.coarse_embed[0]

    def __call__(self, x, keep=None, coarse=None):
        patches = F.unfold(x, vt.P, stride=vt.P)[0].T  # (720, 768), même ordre que la sortie de la convolution
        idx = torch.arange(patches.shape[0]) if keep is None else keep
        parts = [self.cls, (patches[idx] @ self.w + self.b + self.pos[idx])[None]]
        if coarse is not None and len(coarse):
            small = F.interpolate(x, scale_factor=0.5, mode="bilinear", antialias=True)
            cp = F.unfold(small, vt.P, stride=vt.P)[0].T[coarse]
            parts.append((cp @ self.w + self.b + self.pos_c[coarse])[None])
        h = torch.cat(parts + [self.det], 1)
        for layer in self.m.vit.encoder.layer:
            h = layer(h)
        h = self.m.vit.layernorm(h)[:, -vt.NDET:]
        return self.m.class_labels_classifier(h), self.m.bbox_predictor(h).sigmoid()


def load_vit(arm):
    model = vt.build_model(arm)
    model.load_state_dict(torch.load(os.path.join(VIT, "weights", arm, "best.pt"), map_location="cpu"))
    return model.eval()


def check(model, sample):
    """Retirer les jetons = les masquer : mêmes sorties que le forward masqué entraîné sur Colab."""
    x, mask = vit_input(sample[0]), sample[1]
    keep = torch.from_numpy(np.where(mask.reshape(-1))[0])
    with torch.no_grad():
        a, _ = DroppedVit(model)(x, keep)
        b, _ = vt.forward(model, x, torch.from_numpy(mask.reshape(1, -1)))
    return (a - b).abs().max().item()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", type=int, default=96)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--block", type=int, default=40, help="images par mesure (étapes courtes : limite 17 W)")
    parser.add_argument("--dry", action="store_true", help="temps seulement, sans RAPL")
    args = parser.parse_args()
    # Garde-fou mémoire : ~1 Go pour 96 images et les 5 modèles ; on refuse de démarrer sous 3 Go libres
    free_gb = int([l for l in open("/proc/meminfo") if l.startswith("MemAvailable")][0].split()[1]) / 1e6
    need_gb = 0.4 + args.frames * 7.3e-3
    if free_gb < max(3.0, 2 * need_gb):
        sys.exit(f"only {free_gb:.1f} GB free, need {max(3.0, 2 * need_gb):.1f} GB: close some applications first")
    torch.set_num_threads(4)
    roi, uni = frames(37, "roi", args.frames), frames(42, "uniform", args.frames)
    print(len(roi), "ROI frames QP 37,", len(uni), "uniform frames QP 42", flush=True)

    vits = {arm: load_vit(arm) for arm in ("V_full", "V_drop", "V_mix")}
    print("removed vs masked tokens, max logit difference:", round(check(vits["V_drop"], roi[5]), 6), flush=True)
    runners = {a: DroppedVit(m) for a, m in vits.items()}
    from ultralytics import YOLO
    yolo = {s: YOLO(os.path.join(YOLO_RUNS, f"B_uniform_{s}_s0", "weights", "best.pt")).model.fuse().eval().float()
            for s in (640, 320)}

    # Entrées préparées avant la mesure (décodage et redimensionnement exclus pour tous)
    x_uni = [vit_input(f) for f, _ in uni]
    x_roi = [vit_input(f) for f, _ in roi]
    keeps = [torch.from_numpy(np.where(m.reshape(-1))[0]) for _, m in roi]
    coarses = [torch.from_numpy(np.where(vt.coarse_from(m).reshape(-1))[0]) for _, m in roi]
    # Entrée rectangulaire comme Ultralytics : hauteur arrondie au multiple de 32 SUPÉRIEUR (528x224 -> 640x288, 320x160).
    # Relecture du code du 01/12 : l'arrondi inférieur donnait 320x128 à 320, plus petit que ce qu'évalue Ultralytics.
    y_in = {s: [torch.from_numpy(cv2.resize(f, (s, int(np.ceil(s * f.shape[0] / f.shape[1] / 32) * 32))).astype(np.float32)
                                 .transpose(2, 0, 1).copy() / 255)[None] for f, _ in roi] for s in (640, 320)}
    configs = {
        "vit_full_uniform": (lambda i: runners["V_full"](x_uni[i]), vt.GH * vt.GW, 0),
        "vit_drop_roi": (lambda i: runners["V_drop"](x_roi[i], keeps[i]), np.mean([len(k) for k in keeps]), 0),
        "vit_mix_roi": (lambda i: runners["V_mix"](x_roi[i], keeps[i], coarses[i]), np.mean([len(k) for k in keeps]),
                        np.mean([len(c) for c in coarses])),
        "yolov8n_640": (lambda i: yolo[640](y_in[640][i]), None, None),
        "yolov8n_320": (lambda i: yolo[320](y_in[320][i]), None, None)}
    print("YOLOv8n inputs:", tuple(y_in[640][0].shape), tuple(y_in[320][0].shape), flush=True)

    rows, idle = [], IdleMeter(windows=3, window_s=1.0, settle_s=1.0)
    n = len(roi)
    with torch.inference_mode():
        for name, (run, _, _) in configs.items():  # préchauffage
            for i in range(10):
                run(i)
        for r in range(args.rounds):
            order = list(configs)[r % len(configs):] + list(configs)[:r % len(configs)]  # ordre tourné à chaque tour
            for name in order:
                run, kept, coarse = configs[name]
                start = (r * args.block * 3) % max(n - args.block, 1)
                power = (float("nan"),) if args.dry else idle.measure()
                with Stage(energy=not args.dry) as stage:
                    for i in range(start, start + args.block):
                        run(i % n)
                u = stage.usage
                net = u.gross_j - power[0] * u.wall_s
                rows.append(dict(config=name, round=r, frames=args.block, wall_ms=u.wall_s / args.block * 1000,
                                 gross_mj=u.gross_j / args.block * 1000, idle_w=power[0],
                                 net_mj=net / args.block * 1000, kept_patches=kept, coarse_tokens=coarse,
                                 gflops=vt.gflops(kept, vits["V_full"].config, coarse) if kept is not None else None,
                                 load=machine_load()))
                print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
                time.sleep(min(u.wall_s, 5))  # repos, comme le projet
    out = os.path.join(VIT, "laptop_energy", datetime.datetime.now().strftime("%Y%m%d_%H%M%S") + ("_dry" if args.dry else ""))
    os.makedirs(out, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "energy.csv"), index=False)
    print(df.groupby("config")[["wall_ms", "net_mj", "gross_mj", "idle_w"]].agg(["mean", "std"]).round(2).to_string())
    print("saved to", out)


if __name__ == "__main__":
    main()
