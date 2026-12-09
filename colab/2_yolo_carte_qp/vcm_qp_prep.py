# Fichier : colab/2_yolo_carte_qp/vcm_qp_prep.py
# Test CNN « YOLO qui lit la carte de QP » : préparation des données d'entraînement sur Colab.
#   clips   : coupe HollywoodHeads (films, boîtes de têtes vérifiées à la main) en clips de 32 images consécutives.
#             Découpage par film (voir MOVIES) : aucun film dans deux splits.
#   encode  : chaque clip est encodé deux fois avec la chaîne du projet, à un QP tiré au hasard (27 à 47) :
#             uniforme, et RoI (émetteur YOLOv8n une détection / 64 images + suivi Partanen, carte de QP +12 au fond).
#             On garde le flux HEVC, la carte de QP par LCU, les boîtes de l'émetteur et les vraies têtes.
#   build   : décode les flux et écrit les jeux d'images des bras B (uniforme), C (RoI, RVB), D (RoI + carte de QP en
#             4e canal ; 20 % des images avec une carte plate au QP de base, pour que le modèle ne dépende pas de la carte).
# Usage : python vcm_qp_prep.py {clips|encode|build} [--workers 10]
import argparse
import glob
import json
import os
import random
import sys
import tempfile
import xml.etree.ElementTree as ET
from multiprocessing import Pool

import cv2
import numpy as np

PROJECT = "/content/vcm"
sys.path.insert(0, os.path.join(PROJECT, "partanen"))
HH = "/content/data/hh/HollywoodHeads"
OUT = "/content/drive/MyDrive/vcm_roi_colab/qp_data"   # flux, cartes, boîtes (petit, gardé sur Drive)
LOCAL = "/content/qp_data"                              # images décodées (gros, disque local)
CLIP_LEN, QP_RANGE, SEED = 32, (27, 47), 0
PER_SPLIT = {"train": 600, "val": 80, "test": 120}      # clips tirés au hasard
# Les splits val et test officiels ne contiennent que des images isolées (pas de suites) : on découpe les 15 films du
# split train officiel par film. 12 pour l'entraînement, 1 pour la validation, 2 tenus à l'écart pour le test.
MOVIES = {"train": [f"mov_{i:03d}" for i in range(1, 13)], "val": ["mov_013"], "test": ["mov_014", "mov_015"]}
# Suiveur réentraîné sur nos vecteurs Kvazaar, comme les nuits du portable (load_config y ajoute tracker_weights).
# Vérification du 01/12 : les flux HollywoodHeads des 21-22/11 ont été encodés SANS cette clé, donc avec les poids
# des auteurs ("authors", valeur par défaut de TrackedDetectorRoi). Vérifié : c'est toute la différence de +0,85 % de
# débit entre Colab et le portable sur vidyo4 720p (108 877 octets = poids "authors" sur le portable aussi).
SENDER = {"name": "yolo_k64_track_qpmap", "roi": {"type": "tracked", "interval": 64, "weights": "kvz_allqp"},
          "allocator": {"type": "qp_map"}}
UNIFORM = {"name": "uniform", "roi": {"type": "none"}, "allocator": {"type": "none"}}
FLAT_SHARE = 0.2


class Seq:
    """Même interface que vcm.data.Sequence pour une taille d'image quelconque (multiple de 8 pour Kvazaar)."""
    def __init__(self, name, width, height):
        self.name, self.video, self.resolution, self.width, self.height = name, name, f"{width}x{height}", width, height
        self.fps, self.scale, self.frame_bytes = 24, 1.0, width * height * 3 // 2


class Ctx:
    def __init__(self, seq, clip):
        self.seq, self.clip, self.labels, self.frames = seq, clip, [np.zeros((0, 5), np.float32)] * len(clip), len(clip)


def heads(name):
    root = ET.parse(os.path.join(HH, "Annotations", name + ".xml")).getroot()
    out = []
    for obj in root.iter("object"):
        b = obj.find("bndbox")
        if b is not None:
            out.append([float(b.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax")])
    return np.array(out, np.float32).reshape(-1, 4)


def clips():
    rng, chosen = random.Random(SEED), {}
    official = open(os.path.join(HH, "Splits", "train.txt")).read().split()
    for split in PER_SPLIT:
        names = [n for n in official if n.rsplit("_", 1)[0] in MOVIES[split]]
        runs, current = [], []
        for name in names:  # mov_001_007585 : suites d'images consécutives d'un même film
            movie, index = name.rsplit("_", 1)
            if current and (current[-1][0] != movie or int(current[-1][1]) + 1 != int(index)):
                runs.append(current)
                current = []
            current.append((movie, index))
        runs.append(current)
        pieces = [[f"{m}_{i}" for m, i in run[s:s + CLIP_LEN]] for run in runs
                  for s in range(0, len(run) - CLIP_LEN + 1, CLIP_LEN)]
        rng.shuffle(pieces)
        chosen[split] = pieces[:PER_SPLIT[split]]
        print(split, len(names), "images,", len(runs), "suites,", len(pieces), "clips possibles ->", len(chosen[split]),
              "films", sorted({p[0].rsplit("_", 1)[0] for p in chosen[split]}), flush=True)
    os.makedirs(OUT, exist_ok=True)
    json.dump(chosen, open(os.path.join(OUT, "clips.json"), "w"))


def encode_one(job):
    from vcm.experiment import _allocate, _boxes, _prepare
    from vcm.encoder import encode
    split, number, names, qp = (*job, None) if len(job) == 3 else job
    path = os.path.join(OUT, split if qp is None else "test_sweep", f"{number:04d}" + ("" if qp is None else f"_qp{qp}")
                        + ".npz")
    if os.path.exists(path):
        return path
    rng = random.Random(f"{SEED}-{split}-{number}")
    qp = rng.randint(*QP_RANGE) if qp is None else qp
    bgr = [cv2.imread(os.path.join(HH, "JPEGImages", n + ".jpeg")) for n in names]
    h, w = (bgr[0].shape[0] // 8) * 8, (bgr[0].shape[1] // 8) * 8
    bgr = [b[:h, :w] for b in bgr]
    clip = [cv2.cvtColor(b, cv2.COLOR_BGR2YUV_I420) for b in bgr]
    seq = Seq(f"{split}{number}", w, h)
    ctx = Ctx(seq, clip)
    arrays = dict(qp=np.int32(qp), names=np.array(names), width=np.int32(w), height=np.int32(h))
    truth = [heads(n) for n in names]
    arrays["heads"] = np.concatenate([np.column_stack([np.full(len(t), i), t.clip(0, [w, h, w, h])])
                                      for i, t in enumerate(truth)]).astype(np.float32) if any(len(t) for t in truth) \
        else np.zeros((0, 5), np.float32)
    with tempfile.TemporaryDirectory() as tmp:
        for method in (UNIFORM, SENDER):
            roi, allocator = _prepare(ctx, method, qp, tmp)
            boxes = _boxes(ctx, roi, method)
            frames, maps = _allocate(ctx, allocator, boxes)
            stream = os.path.join(tmp, "s.hevc")
            encode(frames, seq, qp, stream, maps)
            key = "roi" if method is SENDER else "uniform"
            arrays[f"{key}_stream"] = np.frombuffer(open(stream, "rb").read(), np.uint8)
            if maps:
                arrays["qp_maps"] = np.stack(maps).astype(np.int8)
                arrays["sender_boxes"] = np.concatenate(
                    [np.column_stack([np.full(len(b), i), np.asarray(b)[:, :4]]) for i, b in enumerate(boxes) if len(b)]
                ).astype(np.float32) if any(len(b) for b in boxes) else np.zeros((0, 5), np.float32)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path + ".part.npz", **arrays)
    os.replace(path + ".part.npz", path)
    return path


def encode_all(workers):
    chosen = json.load(open(os.path.join(OUT, "clips.json")))
    jobs = [(split, i, names) for split, pieces in chosen.items() for i, names in enumerate(pieces)]
    with Pool(workers) as pool:
        for done, _ in enumerate(pool.imap_unordered(encode_one, jobs), 1):
            if done % 20 == 0 or done == len(jobs):
                print(f"{done}/{len(jobs)} clips encodés", flush=True)


SWEEP = [27, 32, 37, 42, 47]


def testset(workers):
    """Clips de test encodés à chaque QP de SWEEP (uniforme et RoI) pour comparer les bras à débit égal ; puis images
    de tous les bras par QP, et le débit de chaque flux (sweep.csv)."""
    chosen = json.load(open(os.path.join(OUT, "clips.json")))
    jobs = [("test", i, names, qp) for i, names in enumerate(chosen["test"]) for qp in SWEEP]
    with Pool(workers) as pool:
        for done, _ in enumerate(pool.imap_unordered(encode_one, jobs), 1):
            if done % 100 == 0 or done == len(jobs):
                print(f"{done}/{len(jobs)} flux de test", flush=True)
    rows = ["clip,qp,frames,width,height,uniform_bytes,roi_bytes"]
    for path in sorted(glob.glob(os.path.join(OUT, "test_sweep", "*.npz"))):
        d = np.load(path)
        stem, qp = os.path.basename(path)[:-4], int(d["qp"])
        w, h, labels = int(d["width"]), int(d["height"]), d["heads"]
        rows.append(f"{stem},{qp},{len(d['names'])},{w},{h},{len(d['uniform_stream'])},{len(d['roi_stream'])}")
        uni_frames, roi_frames = decode(d["uniform_stream"], w, h), decode(d["roi_stream"], w, h)
        for i in range(len(roi_frames)):
            lines = [f"0 {(x0 + x1) / 2 / w:.6f} {(y0 + y1) / 2 / h:.6f} {(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f}"
                     for _, x0, y0, x1, y1 in labels[labels[:, 0] == i] if x1 > x0 and y1 > y0]
            uni = cv2.cvtColor(uni_frames[i], cv2.COLOR_YUV2BGR_I420)
            roi = cv2.cvtColor(roi_frames[i], cv2.COLOR_YUV2BGR_I420)
            flat_map = qp_plane(np.zeros_like(d["qp_maps"][i]), qp, w, h)
            images = {"B_uniform": uni, "C_roi": roi, "D_roi_qp": np.dstack([roi[..., ::-1], qp_plane(d["qp_maps"][i], qp, w, h)]),
                      "D_on_uniform": np.dstack([uni[..., ::-1], flat_map]), "E_roi_flatmap": np.dstack([roi[..., ::-1], flat_map]),
                      "C_on_uniform": uni}
            for arm, image in images.items():
                folder = os.path.join(LOCAL, "sweep", f"qp{qp}", arm)
                os.makedirs(os.path.join(folder, "images"), exist_ok=True)
                os.makedirs(os.path.join(folder, "labels"), exist_ok=True)
                cv2.imwrite(os.path.join(folder, "images", f"{stem}_{i:02d}.png"), image)
                open(os.path.join(folder, "labels", f"{stem}_{i:02d}.txt"), "w").write("\n".join(lines))
    open(os.path.join(OUT, "sweep.csv"), "w").write("\n".join(rows) + "\n")
    print("images de test écrites", flush=True)


def decode(stream, w, h):
    from vcm.encoder import decode_frames
    with tempfile.NamedTemporaryFile(suffix=".hevc") as f:
        f.write(stream.tobytes())
        f.flush()
        return decode_frames(f.name, Seq("d", w, h))


def qp_plane(qp_map, base, w, h):
    """Carte par LCU 64x64 -> plan d'image : QP absolu (base + delta, borné à 51) ramené sur 0..255."""
    full = np.repeat(np.repeat(np.minimum(base + qp_map.astype(int), 51), 64, 0), 64, 1)[:h, :w]
    return (full * 5).astype(np.uint8)


def build():
    rng = random.Random(SEED)
    for split in ("train", "val"):  # le test passe par testset (QP fixes)
        for path in sorted(glob.glob(os.path.join(OUT, split, "*.npz"))):
            d = np.load(path)
            w, h, qp, stem = int(d["width"]), int(d["height"]), int(d["qp"]), os.path.basename(path)[:-4]
            labels = d["heads"]
            planes = {"uniform": decode(d["uniform_stream"], w, h), "roi": decode(d["roi_stream"], w, h)}
            for i in range(len(planes["roi"])):
                lines = [f"0 {(x0 + x1) / 2 / w:.6f} {(y0 + y1) / 2 / h:.6f} {(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f}"
                         for _, x0, y0, x1, y1 in labels[labels[:, 0] == i] if x1 > x0 and y1 > y0]
                uni = cv2.cvtColor(planes["uniform"][i], cv2.COLOR_YUV2BGR_I420)
                roi = cv2.cvtColor(planes["roi"][i], cv2.COLOR_YUV2BGR_I420)
                flat = rng.random() < FLAT_SHARE
                qmap = qp_plane(np.zeros_like(d["qp_maps"][i]) if flat else d["qp_maps"][i], qp, w, h)
                flat_map = qp_plane(np.zeros_like(d["qp_maps"][i]), qp, w, h)
                # 4 canaux : Ultralytics ne retourne BGR -> RVB que pour 3 canaux ; on écrit donc déjà R, V, B, QP
                images = {"B_uniform": uni, "C_roi": roi, "D_roi_qp": np.dstack([roi[..., ::-1], qmap]),
                          # test seulement : D sur le flux uniforme avec sa vraie carte (plate), et E = RoI + carte plate
                          "D_on_uniform": np.dstack([uni[..., ::-1], flat_map]),
                          "E_roi_flatmap": np.dstack([roi[..., ::-1], flat_map])}
                for arm, image in images.items():
                    if split == "train" and arm in ("D_on_uniform", "E_roi_flatmap"):
                        continue
                    folder = os.path.join(LOCAL, arm, split)
                    os.makedirs(os.path.join(folder, "images"), exist_ok=True)
                    os.makedirs(os.path.join(folder, "labels"), exist_ok=True)
                    cv2.imwrite(os.path.join(folder, "images", f"{stem}_{i:02d}.png"), image)
                    open(os.path.join(folder, "labels", f"{stem}_{i:02d}.txt"), "w").write("\n".join(lines))
        print(split, "écrit", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["clips", "encode", "build", "testset"])
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    os.chdir(PROJECT)
    {"clips": clips, "encode": lambda: encode_all(args.workers), "build": build,
     "testset": lambda: testset(args.workers)}[args.stage]()
