# Fichier : colab/1_preparation/tracker_retrain.py
# Réentraîne le suiveur de Partanen sur les vecteurs de NOTRE Kvazaar (v2.3.2 + kvazaar_mv_dump.patch), aux QP de
# l'expérience, au lieu des vecteurs des auteurs. Apprentissage sur les vidéos d'entraînement du papier (a1 à a47),
# évaluation sur ses vidéos de test (a48 à a85) : les vidéos Xiph de l'expérience ne servent jamais.
#   kvazaar          compile Kvazaar avec le patch
#   samples          a1 à a47 : télécharge, encode à chaque QP, garde les entrées 3x24x19 et les cibles du réseau
#   train            même recette que le papier (SGD, MSE, 15 époques, lots de 2, lr 1e-5), deux variantes x 3 graines :
#                    kvz_qp37 (QP 37 seul, comme le papier) et kvz_allqp (tous les QP mélangés)
#   test             a48 à a85 : encode à chaque QP et compare tous les poids (dont ceux appris sur les vecteurs des
#                    auteurs) en IoU par intervalle de détection
# Usage : python tracker_retrain.py {kvazaar|samples|train|test|all}
import argparse
import csv
import os
import subprocess
import sys
import tempfile
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from torch import nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tracker as lib
from fetch_dataset import URL, RemoteFile

OUT = "/content/drive/MyDrive/partanen_extras/tracker"
WORK = "/content/px/tracker"
KVAZAAR = "/content/px/kvazaar_install/bin/kvazaar"
QPS = [27, 32, 37, 42]  # QP de l'expérience (night.yaml)
EPOCHS, BATCH, LR = 15, 2, 1e-5  # valeurs du papier
SEEDS = [0, 1, 2]
VARIANTS = {"kvz_qp37": [37], "kvz_allqp": QPS}
WORKERS, THREADS = 3, 4  # 3 encodages de 4 fils à la fois sur 12 cœurs


def build_kvazaar():
    if os.path.exists(KVAZAAR):
        return
    src = "/content/px/kvazaar"
    commands = ["apt-get -qq install -y libtool > /dev/null",  # libtoolize manque sur Colab
                f"rm -rf {src} && git clone -q -c advice.detachedHead=false --branch v2.3.2 "
                f"https://github.com/ultravideo/kvazaar {src}",
                f"cd {src} && git apply {HERE}/kvazaar_mv_dump.patch",
                f"cd {src} && ./autogen.sh > /dev/null && ./configure -q --prefix=/content/px/kvazaar_install "
                f"--disable-shared && make -s -j12 && make -s install"]
    for command in commands:
        subprocess.run(command, shell=True, check=True)
    print(subprocess.run([KVAZAAR, "--version"], capture_output=True, text=True).stdout.strip())


def fetch(seq):
    """Vidéo et détections d'une séquence, lues dans l'archive distante par requêtes Range."""
    folder = os.path.join(WORK, "data")
    os.makedirs(os.path.join(folder, "detections"), exist_ok=True)
    video = os.path.join(folder, f"{seq}.yuv")
    archive = zipfile.ZipFile(RemoteFile(URL))
    with archive.open(f"detections/{seq}.txt") as src:
        open(os.path.join(folder, "detections", f"{seq}.txt"), "wb").write(src.read())
    if not os.path.exists(video):
        with archive.open(f"videos/{seq}_1920x1080_30.yuv") as src, open(video + ".part", "wb") as dst:
            while chunk := src.read(16 * 1024 * 1024):
                dst.write(chunk)
        os.replace(video + ".part", video)
    return video, folder


def encode_motion(video, qp, dump):
    """Préréglage retenu pour la réplication : ultrafast, faible délai, QP fixe. Renvoie les vecteurs (mémoire)."""
    with tempfile.NamedTemporaryFile(suffix=".hevc", dir=WORK) as out:
        subprocess.run([KVAZAAR, "-i", video, "--input-res", "1920x1080", "--input-fps", "30", "--preset", "ultrafast",
                        "--gop", "0", "--qp", str(qp), "--threads", str(THREADS), "-o", out.name],
                       check=True, capture_output=True, env={**os.environ, "KVZ_MV_DUMP": dump})
    return np.memmap(dump, lib.MV_RECORD, "r")["mv"]


def samples_for(seq):
    """Entrées et cibles d'une vidéo d'entraînement, pour chaque QP. Le fichier .yuv est effacé ensuite."""
    target = os.path.join(WORK, "samples", f"{seq}.npz")
    if os.path.exists(target):
        return seq, 0.0
    torch.set_num_threads(1)
    start = time.time()
    video, root = fetch(seq)
    boxes = lib.load_boxes(seq, root)
    arrays = {}
    for qp in QPS:
        with tempfile.TemporaryDirectory(dir=WORK) as folder:
            motion = encode_motion(video, qp, os.path.join(folder, "mv.bin"))
            assert len(motion) == len(boxes), (seq, len(motion), len(boxes))
            inputs = [lib.crop_input(motion[t], lib.to_center(boxes[t - 1]))[0].numpy() for t in range(1, len(boxes))]
            arrays[f"inputs_{qp}"] = np.stack(inputs)
            del motion
    arrays["targets"] = np.stack([lib.targets_between(boxes[t - 1], boxes[t]) for t in range(1, len(boxes))])
    os.makedirs(os.path.dirname(target), exist_ok=True)
    np.savez(target + ".part.npz", **arrays)
    os.replace(target + ".part.npz", target)
    os.remove(video)
    return seq, time.time() - start


def make_samples():
    os.makedirs(WORK, exist_ok=True)
    start = time.time()
    with ProcessPoolExecutor(WORKERS) as pool:
        for seq, seconds in pool.map(samples_for, lib.TRAIN):
            print(f"{seq} : {seconds:.0f} s ({(time.time() - start) / 60:.0f} min écoulées)", flush=True)


def load_training(qps):
    inputs, targets = [], []
    for seq in lib.TRAIN:
        data = np.load(os.path.join(WORK, "samples", f"{seq}.npz"))
        for qp in qps:
            inputs.append(data[f"inputs_{qp}"])
            targets.append(data["targets"])
    return torch.from_numpy(np.concatenate(inputs)), torch.from_numpy(np.concatenate(targets))


def train_one(job):
    """Recette de partanen/train_eval.py, sur nos vecteurs. Le nombre de pas croît avec le nombre de QP."""
    variant, seed = job
    path = os.path.join(OUT, f"tracker_{variant}_seed{seed}.pt")
    if os.path.exists(path):
        return path, 0.0, float("nan")
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    inputs, targets = load_training(VARIANTS[variant])
    net = lib.TrackerNet()
    optimizer = torch.optim.SGD(net.parameters(), lr=LR)
    loss_fn = nn.MSELoss()
    start = time.time()
    for _ in range(EPOCHS):
        order = torch.randperm(len(inputs))
        total = 0.0
        for i in range(0, len(order), BATCH):
            batch = order[i:i + BATCH]
            loss = loss_fn(net(inputs[batch]), targets[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)
    torch.save(net.state_dict(), path)
    return path, time.time() - start, total / len(order)


def train():
    os.makedirs(OUT, exist_ok=True)
    jobs = [(variant, seed) for variant in VARIANTS for seed in SEEDS]
    with ProcessPoolExecutor(len(jobs)) as pool:
        for path, seconds, mse in pool.map(train_one, jobs):
            print(f"{os.path.basename(path)} : {seconds / 60:.0f} min, MSE finale {mse:.3f}", flush=True)


def all_weights():
    """Poids appris sur les vecteurs des auteurs (réplication, copiés dans code/) et les nouveaux."""
    weights = {f"authors_seed{s}": os.path.join(HERE, f"tracker_seed{s}.pt") for s in SEEDS}
    for variant in VARIANTS:
        weights.update({f"{variant}_seed{s}": os.path.join(OUT, f"tracker_{variant}_seed{s}.pt") for s in SEEDS})
    return weights


def test_one(seq):
    torch.set_num_threads(1)
    steps = {"mean": lib.step_mean}
    for name, path in all_weights().items():
        net = lib.TrackerNet()
        net.load_state_dict(torch.load(path, weights_only=True))
        steps[name] = lib.StepNet(net)
    video, root = fetch(seq)
    boxes = lib.load_boxes(seq, root)
    rows = []
    for qp in QPS:
        with tempfile.TemporaryDirectory(dir=WORK) as folder:
            motion = encode_motion(video, qp, os.path.join(folder, "mv.bin"))
            for name, step in steps.items():
                for interval in lib.INTERVALS:
                    estimate = lib.track(motion, boxes, step, interval)
                    rows.append(dict(seq=seq, qp=qp, weights=name, interval=interval, frames=len(boxes),
                                     iou=float(lib.box_iou(estimate, boxes).mean()),
                                     center_error=float(lib.center_error(estimate, boxes).mean())))
            del motion
    os.remove(video)
    return rows


def test():
    path = os.path.join(OUT, "test_per_video.csv")
    done = set()
    if os.path.exists(path):
        done = {row["seq"] for row in csv.DictReader(open(path))}
    todo = [seq for seq in lib.TEST if seq not in done]
    start = time.time()
    with ProcessPoolExecutor(WORKERS) as pool:
        for rows in pool.map(test_one, todo):
            new = not os.path.exists(path)
            with open(path, "a", newline="") as f:  # une ligne par vidéo finie : une coupure ne perd rien
                writer = csv.DictWriter(f, fieldnames=rows[0].keys())
                if new:
                    writer.writeheader()
                writer.writerows(rows)
            print(f"{rows[0]['seq']} ({(time.time() - start) / 60:.0f} min écoulées)", flush=True)
    summarize(path)


def summarize(path):
    """Moyenne sur les vidéos, puis sur les graines : IoU en % par poids, QP et intervalle."""
    rows = list(csv.DictReader(open(path)))
    family = lambda name: name.rsplit("_seed", 1)[0]
    table = {}
    for row in rows:
        table.setdefault((family(row["weights"]), int(row["qp"]), int(row["interval"])), []).append(float(row["iou"]))
    out = os.path.join(OUT, "test_summary.csv")
    with open(out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["weights", "qp", "interval", "iou_percent", "rows"])
        for (name, qp, interval), values in sorted(table.items()):
            writer.writerow([name, qp, interval, round(100 * np.mean(values), 2), len(values)])
    print(open(out).read())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["kvazaar", "samples", "train", "test", "all"])
    args = parser.parse_args()
    steps = {"kvazaar": build_kvazaar, "samples": make_samples, "train": train, "test": test}
    for name in (steps if args.step == "all" else [args.step]):
        print(f"=== {name} {time.strftime('%H:%M:%S')}", flush=True)
        steps[name]()


if __name__ == "__main__":
    main()
