# Fichier : partanen/train_eval.py
# Entraîne le suiveur et l'évalue. Usage : python partanen/train_eval.py {train|eval|speed|all}
import argparse
import csv
import os
import sys
import time
from functools import partial

import numpy as np
import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tracker as lib

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(PROJECT, "results_partanen")
WEIGHTS = os.path.join(RESULTS, "weights")
SUPPLIED = os.path.join(RESULTS, "1_supplied_vectors")
EPOCHS, BATCH, LR = 15, 2, 1e-5  # valeurs du papier


def weights_path(seed):
    return os.path.join(WEIGHTS, f"tracker_seed{seed}.pt")


def train(seed):
    """Entraînement du papier : SGD, MSE, 15 époques, lots de 2, a1 à a47."""
    os.makedirs(WEIGHTS, exist_ok=True)
    torch.manual_seed(seed)
    start = time.time()
    inputs, targets = lib.build_samples(lib.TRAIN)
    print(f"{len(inputs)} transitions préparées en {time.time() - start:.0f} s", flush=True)
    net = lib.TrackerNet()
    optimizer = torch.optim.SGD(net.parameters(), lr=LR)
    loss_fn = nn.MSELoss()
    start = time.time()
    for epoch in range(EPOCHS):
        order = torch.randperm(len(inputs))
        total = 0.0
        for i in range(0, len(order), BATCH):
            batch = order[i:i + BATCH]
            loss = loss_fn(net(inputs[batch]), targets[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)
        print(f"époque {epoch + 1}/{EPOCHS} : MSE {total / len(order):.3f} ({time.time() - start:.0f} s)", flush=True)
    torch.save(net.state_dict(), weights_path(seed))
    print(f"Entraînement : {time.time() - start:.0f} s")


def load_net(seed):
    net = lib.TrackerNet()
    net.load_state_dict(torch.load(weights_path(seed), weights_only=True))
    return net


def evaluate_all(seed):
    """Sans suivi, moyenne (bords : poids 1 et 2) et réseau, sur a48 à a85."""
    methods = {"no_tracking": lib.step_none, "mean": lib.step_mean,
               "mean_edge2": partial(lib.step_mean, partial_weight=2.0),
               "proposed": lib.StepNet(load_net(seed))}
    rows = []
    for name, step in methods.items():
        start = time.time()
        for row in lib.evaluate(lib.TEST, step):
            rows.append(dict(method=name, seed=seed, **row))
        print(f"{name} : {time.time() - start:.0f} s", flush=True)
    os.makedirs(SUPPLIED, exist_ok=True)
    path = os.path.join(SUPPLIED, f"per_video_seed{seed}.csv")
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"{'méthode':<13}{'N':>5}{'IoU':>8}{'centre (px)':>13}")
    for name in methods:
        for interval in lib.INTERVALS:
            cell = [r for r in rows if r["method"] == name and r["interval"] == interval]
            print(f"{name:<13}{interval:>5}{np.mean([r['iou'] for r in cell]):>8.3f}"
                  f"{np.mean([r['center_error'] for r in cell]):>13.1f}")


def speed(seed, repeats=2000):
    """Temps par RoI sur un seul cœur : extraction des vecteurs, redimensionnement et réseau."""
    torch.set_num_threads(1)
    step = lib.StepNet(load_net(seed))
    motion, boxes = lib.load_motion("a48"), lib.load_boxes("a48")
    raw = motion[50]
    state = lib.to_center(boxes[49])
    for _ in range(200):
        step(raw, state)
    start = time.perf_counter()
    for _ in range(repeats):
        step(raw, state)
    print(f"Vecteurs, redimensionnement et réseau : {(time.perf_counter() - start) / repeats * 1000:.3f} ms par RoI, 1 cœur "
          f"(papier : 0,43 ms sur i7-12700H)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["train", "eval", "speed", "all"])
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.step in ("train", "all"):
        train(args.seed)
    if args.step in ("eval", "all"):
        evaluate_all(args.seed)
    if args.step in ("speed", "all"):
        speed(args.seed)


if __name__ == "__main__":
    main()
