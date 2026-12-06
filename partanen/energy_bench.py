# Fichier : partanen/energy_bench.py
# Temps et énergie RAPL de Kvazaar, du suiveur et de YOLOv8n, avec une soustraction du repos encadrée.
# Usage : python partanen/energy_bench.py {null|bench|all}
#
# Pourquoi pas une seule mesure de repos de 10 s avant le programme :
# - la puissance de repos varie (applications de fond), donc on prend plusieurs fenêtres pour estimer cette variation ;
# - elle dérive pendant la mesure, donc on la mesure avant ET après, et on prend la moyenne des deux ;
# - on attend un peu après une charge, le temps que le processeur redescende ;
# - le test à vide (mesurer un simple sleep comme une charge) donne l'erreur réelle de chaque méthode.
import argparse
import csv
import os
import statistics
import subprocess
import sys
import time

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import tracker as lib
from energy_meter import HardwareEnergyMeter
from kvazaar_eval import PROJECT, encode_command, video_path
from train_eval import load_net

RESULTS = os.path.join(PROJECT, "results_partanen", "3_energy")
WINDOWS, WINDOW_S, SETTLE_S = 5, 3.0, 3.0


def idle_windows(meter):
    """Puissance de repos de chaque fenêtre, après une courte attente."""
    time.sleep(SETTLE_S)
    return [meter.measure_block(time.sleep, WINDOW_S)[2] / WINDOW_S for _ in range(WINDOWS)]


def measure(meter, func):
    """Repos, charge, repos. Renvoie la durée, l'énergie brute, nette, et l'incertitude due au repos."""
    before = idle_windows(meter)
    _, seconds, gross = meter.measure_block(func)
    after = idle_windows(meter)
    idle = statistics.mean(before + after)
    return dict(seconds=seconds, gross_j=gross, idle_w=idle, net_j=gross - idle * seconds,
                idle_std_w=statistics.stdev(before + after), idle_drift_w=statistics.mean(after) - statistics.mean(before))


def null_test(meter, repeats=6, load_s=20.0):
    """Un sleep ne consomme rien de plus que le repos : le net devrait valoir 0, l'écart est l'erreur de la méthode."""
    bracketed, single = [], []
    for _ in range(repeats):
        # Méthode du PoC : un seul sleep de 10 s, puis la charge
        idle_old = meter.measure_block(time.sleep, 10.0)[2] / 10.0
        _, seconds, gross = meter.measure_block(time.sleep, load_s)
        single.append((gross - idle_old * seconds) / seconds)
        row = measure(meter, lambda: time.sleep(load_s))
        bracketed.append(row["net_j"] / row["seconds"])
        print(f"erreur en W : 10 s avant {single[-1]:+.3f}, encadré {bracketed[-1]:+.3f}", flush=True)
    for name, values in (("10 s avant", single), ("encadré", bracketed)):
        print(f"{name} : erreur absolue moyenne {np.mean(np.abs(values)):.3f} W, max {np.max(np.abs(values)):.3f} W")


def encode_load(seq, qp, threads):
    extra = [] if threads == "auto" else ["--threads", str(threads), "--owf", "0" if threads == 0 else "1"]
    command = encode_command(seq, qp, "/dev/null", extra)
    return lambda: subprocess.run(command, check=True, capture_output=True)


def tracker_load(count):
    step = lib.StepNet(load_net(0))
    raw = lib.load_motion("a48")[50]
    state = lib.to_center(lib.load_boxes("a48")[49])
    return lambda: [step(raw, state) for _ in range(count)]


def yolo_load(count):
    from ultralytics import YOLO
    net = YOLO(os.path.join(PROJECT, "yolov8n.pt")).model.eval()
    # Vraie image de a48, luminance seule : YOLO ne sert ici qu'à mesurer un coût de calcul
    luma = np.fromfile(video_path("a48"), np.uint8, 1920 * 1080).reshape(1080, 1920)
    picture = cv2.resize(luma, (640, 640)).astype(np.float32) / 255
    tensor = torch.from_numpy(picture).expand(3, -1, -1).unsqueeze(0)

    def run():
        with torch.inference_mode():
            for _ in range(count):
                net(tensor)
    return run


def bench(meter, repeats=3):
    frames = len(lib.load_boxes("a48"))
    with open(video_path("a48"), "rb") as f:  # vidéo en cache, pour ne pas mesurer le disque
        while f.read(1 << 26):
            pass
    torch.set_num_threads(1)
    # (nom, charge, unités) : l'énergie par unité est celle d'une image encodée ou d'une inférence
    cases = [(f"kvazaar_qp{qp}_{threads}t", encode_load("a48", qp, threads), frames)
             for qp in (22, 37) for threads in ("auto", 0)]
    cases += [("tracker_1core", tracker_load(50000), 50000), ("yolov8n_1core", yolo_load(100), 100)]
    os.makedirs(RESULTS, exist_ok=True)
    rows = []
    for name, load, units in cases:
        load()  # première passe jetée : caches et fréquence pas encore stables
        for repeat in range(repeats):
            row = dict(case=name, repeat=repeat, units=units, **measure(meter, load))
            row["ms_per_unit"] = row["seconds"] / units * 1000
            row["net_mj_per_unit"] = row["net_j"] / units * 1000
            row["gross_mj_per_unit"] = row["gross_j"] / units * 1000
            rows.append(row)
            print(f"{name} #{repeat} : {row['ms_per_unit']:.3f} ms, {row['net_mj_per_unit']:.3f} mJ net, "
                  f"{row['gross_mj_per_unit']:.3f} mJ brut, repos {row['idle_w']:.2f} W "
                  f"(écart {row['idle_std_w']:.2f}, dérive {row['idle_drift_w']:+.2f})", flush=True)
            with open(os.path.join(RESULTS, "energy_a48.csv"), "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["null", "bench", "all"])
    args = parser.parse_args()
    meter = HardwareEnergyMeter()
    if args.step in ("null", "all"):
        null_test(meter)
    if args.step in ("bench", "all"):
        bench(meter)


if __name__ == "__main__":
    main()
