# Fichier : partanen/scripts/run_experiment.py
# Lance une passe d'une configuration : précision (tous les QP) ou énergie (QP répétés, machine au calme).
# Usage : python partanen/scripts/run_experiment.py configs/night.yaml quality|energy [--sequences vidyo4_360p ...]
import argparse
import os
import random
import sys
import time

import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vcm.data import sequence
from vcm.experiment import ResultsFile, SequenceContext, energy_job, quality_job, stream_path_for
from vcm.measure import IdleMeter
from vcm.paths import PARTANEN, RESULTS_DIR


def load_config(path):
    path = path if os.path.exists(path) else os.path.join(PARTANEN, path)
    with open(path) as f:
        config = yaml.safe_load(f)
    # Mêmes poids du suiveur partout (émetteur et récepteur), sauf si une méthode en précise d'autres
    weights = config.get("tracker_weights", "authors")
    for method in config["methods"]:
        if method["roi"]["type"] == "tracked" and method["roi"].get("step", "proposed") == "proposed":
            method["roi"].setdefault("weights", weights)
    if config.get("receiver_tracking"):
        config["receiver_tracking"].setdefault("weights", weights)
    return os.path.splitext(os.path.basename(path))[0], config


def jobs_for(config, phase, sequences, seed):
    """Travaux groupés par vidéo (une seule vidéo en mémoire à la fois), mélangés dans chaque vidéo et chaque passe."""
    rng = random.Random(seed)
    jobs = []
    if phase == "quality":
        for name in sequences:
            batch = [(name, m, qp, 0) for m in config["methods"] for qp in config["qps"]]
            rng.shuffle(batch)
            jobs += batch
    else:
        energy = config["energy"]
        methods = [m for m in config["methods"] if m["name"] not in energy.get("skip_methods", [])]
        for name in sequences:
            for repeat in range(energy["repeats"]):
                batch = [(name, m, qp, repeat) for m in methods for qp in energy["qps"]]
                rng.shuffle(batch)
                jobs += batch
    return jobs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("phase", choices=["quality", "energy"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--sequences", nargs="+", help="sous-ensemble des vidéos de la configuration")
    args = parser.parse_args()
    name, config = load_config(args.config)
    sequences = args.sequences or config["sequences"]
    assert set(sequences) <= set(config["sequences"]), f"vidéos absentes de la configuration : {set(sequences) - set(config['sequences'])}"
    folder = os.path.join(RESULTS_DIR, name)
    results = ResultsFile(os.path.join(folder, f"{args.phase}.csv"))
    streams = os.path.join(folder, "streams")
    os.makedirs(streams, exist_ok=True)
    energy = config.get("energy", {})
    idle_meter, rng = IdleMeter(), random.Random(args.seed)

    jobs = [job for job in jobs_for(config, args.phase, sequences, args.seed) if (job[0], job[1]["name"], job[2], job[3]) not in results]
    context, start = None, time.time()
    for number, (seq_name, method, qp, repeat) in enumerate(jobs, 1):
        if context is None or context.seq.name != seq_name:
            context = SequenceContext(sequence(seq_name), config["frames"], config["evaluate_every"], config["task_models"],
                                      config.get("cross"), energy.get("batch_frames", 16),
                                      config.get("receiver_tracking"), config.get("evaluate_offset", 0))
            if args.phase == "quality":  # plafond de chaque modèle : sans compression
                originals = ResultsFile(os.path.join(folder, "original.csv"))
                if (seq_name, "original", 0, 0) not in originals:
                    originals.append(dict(method="original", qp=0, repeat=0) | context.original_row())
        job_start = time.time()
        if args.phase == "quality":
            dump = None
            if config.get("frame_dump"):  # night3 : machine à machine image par image
                os.makedirs(os.path.join(folder, "frames"), exist_ok=True)
                dump = os.path.join(folder, "frames", f"{seq_name}_{method['name']}_qp{qp}.npz")
            row = quality_job(context, method, qp, stream_path_for(streams, context.seq, method, qp), dump)
            summary = " ".join(f"{m} {row[f'map_{m}']:.1f}" for m in config["task_models"])
            summary = f"{row['bitrate_kbps']:.0f} kb/s, mAP {summary}, PSNR têtes/fond {row['psnr_heads']:.1f}/{row['psnr_background']:.1f}"
        else:
            row = energy_job(context, method, qp, idle_meter, energy.get("rest_s", 20), rng)
            net = row["roi_gross_mj"] - row["idle_w"] * row["roi_ms"]
            summary = f"repos {row['idle_w']:.2f} W, E_roi {net:.1f} mJ/image, {row['cpu_temp_c']:.0f} °C"
        results.append(dict(repeat=repeat) | row)
        elapsed = time.time() - start
        remaining = elapsed / number * (len(jobs) - number)
        print(f"[{number}/{len(jobs)}] {seq_name} {method['name']} QP{qp} #{repeat} : {summary} "
              f"({time.time() - job_start:.0f} s, reste ~{remaining / 60:.0f} min)", flush=True)


if __name__ == "__main__":
    main()
