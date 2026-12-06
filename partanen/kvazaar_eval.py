# Fichier : partanen/kvazaar_eval.py
# Le suiveur fonctionne-t-il avec les vecteurs de notre propre Kvazaar ? Encode chaque vidéo téléchargée, puis compare
# le suivi avec nos vecteurs et avec ceux des auteurs, vidéo par vidéo.
# Usage : python partanen/kvazaar_eval.py --qps 37
#         python partanen/kvazaar_eval.py --seqs a48 --qps 22 27 32 37 42
import argparse
import csv
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tracker as lib
from train_eval import RESULTS, load_net

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KVAZAAR = os.path.join(PROJECT, "tools", "kvazaar_install", "bin", "kvazaar")
OUTPUT = os.path.join(RESULTS, "2_kvazaar_vectors", "per_video.csv")


def video_path(seq):
    return os.path.join(lib.ROOT, "videos", f"{seq}.yuv")


def downloaded_test_videos():
    return [s for s in lib.TEST if os.path.exists(video_path(s))]


def encode_command(seq, qp, output, extra=()):
    """Préréglage du papier en faible délai : les vecteurs d'une image sont disponibles pour l'image suivante."""
    return [KVAZAAR, "-i", video_path(seq), "--input-res", "1920x1080", "--input-fps", "30", "--preset", "ultrafast",
            "--gop", "0", "--qp", str(qp), "-o", output, *extra]


def encode_with_dump(seq, qp, dump):
    """Encode en écrivant les vecteurs dans `dump` (patch kvazaar_mv_dump.patch). Renvoie durée et taille du flux."""
    with tempfile.NamedTemporaryFile(suffix=".hevc") as out:
        start = time.time()
        subprocess.run(encode_command(seq, qp, out.name), check=True, capture_output=True,
                       env={**os.environ, "KVZ_MV_DUMP": dump})
        return time.time() - start, os.path.getsize(out.name)


def tracking_rows(motion, boxes, methods, source, base):
    rows = []
    for name, step in methods.items():
        for interval in lib.INTERVALS:
            estimate = lib.track(motion, boxes, step, interval)
            rows.append(dict(base, vectors=source, method=name, interval=interval,
                             iou=float(lib.box_iou(estimate, boxes).mean()),
                             center_error=float(lib.center_error(estimate, boxes).mean())))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seqs", nargs="+", default=None, help="par défaut : toutes les vidéos de test téléchargées")
    parser.add_argument("--qps", type=int, nargs="+", default=[37])
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    methods = {"mean": lib.step_mean, "proposed": lib.StepNet(load_net(args.seed))}
    rows = []
    for seq in args.seqs or downloaded_test_videos():
        boxes, ref = lib.load_boxes(seq), lib.load_motion(seq)
        rows += tracking_rows(ref, boxes, methods, "authors", dict(seq=seq, qp="", seconds="", bitrate_mbps="",
                                                                   same_type="", same_vector=""))
        for qp in args.qps:
            with tempfile.TemporaryDirectory() as folder:
                dump = os.path.join(folder, "mv.bin")
                seconds, size = encode_with_dump(seq, qp, dump)
                ours = np.memmap(dump, lib.MV_RECORD, "r")["mv"]
                assert len(ours) == len(ref), seq
                base = dict(seq=seq, qp=qp, seconds=seconds, bitrate_mbps=size * 8 / len(ref) * 30 / 1e6,
                            same_type=float((ours[..., 0] == ref[..., 0]).mean()),
                            same_vector=float((ours[..., 1:] == ref[..., 1:]).all(-1).mean()))
                rows += tracking_rows(ours, boxes, methods, "ours", base)
            print(f"{seq} QP{qp} : {len(ref) / seconds:.0f} fps, vecteurs identiques {base['same_vector']:.3f}", flush=True)
        os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
        with open(OUTPUT, "w", newline="") as f:  # réécrit après chaque vidéo : une interruption ne perd rien
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
