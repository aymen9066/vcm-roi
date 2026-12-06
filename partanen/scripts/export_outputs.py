# Fichier : partanen/scripts/export_outputs.py
# Sorties à regarder : chaque flux en MP4 (sans réencodage), et une vidéo de la carte de qualité sur toutes les images.
# Usage : python partanen/scripts/export_outputs.py night [--sequences vidyo4_720p ...]
#
# Carte de qualité : la vidéo décodée, teintée en vert là où l'encodeur garde la qualité normale (boîte + marge,
# arrondie aux LCU de 64x64 pour la carte de QP) et en rouge là où le fond est dégradé ; les boîtes en blanc.
# Tourne après les mesures : n'influence aucune énergie.
import argparse
import os
import subprocess
import sys
import tempfile

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from run_experiment import load_config
from vcm.allocation import LCU, QpMap, make_allocator, protected_mask
from vcm.data import load_labels, read_clip, sequence
from vcm.encoder import decode_frames
from vcm.experiment import stream_path_for, to_bgr
from vcm.paths import RESULTS_DIR
from vcm.roi import make_roi_source

PROTECTED, DEGRADED, BOX = (0, 200, 0), (0, 0, 230), (255, 255, 255)  # BGR


def remux(stream, seq, output):
    """Met le flux HEVC dans un conteneur MP4 sans le réencoder."""
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-r", str(seq.fps), "-f", "hevc", "-i", stream, "-c", "copy",
                    "-tag:v", "hvc1", output], check=True)


def boxes_for(method, clip, labels, seq, qp):
    """Boîtes réellement utilisées à chaque image ; avec le suivi, on refait la boucle fermée de l'encodage."""
    source, allocator = make_roi_source(method["roi"]), make_allocator(method["allocator"])
    if hasattr(source, "prepare"):
        with tempfile.TemporaryDirectory() as folder:
            source.prepare(clip, seq, qp, allocator, folder)
        return source.reference, allocator
    return source.boxes_for_clip(clip, seq, labels), allocator


def overlay(frame_bgr, boxes, allocator, seq):
    height, width = frame_bgr.shape[:2]
    if isinstance(allocator, QpMap):
        mask = protected_mask(boxes, allocator.margin, width, height, LCU)
        mask = np.repeat(np.repeat(mask, LCU, 0), LCU, 1)[:height, :width]
    else:
        mask = protected_mask(boxes, allocator.margin, width, height)
    tint = np.where(mask[..., None], np.array(PROTECTED, np.uint8), np.array(DEGRADED, np.uint8))
    out = cv2.addWeighted(frame_bgr, 0.7, tint, 0.3, 0)
    for x0, y0, x1, y1 in np.asarray(boxes).astype(int):
        cv2.rectangle(out, (x0, y0), (x1, y1), BOX, max(1, height // 360))
    return out


def write_video(frames, seq, output):
    """Images BGR -> MP4 H.264 lisible partout."""
    height, width = frames[0].shape[:2]
    process = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}",
                                "-r", str(seq.fps), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                                "-pix_fmt", "yuv420p", output], stdin=subprocess.PIPE)
    for frame in frames:
        process.stdin.write(frame.tobytes())
    process.stdin.close()
    if process.wait() != 0:
        raise RuntimeError(f"Échec de l'écriture de {output}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", nargs="?", default="night")
    parser.add_argument("--sequences", nargs="+")
    args = parser.parse_args()
    name, config = load_config(f"configs/{args.run}.yaml")
    folder = os.path.join(RESULTS_DIR, name)
    streams = os.path.join(folder, "streams")
    videos, maps = os.path.join(folder, "videos"), os.path.join(folder, "quality_maps")
    os.makedirs(videos, exist_ok=True)
    os.makedirs(maps, exist_ok=True)
    energy_qps = config.get("energy", {}).get("qps", [37])
    qp = 37 if 37 in energy_qps else energy_qps[0]  # comme summarize.py : cartes de qualité au QP 37
    for seq_name in args.sequences or config["sequences"]:
        seq = sequence(seq_name)
        clip, labels = read_clip(seq, config["frames"]), load_labels(seq, config["frames"])
        busiest = int(np.argmax([len(frame_labels) for frame_labels in labels]))
        for method in config["methods"]:
            for stream_qp in config["qps"]:
                stream = stream_path_for(streams, seq, method, stream_qp)
                if os.path.exists(stream):
                    remux(stream, seq, os.path.join(videos, f"{seq.name}_{method['name']}_qp{stream_qp}.mp4"))
            stream = stream_path_for(streams, seq, method, qp)
            if method["roi"]["type"] == "none" or not os.path.exists(stream):
                continue
            boxes, allocator = boxes_for(method, clip, labels, seq, qp)
            frames = [overlay(bgr, b, allocator, seq) for bgr, b in zip(to_bgr(decode_frames(stream, seq)), boxes)]
            write_video(frames, seq, os.path.join(maps, f"{seq.name}_{method['name']}_qp{qp}.mp4"))
            cv2.imwrite(os.path.join(maps, f"{seq.name}_{method['name']}_qp{qp}.jpg"), frames[busiest], [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(seq.name, flush=True)


if __name__ == "__main__":
    main()
