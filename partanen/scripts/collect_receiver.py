# Fichier : partanen/scripts/collect_receiver.py
# Run 2, passe de données (précision, sans énergie) : tout ce qu'il faut pour simuler après coup chaque variante de
# réduction de la tâche au récepteur, sans refaire de run :
#   - détections de chaque modèle sur CHAQUE image décodée (et sur chaque image d'origine, référence de fidélité) ;
#   - boîtes de l'émetteur (sur les images d'origine), vecteurs de mouvement et type des blocs de chaque image, taille
#     de chaque image dans le flux (signaux pour relancer la tâche au bon moment) ;
#   - head_s à 160 sur des recadrages autour des boîtes de l'émetteur (variante « recadrages »).
# Ensuite simulate_receiver.py simule : tâche une image sur K (K quelconque), suivi Partanen / vecteur moyen / boîtes
# figées, relance adaptative selon n'importe quelle règle, boîtes de l'émetteur seules, budgets de débit.
# Un fichier .npz par (vidéo, méthode d'émission, QP), reprise possible. Usage :
#   VCM_RESULTS=results_partanen/6_vcm/<date> python partanen/scripts/collect_receiver.py configs/night3.yaml
import os
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from run_experiment import load_config
from vcm.data import sequence
from vcm.encoder import decode_frames, encode
from vcm.experiment import EVAL_CONFIDENCE, SequenceContext, _allocate, _boxes, _prepare, to_bgr
from vcm.paths import RESULTS_DIR, ROI_MODEL, TASK_MODELS, TASK_VARIANTS
from vcm.receiver import read_motions
from vcm.task import Detector

CROP_FACTOR, CROP_MIN = 2.0, 64  # recadrage carré : 2 fois le grand côté de la boîte, au moins 64 px


def detector(name):
    if name in TASK_MODELS:
        return Detector(TASK_MODELS[name])
    return Detector(TASK_VARIANTS[name], size=int(name.rsplit("_", 1)[1]) if name.split("_")[-1].isdigit() else 640)


def pack(per_frame):
    """Liste de tableaux (n, 6) par image -> un tableau (N, 7) avec l'indice de l'image en première colonne."""
    rows = [np.column_stack([np.full(len(p), i, np.float32), p]) for i, p in enumerate(per_frame) if len(p)]
    return np.concatenate(rows) if rows else np.zeros((0, 7), np.float32)


def crop_detections(det, frame, boxes, confidence):
    """head_s 160 sur un carré autour de chaque boîte de l'émetteur ; détections ramenées dans l'image entière."""
    height, width = frame.shape[:2]
    found = []
    for x0, y0, x1, y1 in boxes[:, :4]:
        side = max(CROP_MIN, CROP_FACTOR * max(x1 - x0, y1 - y0))
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        a0, b0 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
        a1, b1 = int(min(width, cx + side / 2)), int(min(height, cy + side / 2))
        if a1 - a0 < 8 or b1 - b0 < 8:
            continue
        d = det(frame[b0:b1, a0:a1], confidence)
        d[:, [0, 2]] += a0
        d[:, [1, 3]] += b0
        found.append(d)
    return np.concatenate(found) if found else np.zeros((0, 6), np.float32)


def frame_sizes(stream):
    """Taille en octets de chaque image du flux HEVC (ffprobe), dans l'ordre de décodage (faible délai : même ordre)."""
    out = subprocess.run(["ffprobe", "-v", "error", "-f", "hevc", "-show_entries", "packet=size", "-of", "csv=p=0",
                          stream], capture_output=True, text=True, check=True).stdout.split()
    return np.array([int(v) for v in out], np.int32)


def main():
    name, config = load_config(sys.argv[1])
    collect = config["collect"]
    folder = os.path.join(RESULTS_DIR, name, "collect")
    os.makedirs(folder, exist_ok=True)
    methods = {m["name"]: m for m in config["methods"]}
    start, done = time.time(), 0
    jobs = [(s, m, qp) for s in config["sequences"] for m in collect["senders"] for qp in collect["qps"]]
    for seq_name in config["sequences"]:
        seq = sequence(seq_name)
        ctx = SequenceContext(seq, config["frames"], 1, [])
        original_path = os.path.join(folder, f"{seq_name}_original.npz")
        detectors = {}
        if not os.path.exists(original_path):
            bgr = to_bgr(ctx.clip)
            arrays = {}
            for model in collect["models"]:
                detectors[model] = detectors.get(model) or detector(model)
                arrays[model] = pack([detectors[model](image, EVAL_CONFIDENCE) for image in bgr])
            np.savez_compressed(original_path, **arrays)
            print(f"{seq_name} original ({(time.time() - start) / 60:.0f} min)", flush=True)
        for sender in collect["senders"]:
            for qp in collect["qps"]:
                done += 1
                path = os.path.join(folder, f"{seq_name}_{sender}_qp{qp}.npz")
                if os.path.exists(path):
                    continue
                job_start = time.time()
                method = methods[sender]
                with tempfile.TemporaryDirectory() as tmp:
                    roi_source, allocator = _prepare(ctx, method, qp, tmp)
                    boxes = _boxes(ctx, roi_source, method)
                    allocated, qp_maps = _allocate(ctx, allocator, boxes)
                    stream, dump = os.path.join(tmp, "s.hevc"), os.path.join(tmp, "mv.bin")
                    size = encode(allocated, seq, qp, stream, qp_maps, mv_dump=dump)
                    motions = np.stack(read_motions(dump, seq.width, seq.height)).astype(np.int16)
                    sizes = frame_sizes(stream)
                    bgr = to_bgr(decode_frames(stream, seq))
                    if collect.get("keep_streams"):
                        os.makedirs(os.path.join(folder, "streams"), exist_ok=True)
                        shutil.copy(stream, os.path.join(folder, "streams", f"{seq_name}_{sender}_qp{qp}.hevc"))
                arrays = dict(motions=motions, frame_bytes=sizes, stream_bytes=np.int64(size),
                              sender_boxes=pack([np.column_stack([b[:, :4], np.ones(len(b)), np.zeros(len(b))])
                                                 if len(b) else np.zeros((0, 6), np.float32) for b in boxes]))
                if collect.get("sender_scores") and sender != "uniform":
                    # Détections de l'émetteur avec leur score (seuil 0,01) sur ses images clés, sur l'original : de quoi
                    # simuler n'importe quel seuil de l'émetteur après coup 
                    detectors["_sender"] = detectors.get("_sender") or Detector(ROI_MODEL)
                    keys = list(range(0, config["frames"], method["roi"].get("interval", 1)))
                    arrays["sender_keyframes"] = np.array(keys)
                    arrays["sender_detections"] = pack([detectors["_sender"](image, 0.01) for image in to_bgr(ctx.clip[keys])])
                models = collect["models"] if qp in collect["qps_all_models"] else collect["models_main"]
                for model in models:
                    detectors[model] = detectors.get(model) or detector(model)
                    arrays[model] = pack([detectors[model](image, EVAL_CONFIDENCE) for image in bgr])
                if sender != "uniform" and qp in collect["qps_all_models"]:  # recadrages autour des boîtes envoyées
                    detectors["head_s_160"] = detectors.get("head_s_160") or detector("head_s_160")
                    arrays["crops_head_s_160"] = pack([crop_detections(detectors["head_s_160"], image, np.asarray(b),
                                                                       EVAL_CONFIDENCE) if len(b) else
                                                       np.zeros((0, 6), np.float32) for image, b in zip(bgr, boxes)])
                np.savez_compressed(path + ".part.npz", **arrays)
                os.replace(path + ".part.npz", path)
                remaining = (time.time() - start) / done * (len(jobs) - done)
                print(f"[{done}/{len(jobs)}] {seq_name} {sender} QP{qp} : {size * 8 / config['frames'] * seq.fps / 1000:.0f}"
                      f" kb/s ({time.time() - job_start:.0f} s, reste ~{remaining / 60:.0f} min)", flush=True)


if __name__ == "__main__":
    main()
