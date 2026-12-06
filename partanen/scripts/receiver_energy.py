# Fichier : partanen/scripts/receiver_energy.py
# Run 2, énergie du récepteur (turbo coupé, machine au calme). Coûts unitaires qui servent à composer l'énergie de
# chaque variante simulée par simulate_receiver.py, puis quelques boucles complètes mesurées d'un bloc pour vérifier
# la composition :
#   task_<modèle>        modèle sur une image entière (lot d'images), mJ par image
#   crops_head_s_160     head_s 160 sur les recadrages autour des boîtes de l'émetteur, mJ par image
#   track_proposed/mean  suivi entre deux exécutions (toutes les boîtes d'une image), mJ par image
#   signals              signaux de relance (blocs intra, vecteurs dans et hors des boîtes), mJ par image
#   loop_<modèle>_every / loop_<modèle>_rx8   boucle réelle du récepteur, mJ par image
# Le décodage n'est pas mesuré ici (passe d'énergie de l'émetteur). Ordre au hasard, répétitions, repos court.
# Usage : VCM_RESULTS=results_partanen/6_vcm/<date> python partanen/scripts/receiver_energy.py configs/rx_clean.yaml
import os
import random
import sys
import tempfile

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from collect_receiver import crop_detections, detector
from run_experiment import load_config
from vcm.data import sequence
from vcm.encoder import decode_frames, encode
from vcm.experiment import EVAL_CONFIDENCE, SequenceContext, cpu_temperature, to_bgr
from vcm.measure import IdleMeter, Stage, rest_after
from vcm.paths import RESULTS_DIR
from vcm.receiver import frame_signals, key_indices, read_motions, receiver_predictions
from vcm.roi import PeriodicDetectorRoi
from vcm.tracking import BoxTracker


def stream_data(seq, frames, qp):
    """Images décodées, vecteurs et boîtes de l'émetteur (YOLOv8n sur les originaux) d'un flux uniforme."""
    ctx = SequenceContext(seq, frames, 1, [])
    with tempfile.TemporaryDirectory() as tmp:
        stream, dump = os.path.join(tmp, "s.hevc"), os.path.join(tmp, "mv.bin")
        encode(list(ctx.clip), seq, qp, stream, None, mv_dump=dump)
        bgr = to_bgr(decode_frames(stream, seq))
        motions = read_motions(dump, seq.width, seq.height)
    roi = PeriodicDetectorRoi(1)
    boxes = roi.boxes_for_clip(ctx.clip, seq, ctx.labels)
    return bgr, motions, boxes


def main():
    name, config = load_config(sys.argv[1])
    spec = config["receiver_energy"]
    out_dir = os.path.join(RESULTS_DIR, name)
    os.makedirs(out_dir, exist_ok=True)
    idle, rng, rows = IdleMeter(), random.Random(1), []
    for seq_name in spec["sequences"]:
        seq = sequence(seq_name)
        bgr, motions, boxes = stream_data(seq, spec["window"], spec["qp"])
        batch = bgr[::max(1, len(bgr) // spec["batch_frames"])][:spec["batch_frames"]]
        dets = {m: detector(m) for m in spec["models"] + ["head_s_160"]}
        for d in dets.values():
            d(bgr[0], EVAL_CONFIDENCE)
        trackers = {s: BoxTracker(seq.width, seq.height, s, 0, config["tracker_weights"]) for s in ("proposed", "mean")}
        n = len(bgr)
        keys_full = {k: dets["head_n"](bgr[k], EVAL_CONFIDENCE) for k in key_indices(n, 8)}

        def job(kind, model=None):
            if kind == "task":
                with Stage(energy=True) as st:
                    for image in batch:
                        dets[model](image, EVAL_CONFIDENCE)
                return st, len(batch)
            if kind == "crops":
                with Stage(energy=True) as st:
                    for image, b in zip(bgr, boxes):
                        if len(b):
                            crop_detections(dets["head_s_160"], image, b, EVAL_CONFIDENCE)
                return st, n
            if kind in trackers:
                with Stage(energy=True) as st:
                    receiver_predictions(keys_full, motions, 8, set(range(n)), trackers[kind])
                return st, n
            if kind == "signals":
                with Stage(energy=True) as st:
                    for motion, b in zip(motions, boxes):
                        frame_signals(motion, b)
                return st, n
            if kind == "every":
                frames = bgr[:spec["batch_frames"]]
                with Stage(energy=True) as st:
                    for image in frames:
                        dets[model](image, EVAL_CONFIDENCE)
                return st, len(frames)
            with Stage(energy=True) as st:  # rx8 : boucle réelle, tâche sur les images clés et suivi Partanen
                keys = {k: dets[model](bgr[k], EVAL_CONFIDENCE) for k in key_indices(n, 8)}
                receiver_predictions(keys, motions, 8, set(range(n)), trackers["proposed"])
            return st, n

        plan = [("task", m) for m in spec["models"]] + [("crops", None), ("proposed", None), ("mean", None),
                                                        ("signals", None)]
        plan += [(k, m) for m in spec["loop_models"] for k in ("every", "rx8")]
        jobs = [(k, m, r) for r in range(spec["repeats"]) for k, m in plan]
        rng.shuffle(jobs)
        for kind, model, repeat in jobs:
            idle_w, _, _ = idle.measure()
            stage, frames = job(kind, model)
            net = (stage.usage.gross_j - idle_w * stage.usage.wall_s) * 1000 / frames
            label = {"task": f"task_{model}", "crops": "crops_head_s_160", "every": f"loop_{model}_every",
                     "rx8": f"loop_{model}_rx8"}.get(kind, f"track_{kind}" if kind in trackers else kind)
            rows.append(dict(sequence=seq_name, item=label, repeat=repeat, frames=frames, idle_w=idle_w,
                             wall_ms=stage.usage.wall_s * 1000 / frames, cpu_ms=stage.usage.cpu_s * 1000 / frames,
                             net_mj=net, boxes_per_frame=sum(len(b) for b in boxes) / n,
                             cpu_temp_c=cpu_temperature()))
            print(f"{seq_name} {label} #{repeat}: {net:.1f} mJ/image ({rows[-1]['wall_ms']:.1f} ms)", flush=True)
            rest_after(stage, spec["rest_s"])
    data = pd.DataFrame(rows)
    data.to_csv(os.path.join(out_dir, "receiver_energy.csv"), index=False)
    print(data.groupby(["sequence", "item"])["net_mj"].agg(["mean", "std"]).round(1).to_string())


if __name__ == "__main__":
    main()
