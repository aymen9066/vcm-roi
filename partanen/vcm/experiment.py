# Fichier : partanen/vcm/experiment.py
# Une expérience : RoI -> allocation -> encodage -> décodage -> tâche, en deux passes séparées.
#
# - Passe de précision (quality_job) : tous les QP, toutes les méthodes. Débit, mAP de chaque modèle de tâche,
#   mesures machine à machine, PSNR et SSIM, temps CPU. Pas d'énergie : pas besoin d'attendre ni de mesurer le repos.
# - Passe d'énergie (energy_job) : un QP, répétée, machine au calme. Chaque étape est mesurée seule, courte, avec un
#   repos après. La tâche passe sur un petit lot fixe d'images : son coût par image ne dépend pas de la méthode, et un
#   lot court reste sous la limite de puissance du processeur (une première version mesurait 75 images d'un coup, et YOLOv8m
#   ralentissait en cours de route).
# - Suivi côté récepteur (receiver.py), sur quelques méthodes : la tâche ne tourne qu'une image sur K, ses détections
#   suivent les vecteurs du flux. Colonnes rx{K}_{modèle}, à côté des colonnes de la tâche sur chaque image, gardées.
import csv
from dataclasses import dataclass, field
import glob
import os
import tempfile
import time

import cv2
import numpy as np

from .allocation import make_allocator
from .data import read_clip, load_labels, split_planes
from .encoder import decode_frames, encode
from .fidelity import feature_metrics, machine_metrics
from .measure import Stage, machine_load, rest_after
from .paths import TASK_MODELS
from .receiver import key_indices, make_tracker, read_motions, receiver_predictions
from .quality import clip_quality, frame_quality, head_mask
from .roi import make_roi_source
from .task import EVAL_CONFIDENCE, Detector, mean_average_precision


def per_frame(name, usage, frames):
    return {f"{name}_ms": usage.wall_s / frames * 1000, f"{name}_cpu_ms": usage.cpu_s / frames * 1000,
            f"{name}_gross_mj": usage.gross_j / frames * 1000}


def to_bgr(frames):
    return [cv2.cvtColor(frame, cv2.COLOR_YUV2BGR_I420) for frame in frames]


def cpu_temperature():
    """Température du paquet processeur (°C), pour repérer une mesure faite sur une machine chaude."""
    for zone in glob.glob("/sys/class/thermal/thermal_zone*"):
        try:
            if open(os.path.join(zone, "type")).read().strip() == "x86_pkg_temp":
                return int(open(os.path.join(zone, "temp")).read()) / 1000
        except OSError:
            pass
    return float("nan")


@dataclass
class SequenceContext:
    """Tout ce qui ne dépend que de la vidéo : images, têtes de référence, modèles, détections sur l'original."""
    seq: object
    frames: int
    evaluate_every: int
    task_models: list
    cross: dict = None          # {"light": "head_n", "heavy": "head_m"}
    batch_frames: int = 16
    receiver: dict = None       # {"methods": [...], "intervals": [8, 16], "weights": "authors", "energy_frames": 64}
    evaluate_offset: int = 0    # première image évaluée ; > 0 pour que les images évaluées ne soient pas des images clés
    clip: np.ndarray = field(init=False)
    labels: list = field(init=False)
    detectors: dict = field(init=False)
    original: dict = field(init=False)

    def __post_init__(self):
        self.clip = read_clip(self.seq, self.frames)
        self.labels = load_labels(self.seq, self.frames)
        self.eval_indices = list(range(self.evaluate_offset, self.frames, self.evaluate_every))
        self.batch_indices = sorted({int(i) for i in np.linspace(0, self.frames - 1, self.batch_frames)})
        self.detectors = {}
        for name in self.task_models:
            self.detectors[name] = Detector(TASK_MODELS[name], features=True)
            self.detectors[name](np.zeros((360, 640, 3), dtype=np.uint8), EVAL_CONFIDENCE)  # préchauffage, hors mesure
        self.original = None

    def receiver_for(self, method):
        """Réglages du suivi côté récepteur si cette méthode en fait partie, sinon None."""
        if self.receiver and method["name"] in self.receiver["methods"]:
            return self.receiver
        return None

    def originals(self):
        """Détections de chaque modèle sur les images d'origine évaluées, calculées une fois (hors mesure).
        Garde aussi leurs cartes P3, P4, P5 (float16) pour l'écart de caractéristiques."""
        if self.original is None:
            bgr = to_bgr(self.clip[self.eval_indices])
            self.original, self.original_features = {}, {}
            for name, det in self.detectors.items():
                outputs = [det.with_features(image, EVAL_CONFIDENCE) for image in bgr]
                self.original[name] = [boxes for boxes, _, _ in outputs]
                self.original_features[name] = [maps for _, maps, _ in outputs]
                self.geometry = outputs[0][2]  # même letterbox pour toutes les images d'une vidéo
        return self.original

    def original_row(self):
        """Ce que chaque modèle obtient sans compression : le plafond de chaque courbe."""
        seq, labels = self.seq, [self.labels[i] for i in self.eval_indices]
        row = dict(sequence=seq.name, video=seq.video, resolution=seq.resolution)
        for name, predictions in self.originals().items():
            row[f"map_{name}"], row[f"map50_{name}"] = mean_average_precision(labels, predictions, seq.width, seq.height)
        if self.cross:
            light, heavy = self.cross["light"], self.cross["heavy"]
            row |= machine_metrics(self.original[light], self.original[heavy], seq.width, seq.height, f"cross_{light}_vs_{heavy}")
        return row


def _prepare(ctx, method, qp, folder):
    roi_source = make_roi_source(method["roi"])
    allocator = make_allocator(method["allocator"])
    if hasattr(roi_source, "prepare"):  # suivi de Partanen : encodage en boucle fermée, hors mesure
        roi_source.prepare(ctx.clip, ctx.seq, qp, allocator, folder)
    return roi_source, allocator


def _boxes(ctx, roi_source, method):
    boxes = roi_source.boxes_for_clip(ctx.clip, ctx.seq, ctx.labels)
    if getattr(roi_source, "reference", None) is not None:  # même calcul que dans la boucle, sinon le flux différerait
        assert all(np.array_equal(a, b) for a, b in zip(boxes, roi_source.reference)), method["name"]
    return boxes


def _allocate(ctx, allocator, boxes):
    seq = ctx.seq
    applied = [allocator.apply(frame, frame_boxes, seq.width, seq.height) for frame, frame_boxes in zip(ctx.clip, boxes)]
    qp_maps = [qp_map for _, qp_map in applied] if applied[0][1] is not None else None
    return [frame for frame, _ in applied], qp_maps


def _base_row(ctx, method, qp):
    seq = ctx.seq
    return dict(sequence=seq.name, video=seq.video, resolution=seq.resolution, method=method["name"], qp=qp,
                frames=ctx.frames)


def pack(per_frame):
    """Liste de tableaux (n, k) par image -> un tableau (N, k + 1) avec l'indice (dans la liste) en première colonne."""
    rows = [np.column_stack([np.full(len(p), i, np.float32), np.asarray(p, np.float32)]) for i, p in enumerate(per_frame) if len(p)]
    width = 1 + (np.asarray(per_frame[0]).shape[1] if len(per_frame) and np.asarray(per_frame[0]).ndim == 2 else 6)
    return np.concatenate(rows) if rows else np.zeros((0, width), np.float32)


def dump_frames(path, ctx, boxes, qp_maps, originals_y, decoded_y, labels, predictions, features):
    """Machine à machine image par image (night3) : de quoi refaire après coup toute analyse par image et par zone.
    - qualité de chaque image évaluée (PSNR / SSIM : image, têtes de référence, fond ; RoI et hors RoI de la carte) ;
    - écart des caractéristiques de chaque modèle par image (toute l'image, têtes) ;
    - détections de chaque modèle sur l'image décodée et sur l'originale (avec score) : fidélité, seuils, etc. ;
    - boîtes de l'émetteur sur toutes les images, cartes de QP par LCU."""
    seq, quality = ctx.seq, []
    for i, (o, d, l) in enumerate(zip(originals_y, decoded_y, labels)):
        q = frame_quality(o, d, head_mask(l, seq.width, seq.height))
        if qp_maps is not None:
            from .allocation import LCU
            protected = np.repeat(np.repeat(qp_maps[ctx.eval_indices[i]] == 0, LCU, 0), LCU, 1)[:seq.height, :seq.width]
            q |= {k.replace("_heads", "_roi"): v for k, v in frame_quality(o, d, protected).items() if k.endswith("heads")}
            q |= {k.replace("_heads", "_nonroi"): v for k, v in frame_quality(o, d, ~protected).items() if k.endswith("heads")}
        quality.append(q)
    keys = sorted({k for q in quality for k in q})
    arrays = dict(eval_indices=np.array(ctx.eval_indices), quality_columns=np.array(keys),
                  quality=np.array([[q.get(k, np.nan) for k in keys] for q in quality], np.float32),
                  sender_boxes=pack([np.asarray(b, np.float32)[:, :4] if len(b) else np.zeros((0, 4), np.float32) for b in boxes]))
    if qp_maps is not None:
        arrays["qp_maps"] = np.stack(qp_maps).astype(np.int8)
    for name, preds in predictions.items():
        arrays[f"decoded_{name}"] = pack(preds)
        arrays[f"original_{name}"] = pack(ctx.originals()[name])
        cols = sorted(features[name][0])
        arrays[f"features_{name}_columns"] = np.array(cols)
        arrays[f"features_{name}"] = np.array([[f[c] for c in cols] for f in features[name]], np.float32)
    np.savez_compressed(path + ".part.npz", **arrays)
    os.replace(path + ".part.npz", path)


def quality_job(ctx, method, qp, stream_path, dump_path=None):
    """Passe de précision : une ligne de résultats, sans énergie. Le flux est gardé pour les vidéos de sortie.
    dump_path : en plus, les mesures image par image (dump_frames)."""
    seq, frames = ctx.seq, ctx.frames
    with tempfile.TemporaryDirectory() as folder:
        roi_source, allocator = _prepare(ctx, method, qp, folder)
    with Stage() as roi_stage:
        boxes = _boxes(ctx, roi_source, method)
    with Stage() as alloc_stage:
        allocated, qp_maps = _allocate(ctx, allocator, boxes)
    with Stage() as enc_stage:
        size = encode(allocated, seq, qp, stream_path, qp_maps)
    with Stage() as dec_stage:
        decoded = decode_frames(stream_path, seq, ctx.eval_indices)

    row = _base_row(ctx, method, qp) | dict(
        bitrate_kbps=size * 8 / frames * seq.fps / 1000,
        protected_share=float(np.mean([allocator.protected_share(b, seq.width, seq.height) for b in boxes])),
        roi_boxes=float(np.mean([len(b) for b in boxes])))
    for name, stage in (("roi", roi_stage), ("alloc", alloc_stage), ("enc", enc_stage), ("dec", dec_stage)):
        row |= {k: v for k, v in per_frame(name, stage.usage, frames).items() if not k.endswith("gross_mj")}

    labels = [ctx.labels[i] for i in ctx.eval_indices]
    luma = lambda f: split_planes(f, seq.width, seq.height)[0]
    originals_y, decoded_y = [luma(ctx.clip[i]) for i in ctx.eval_indices], [luma(f) for f in decoded]
    row |= clip_quality(originals_y, decoded_y, labels, seq.width, seq.height)

    bgr, originals, predictions, frame_features = to_bgr(decoded), ctx.originals(), {}, {}
    for name, detector in ctx.detectors.items():
        with Stage() as task_stage:  # une inférence donne boîtes et cartes ; sortir les cartes coûte ~1 % du temps
            outputs = [detector.with_features(image, EVAL_CONFIDENCE) for image in bgr]
        predictions[name] = [boxes for boxes, _, _ in outputs]
        row[f"map_{name}"], row[f"map50_{name}"] = mean_average_precision(labels, predictions[name], seq.width, seq.height)
        row[f"task_cpu_ms_{name}"] = task_stage.usage.cpu_s / len(bgr) * 1000
        # Fidélité : ce modèle sur la vidéo décodée contre lui-même sur l'original
        row |= machine_metrics(predictions[name], originals[name], seq.width, seq.height, f"self_{name}")
        # Niveau 3 : écart des caractéristiques internes, même modèle, décodé contre original
        row |= feature_metrics([maps for _, maps, _ in outputs], ctx.original_features[name], originals[name],
                               ctx.geometry, f"self_{name}")
        if dump_path:  # même mesure, image par image
            frame_features[name] = [feature_metrics([maps], [orig], [ref], ctx.geometry, "f")
                                    for (_, maps, _), orig, ref in zip(outputs, ctx.original_features[name], originals[name])]
        del outputs
    if ctx.cross:  # le petit modèle sur la vidéo décodée contre le gros sur l'original
        light, heavy = ctx.cross["light"], ctx.cross["heavy"]
        row |= machine_metrics(predictions[light], originals[heavy], seq.width, seq.height, f"cross_{light}_vs_{heavy}")
    rx = ctx.receiver_for(method)
    if rx:
        row |= _receiver_quality(ctx, rx, allocated, qp, qp_maps, stream_path, predictions, labels)
    if dump_path:
        dump_frames(dump_path, ctx, boxes, qp_maps, originals_y, decoded_y, labels, predictions, frame_features)
    return row


def _stream_motions(ctx, allocated, qp, qp_maps, folder, size=None):
    """Vecteurs du flux : même encodage, refait hors mesure avec l'écriture des vecteurs (le flux ne change pas)."""
    seq, dump = ctx.seq, os.path.join(folder, "motion.bin")
    again = encode(allocated, seq, qp, os.path.join(folder, "again.hevc"), qp_maps, mv_dump=dump)
    assert size is None or again == size, "le flux avec écriture des vecteurs diffère"
    return read_motions(dump, seq.width, seq.height)


def _receiver_quality(ctx, rx, allocated, qp, qp_maps, stream_path, predictions, labels):
    """Précision du suivi côté récepteur pour chaque K et chaque modèle, contre les mêmes références."""
    seq, frames, row = ctx.seq, ctx.frames, {}
    tracker = make_tracker(seq, rx.get("weights", "authors"))
    with tempfile.TemporaryDirectory() as folder:
        motions = _stream_motions(ctx, allocated, qp, qp_maps, folder, os.path.getsize(stream_path))
    keys = sorted({k for interval in rx["intervals"] for k in key_indices(frames, interval)} - set(ctx.eval_indices))
    key_bgr = to_bgr(decode_frames(stream_path, seq, keys))
    wanted, originals, tracked = set(ctx.eval_indices), ctx.originals(), {}
    for name, detector in ctx.detectors.items():
        by_index = dict(zip(ctx.eval_indices, predictions[name]))
        by_index |= {k: detector(image, EVAL_CONFIDENCE) for k, image in zip(keys, key_bgr)}
        for interval in rx["intervals"]:
            tag = f"rx{interval}_{name}"
            with Stage() as stage:
                tracked[tag] = receiver_predictions({k: by_index[k] for k in key_indices(frames, interval)}, motions,
                                                    interval, wanted, tracker)
            row[f"map_{tag}"], row[f"map50_{tag}"] = mean_average_precision(labels, tracked[tag], seq.width, seq.height)
            row[f"track_cpu_ms_{tag}"] = stage.usage.cpu_s / (max(wanted) + 1) * 1000
            row |= machine_metrics(tracked[tag], originals[name], seq.width, seq.height, f"self_{tag}")
    if ctx.cross:
        light, heavy = ctx.cross["light"], ctx.cross["heavy"]
        for interval in rx["intervals"]:
            tag = f"rx{interval}_{light}"
            row |= machine_metrics(tracked[tag], originals[heavy], seq.width, seq.height, f"cross_{tag}_vs_{heavy}")
    return row


def energy_job(ctx, method, qp, idle_meter, rest_s, rng):
    """Passe d'énergie : chaque étape mesurée seule (temps, CPU, RAPL brut), repos après chacune."""
    seq, frames = ctx.seq, ctx.frames
    with tempfile.TemporaryDirectory() as folder:
        roi_source, allocator = _prepare(ctx, method, qp, folder)
        idle_w, idle_std_w, retries = idle_meter.measure()
        row = _base_row(ctx, method, qp) | dict(idle_w=idle_w, idle_std_w=idle_std_w, idle_retries=retries,
                                                machine_load=machine_load(), cpu_temp_c=cpu_temperature())
        with Stage(energy=True) as roi_stage:
            boxes = _boxes(ctx, roi_source, method)
        rest_after(roi_stage, rest_s)
        with Stage(energy=True) as alloc_stage:
            allocated, qp_maps = _allocate(ctx, allocator, boxes)
        rest_after(alloc_stage, rest_s)
        stream = os.path.join(folder, "stream.bin")
        with Stage(energy=True) as enc_stage:
            encode(allocated, seq, qp, stream, qp_maps)
        rest_after(enc_stage, rest_s)
        with Stage(energy=True) as dec_stage:
            batch = to_bgr(decode_frames(stream, seq, ctx.batch_indices))
        rest_after(dec_stage, rest_s)
        rx = ctx.receiver_for(method)
        if rx:  # hors mesure : vecteurs du flux et images clés de la fenêtre de suivi
            motions = _stream_motions(ctx, allocated, qp, qp_maps, folder, os.path.getsize(stream))
            window = min(rx.get("energy_frames", 64), frames)
            keys = sorted({k for interval in rx["intervals"] for k in key_indices(window, interval)})
            key_bgr = to_bgr(decode_frames(stream, seq, keys))
    for name, stage in (("roi", roi_stage), ("alloc", alloc_stage), ("enc", enc_stage), ("dec", dec_stage)):
        row |= per_frame(name, stage.usage, frames)
    order = list(ctx.detectors)
    rng.shuffle(order)  # ordre tiré au hasard : aucun modèle ne profite toujours d'un processeur reposé
    for name in order:
        with Stage(energy=True) as task_stage:
            for image in batch:
                ctx.detectors[name](image, EVAL_CONFIDENCE)
        rest_after(task_stage, rest_s)
        row |= {f"{k}_{name}": v for k, v in per_frame("task", task_stage.usage, len(batch)).items()}
        if rx:  # suivi côté récepteur : seul le suivi est mesuré ici, la détection l'est juste au-dessus
            tracker = make_tracker(seq, rx.get("weights", "authors"))
            detected = {k: ctx.detectors[name](image, EVAL_CONFIDENCE) for k, image in zip(keys, key_bgr)}
            # Repos après ces détections non mesurées : sans lui, la mesure suivante (suivi, puis tâche du modèle suivant)
            # commençait sur un processeur chaud, et l'énergie de la tâche sortait 3 à 15 % trop basse (night, 2026-11-15)
            time.sleep(rest_s)
            for interval in rx["intervals"]:
                key_predictions = {k: detected[k] for k in key_indices(window, interval)}
                with Stage(energy=True) as track_stage:
                    receiver_predictions(key_predictions, motions, interval, set(range(window)), tracker)
                rest_after(track_stage, rest_s)
                row |= {f"{k}_rx{interval}_{name}": v for k, v in per_frame("track", track_stage.usage, window).items()}
    row["task_batch_frames"] = len(batch)
    if rx:
        row["track_window_frames"] = window
    return row


def stream_path_for(folder, seq, method, qp):
    return os.path.join(folder, f"{seq.name}_{method['name']}_qp{qp}.hevc")


class ResultsFile:
    """CSV ajouté ligne à ligne : une exécution interrompue reprend là où elle s'est arrêtée."""

    def __init__(self, path):
        self.path = path
        self.done = set()
        if os.path.exists(path):
            with open(path, newline="") as f:
                self.done = {(r["sequence"], r["method"], int(r["qp"]), int(r["repeat"])) for r in csv.DictReader(f)}

    def __contains__(self, key):
        return key in self.done

    def append(self, row):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        new_file = not os.path.exists(self.path)
        fieldnames = list(row) if new_file else next(csv.reader(open(self.path)))
        extra = [key for key in row if key not in fieldnames]
        if extra:  # colonnes nouvelles (suivi côté récepteur sur certaines méthodes) : on réécrit avec l'en-tête élargi
            with open(self.path, newline="") as f:
                rows = list(csv.DictReader(f))
            fieldnames += extra
            with open(self.path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)
        with open(self.path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if new_file:
                writer.writeheader()
            writer.writerow(row)
        self.done.add((row["sequence"], row["method"], int(row["qp"]), int(row["repeat"])))
