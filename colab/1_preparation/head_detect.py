# Fichier : colab/1_preparation/head_detect.py
# Boîtes de référence des têtes pour la Fig. 4(c, d) de Partanen : détecteur de têtes YOLOv8 medium (SCUT-HEAD, ONNX)
# sur chaque image des 5 vidéos Xiph, avec image miroir. Écrit une ligne par boîte : video, frame, x1, y1, x2, y2, score.
# Le choix des vraies personnes (affiches, chaise) se fait ensuite dans partanen/clean_heads.py.
# Usage : python head_detect.py /content/xiph /content/yolo-head-medium.onnx /content/heads.csv
import csv
import os
import sys
import time

import cv2
import numpy as np
import onnxruntime as ort

SIZE = 640
MIN_SCORE = 0.25  # on garde les boîtes faibles ; le seuil final se choisit à l'analyse
IOU_NMS = 0.5


def y4m_frames(path):
    """Images BGR d'un fichier y4m 4:2:0 8 bits."""
    with open(path, "rb") as f:
        header = f.readline().split()
        width = int(next(p[1:] for p in header if p.startswith(b"W")))
        height = int(next(p[1:] for p in header if p.startswith(b"H")))
        size = width * height * 3 // 2
        while f.readline().startswith(b"FRAME"):
            yuv = np.frombuffer(f.read(size), np.uint8).reshape(height * 3 // 2, width)
            yield cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_I420)


def letterbox(image):
    """Redimensionne en gardant les proportions et complète en gris jusqu'à 640×640, comme Ultralytics."""
    height, width = image.shape[:2]
    scale = SIZE / max(height, width)
    resized = cv2.resize(image, (round(width * scale), round(height * scale)))
    top = (SIZE - resized.shape[0]) // 2
    left = (SIZE - resized.shape[1]) // 2
    canvas = np.full((SIZE, SIZE, 3), 114, np.uint8)
    canvas[top:top + resized.shape[0], left:left + resized.shape[1]] = resized
    blob = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255
    return blob, scale, left, top


def decode(output, scale, left, top):
    """Sortie YOLOv8 (1, 4 + classes, ancres) vers boîtes en pixels de l'image d'origine, après NMS."""
    pred = output[0].T
    scores = pred[:, 4:].max(axis=1)
    keep = scores >= MIN_SCORE
    pred, scores = pred[keep], scores[keep]
    cx, cy, w, h = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
    boxes = np.stack([cx - w / 2 - left, cy - h / 2 - top, cx + w / 2 - left, cy + h / 2 - top], axis=1) / scale
    chosen = cv2.dnn.NMSBoxes([[x1, y1, x2 - x1, y2 - y1] for x1, y1, x2, y2 in boxes.tolist()],
                              scores.tolist(), MIN_SCORE, IOU_NMS)
    return [(boxes[i], scores[i]) for i in np.array(chosen).flatten()]


def iou(a, b):
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def detect_with_flip(session, name, image):
    """Augmentation au test : image et image miroir. Une boîte vue dans les deux est la moyenne pondérée par le score ;
    une boîte vue dans une seule garde la moitié de son score, ce qui écarte les détections instables."""
    width = image.shape[1]
    found = []
    for flip in (False, True):
        blob, scale, left, top = letterbox(image[:, ::-1] if flip else image)
        for box, score in decode(session.run(None, {name: blob})[0], scale, left, top):
            if flip:
                box = np.array([width - box[2], box[1], width - box[0], box[3]])
            found.append((flip, box, float(score)))
    plain = [(b, s) for f, b, s in found if not f]
    mirrored = [(b, s) for f, b, s in found if f]
    fused, used = [], set()
    for box, score in plain:
        match = max(range(len(mirrored)), key=lambda j: iou(box, mirrored[j][0]), default=None)
        if match is not None and match not in used and iou(box, mirrored[match][0]) >= 0.5:
            used.add(match)
            other, other_score = mirrored[match]
            fused.append(((box * score + other * other_score) / (score + other_score), (score + other_score) / 2))
        else:
            fused.append((box, score / 2))
    fused += [(b, s / 2) for j, (b, s) in enumerate(mirrored) if j not in used]
    return fused


def main():
    folder, model, out = sys.argv[1:4]
    session = ort.InferenceSession(model, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    print("providers :", session.get_providers(), flush=True)
    name = session.get_inputs()[0].name
    with open(out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["video", "frame", "x1", "y1", "x2", "y2", "score"])
        for video in sorted(p for p in os.listdir(folder) if p.endswith(".y4m")):
            start, count = time.time(), 0
            for frame, image in enumerate(y4m_frames(os.path.join(folder, video))):
                for (x1, y1, x2, y2), score in detect_with_flip(session, name, image):
                    writer.writerow([video[:-4], frame, round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1),
                                     round(float(score), 3)])
                count += 1
            print(f"{video} : {count} images en {time.time() - start:.0f} s", flush=True)
    print("DETECT_DONE", flush=True)


if __name__ == "__main__":
    main()
