# Fichier : partanen/vcm/task.py
# Détecteurs de têtes (ONNX lu par OpenVINO) et mAP.
#
# Le même moteur sert aux RoI (émetteur) et aux modèles de tâche (serveur) : leurs coûts se comparent directement.
# Dans une première version, YOLOv8n tournait en OpenVINO pour les RoI et en PyTorch pour la tâche, ce qui faussait la comparaison.
import contextlib
import io

import cv2
import numpy as np

EVAL_CONFIDENCE = 0.001  # seuil standard pour un mAP COCO
SIZE = 640  # les ONNX ont une entrée fixe 640x640 : le coût par image ne dépend pas de la résolution de la vidéo
NMS_IOU = 0.5
MAX_CANDIDATES, MAX_DETECTIONS = 3000, 300  # comme Ultralytics


# Cartes de caractéristiques qui entrent dans la tête de détection (YOLOv8 : P3, P4, P5 aux pas 8, 16, 32).
# Mêmes noms dans les trois ONNX (nano, small, medium), tous exportés par Ultralytics.
FEATURE_LAYERS = {"p3": "/model.15/cv2/act/Mul_output_0", "p4": "/model.18/cv2/act/Mul_output_0",
                  "p5": "/model.21/cv2/act/Mul_output_0"}


class Detector:
    """Image BGR -> tableau (n, 6) [x0, y0, x1, y1, score, classe 0], en pixels de l'image.
    features=True compile aussi une copie qui sort P3, P4 et P5 avec les boîtes (passe de précision seulement :
    la passe d'énergie garde le modèle d'origine)."""

    def __init__(self, path, features=False, size=SIZE):
        import openvino as ov
        core, config = ov.Core(), {"PERFORMANCE_HINT": "LATENCY"}
        self.size = size  # côté de l'entrée du réseau (640, ou 320 et 160 pour les modèles réduits)
        self.request = core.compile_model(path, "CPU", config).create_infer_request()
        self.feature_model = None
        if features:
            model = core.read_model(path)
            model.add_outputs(list(FEATURE_LAYERS.values()))
            self.feature_model = core.compile_model(model, "CPU", config)
            self.feature_request = self.feature_model.create_infer_request()

    def __call__(self, bgr, confidence):
        blob, scale, left, top = letterbox(bgr, self.size)
        output = self.request.infer({0: blob})[0]
        return decode(output, scale, left, top, confidence, bgr.shape[1], bgr.shape[0])

    def with_features(self, bgr, confidence):
        """Boîtes, cartes {p3, p4, p5} (C, H, W) en float16, et (scale, left, top) du letterbox. Une seule inférence."""
        blob, scale, left, top = letterbox(bgr, self.size)
        result = self.feature_request.infer({0: blob})
        boxes = decode(result[self.feature_model.output(0)], scale, left, top, confidence, bgr.shape[1], bgr.shape[0])
        maps = {level: result[self.feature_model.output(name)][0].astype(np.float16)
                for level, name in FEATURE_LAYERS.items()}
        return boxes, maps, (scale, left, top)


def letterbox(image, size=SIZE):
    """Redimensionne en gardant les proportions et complète en gris jusqu'au carré size x size, comme Ultralytics."""
    height, width = image.shape[:2]
    scale = size / max(height, width)
    resized = cv2.resize(image, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_LINEAR)
    top, left = (size - resized.shape[0]) // 2, (size - resized.shape[1]) // 2
    canvas = np.full((size, size, 3), 114, np.uint8)
    canvas[top:top + resized.shape[0], left:left + resized.shape[1]] = resized
    return canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255, scale, left, top


def decode(output, scale, left, top, confidence, width, height):
    """Sortie YOLOv8 (1, 5, 8400) d'une seule classe -> boîtes après NMS."""
    pred = output[0].T
    scores = pred[:, 4]
    keep = np.flatnonzero(scores >= confidence)
    keep = keep[np.argsort(-scores[keep])[:MAX_CANDIDATES]]
    if not len(keep):
        return np.empty((0, 6), dtype=np.float32)
    cx, cy, w, h = pred[keep, :4].T
    boxes = np.stack([cx - w / 2 - left, cy - h / 2 - top, cx + w / 2 - left, cy + h / 2 - top], axis=1) / scale
    boxes = boxes.clip(0, [width, height, width, height])
    chosen = cv2.dnn.NMSBoxes(np.column_stack([boxes[:, :2], boxes[:, 2:] - boxes[:, :2]]).tolist(),
                              scores[keep].tolist(), confidence, NMS_IOU)
    chosen = np.array(chosen, dtype=int).flatten()[:MAX_DETECTIONS]
    out = np.zeros((len(chosen), 6), dtype=np.float32)
    out[:, :4], out[:, 4] = boxes[chosen], scores[keep][chosen]
    return out


def mean_average_precision(labels, predictions, width, height):
    """mAP COCO en % : renvoie (mAP@[.5:.95], mAP@.5). labels : (n, >=4) par image ; predictions : (n, 6) par image.
    Une seule classe (tête). Les étiquettes peuvent être les sorties d'un autre détecteur (mesure machine à machine)."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    images = [dict(id=i, width=width, height=height) for i in range(len(labels))]
    annotations = []
    for i, frame_labels in enumerate(labels):
        for x0, y0, x1, y1 in frame_labels[:, :4]:
            annotations.append(dict(id=len(annotations) + 1, image_id=i, category_id=1, iscrowd=0,
                                    bbox=[float(x0), float(y0), float(x1 - x0), float(y1 - y0)],
                                    area=float((x1 - x0) * (y1 - y0))))
    detections = [dict(image_id=i, category_id=1, score=float(score), bbox=[float(x0), float(y0), float(x1 - x0), float(y1 - y0)])
                  for i, frame_preds in enumerate(predictions) for x0, y0, x1, y1, score, _ in frame_preds]
    if not detections or not annotations:
        return 0.0, 0.0
    with contextlib.redirect_stdout(io.StringIO()):  # pycocotools écrit beaucoup sur la sortie standard
        truth = COCO()
        truth.dataset = dict(images=images, annotations=annotations, categories=[dict(id=1)])
        truth.createIndex()
        evaluation = COCOeval(truth, truth.loadRes(detections), "bbox")
        evaluation.evaluate()
        evaluation.accumulate()
        evaluation.summarize()
    return float(evaluation.stats[0] * 100), float(evaluation.stats[1] * 100)
