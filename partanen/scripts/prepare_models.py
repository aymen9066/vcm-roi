# Fichier : partanen/scripts/prepare_models.py
# Variantes des modèles de tâche pour le run 2 (réduction de l'énergie de la tâche) :
#   - INT8 des trois modèles (NNCF, quantification après entraînement), calibrée sur 300 images des séquences SFU
#     FourPeople et BasketballDrive : jamais sur les vidéos Xiph de test ;
#   - head_s à entrée 320 (image entière) et 160 (recadrages autour des boîtes de l'émetteur), exporté depuis ses poids.
# Usage : python partanen/scripts/prepare_models.py   (ne refait que ce qui manque)
import os
import shutil
import sys
import tempfile

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vcm.paths import HEAD_S_WEIGHTS, INT8_DIR, PROJECT, TASK_MODELS, TASK_VARIANTS
from vcm.task import letterbox

CALIBRATION = [("FourPeople_1280x720_600f.yuv", 1280, 720), ("BasketballDrive_1920x1080_500f.yuv", 1920, 1080)]
PER_VIDEO = 150


def calibration_blobs():
    blobs = []
    for name, width, height in CALIBRATION:
        path = os.path.join(PROJECT, "data", "sfu", "videos", name)
        frame_bytes = width * height * 3 // 2
        count = os.path.getsize(path) // frame_bytes
        with open(path, "rb") as f:
            for index in np.linspace(0, count - 1, PER_VIDEO).astype(int):
                f.seek(int(index) * frame_bytes)
                yuv = np.frombuffer(f.read(frame_bytes), np.uint8).reshape(height * 3 // 2, width)
                blobs.append(letterbox(cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_I420))[0])
    return blobs


def int8_models():
    import nncf
    import openvino as ov
    os.makedirs(INT8_DIR, exist_ok=True)
    blobs = None
    for name, path in TASK_MODELS.items():
        target = TASK_VARIANTS[f"{name}_int8"]
        if os.path.exists(target):
            continue
        blobs = blobs or calibration_blobs()
        model = ov.Core().read_model(path)
        quantized = nncf.quantize(model, nncf.Dataset(blobs), preset=nncf.QuantizationPreset.MIXED,
                                  subset_size=len(blobs))
        ov.save_model(quantized, target)
        print("INT8", name, "->", target, flush=True)


def small_inputs():
    from ultralytics import YOLO
    for size in (320, 160):
        target = TASK_VARIANTS[f"head_s_{size}"]
        if os.path.exists(target):
            continue
        # Export depuis une copie : Ultralytics écrit l'ONNX à côté des poids, sous leur nom, ce qui écraserait
        # yolo-head-small.onnx (le modèle 640 de la nuit 1)
        with tempfile.TemporaryDirectory() as folder:
            weights = shutil.copy(HEAD_S_WEIGHTS, os.path.join(folder, "head_s.pt"))
            exported = YOLO(weights).export(format="onnx", imgsz=size, opset=12, simplify=True, dynamic=False,
                                            verbose=False)
            shutil.move(exported, target)
        print("head_s", size, "->", target, flush=True)


if __name__ == "__main__":
    small_inputs()
    int8_models()
