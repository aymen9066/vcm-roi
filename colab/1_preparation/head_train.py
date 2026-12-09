# Fichier : colab/1_preparation/head_train.py
# Troisième modèle de tâche : détecteur de têtes YOLOv8s entraîné sur SCUT-HEAD A+B, pour se placer entre les modèles
# nano et medium d'Abcfsa (dont la recette n'est pas publiée : la nôtre est celle d'Ultralytics par défaut).
# Découpage officiel du jeu : entraînement 1500 + 1905 images, test 500 + 500 images (servant de validation).
# Les vidéos Xiph de l'expérience ne sont jamais utilisées ici.
# Usage : python head_train.py {data|train|export|val|all} --out /content/drive/MyDrive/partanen_extras/head_s
import argparse
import csv
import glob
import os
import shutil
import subprocess
import xml.etree.ElementTree as ET
import zipfile

WORK = "/content/px/scut"
PARTS = {"A": "1yaOF9os5wPVNNG4GVzNyULLVe74vdrBE", "B": "1LZ_KlTPStDEcqycfqUkDkqQ-aNMMC3cl"}  # liens Google Drive du README
HF = "https://huggingface.co/trysem/YOLOv8_head_detector/resolve/main"
EPOCHS, IMGSZ, BATCH, SEED = 100, 640, 32, 0


def fetch_part(part, file_id):
    """Télécharge et décompresse une partie ; renvoie le dossier VOC (celui qui contient Annotations/)."""
    folder = os.path.join(WORK, "raw", part)
    found = glob.glob(os.path.join(folder, "**", "Annotations"), recursive=True)
    if found:
        return os.path.dirname(found[0])
    os.makedirs(folder, exist_ok=True)
    archive = os.path.join(folder, "archive")
    subprocess.run(["gdown", "--fuzzy", f"https://drive.google.com/uc?id={file_id}", "-O", archive], check=True)
    if zipfile.is_zipfile(archive):
        zipfile.ZipFile(archive).extractall(folder)
    else:
        subprocess.run(["tar", "-xf", archive, "-C", folder], check=True)
    os.remove(archive)
    return os.path.dirname(glob.glob(os.path.join(folder, "**", "Annotations"), recursive=True)[0])


def voc_to_yolo(xml_path):
    root = ET.parse(xml_path).getroot()
    width, height = float(root.find("size/width").text), float(root.find("size/height").text)
    lines = []
    for obj in root.iter("object"):
        box = obj.find("bndbox")
        x0, y0, x1, y1 = (float(box.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax"))
        x0, x1 = max(0.0, x0), min(width, x1)
        y0, y1 = max(0.0, y0), min(height, y1)
        if x1 > x0 and y1 > y0:
            lines.append(f"0 {(x0 + x1) / 2 / width:.6f} {(y0 + y1) / 2 / height:.6f} "
                         f"{(x1 - x0) / width:.6f} {(y1 - y0) / height:.6f}")
    return lines


def data():
    """Jeu au format YOLO : images/{train,val}, labels/{train,val}, et scut.yaml."""
    counts = {}
    for part, file_id in PARTS.items():
        voc = fetch_part(part, file_id)
        for split, listing in (("train", "trainval.txt"), ("val", "test.txt")):
            names = open(os.path.join(voc, "ImageSets", "Main", listing)).read().split()
            os.makedirs(os.path.join(WORK, "images", split), exist_ok=True)
            os.makedirs(os.path.join(WORK, "labels", split), exist_ok=True)
            for name in names:
                image = os.path.join(voc, "JPEGImages", name + ".jpg")
                shutil.copy(image, os.path.join(WORK, "images", split, f"{part}_{name}.jpg"))
                with open(os.path.join(WORK, "labels", split, f"{part}_{name}.txt"), "w") as f:
                    f.write("\n".join(voc_to_yolo(os.path.join(voc, "Annotations", name + ".xml"))))
            counts[(part, split)] = len(names)
    with open(os.path.join(WORK, "scut.yaml"), "w") as f:
        f.write(f"path: {WORK}\ntrain: images/train\nval: images/val\nnames:\n  0: head\n")
    print("images :", counts)


def train(out):
    from ultralytics import YOLO
    last = os.path.join(out, "train", "weights", "last.pt")
    if os.path.exists(last):  # reprise après une déconnexion
        YOLO(last).train(resume=True)
        return
    YOLO("yolov8s.pt").train(data=os.path.join(WORK, "scut.yaml"), epochs=EPOCHS, imgsz=IMGSZ, batch=BATCH,
                             seed=SEED, deterministic=True, workers=8, project=out, name="train", exist_ok=True)


def export(out):
    """ONNX à entrée fixe 1×3×640×640, sortie 1×5×8400 : même format que les modèles nano et medium."""
    from ultralytics import YOLO
    path = YOLO(os.path.join(out, "train", "weights", "best.pt")).export(format="onnx", imgsz=IMGSZ, opset=12,
                                                                        simplify=True, dynamic=False)
    shutil.copy(path, os.path.join(out, "yolo-head-small.onnx"))


def val(out):
    """Les trois modèles sur le test SCUT-HEAD, même code d'évaluation : place le s entre le n et le m."""
    from ultralytics import YOLO
    models = {"head_s": os.path.join(out, "yolo-head-small.onnx")}
    for size in ("nano", "medium"):
        path = os.path.join(WORK, f"yolo-head-{size}.onnx")
        if not os.path.exists(path):
            subprocess.run(["wget", "-q", "-O", path, f"{HF}/yolo-head-{size}.onnx"], check=True)
        models[f"head_{size[0]}"] = path
    rows = []
    for name, path in models.items():
        metrics = YOLO(path, task="detect").val(data=os.path.join(WORK, "scut.yaml"), imgsz=IMGSZ, batch=1,
                                                 project=os.path.join(out, "val"), name=name, exist_ok=True)
        rows.append(dict(model=name, map50_95=metrics.box.map, map50=metrics.box.map50,
                         precision=metrics.box.mp, recall=metrics.box.mr, ms_per_image_gpu=metrics.speed["inference"]))
        print(rows[-1], flush=True)
    with open(os.path.join(out, "scut_test_metrics.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["data", "train", "export", "val", "all"])
    parser.add_argument("--out", default="/content/drive/MyDrive/partanen_extras/head_s")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    steps = ["data", "train", "export", "val"] if args.step == "all" else [args.step]
    for step in steps:
        if step == "data":
            data()
        else:
            globals()[step](args.out)


if __name__ == "__main__":
    main()
