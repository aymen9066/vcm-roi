# Fichier : colab/3_vit_jetons_roi/vcm_vit_images.py
# Images du test ViT : décode les flux gardés sur Drive (copie locale /content/npz) et écrit seulement les deux jeux
# 3 canaux utiles, mêmes noms et étiquettes que vcm_qp_prep.py :
#   qp_data/B_uniform/{train,val}, qp_data/C_roi/{train,val}, qp_data/sweep/qp*/{B_uniform,C_roi}
# Usage : python vcm_vit_images.py [--workers 12]
import argparse
import glob
import os
import subprocess
import tempfile
from multiprocessing import Pool

import cv2
import numpy as np

NPZ, LOCAL = "/content/npz", "/content/qp_data"


def decode(stream, w, h):
    with tempfile.NamedTemporaryFile(suffix=".hevc") as f:
        f.write(stream.tobytes())
        f.flush()
        raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "hevc", "-i", f.name, "-f", "rawvideo",
                              "-pix_fmt", "yuv420p", "-"], capture_output=True, check=True).stdout
    size = w * h * 3 // 2
    return [np.frombuffer(raw[i:i + size], np.uint8).reshape(h * 3 // 2, w) for i in range(0, len(raw) - size + 1, size)]


def one(path):
    split = os.path.basename(os.path.dirname(path))
    d = np.load(path)
    w, h, stem, labels = int(d["width"]), int(d["height"]), os.path.basename(path)[:-4], d["heads"]
    frames = {"B_uniform": decode(d["uniform_stream"], w, h), "C_roi": decode(d["roi_stream"], w, h)}
    for arm, images in frames.items():
        folder = os.path.join(LOCAL, arm, split) if split != "test_sweep" else \
            os.path.join(LOCAL, "sweep", f"qp{int(d['qp'])}", arm)
        os.makedirs(os.path.join(folder, "images"), exist_ok=True)
        os.makedirs(os.path.join(folder, "labels"), exist_ok=True)
        for i, yuv in enumerate(images):
            lines = [f"0 {(x0 + x1) / 2 / w:.6f} {(y0 + y1) / 2 / h:.6f} {(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f}"
                     for _, x0, y0, x1, y1 in labels[labels[:, 0] == i] if x1 > x0 and y1 > y0]
            cv2.imwrite(os.path.join(folder, "images", f"{stem}_{i:02d}.png"), cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_I420))
            open(os.path.join(folder, "labels", f"{stem}_{i:02d}.txt"), "w").write("\n".join(lines))
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    paths = sorted(glob.glob(os.path.join(NPZ, "*", "*.npz")))
    with Pool(args.workers) as pool:
        for n, _ in enumerate(pool.imap_unordered(one, paths), 1):
            if n % 200 == 0 or n == len(paths):
                print(f"{n}/{len(paths)} flux décodés", flush=True)
