# Fichier : partanen/vcm/data.py
# Vidéos Xiph de la Fig. 4(c, d) de Partanen, à trois résolutions, et leurs boîtes de têtes.
#
# Même contenu à 360p, 720p (natif) et 1080p : la résolution est la seule chose qui change entre ces versions.
# Le 1080p est un agrandissement Lanczos, comme dans le papier (son suivi travaille en 1080p).
from dataclasses import dataclass
import csv
import os
import subprocess

import numpy as np

from .paths import CLIPS_DIR, HEADS_CSV, XIPH_DIR

VIDEOS = {"Johnny": "Johnny_1280x720_60", "KristenAndSara": "KristenAndSara_1280x720_60",
          "vidyo1": "vidyo1_720p_60fps", "vidyo3": "vidyo3_720p_60fps", "vidyo4": "vidyo4_720p_60fps"}
RESOLUTIONS = {"360p": (640, 360), "720p": (1280, 720), "1080p": (1920, 1080)}
SOURCE_WIDTH, SOURCE_FRAMES, FPS = 1280, 601, 60


@dataclass(frozen=True)
class Sequence:
    video: str
    resolution: str

    @property
    def name(self):
        return f"{self.video}_{self.resolution}"

    @property
    def width(self):
        return RESOLUTIONS[self.resolution][0]

    @property
    def height(self):
        return RESOLUTIONS[self.resolution][1]

    @property
    def fps(self):
        return FPS

    @property
    def scale(self):
        """Facteur depuis le 720p source, où sont les boîtes de référence."""
        return self.width / SOURCE_WIDTH

    @property
    def frame_bytes(self):
        return self.width * self.height * 3 // 2


def sequence(name):
    """"vidyo4_360p" -> Sequence("vidyo4", "360p")."""
    video, resolution = name.rsplit("_", 1)
    assert video in VIDEOS and resolution in RESOLUTIONS, name
    return Sequence(video, resolution)


def clip_path(seq, frames):
    return os.path.join(CLIPS_DIR, f"{seq.name}_{frames}f.yuv")


def prepare_clip(seq, frames):
    """Convertit les premières images du y4m en I420 brut à la résolution voulue (Lanczos), une seule fois."""
    path = clip_path(seq, frames)
    if os.path.exists(path) and os.path.getsize(path) == frames * seq.frame_bytes:
        return path
    os.makedirs(CLIPS_DIR, exist_ok=True)
    scale = [] if seq.resolution == "720p" else ["-vf", f"scale={seq.width}:{seq.height}:flags=lanczos"]
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", os.path.join(XIPH_DIR, f"{VIDEOS[seq.video]}.y4m"),
                    "-frames:v", str(frames), *scale, "-pix_fmt", "yuv420p", "-f", "rawvideo", path + ".part"], check=True)
    os.replace(path + ".part", path)
    return path


def read_clip(seq, frames):
    """Renvoie un tableau (images, hauteur * 3 / 2, largeur) : chaque image est un bloc I420."""
    raw = np.fromfile(prepare_clip(seq, frames), np.uint8)
    return raw.reshape(frames, seq.height * 3 // 2, seq.width)


def split_planes(frame, width, height):
    """Vues (y, u, v) sur une image I420, sans copie."""
    flat = frame.ravel()
    luma, chroma = width * height, width * height // 4
    return (flat[:luma].reshape(height, width),
            flat[luma:luma + chroma].reshape(height // 2, width // 2),
            flat[luma + chroma:].reshape(height // 2, width // 2))


def load_labels(seq, frames):
    """Têtes de chaque image : tableau (n, 5) [x0, y0, x1, y1, classe 0] en pixels de cette résolution.
    Source : partanen/clean_heads.py (détecteur de têtes medium avec image miroir, vraies personnes seulement)."""
    labels = [[] for _ in range(frames)]
    with open(HEADS_CSV, newline="") as f:
        for row in csv.DictReader(f):
            frame = int(row["frame"])
            if row["video"] == VIDEOS[seq.video] and frame < frames:
                labels[frame].append([float(row[k]) * seq.scale for k in ("x1", "y1", "x2", "y2")] + [0])
    return [np.array(rows, dtype=np.float32).reshape(-1, 5) for rows in labels]
