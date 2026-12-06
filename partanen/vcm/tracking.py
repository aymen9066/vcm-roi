# Fichier : partanen/vcm/tracking.py
# RoI de Partanen : détecteur de têtes toutes les `interval` images, et entre deux détections, les boîtes suivent les
# vecteurs de mouvement que Kvazaar calcule de toute façon pour encoder. Réseau et poids : partanen/tracker.py.
#
# Décalage d'une image, comme dans le papier : la carte de QP de l'image t utilise les boîtes estimées pour t-1, car les
# vecteurs de t n'existent qu'après l'encodage de t. Sur une image de détection, la détection sert directement.
#
# Le réseau a appris sur des vecteurs 1080p (en pixels 1080p). À une autre résolution, les vecteurs sont ramenés en
# pixels 1080p avant le réseau, et ses sorties ramenées à la résolution de la vidéo (la première version du code ne le faisait pas).
import sys

import numpy as np
import torch

from .paths import PARTANEN, TRACKER_WEIGHTS

sys.path.insert(0, PARTANEN)
from tracker import FRAME_H, INPUT_H, INPUT_W, TrackerNet, motion_channels  # noqa: E402

BLOCK = 8  # un vecteur par bloc de 8x8 (patch kvazaar_mv_dump.patch)


def read_motion(stream, width, height):
    """Lit l'enregistrement d'une image dans le flux du patch : (n, largeur, hauteur) puis (type, x, y) par bloc."""
    header = np.frombuffer(stream.read(12), np.int32)
    columns, rows = int(header[1]), int(header[2])
    assert (columns, rows) == (width // BLOCK, height // BLOCK), header
    return np.frombuffer(stream.read(columns * rows * 12), np.int32).reshape(rows, columns, 3)


class BoxTracker:
    """Déplace des boîtes [x0, y0, x1, y1] avec les vecteurs d'une image. `step` : "proposed" (réseau) ou "mean"."""

    def __init__(self, width, height, step="proposed", seed=0, weights="authors"):
        self.width, self.height, self.step = width, height, step
        self.to_1080p = FRAME_H / height
        if step == "proposed":
            self.net = TrackerNet()
            self.net.load_state_dict(torch.load(TRACKER_WEIGHTS[weights].format(seed), weights_only=True))
            self.net.eval()

    def _blocks(self, box):
        """Blocs qui touchent la boîte, même en partie : (ligne0, ligne1, colonne0, colonne1)."""
        x0, y0, x1, y1 = box
        col0, col1 = int(max(x0, 0) // BLOCK), int(np.ceil(min(x1, self.width) / BLOCK))
        row0, row1 = int(max(y0, 0) // BLOCK), int(np.ceil(min(y1, self.height) / BLOCK))
        return row0, max(row1, row0 + 1), col0, max(col1, col0 + 1)

    def _deltas(self, channels, boxes):
        """Variations [dx, dw, dy, dh] de toutes les boîtes, en pixels 1080p, dans l'ordre de sortie du réseau.
        Les canaux sont calculés une fois pour l'image ; le réseau traite toutes les boîtes en un seul lot."""
        crops = []
        for box in boxes:
            row0, row1, col0, col1 = self._blocks(box)
            crop = channels[:, row0:row1, col0:col1]
            if self.step == "mean":
                crops.append([crop[0].mean(), 0.0, crop[1].mean(), 0.0])
            else:  # plus proche voisin, mêmes indices que nn.functional.interpolate(mode="nearest") à l'entraînement
                rows = (np.arange(INPUT_H) * crop.shape[1] / INPUT_H).astype(int)
                cols = (np.arange(INPUT_W) * crop.shape[2] / INPUT_W).astype(int)
                crops.append(crop[:, rows][:, :, cols])
        if self.step == "mean":
            return np.array(crops, dtype=np.float32)
        with torch.inference_mode():
            return self.net(torch.from_numpy(np.stack(crops))).numpy()

    def __call__(self, motion, boxes):
        if not len(boxes):
            return boxes
        channels = motion_channels(motion)
        channels[:2] *= self.to_1080p
        # Un seul fil : sur un réseau de 0,46 M FLOPs, plusieurs fils coûtent plus de temps CPU qu'ils n'en gagnent.
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            deltas = self._deltas(channels, boxes) / self.to_1080p
        finally:
            torch.set_num_threads(threads)
        dx, dw, dy, dh = deltas.T
        w = np.clip(boxes[:, 2] - boxes[:, 0] + dw, BLOCK, self.width)
        h = np.clip(boxes[:, 3] - boxes[:, 1] + dh, BLOCK, self.height)
        cx = np.clip((boxes[:, 0] + boxes[:, 2]) / 2 + dx, w / 2, self.width - w / 2)
        cy = np.clip((boxes[:, 1] + boxes[:, 3]) / 2 + dy, h / 2, self.height - h / 2)
        return np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1).astype(np.float32)


class TrackedBoxes:
    """État du suivi au fil des images : boxes_for(t) avant l'encodage de t, update(t, vecteurs de t) après."""

    def __init__(self, detect, tracker, interval):
        self.detect, self.tracker, self.interval = detect, tracker, interval
        self.state = None

    def boxes_for(self, index, frame):
        if index % self.interval == 0:
            self.state = self.detect(frame)
        return self.state

    def update(self, index, motion):
        """Après l'encodage de l'image `index`. Rien sur une image de détection (la boîte y est déjà juste, comme
        dans le papier) ni juste avant la suivante (elle sera remplacée)."""
        if index % self.interval != 0 and (index + 1) % self.interval != 0 and len(self.state):
            self.state = self.tracker(motion, self.state)
