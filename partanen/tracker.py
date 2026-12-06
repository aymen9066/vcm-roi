# Fichier : partanen/tracker.py
# Suivi de RoI par vecteurs de mouvement (Partanen et al., EUSIPCO 2024) : données, réseau, suiveurs, métriques.
import os

import numpy as np
import torch
from torch import nn

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "head_tracking")
BLOCK = 8  # un vecteur par bloc de 8x8 pixels (readme du jeu de données ; le papier dit 16x16)
GRID_W, GRID_H = 240, 135
FRAME_W, FRAME_H = 1920, 1080
INTRA = 1  # le readme dit l'inverse, mais l'image 0 est entièrement de type 1 et les blocs de type 2 ont des vecteurs
INPUT_H, INPUT_W = 24, 19  # entrée 3x24x19 du papier, lue dans l'ordre PyTorch (C, H, L)
TRAIN = [f"a{i}" for i in range(1, 48)]
TEST = [f"a{i}" for i in range(48, 86)]
INTERVALS = [32, 64, 96, 128, 160, 192, 224, 256]  # axe de la figure 4 du papier
MV_RECORD = np.dtype([("n", "<i4"), ("w", "<i4"), ("h", "<i4"), ("mv", "<i4", (GRID_H, GRID_W, 3))])


# --- Données ---

def load_motion(seq, root=ROOT):
    """Fichier .mv projeté en mémoire : (image, ligne, colonne) -> (type, x, y) en quarts de pixel."""
    return np.memmap(os.path.join(root, "motion", f"{seq}.mv"), MV_RECORD, "r")["mv"]


def motion_channels(raw):
    """Trois canaux du papier : x et y en pixels, drapeau intra. Les blocs intra ont un vecteur nul."""
    intra = raw[..., 0] == INTRA
    x = raw[..., 1] * -0.25
    y = raw[..., 2] * -0.25
    x = np.where(intra, 0.0, x)
    y = np.where(intra, 0.0, y)
    return np.stack([x, y, intra.astype(np.float64)]).astype(np.float32)


def load_boxes(seq, root=ROOT):
    """Une boîte [gauche, haut, droite, bas] par image. Si une image en a plusieurs, on garde la première."""
    rows = np.loadtxt(os.path.join(root, "detections", f"{seq}.txt"), delimiter=",", ndmin=2)
    frames, first = np.unique(rows[:, 0].astype(int), return_index=True)
    assert (frames == np.arange(len(frames))).all(), seq
    return rows[first, 1:5].astype(np.float32)


# --- Boîtes et métriques ---

def to_center(box):
    """[gauche, haut, droite, bas] -> [cx, cy, largeur, hauteur]."""
    x0, y0, x1, y1 = box
    return np.array([(x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0], dtype=np.float32)


def to_corners(state):
    cx, cy, w, h = state
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dtype=np.float32)


def box_iou(a, b):
    """IoU entre deux tableaux de boîtes (..., 4)."""
    w = np.minimum(a[..., 2], b[..., 2]) - np.maximum(a[..., 0], b[..., 0])
    h = np.minimum(a[..., 3], b[..., 3]) - np.maximum(a[..., 1], b[..., 1])
    inter = w.clip(0) * h.clip(0)
    union = (a[..., 2] - a[..., 0]) * (a[..., 3] - a[..., 1]) + (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1]) - inter
    return inter / union.clip(1e-6)


def center_error(a, b):
    """Distance en pixels entre les centres de deux tableaux de boîtes."""
    dx = (a[..., 0] + a[..., 2] - b[..., 0] - b[..., 2]) / 2
    dy = (a[..., 1] + a[..., 3] - b[..., 1] - b[..., 3]) / 2
    return np.hypot(dx, dy)


def clamp_state(state):
    """Garde la boîte dans l'image, avec une taille d'au moins un bloc."""
    w = np.clip(state[2], BLOCK, FRAME_W)
    h = np.clip(state[3], BLOCK, FRAME_H)
    return np.array([np.clip(state[0], w / 2, FRAME_W - w / 2), np.clip(state[1], h / 2, FRAME_H - h / 2), w, h],
                    dtype=np.float32)


def block_range(state):
    """Blocs qui chevauchent la RoI, même partiellement : (ligne0, ligne1, colonne0, colonne1)."""
    x0, y0, x1, y1 = to_corners(state)
    col0, col1 = int(max(x0, 0) // BLOCK), int(np.ceil(min(x1, FRAME_W) / BLOCK))
    row0, row1 = int(max(y0, 0) // BLOCK), int(np.ceil(min(y1, FRAME_H) / BLOCK))
    return row0, max(row1, row0 + 1), col0, max(col1, col0 + 1)


# --- Réseau ---

class TrackerNet(nn.Module):
    """3x24x19 -> 8x22x17 -> 8x18x13 -> 4 sorties (les noyaux 3 et 5 se déduisent des tailles du papier)."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 8, 3)
        self.conv2 = nn.Conv2d(8, 8, 5)
        self.fc = nn.Linear(8 * 18 * 13, 4)

    def forward(self, x):
        x = torch.relu(self.conv1(x))
        x = torch.relu(self.conv2(x))
        return self.fc(x.flatten(1))


def count_macs():
    """Multiplications par passe : à comparer aux 0,47 M FLOPs du papier."""
    return 3 * 8 * 3 * 3 * 22 * 17 + 8 * 8 * 5 * 5 * 18 * 13 + 8 * 18 * 13 * 4


def crop_input(raw, state):
    """Vecteurs de la RoI, redimensionnés en 3x24x19 (couche de redimensionnement du papier)."""
    row0, row1, col0, col1 = block_range(state)
    crop = torch.from_numpy(motion_channels(np.asarray(raw[row0:row1, col0:col1]))).unsqueeze(0)
    return nn.functional.interpolate(crop, (INPUT_H, INPUT_W), mode="nearest")


def targets_between(previous, current):
    """Vérité terrain : variation entre deux images de [cx, cy, largeur, hauteur], dans l'ordre du papier."""
    a, b = to_center(previous), to_center(current)
    return np.array([b[0] - a[0], b[2] - a[2], b[1] - a[1], b[3] - a[3]], dtype=np.float32)


def build_samples(sequences, root=ROOT):
    """Une entrée par transition t-1 -> t. La RoI de sélection est la détection de t-1."""
    inputs, targets = [], []
    for seq in sequences:
        motion, boxes = load_motion(seq, root), load_boxes(seq, root)
        for t in range(1, len(boxes)):
            inputs.append(crop_input(motion[t], to_center(boxes[t - 1]))[0])
            targets.append(targets_between(boxes[t - 1], boxes[t]))
    return torch.stack(inputs), torch.from_numpy(np.stack(targets))


# --- Suiveurs : chacun renvoie la variation [dx, dw, dy, dh] pour une image ---

def step_none(raw, state):
    """Sans suivi : la boîte reste fixe jusqu'à la détection suivante."""
    return np.zeros(4, dtype=np.float32)


def step_mean(raw, state, partial_weight=1.0):
    """Moyenne des vecteurs de la RoI (Sutter). partial_weight pondère les blocs à cheval sur le bord."""
    row0, row1, col0, col1 = block_range(state)
    weights = np.full((row1 - row0, col1 - col0), partial_weight, dtype=np.float32)
    x0, y0, x1, y1 = to_corners(state)
    inner_x = (col0 * BLOCK >= x0, (col1 - 1) * BLOCK + BLOCK <= x1)
    inner_y = (row0 * BLOCK >= y0, (row1 - 1) * BLOCK + BLOCK <= y1)
    r0, r1 = row0 + (not inner_y[0]), row1 - (not inner_y[1])
    c0, c1 = col0 + (not inner_x[0]), col1 - (not inner_x[1])
    weights[r0 - row0:max(r1 - row0, 0), c0 - col0:max(c1 - col0, 0)] = 1.0
    total = weights.sum()
    channels = motion_channels(np.asarray(raw[row0:row1, col0:col1]))
    dx = (channels[0] * weights).sum() / total
    dy = (channels[1] * weights).sum() / total
    return np.array([dx, 0.0, dy, 0.0], dtype=np.float32)


class StepNet:
    """Applique le réseau entraîné à une RoI."""

    def __init__(self, net):
        self.net = net.eval()

    @torch.inference_mode()
    def __call__(self, raw, state):
        return self.net(crop_input(raw, state))[0].numpy()


def track(motion, boxes, step, interval):
    """Détection toutes les `interval` images, suivi entre deux. Renvoie les boîtes estimées."""
    out = np.empty_like(boxes)
    state = None
    for t in range(len(boxes)):
        if t % interval == 0:
            state = to_center(boxes[t])
        else:
            dx, dw, dy, dh = step(motion[t], state)
            state = clamp_state(state + np.array([dx, dy, dw, dh], dtype=np.float32))
        out[t] = to_corners(state)
    return out


def evaluate(sequences, step, intervals=INTERVALS, root=ROOT):
    """IoU et erreur de centre moyennes par vidéo, puis sur les vidéos, contre les détections image par image."""
    rows = []
    for seq in sequences:
        motion, boxes = load_motion(seq, root), load_boxes(seq, root)
        for interval in intervals:
            estimate = track(motion, boxes, step, interval)
            rows.append(dict(seq=seq, interval=interval, frames=len(boxes),
                             iou=float(box_iou(estimate, boxes).mean()),
                             center_error=float(center_error(estimate, boxes).mean())))
    return rows
