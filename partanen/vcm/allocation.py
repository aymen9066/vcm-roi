# Fichier : partanen/vcm/allocation.py
# Allocation spatiale de la qualité : qualité normale dans les RoI, qualité basse dans le fond.
#
# - QpMap : on demande à Kvazaar un QP plus élevé dans le fond. Aucun pixel n'est modifié, donc presque aucun calcul.
# - Gaussian : on floute le fond avant l'encodage (préfiltre de la preuve de concept), pour comparer.
#
# Kvazaar n'applique la carte qu'une fois par LCU de 64x64, en lisant la case de la carte qui tombe sur le coin haut
# gauche du LCU (rate_control.c, kvz_set_lcu_lambda_and_qp ; vérifié par encodage). La carte est donc construite
# directement par LCU : un LCU garde la qualité normale dès qu'il touche une boîte élargie de la marge.
# (une première version faisait une carte par cases de 16 px : seule la case du coin comptait, d'où des RoI décalées.)
import cv2
import numpy as np

from .data import split_planes

LCU = 64
REFERENCE_HEIGHT = 720  # la marge est donnée en pixels du 720p et suit la résolution


def _margin(margin, height):
    return margin * height / REFERENCE_HEIGHT


def protected_mask(boxes, margin, width, height, block=1):
    """Grille (hauteur / block, largeur / block) : vrai là où une boîte élargie de la marge touche la case."""
    grid_w, grid_h = -(-width // block), -(-height // block)
    mask = np.zeros((grid_h, grid_w), dtype=bool)
    m = _margin(margin, height)
    for x0, y0, x1, y1 in boxes:
        c0, r0 = int(max(0, x0 - m) // block), int(max(0, y0 - m) // block)
        c1, r1 = int(np.ceil(min(width, x1 + m) / block)), int(np.ceil(min(height, y1 + m) / block))
        mask[r0:max(r1, r0 + 1), c0:max(c1, c0 + 1)] = True
    return mask


class QpMap:
    """Carte de delta QP par LCU pour Kvazaar : fond à +background_delta, RoI à 0."""

    def __init__(self, background_delta=12, margin=32):
        self.delta, self.margin = background_delta, margin

    def apply(self, frame, boxes, width, height):
        roi = protected_mask(boxes, self.margin, width, height, LCU)
        return frame, np.where(roi, 0, self.delta).astype(np.int8)

    def protected_share(self, boxes, width, height):
        """Part de l'image réellement encodée en qualité normale (LCU entiers)."""
        mask = protected_mask(boxes, self.margin, width, height, LCU)
        pixels = np.repeat(np.repeat(mask, LCU, 0), LCU, 1)[:height, :width]
        return float(pixels.mean())


class Gaussian:
    """Préfiltre de la preuve de concept : fond flouté (noyau 31x31, sigma 8 en 720p), RoI recollées nettes."""

    def __init__(self, margin=32):
        self.margin = margin

    def apply(self, frame, boxes, width, height):
        out = np.empty_like(frame)
        mask = protected_mask(boxes, self.margin, width, height)
        factor = height / REFERENCE_HEIGHT
        for source, target, step in zip(split_planes(frame, width, height), split_planes(out, width, height), (1, 2, 2)):
            plane_mask = mask[::step, ::step]
            size = max(3, int(31 * factor / step) | 1)
            blurred = cv2.GaussianBlur(source, (size, size), 8 * factor / step)
            target[:] = np.where(plane_mask, source, blurred)
        return out, None

    def protected_share(self, boxes, width, height):
        return float(protected_mask(boxes, self.margin, width, height).mean())


class Nothing:
    """Uniforme : image et encodeur inchangés."""

    def apply(self, frame, boxes, width, height):
        return frame, None

    def protected_share(self, boxes, width, height):
        return 1.0


ALLOCATORS = {"none": Nothing, "gaussian": Gaussian, "qp_map": QpMap}


def make_allocator(config):
    options = dict(config)
    return ALLOCATORS[options.pop("type")](**options)
