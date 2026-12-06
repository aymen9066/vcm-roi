# Fichier : partanen/vcm/roi.py
# Sources de RoI. Chaque source renvoie, pour chaque image, un tableau (n, 4) [x0, y0, x1, y1] en pixels.
import os

import cv2
import numpy as np

from .paths import ROI_MODEL
from .task import Detector

NO_BOXES = np.empty((0, 4), dtype=np.float32)
ROI_CONFIDENCE = 0.25


class NoRoi:
    """Uniforme : aucune RoI, aucun coût."""

    def boxes_for_clip(self, clip, seq, labels):
        return [NO_BOXES] * len(clip)


class OracleRoi:
    """Têtes de référence : borne haute seulement, inutilisable en conditions réelles."""

    def boxes_for_clip(self, clip, seq, labels):
        return [frame_labels[:, :4] for frame_labels in labels]


class PeriodicDetectorRoi:
    """Détecteur de têtes YOLOv8n toutes les `interval` images ; entre deux détections, les boîtes restent en place."""

    _detector = None  # chargé une fois, partagé entre les expériences

    def __init__(self, interval=1, confidence=ROI_CONFIDENCE):
        self.interval, self.confidence = interval, confidence
        # Chargé et préchauffé ici, hors mesure : le coût d'une RoI ne doit pas inclure le chargement du modèle
        if PeriodicDetectorRoi._detector is None:
            PeriodicDetectorRoi._detector = Detector(ROI_MODEL)
            PeriodicDetectorRoi._detector(np.zeros((360, 640, 3), dtype=np.uint8), confidence)

    def detect(self, frame):
        return self._detector(cv2.cvtColor(frame, cv2.COLOR_YUV2BGR_I420), self.confidence)[:, :4]

    def boxes_for_clip(self, clip, seq, labels):
        boxes, current = [], NO_BOXES
        for index, frame in enumerate(clip):
            if index % self.interval == 0:
                current = self.detect(frame)
            boxes.append(current)
        return boxes


class TrackedDetectorRoi(PeriodicDetectorRoi):
    """Partanen : détections toutes les `interval` images, et entre deux, les boîtes suivent les vecteurs de Kvazaar.

    Les boîtes dépendent des vecteurs, donc de l'encodage. prepare() fait d'abord l'encodage en boucle fermée, hors
    mesure, et garde les vecteurs. Ensuite boxes_for_clip() refait exactement le même calcul (détections et suivi) pour
    mesurer E_roi seul, et l'encodage mesuré lit les mêmes cartes de QP : le flux est identique octet pour octet."""

    def __init__(self, interval=8, confidence=ROI_CONFIDENCE, step="proposed", seed=0, weights="authors"):
        super().__init__(interval, confidence)
        self.step, self.seed, self.weights = step, seed, weights
        self.motions = self.reference = None

    def _tracked(self, seq):
        from .tracking import BoxTracker, TrackedBoxes
        return TrackedBoxes(self.detect, BoxTracker(seq.width, seq.height, self.step, self.seed, self.weights), self.interval)

    def prepare(self, clip, seq, qp, allocator, folder):
        from .encoder import encode_closed_loop
        make_map = lambda frame, boxes: allocator.apply(frame, boxes, seq.width, seq.height)[1]
        self.reference, self.motions = encode_closed_loop(clip, seq, qp, os.path.join(folder, "loop.bin"),
                                                          self._tracked(seq), make_map)

    def boxes_for_clip(self, clip, seq, labels):
        tracked, boxes = self._tracked(seq), []
        for index, frame in enumerate(clip):
            boxes.append(tracked.boxes_for(index, frame))
            tracked.update(index, self.motions[index])
        return boxes


ROI_SOURCES = {"none": NoRoi, "oracle": OracleRoi, "detector": PeriodicDetectorRoi, "tracked": TrackedDetectorRoi}


def make_roi_source(config):
    options = dict(config)
    return ROI_SOURCES[options.pop("type")](**options)
