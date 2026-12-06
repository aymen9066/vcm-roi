# Fichier : partanen/vcm/receiver.py
# Suivi côté récepteur : le modèle de tâche ne tourne qu'une image sur K (images clés), et entre deux, ses détections
# suivent les vecteurs de mouvement du flux reçu, avec le même suiveur que l'émetteur (Partanen).
#
# Vecteurs : ceux que Kvazaar a écrits pour CE flux (patch kvazaar_mv_dump.patch). Un décodeur HEVC reconstruit
# exactement les mêmes en lisant le flux ; FFmpeg ne les exporte pas pour le HEVC (export_mvs : H.264 et MPEG
# seulement), d'où le fichier de l'encodeur comme substitut. Leur extraction est comptée nulle : le décodeur les calcule
# de toute façon (hypothèse écrite dans le rapport).
#
# Pas de décalage d'une image ici : le récepteur a les vecteurs de l'image t quand il la décode, donc
# boîtes(t) = suiveur(vecteurs(t), boîtes(t-1)), exactement la transition apprise par le réseau.
import numpy as np

from .tracking import BoxTracker, read_motion

TRACK_CONFIDENCE = 0.05  # détections suivies : sous ce score, elles ne changent presque pas le mAP et coûtent du suivi


def read_motions(path, width, height):
    """Tous les enregistrements de vecteurs d'un fichier écrit par le patch, un par image."""
    motions = []
    with open(path, "rb") as f:
        while f.peek(1):
            motions.append(read_motion(f, width, height))
    return motions


def key_indices(frames, interval):
    return list(range(0, frames, interval))


def receiver_predictions(key_predictions, motions, interval, wanted, tracker):
    """Prédictions (n, 6) de chaque image de `wanted`. key_predictions : {image clé: détections (n, 6)}.
    Le score de chaque boîte suivie est celui de sa détection d'origine."""
    out, state, last = {}, None, max(wanted)
    for index in range(last + 1):
        if index % interval == 0:
            state = key_predictions[index]
            state = state[state[:, 4] >= TRACK_CONFIDENCE].copy()
        elif len(state):
            state[:, :4] = tracker(motions[index], state[:, :4])
        if index in wanted:
            out[index] = state.copy()
    return [out[i] for i in sorted(wanted)]


def make_tracker(seq, weights="authors", seed=0):
    return BoxTracker(seq.width, seq.height, "proposed", seed, weights)


INTRA = 1  # type de bloc intra dans le fichier du patch (le readme du jeu de Partanen dit l'inverse ; voir PARTANEN_REPLICATION.md)


def frame_signals(motion, boxes, block=8):
    """Signaux gratuits du flux pour décider de relancer la tâche : part de blocs intra (dans et hors des boîtes) et
    norme moyenne des vecteurs (dans et hors des boîtes). motion : (lignes, colonnes, 3) [type, x, y]."""
    inside = np.zeros(motion.shape[:2], bool)
    for x0, y0, x1, y1 in (np.asarray(boxes)[:, :4] if len(boxes) else []):
        inside[int(max(y0, 0)) // block:int(np.ceil(y1 / block)), int(max(x0, 0)) // block:int(np.ceil(x1 / block))] = True
    intra = motion[..., 0] == INTRA
    norm = np.hypot(motion[..., 1], motion[..., 2])
    share = lambda values, mask: float(values[mask].mean()) if mask.any() else 0.0
    return dict(intra_out=share(intra, ~inside), intra_in=share(intra, inside),
                motion_out=share(norm, ~inside), motion_in=share(norm, inside))
