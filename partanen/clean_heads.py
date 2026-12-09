# Fichier : partanen/clean_heads.py
# Boîtes de référence propres pour la Fig. 4(c, d) : à partir des détections brutes de colab/1_preparation/head_detect.py,
# garde seulement les vraies personnes de chaque vidéo (pas les visages d'affiche ni la chaise), une boîte par image.
#   1. relie les boîtes d'une image à l'autre en pistes (IoU) ;
#   2. garde les N pistes les plus présentes, sûres et grandes, N étant le nombre de personnes vu sur les images ;
#   3. pour chaque image, prend la détection qui recouvre la piste ; sinon interpole entre les images voisines.
# Sorties : heads_clean.csv (toutes les boîtes) et detections/<video>_p<k>.txt au format du jeu de données du papier.
# Usage : python partanen/clean_heads.py
import os

import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "xiph_well_known")
RAW = os.path.join(ROOT, "heads", "heads_flip.csv")
# Nombre de personnes réelles, compté sur les images (les visages des affiches ne comptent pas)
PEOPLE = {"Johnny_1280x720_60": 1, "KristenAndSara_1280x720_60": 2, "vidyo1_720p_60fps": 3,
          "vidyo3_720p_60fps": 1, "vidyo4_720p_60fps": 1}
MIN_SCORE = 0.3  # après fusion avec l'image miroir, une boîte vue une seule fois a au plus 0,5
LINK_IOU = 0.3
MAX_GAP = 30  # images sans détection avant de fermer une piste


def iou(a, b):
    w = np.clip(np.minimum(a[..., 2], b[..., 2]) - np.maximum(a[..., 0], b[..., 0]), 0, None)
    h = np.clip(np.minimum(a[..., 3], b[..., 3]) - np.maximum(a[..., 1], b[..., 1]), 0, None)
    inter = w * h
    area = lambda x: (x[..., 2] - x[..., 0]) * (x[..., 3] - x[..., 1])
    return inter / (area(a) + area(b) - inter)


def link_tracks(rows):
    """Pistes gloutonnes : chaque boîte rejoint la piste ouverte dont la dernière boîte la recouvre le plus."""
    tracks = []  # chacune : liste de (image, boîte, score)
    for frame, group in rows.groupby("frame"):
        boxes = group[["x1", "y1", "x2", "y2"]].to_numpy()
        scores = group["score"].to_numpy()
        open_tracks = [t for t in tracks if frame - t[-1][0] <= MAX_GAP]
        taken = set()
        for i in np.argsort(-scores):
            best, best_iou = None, LINK_IOU
            for t in open_tracks:
                if id(t) in taken:
                    continue
                overlap = iou(boxes[i], t[-1][1])
                if overlap >= best_iou:
                    best, best_iou = t, overlap
            if best is None:
                best = []
                tracks.append(best)
            else:
                taken.add(id(best))
            best.append((frame, boxes[i], scores[i]))
    return tracks


def track_rank(track, frames):
    """Présence × score moyen × racine de la surface : les vraies têtes sont présentes, sûres et proches."""
    boxes = np.array([b for _, b, _ in track])
    area = ((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])).mean()
    return len(track) / frames * np.mean([s for _, _, s in track]) * np.sqrt(area)


def person_boxes(track, rows, frames):
    """Une boîte par image : la détection qui recouvre le plus la piste près de cette image, sinon interpolation."""
    known = {f: b for f, b, _ in track}
    anchor_frames = np.array(sorted(known))
    out, score, filled = np.full((frames, 4), np.nan), np.zeros(frames), np.zeros(frames, bool)
    by_frame = {f: g for f, g in rows.groupby("frame")}
    for frame in range(frames):
        reference = known[anchor_frames[np.abs(anchor_frames - frame).argmin()]]
        group = by_frame.get(frame)
        if group is not None:
            boxes = group[["x1", "y1", "x2", "y2"]].to_numpy()
            overlaps = iou(boxes, reference[None])
            if overlaps.max() >= LINK_IOU:
                out[frame], score[frame] = boxes[overlaps.argmax()], group["score"].to_numpy()[overlaps.argmax()]
    missing = np.isnan(out[:, 0])
    filled[missing] = True
    for c in range(4):  # interpolation linéaire ; aux bords, la boîte connue la plus proche
        out[missing, c] = np.interp(np.flatnonzero(missing), np.flatnonzero(~missing), out[~missing, c])
    return out, score, filled


def main():
    raw = pd.read_csv(RAW)
    raw = raw[raw.score >= MIN_SCORE]
    rows, report = [], []
    os.makedirs(os.path.join(ROOT, "detections"), exist_ok=True)
    for video, count in PEOPLE.items():
        part = raw[raw.video == video]
        frames = int(part.frame.max()) + 1
        tracks = sorted(link_tracks(part), key=lambda t: -track_rank(t, frames))
        chosen = sorted(tracks[:count], key=lambda t: np.mean([b[0] for _, b, _ in t]))  # personnes de gauche à droite
        for k, track in enumerate(chosen):
            boxes, score, filled = person_boxes(track, part, frames)
            name = f"{video}_p{k}"
            np.savetxt(os.path.join(ROOT, "detections", f"{name}.txt"),
                       np.column_stack([np.arange(frames), boxes]), fmt=["%d", "%.2f", "%.2f", "%.2f", "%.2f"],
                       delimiter=",")
            for f in range(frames):
                rows.append(dict(video=video, person=k, frame=f, x1=boxes[f, 0], y1=boxes[f, 1], x2=boxes[f, 2],
                                 y2=boxes[f, 3], score=score[f], filled=filled[f]))
            report.append(dict(roi=name, frames=frames, filled=int(filled.sum()),
                               mean_score=round(float(score[~filled].mean()), 3),
                               h_over_w=round(float(np.median((boxes[:, 3] - boxes[:, 1]) / (boxes[:, 2] - boxes[:, 0]))), 2)))
        dropped = [round(float(track_rank(t, frames)), 1) for t in tracks[count:count + 3]]
        print(f"{video} : {len(tracks)} pistes, rangs gardés "
              f"{[round(float(track_rank(t, frames)), 1) for t in tracks[:count]]}, suivants écartés {dropped}")
    pd.DataFrame(rows).round(2).to_csv(os.path.join(ROOT, "heads", "heads_clean.csv"), index=False)
    print(pd.DataFrame(report).to_string(index=False))


if __name__ == "__main__":
    main()
