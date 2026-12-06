# Fichier : partanen/tests/test_vcm.py
# Tests rapides de la chaîne VCM (moins d'une minute, sans modèle de tâche). Usage : python partanen/tests/test_vcm.py
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vcm.allocation import LCU, Gaussian, Nothing, QpMap, protected_mask
from vcm.data import Sequence, load_labels, sequence, split_planes
from vcm.encoder import decode_frames, encode
from vcm.fidelity import feature_metrics, head_mask, agreement, iou_matrix
from vcm.quality import PSNR_CAP, frame_quality
from vcm.task import decode, mean_average_precision
from vcm.tracking import BoxTracker

rng = np.random.default_rng(0)

# Carte de QP par LCU : un LCU est protégé dès qu'une boîte (avec marge) le touche, même seulement à droite
_, qp_map = QpMap(margin=0).apply(None, np.array([[40, 10, 60, 20]]), 640, 360)
assert qp_map.shape == (6, 10) and qp_map[0, 0] == 0 and qp_map[0, 1] == 12 and qp_map[1, 0] == 12
_, qp_map = QpMap(margin=0).apply(None, np.array([[100, 70, 140, 80]]), 640, 360)
assert qp_map[1, 1] == 0 and qp_map[1, 2] == 0 and qp_map[0, 1] == 12 and (qp_map == 0).sum() == 2
# La marge suit la résolution : 32 px en 720p = 16 px en 360p
assert protected_mask(np.array([[100, 100, 110, 110]]), 32, 640, 360)[100, 84] and not protected_mask(
    np.array([[100, 100, 110, 110]]), 32, 640, 360)[100, 83]
assert QpMap(margin=0).protected_share(np.array([[0, 0, 10, 10]]), 640, 360) == LCU * LCU / (640 * 360)
assert Nothing().protected_share([], 640, 360) == 1.0
print("OK carte de QP par LCU")

# Préfiltre : têtes intactes, fond lissé, source intacte
seq = Sequence("vidyo4", "360p")
frame = rng.integers(0, 255, (seq.height * 3 // 2, seq.width), dtype=np.uint8)
copy = frame.copy()
out, none = Gaussian(margin=0).apply(frame, np.array([[64, 64, 192, 192]]), seq.width, seq.height)
y, oy = split_planes(frame, seq.width, seq.height)[0], split_planes(out, seq.width, seq.height)[0]
assert none is None and (frame == copy).all() and (oy[64:192, 64:192] == y[64:192, 64:192]).all()
assert oy[:60].std() < y[:60].std() / 3
print("OK flou du fond")

# Encodage réel : la carte par LCU réduit le débit, et le flux se décode en I420
yy, xx = np.mgrid[:seq.height * 3 // 2, :seq.width]
clip = [((xx + 3 * t + yy) % 255).astype(np.uint8) ^ rng.integers(0, 40, xx.shape, dtype=np.uint8) for t in range(8)]
with tempfile.TemporaryDirectory() as folder:
    plain = encode(clip, seq, 32, f"{folder}/a.hevc")
    maps = [QpMap().apply(f, np.array([[200, 100, 300, 200]]), seq.width, seq.height)[1] for f in clip]
    mapped = encode(clip, seq, 32, f"{folder}/b.hevc", maps)
    assert 0 < mapped < plain, (plain, mapped)
    frames = decode_frames(f"{folder}/a.hevc", seq, [0, 7])
    assert len(frames) == 2 and frames[0].shape == (540, 640)
print("OK encodage et décodage")

# Qualité : identique -> PSNR plafonné et SSIM 1 ; un bruit dans le fond seulement ne touche pas les têtes
image = rng.integers(0, 255, (360, 640), dtype=np.uint8)
mask = np.zeros((360, 640), dtype=bool)
mask[100:200, 100:200] = True
same = frame_quality(image, image, mask)
assert same["psnr"] == PSNR_CAP and abs(same["ssim"] - 1) < 1e-4
noisy = image.copy()
noisy[~mask] = np.clip(noisy[~mask].astype(int) + rng.integers(-20, 21, (~mask).sum()), 0, 255)
q = frame_quality(image, noisy, mask)
assert q["psnr_heads"] == PSNR_CAP and q["psnr_background"] < 30 and q["ssim_heads"] > q["ssim_background"]
print("OK PSNR et SSIM")

# Machine à machine : accord parfait, puis boîte décalée et tête manquée
ref = [np.array([[10, 10, 50, 50, 0.9, 0], [100, 100, 140, 140, 0.8, 0]], dtype=np.float32)]
perfect = agreement(ref, ref)
assert perfect["f1"] == 100 and abs(perfect["matched_iou"] - 100) < 1e-3 and perfect["score_drift"] == 0
worse = agreement([np.array([[14, 10, 54, 50, 0.6, 0]], dtype=np.float32)], ref)
assert worse["recall"] == 50 and worse["precision"] == 100 and worse["matched_iou"] < 90 and worse["score_drift"] < 0
assert abs(iou_matrix(ref[0], ref[0])[0, 0] - 1) < 1e-6
assert mean_average_precision(ref, ref, 640, 360)[0] == 100
print("OK mesures machine à machine")

# Niveau 3 : écart nul sur des cartes identiques ; un dégât dans le fond seul ne touche pas l'écart dans les têtes
rng = np.random.default_rng(0)
maps = {"p3": rng.random((4, 80, 80)).astype(np.float16), "p4": rng.random((4, 40, 40)).astype(np.float16)}
geometry = (0.5, 0, 140)  # 1280x720 dans le letterbox 640x640
head = [np.array([[600, 300, 680, 380, 0.9, 0]], dtype=np.float32)]
assert head_mask(head[0], geometry, 80)[36:42, 37:43].all() and head_mask(head[0], geometry, 80).sum() == 36
same = feature_metrics([maps], [maps], head, geometry, "x")
assert same["x_feat_err"] == 0 and same["x_feat_err_heads"] == 0
damaged = {k: v.copy() for k, v in maps.items()}
for level, v in damaged.items():
    keep = head_mask(head[0], geometry, v.shape[-1])
    v[:, ~keep] = 0  # fond effacé, têtes intactes
hurt = feature_metrics([damaged], [maps], head, geometry, "x")
assert hurt["x_feat_err"] > 50 and hurt["x_feat_err_heads"] == 0
print("OK écart des caractéristiques")

# Sortie YOLOv8 : une boîte au centre de l'entrée 640x640 revient en pixels de l'image 1280x720
output = np.zeros((1, 5, 8400), dtype=np.float32)
output[0, :, 0] = [320, 320, 64, 32, 0.9]  # letterbox 1280x720 -> échelle 0,5, bandes de 140 px en haut et en bas
boxes = decode(output, 0.5, 0, 140, 0.25, 1280, 720)
assert boxes.shape == (1, 6) and np.allclose(boxes[0, :4], [576, 328, 704, 392])
print("OK décodage YOLOv8")

# Suivi : un mouvement uniforme de 4 px déplace la boîte de 4 px quelle que soit la résolution (pas moyen) ;
# le réseau donne des boîtes finies dans l'image
for resolution in ("360p", "1080p"):
    s = Sequence("vidyo4", resolution)
    motion = np.zeros((s.height // 8, s.width // 8, 3), dtype=np.int32)
    motion[..., 0], motion[..., 1] = 2, -16  # inter, -16 quarts de pixel -> +4 px (signe du papier)
    box = np.array([[100, 100, 180, 200]], dtype=np.float32)
    moved = BoxTracker(s.width, s.height, "mean")(motion, box)
    assert np.allclose(moved, box + [4, 0, 4, 0], atol=1e-4), (resolution, moved)
    out = BoxTracker(s.width, s.height, "proposed")(motion, box)
    assert np.isfinite(out).all() and (out[:, 2] <= s.width).all()
print("OK suivi selon la résolution")

# Données : noms des vidéos, têtes ramenées à la résolution
assert sequence("vidyo4_1080p") == Sequence("vidyo4", "1080p")
small, big = load_labels(sequence("vidyo1_360p"), 2), load_labels(sequence("vidyo1_1080p"), 2)
assert len(small[0]) == 3 and np.allclose(big[0][:, :4], small[0][:, :4] * 3, rtol=1e-4)
print("OK données")

# Suivi côté récepteur : boîtes de l'image clé, puis déplacées par les vecteurs de chaque image ; score gardé, détections
# trop faibles écartées ; vecteurs relus du fichier du patch dans l'ordre des images
from vcm.experiment import ResultsFile
from vcm.receiver import TRACK_CONFIDENCE, read_motions, receiver_predictions

s = Sequence("vidyo4", "360p")
step = np.zeros((s.height // 8, s.width // 8, 3), dtype=np.int32)
step[..., 0], step[..., 1] = 2, -16  # +4 px par image
motions = [step] * 8
key = np.array([[100, 100, 180, 200, 0.9, 0], [10, 10, 20, 20, TRACK_CONFIDENCE / 2, 0]], dtype=np.float32)
tracked = receiver_predictions({0: key, 4: key}, motions, 4, {0, 2, 5}, BoxTracker(s.width, s.height, "mean"))
assert [len(t) for t in tracked] == [1, 1, 1] and np.isclose(tracked[1][0, 4], 0.9)
assert np.allclose(tracked[1][0, :4], [108, 100, 188, 200], atol=1e-4) and np.allclose(tracked[2][0, :4], [104, 100, 184, 200], atol=1e-4)
with tempfile.TemporaryDirectory() as folder:
    path = f"{folder}/mv.bin"
    with open(path, "wb") as f:
        for n in range(3):
            f.write(np.array([n, s.width // 8, s.height // 8], np.int32).tobytes() + (step + n).astype(np.int32).tobytes())
    read = read_motions(path, s.width, s.height)
    assert len(read) == 3 and (read[2] == step + 2).all()
    # Le CSV s'élargit quand une ligne apporte des colonnes nouvelles, sans perdre les anciennes lignes
    results = ResultsFile(f"{folder}/r.csv")
    results.append(dict(sequence="a", method="m", qp=1, repeat=0, x=1))
    results.append(dict(sequence="a", method="n", qp=1, repeat=0, x=2, y=3))
    lines = open(f"{folder}/r.csv").read().splitlines()
    assert lines[0].endswith("x,y") and lines[1].endswith("1,") and lines[2].endswith("2,3")
print("OK suivi côté récepteur")
