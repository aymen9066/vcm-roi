# Fichier : partanen/tests/test_tracker.py
# Tests sans le jeu de données. Usage : python partanen/tests/test_tracker.py
import os
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import tracker as lib

# Réseau : tailles et coût du papier
net = lib.TrackerNet()
assert net(torch.zeros(2, 3, 24, 19)).shape == (2, 4)
assert torch.relu(net.conv1(torch.zeros(1, 3, 24, 19))).shape[1:] == (8, 22, 17)
assert abs(lib.count_macs() - 0.47e6) < 0.02e6, lib.count_macs()
print("OK réseau :", lib.count_macs(), "multiplications")

# Boîtes et métriques
a = np.array([0, 0, 10, 10], dtype=np.float32)
b = np.array([5, 0, 15, 10], dtype=np.float32)
assert abs(lib.box_iou(a, b) - 50 / 150) < 1e-6 and lib.center_error(a, b) == 5
assert (lib.to_corners(lib.to_center(b)) == b).all()
assert lib.block_range(lib.to_center(np.array([12, 16, 24, 32], dtype=np.float32))) == (2, 4, 1, 3)
assert lib.block_range(lib.to_center(np.array([9, 16, 25, 32], dtype=np.float32))) == (2, 4, 1, 4)
assert (lib.targets_between(a, np.array([1, 2, 13, 16], dtype=np.float32)) == [2, 2, 4, 4]).all()
clamped = lib.clamp_state(np.array([-50, 2000, 100, 100], dtype=np.float32))
assert (clamped == [50, 1030, 100, 100]).all()

# Vecteurs : -0.25 x quart de pixel, intra mis à zéro
raw = np.zeros((lib.GRID_H, lib.GRID_W, 3), dtype=np.int32)
raw[..., 0] = 2
raw[..., 1] = -8  # l'objet se déplace de +2 px en x
raw[..., 2] = 4   # et de -1 px en y
raw[0, 0] = [lib.INTRA, 100, 100]
channels = lib.motion_channels(raw)
assert channels[0, 1, 1] == 2 and channels[1, 1, 1] == -1 and channels[2, 1, 1] == 0
assert channels[0, 0, 0] == 0 and channels[2, 0, 0] == 1

# Entrée du réseau : blocs partiellement couverts inclus, taille fixe
state = lib.to_center(np.array([100, 100, 300, 400], dtype=np.float32))
assert lib.crop_input(raw, state).shape == (1, 3, 24, 19)

# Moyenne : mouvement uniforme retrouvé quelle que soit la pondération des bords
for weight in (0.0, 0.5, 1.0, 2.0):
    state = lib.to_center(np.array([101, 103, 301, 405], dtype=np.float32))
    assert np.allclose(lib.step_mean(raw, state, weight), [2, 0, -1, 0])
# Bords pondérés : seuls les blocs à cheval comptent différemment
edge = raw.copy()
row0, row1, col0, col1 = lib.block_range(state)
edge[row0:row1, col0, 1] = -400  # 100 px en x sur la colonne de gauche
assert lib.step_mean(edge, state, 0.0)[0] == 2
assert lib.step_mean(edge, state, 1.0)[0] > 2

# Suivi sur données synthétiques : un mouvement constant est suivi exactement, et la détection recale
motion_frames = np.stack([raw] * 40)
boxes = np.array([[100 + 2 * t, 200 - t, 300 + 2 * t, 400 - t] for t in range(40)], dtype=np.float32)
estimate = lib.track(motion_frames, boxes, lib.step_mean, 16)
assert np.allclose(estimate, boxes, atol=1e-3) and lib.box_iou(estimate, boxes).min() > 0.999
still = lib.track(motion_frames, boxes, lib.step_none, 16)
assert (still[15] == boxes[0]).all() and (still[16] == boxes[16]).all()

# Lecture du format binaire et échantillons, avec un petit jeu de données factice
with tempfile.TemporaryDirectory() as root:
    os.makedirs(f"{root}/motion")
    os.makedirs(f"{root}/detections")
    records = np.zeros(3, lib.MV_RECORD)
    records["n"], records["w"], records["h"] = np.arange(3), lib.GRID_W, lib.GRID_H
    records["mv"] = raw
    records.tofile(f"{root}/motion/z.mv")
    with open(f"{root}/detections/z.txt", "w") as f:
        for t in range(3):
            f.write(f"{t},{100 + 2 * t},{200 - t},{300 + 2 * t},{400 - t}\n")
    assert (lib.load_motion("z", root)[1] == raw).all() and lib.load_boxes("z", root).shape == (3, 4)
    inputs, targets = lib.build_samples(["z"], root)
    assert inputs.shape == (2, 3, 24, 19) and (targets == torch.tensor([2.0, 0, -1, 0])).all()
    rows = lib.evaluate(["z"], lib.step_mean, [2], root)
    assert rows[0]["iou"] > 0.999 and rows[0]["center_error"] < 1e-3

print("TOUS LES TESTS PASSENT")
