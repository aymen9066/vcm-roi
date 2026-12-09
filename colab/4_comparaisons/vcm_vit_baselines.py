# Fichier : colab/4_comparaisons/vcm_vit_baselines.py
# Règles de sélection des jetons d'Arena et de CodecSight, réimplémentées (leur code n'est pas public) et testées avec
# NOTRE modèle V_drop sur les 120 clips de test HollywoodHeads, au même balayage de QP que notre méthode.
#
# CodecSight (Zou et al., arXiv 2604.06036, § 3.3.2 et § 6) : un patch est « dynamique » si son vecteur de mouvement
#   vaut au moins tau = 0,25 pixel ; l'ensemble dynamique s'accumule d'une image P à l'autre jusqu'à l'image I suivante ;
#   les images I sont gardées entières ; GOP de 16 images. Côté récepteur seulement, sur un flux uniforme : on réencode
#   le flux uniforme avec une image I toutes les 16 (--period 16) en écrivant les vecteurs (notre correctif Kvazaar).
#   Écart assumé : leurs vecteurs viennent de H.264 / NVDEC ; ici HEVC, vecteurs entiers (ultrafast). Un bloc intra dans
#   une image P (sans vecteur) est compté dynamique : c'est un changement de contenu.
# Arena (Peng et al., IEEE TC 2026, algorithme 1, § V-A 3) : à l'émetteur, les patchs des boîtes détectées sur l'image
#   précédente, élargis de m = 1 patch, plus les patchs dont la somme des différences de pixels avec l'image précédente
#   dépasse F = 200, puis tirage aléatoire de p = 0,9 de ces patchs ; image clé entière. Écarts assumés : image clé
#   fixe (image 0 de chaque clip de 32, comme notre émetteur), pas l'intervalle adaptatif ni le module MFR (réseau
#   propre à Arena) ; les boîtes « de l'image précédente » sont celles de V_full sur le flux uniforme au même QP (la
#   vraie boucle passerait par le flux Arena lui-même) ; Arena envoie des patchs bruts, ici les patchs choisis gardent
#   le QP de base et le reste du bloc de 64x64 passe à QP + 12, comme notre émetteur : seule la règle de choix change.
# Le récepteur est toujours V_drop avec le masque de la règle (sans anneau). Mêmes étiquettes, mêmes groupes de têtes
# (dans / hors de NOTRE RoI), même score et même calcul de débit que vcm_vit_tokens.evaluate.
# Usage : python vcm_vit_baselines.py setup | codecsight | arena | eval
import argparse
import glob
import os
import subprocess
import sys
import tempfile
import zipfile
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, "/content/vcm")  # sur Colab, tous les scripts sont copiés à plat dans /content/vcm
COLAB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # dossier colab/ du dépôt
sys.path[1:1] = [os.path.join(COLAB, d) for d in sorted(os.listdir(COLAB)) if d[:1].isdigit()]  # scripts voisins
import vcm_vit_tokens as T  # noqa: E402

KVZ = "/content/kvazaar/install/bin/kvazaar"
HH_ZIP = "/content/drive/MyDrive/vcm_roi_colab/datasets/HollywoodHeads.zip"
HH = "/content/data/hh/HollywoodHeads/JPEGImages"
OUT = os.path.join(T.OUT, "baselines")
TAU_QPEL, CS_GOP = 1, 16          # 0,25 pixel = 1 quart de pixel (unité des vecteurs HEVC) ; GOP de 16
ARENA_M, ARENA_F, ARENA_P = 1, 200, 0.9
# Le papier ne dit pas l'échelle des pixels de F = 200 (somme des différences d'un patch). « u8 » : luminance 0-255
# (presque tout patch de film passe le seuil) ; « rgb01 » : RVB 0-1 sommé sur 3 canaux, soit environ 200 x 255 / 3 en
# luminance 0-255 (seuls les grands changements passent). Les deux lectures sont évaluées.
ARENA_F_SCALE = {"u8": 200, "rgb01": 200 * 255 / 3}
LCU, BG_DELTA = 64, 12


def test_npz(qp):
    return sorted(glob.glob(os.path.join(T.NPZ, "test_sweep", f"*_qp{qp}.npz")))


def qps():
    return sorted(pd.read_csv(os.path.join(T.NPZ, "sweep.csv")).qp.unique())


def frames_of(d):
    """Images d'origine du clip, recadrées comme dans vcm_qp_prep.encode_one, en I420."""
    w, h = int(d["width"]), int(d["height"])
    return [cv2.cvtColor(cv2.imread(os.path.join(HH, n + ".jpeg"))[:h, :w], cv2.COLOR_BGR2YUV_I420) for n in d["names"]]


def kvazaar(frames, w, h, qp, out, extra=(), maps=None, mv=None):
    """Même commande que partanen/vcm/encoder.py (24 images/s comme vcm_qp_prep), options en plus à la fin."""
    cmd = [KVZ, "-i", "-", "--input-res", f"{w}x{h}", "--input-fps", "24", "--preset", "ultrafast", "--gop", "0",
           "--qp", str(qp), "-o", out, *extra]
    with tempfile.TemporaryDirectory() as tmp:
        if maps is not None:
            roi = os.path.join(tmp, "roi.bin")
            with open(roi, "wb") as f:
                for m in maps:
                    f.write(np.array([m.shape[1], m.shape[0]], np.int32).tobytes() + m.astype(np.int8).tobytes())
            cmd += ["--roi", roi]
        env = {**os.environ, "KVZ_MV_DUMP": mv} if mv else None
        subprocess.run(cmd, input=b"".join(f.tobytes() for f in frames), check=True, capture_output=True, env=env)
    return os.path.getsize(out)


def decode_to_png(stream, w, h, folder, stem):
    os.makedirs(folder, exist_ok=True)
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "hevc", "-i", stream, "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"],
                         capture_output=True, check=True).stdout
    size = w * h * 3 // 2
    for i in range(len(raw) // size):
        yuv = np.frombuffer(raw[i * size:(i + 1) * size], np.uint8).reshape(h * 3 // 2, w)
        cv2.imwrite(os.path.join(folder, f"{stem}_{i:02d}.png"), cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_I420))


def to_patches(pixel_mask):
    """Masque en pixels (taille d'origine) -> patchs GH x GW du ViT (un patch est gardé s'il touche le masque)."""
    return cv2.resize(pixel_mask.astype(np.float32), (T.GW, T.GH), interpolation=cv2.INTER_AREA) > 0


# ---------- préparation ----------
def setup():
    if not os.path.exists(KVZ):
        P = "/content/vcm"
        cmds = ["git clone -q https://github.com/ultravideo/kvazaar /content/kvazaar",
                "cd /content/kvazaar && git checkout -q 6040962",
                "cp -r /content/drive/MyDrive/vcm_roi_colab/partanen /content/vcm/ 2>/dev/null; true",
                f"cd /content/kvazaar && git apply {P}/partanen/kvazaar_mv_dump.patch",
                "apt-get -qq install -y libtool > /dev/null 2>&1",
                "cd /content/kvazaar && ./autogen.sh > /tmp/kvz.log 2>&1 && ./configure --prefix=/content/kvazaar/install "
                "--disable-shared >> /tmp/kvz.log 2>&1 && make -j12 >> /tmp/kvz.log 2>&1 && make install >> /tmp/kvz.log 2>&1"]
        for c in cmds:
            subprocess.run(c, shell=True, check=True)
    print(subprocess.run([KVZ, "--version"], capture_output=True, text=True).stdout.splitlines()[0])
    names = {n + ".jpeg" for p in glob.glob(os.path.join(T.NPZ, "test_sweep", "*.npz")) for n in np.load(p)["names"]}
    os.makedirs(HH, exist_ok=True)
    with zipfile.ZipFile(HH_ZIP) as z:
        todo = [m for m in z.namelist() if "JPEGImages/" in m and os.path.basename(m) in names
                and not os.path.exists(os.path.join(HH, os.path.basename(m)))]
        for m in todo:
            open(os.path.join(HH, os.path.basename(m)), "wb").write(z.read(m))
    print(len(names), "images de test,", len(os.listdir(HH)), "extraites")
    # Contrôle : avec les réglages du balayage, notre réencodage redonne le flux uniforme gardé, octet pour octet
    d = np.load(test_npz(37)[0])
    with tempfile.NamedTemporaryFile(suffix=".hevc") as f:
        kvazaar(frames_of(d), int(d["width"]), int(d["height"]), 37, f.name)
        print("réencodage uniforme identique au flux gardé :", open(f.name, "rb").read() == d["uniform_stream"].tobytes())


# ---------- CodecSight ----------
def codecsight_one(job):
    path, qp = job
    d = np.load(path)
    w, h, stem = int(d["width"]), int(d["height"]), os.path.basename(path)[:-4]
    with tempfile.TemporaryDirectory() as tmp:
        stream, mv = os.path.join(tmp, "s.hevc"), os.path.join(tmp, "mv.bin")
        size = kvazaar(frames_of(d), w, h, qp, stream, ("--period", str(CS_GOP)), mv=mv)
        decode_to_png(stream, w, h, os.path.join(T.LOCAL, "sweep_cs", f"qp{qp}", "images"), stem)
        raw = np.fromfile(mv, np.int32)
    cols, rows = w // 8, h // 8
    rec = 3 + cols * rows * 3
    # Deux variantes : bloc intra d'une image P compté dynamique (« intra ») ou statique (« mv », comme un décodeur
    # H.264 qui rend un vecteur nul pour un macrobloc intra : la règle de CodecSight ne regarde que les vecteurs)
    masks, active = {"intra": [], "mv": []}, None
    for i in range(len(raw) // rec):
        r = raw[i * rec:(i + 1) * rec]
        blocks = r[3:].reshape(rows, cols, 3)   # gop 0 : ordre de codage = ordre d'affichage
        if i % CS_GOP == 0:                      # image I : entière, et l'accumulation repart de zéro
            active = {k: np.zeros((rows, cols), bool) for k in masks}
            for k in masks:
                masks[k].append(np.ones((T.GH, T.GW), bool))
            continue
        moving = (np.hypot(blocks[..., 1], blocks[..., 2]) >= TAU_QPEL) & (blocks[..., 0] == 2)
        active["mv"] |= moving
        active["intra"] |= moving | (blocks[..., 0] == 1)
        for k in masks:
            masks[k].append(to_patches(np.repeat(np.repeat(active[k], 8, 0), 8, 1)))
    return stem, size, {k: np.stack(v) for k, v in masks.items()}


def codecsight():
    os.makedirs(OUT, exist_ok=True)
    rows, masks = [], {"intra": {}, "mv": {}}
    jobs = [(p, qp) for qp in qps() for p in test_npz(qp)]
    with Pool(12) as pool:
        for n, (stem, size, m) in enumerate(pool.imap_unordered(codecsight_one, jobs), 1):
            rows.append(dict(stem=stem, qp=int(stem.rsplit("_qp", 1)[1]), bytes=size, frames=len(m["mv"]),
                             kept=float(m["intra"].mean()), kept_mv=float(m["mv"].mean())))
            for k in masks:
                masks[k][stem] = m[k]
            if n % 100 == 0:
                print(f"CodecSight {n}/{len(jobs)}", flush=True)
    for k in masks:
        pd.DataFrame(rows).to_csv(os.path.join(OUT, f"codecsight{'' if k == 'intra' else '_mv'}_streams.csv"), index=False)
        np.savez_compressed(os.path.join(OUT, f"codecsight{'' if k == 'intra' else '_mv'}_masks.npz"), **masks[k])


# ---------- Arena ----------
def full_frame_boxes():
    """Boîtes de V_full (seuil 0,25) sur chaque image du flux uniforme, par QP : ce que le serveur renvoie à la caméra."""
    import torch
    model = T.build_model("V_full")
    model.load_state_dict(torch.load(os.path.join(T.OUT, "V_full", "best.pt"), map_location="cpu"))
    model = model.cuda()
    boxes = {}
    for qp in qps():
        images = sorted(glob.glob(os.path.join(T.LOCAL, "sweep", f"qp{qp}", "B_uniform", "images", "*.png")))
        for k, p in T.predictions(model, images, None).items():
            boxes[k] = p[p[:, 4] >= 0.25, :4]
    return boxes


def pps(prev_boxes, prev_y, cur_y, rng, f=ARENA_F):
    """Algorithme 1 d'Arena sur la grille de patchs du ViT (640x288, patchs de 16)."""
    sel = np.zeros((T.GH, T.GW), bool)
    for x0, y0, x1, y1 in prev_boxes:                      # boîtes normalisées -> patchs, élargis de m
        c0, r0 = int(x0 * T.W) // T.P - ARENA_M, int(y0 * T.H) // T.P - ARENA_M
        c1, r1 = int(x1 * T.W) // T.P + 1 + ARENA_M, int(y1 * T.H) // T.P + 1 + ARENA_M
        sel[max(r0, 0):max(r1, 0), max(c0, 0):max(c1, 0)] = True
    diff = np.abs(cur_y.astype(np.int32) - prev_y.astype(np.int32)).reshape(T.GH, T.P, T.GW, T.P).sum((1, 3))
    sel |= diff > f
    return sel & (rng.random(sel.shape) < ARENA_P)


def arena_one(job):
    path, qp, boxes, scale = job
    d = np.load(path)
    w, h, stem = int(d["width"]), int(d["height"]), os.path.basename(path)[:-4]
    frames = frames_of(d)
    luma = [cv2.resize(f[:h], (T.W, T.H), interpolation=cv2.INTER_AREA) for f in frames]
    rng = np.random.default_rng(int(stem[:4]) * 100 + qp)
    masks = [np.ones((T.GH, T.GW), bool)]                 # image clé entière
    for i in range(1, len(frames)):
        masks.append(pps(boxes.get(f"{stem}_{i - 1:02d}", np.zeros((0, 4))), luma[i - 1], luma[i], rng, ARENA_F_SCALE[scale]))
    maps = []
    for m in masks:                                        # patchs choisis -> blocs de 64x64 au QP de base
        pixels = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
        lw, lh = -(-w // LCU), -(-h // LCU)
        pad = np.zeros((lh * LCU, lw * LCU), bool)
        pad[:h, :w] = pixels
        maps.append(np.where(pad.reshape(lh, LCU, lw, LCU).any((1, 3)), 0, BG_DELTA))
    with tempfile.TemporaryDirectory() as tmp:
        stream = os.path.join(tmp, "s.hevc")
        size = kvazaar(frames, w, h, qp, stream, maps=maps)
        decode_to_png(stream, w, h, os.path.join(T.LOCAL, "sweep_arena" + ("" if scale == "u8" else "_" + scale), f"qp{qp}", "images"), stem)
    return stem, size, np.stack(masks)


def arena_encode_one(job):
    """Encode et décode un clip à partir de masques de patchs donnés (même allocation que arena_one)."""
    path, qp, masks, folder = job
    d = np.load(path)
    w, h, stem = int(d["width"]), int(d["height"]), os.path.basename(path)[:-4]
    maps = []
    for m in masks:
        pixels = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
        lw, lh = -(-w // LCU), -(-h // LCU)
        pad = np.zeros((lh * LCU, lw * LCU), bool)
        pad[:h, :w] = pixels
        maps.append(np.where(pad.reshape(lh, LCU, lw, LCU).any((1, 3)), 0, BG_DELTA))
    with tempfile.TemporaryDirectory() as tmp:
        stream = os.path.join(tmp, "s.hevc")
        size = kvazaar(frames_of(d), w, h, qp, stream, maps=maps)
        decode_to_png(stream, w, h, os.path.join(T.LOCAL, folder, f"qp{qp}", "images"), stem)
    return stem, size, len(masks), float(np.mean(masks))


def arena_from_masks(name, masks):
    jobs = [(p, qp, masks[os.path.basename(p)[:-4]], "sweep_" + name) for qp in qps() for p in test_npz(qp)]
    rows = []
    with Pool(12) as pool:
        for stem, size, frames, kept in pool.imap_unordered(arena_encode_one, jobs):
            rows.append(dict(stem=stem, qp=int(stem.rsplit("_qp", 1)[1]), bytes=size, frames=frames, kept=kept))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, f"{name}_streams.csv"), index=False)
    print(name, "flux encodés", len(rows), flush=True)


def arena(scale="u8"):
    os.makedirs(OUT, exist_ok=True)
    name = "arena" if scale == "u8" else "arena_" + scale
    boxes = full_frame_boxes()
    print("boîtes V_full calculées", flush=True)
    rows, masks = [], {}
    jobs = [(p, qp, {k: v for k, v in boxes.items() if k.startswith(os.path.basename(p)[:-4] + "_")}, scale)
            for qp in qps() for p in test_npz(qp)]
    with Pool(12) as pool:
        for n, (stem, size, m) in enumerate(pool.imap_unordered(arena_one, jobs), 1):
            rows.append(dict(stem=stem, qp=int(stem.rsplit("_qp", 1)[1]), bytes=size, frames=len(m), kept=float(m.mean())))
            masks[stem] = m
            if n % 100 == 0:
                print(f"Arena {n}/{len(jobs)}", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, f"{name}_streams.csv"), index=False)
    np.savez_compressed(os.path.join(OUT, f"{name}_masks.npz"), **masks)


# ---------- évaluation : V_drop avec le masque de chaque règle ----------
def evaluate(rules=(("codecsight", "sweep_cs"), ("codecsight_mv", "sweep_cs"), ("arena", "sweep_arena"),
                   ("arena_rgb01", "sweep_arena_rgb01"))):
    import torch
    from vcm_qp_split import score, truth
    model = T.build_model("V_drop")
    model.load_state_dict(torch.load(os.path.join(T.OUT, "V_drop", "best.pt"), map_location="cpu"))
    model = model.cuda()
    out = os.path.join(OUT, "eval_baselines.csv")
    rows = pd.read_csv(out).to_dict("records") if os.path.exists(out) else []
    done = {(r["test"], r["qp"]) for r in rows}
    for rule, folder in rules:
        streams = pd.read_csv(os.path.join(OUT, f"{rule}_streams.csv"))
        with np.load(os.path.join(OUT, f"{rule}_masks.npz")) as z:  # lu en entier : pas de lecture paresseuse sur Drive
            masks = {k: z[k] for k in z.files}
        for qp in qps():
            if (f"{rule}_mask", qp) in done:
                continue
            s = streams[streams.qp == qp]
            kbps = s.bytes.sum() * 8 / s.frames.sum() * 24 / 1000
            gt = {k: (b / np.array([w, h, w, h], np.float32), inside, 1, 1) for k, (b, inside, w, h) in truth(qp).items()}
            everyone = {k: (b, np.ones(len(b), bool), w, h) for k, (b, _, w, h) in gt.items()}
            images = sorted(glob.glob(os.path.join(T.LOCAL, folder, f"qp{qp}", "images", "*.png")))
            m = [masks[os.path.basename(p)[:-7]][int(p[-6:-4])] for p in images]
            preds = T.predictions(model, images, m)
            kept = float(np.mean([x.sum() for x in m]))
            for heads, g, group in (("all", everyone, True), ("inside", gt, True), ("outside", gt, False)):
                rows.append(dict(model="V_drop", test=f"{rule}_mask", stream=rule, qp=int(qp), kbps=kbps, kept_patches=kept,
                                 coarse_tokens=0, gflops=T.gflops(kept, model.config), heads=heads, **score(g, preds, group)))
            print({k: (round(v, 1) if isinstance(v, float) else v) for k, v in rows[-3].items()}, flush=True)
            pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["setup", "codecsight", "arena", "arena_rgb01", "eval"])
    m = ap.parse_args().mode
    {"setup": setup, "codecsight": codecsight, "arena": arena, "arena_rgb01": lambda: arena("rgb01"), "eval": evaluate}[m]()
