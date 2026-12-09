# Fichier : partanen/scripts/vit_xiph_cache.py
# V_drop + CACHE DE LA RoI sur les vidéos Xiph de la nuit 3 (visioconférence, caméra fixe : le cas d'usage visé).
# Même règle que colab/4_comparaisons/vcm_vit_cache.py (réglage tau, R choisi sur le film de validation HollywoodHeads, pas ici) :
# à chaque image, seuls les jetons de la RoI qui ont changé (vecteur >= tau quarts de pixel ou bloc intra, ou entrés
# dans la RoI) sont recalculés ; les autres gardent leurs clés et valeurs en cache ; toute la RoI est recalculée toutes
# les R images. Calcul vraiment partiel sur le CPU (comme DroppedVit de colab/3_vit_jetons_roi/vcm_vit_energy.py) : seuls les jetons recalculés,
# le CLS et les jetons de détection passent par les couches ; l'attention ne voit que la RoI, comme V_drop.
# Vecteurs : flux RoI de la nuit réencodé avec le correctif (contrôlé identique octet pour octet au flux de la nuit).
# Précision : 30 images évaluées par vidéo (comme quality.csv) ; V_drop sans cache passe par le même code (contrôle).
# Énergie (--energy) : RAPL net sur des suites d'images consécutives (le cache dépend de l'ordre), V_drop contre V_drop
# + cache, QP 37, ordre alterné, comme vit_xiph.py.
# Entrées : le dossier night3 d'une nuit (flux streams/*.hevc et cartes frames/*.npz de l'émetteur yolo_k64_track_qpmap),
#   dans VCM_RESULTS comme pour vit_xiph.py ; poids V_drop de results_colab/vit_20261122/weights/.
# Sorties : results_colab/vit_20261207/xiph_cache/accuracy_tau<T>_R<R>.csv et energy_tau<T>_R<R>_qp37.csv
# Usage (réglage retenu : tau 8 quarts de pixel = 2 px, R 16 ; sous plafond mémoire comme vit_xiph.py) :
#   VCM_RESULTS=results_partanen/6_vcm/<date> .venv/bin/python partanen/scripts/vit_xiph_cache.py --tau 8 --refresh 16
#   VCM_RESULTS=results_partanen/6_vcm/<date> .venv/bin/python partanen/scripts/vit_xiph_cache.py --tau 8 --refresh 16 --energy
import argparse
import os
import sys
import tempfile
import time

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "partanen"))
sys.path[:0] = [os.path.join(ROOT, "colab", d) for d in sorted(os.listdir(os.path.join(ROOT, "colab"))) if d[:1].isdigit()]
from vcm.data import load_labels, read_clip, sequence  # noqa: E402
from vcm.encoder import decode_frames, encode  # noqa: E402
from vcm.experiment import to_bgr  # noqa: E402
from vcm.paths import RESULTS_DIR  # noqa: E402
import vcm_vit_tokens as vt  # noqa: E402
from vcm_qp_split import score  # noqa: E402
from vcm_vit_energy import DroppedVit, load_vit  # noqa: E402

vt.W, vt.H = 512, 288  # grille 16:9 de vit_xiph.py : 32x18 patchs
vt.GW, vt.GH = vt.W // vt.P, vt.H // vt.P
NIGHT = os.path.join(RESULTS_DIR, "night3")  # nuit utilisée pour le rapport : results_partanen/6_vcm/20261130_225701
SEQS = ["vidyo1_720p", "vidyo4_720p", "vidyo1_360p", "vidyo4_360p", "vidyo1_1080p", "vidyo4_1080p", "KristenAndSara_720p"]
SENDER = "yolo_k64_track_qpmap"
OUT = os.path.join(ROOT, "results_colab", "vit_20261207", "xiph_cache")


def vit_input(bgr):
    im = cv2.resize(bgr[..., ::-1], (vt.W, vt.H), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255
    return torch.from_numpy(((im - vt.MEAN) / vt.STD).transpose(2, 0, 1).copy())[None]


class CachedDrop:
    """V_drop en calcul partiel avec cache de clés / valeurs par couche et par position de patch."""

    def __init__(self, model):
        self.d, self.m = DroppedVit(model), model
        self.heads = model.config.num_attention_heads
        self.reset()

    def reset(self):
        n, dim = vt.GH * vt.GW, self.m.config.hidden_size
        self.k = [torch.zeros(1, self.heads, n, dim // self.heads) for _ in self.m.vit.encoder.layer]
        self.v = [torch.zeros_like(k) for k in self.k]

    def _split(self, t):
        return t.view(1, t.shape[1], self.heads, -1).transpose(1, 2)

    def __call__(self, x, roi, q):
        """roi, q : indices de patchs (q sous-ensemble de roi, triés). Renvoie logits, boîtes."""
        e = self.d
        patches = F.unfold(x, vt.P, stride=vt.P)[0].T[q]
        h = torch.cat([e.cls, (patches @ e.w + e.b + e.pos[q])[None], e.det], 1)
        nq = len(q)
        for li, layer in enumerate(self.m.vit.encoder.layer):
            att = layer.attention.attention
            z = layer.layernorm_before(h)
            k_new, v_new = self._split(att.key(z)), self._split(att.value(z))
            self.k[li][:, :, q], self.v[li][:, :, q] = k_new[:, :, 1:1 + nq], v_new[:, :, 1:1 + nq]
            keys = torch.cat([k_new[:, :, :1], self.k[li][:, :, roi], k_new[:, :, 1 + nq:]], 2)
            vals = torch.cat([v_new[:, :, :1], self.v[li][:, :, roi], v_new[:, :, 1 + nq:]], 2)
            ctx = F.scaled_dot_product_attention(self._split(att.query(z)), keys, vals)
            h = layer.attention.output.dense(ctx.transpose(1, 2).reshape(1, h.shape[1], -1)) + h
            h = layer.output.dense(layer.intermediate(layer.layernorm_after(h))) + h
        h = self.m.vit.layernorm(h)[:, -vt.NDET:]
        return self.m.class_labels_classifier(h), self.m.bbox_predictor(h).sigmoid()


def stream_and_motion(seq, qp, maps):
    """Flux RoI réencodé avec les vecteurs ; contrôle : identique au flux de la nuit. Renvoie images, mouvement par patch."""
    clip = read_clip(seq, 240)
    night = os.path.join(NIGHT, "streams", f"{seq.name}_{SENDER}_qp{qp}.hevc")
    with tempfile.TemporaryDirectory() as tmp:
        out, mv = os.path.join(tmp, "s.hevc"), os.path.join(tmp, "mv.bin")
        encode(clip, seq, qp, out, list(maps), mv_dump=mv)
        same = open(out, "rb").read() == open(night, "rb").read()
        raw = np.fromfile(mv, np.int32)
        del clip
        frames = []  # entrées du ViT, décodage par morceaux (mémoire : le 1080p décodé en entier ferait plusieurs Go)
        for c in range(0, 240, 40):
            frames += [vit_input(b) for b in to_bgr(decode_frames(out, seq, list(range(c, c + 40))))]
    cols, rows = seq.width // 8, seq.height // 8
    rec = 3 + cols * rows * 3
    mag, intra = [], []
    for t in range(240):
        b = raw[t * rec:(t + 1) * rec][3:].reshape(rows, cols, 3)
        mag.append(np.where(b[..., 0] == 2, np.hypot(b[..., 1], b[..., 2]), 0))
        intra.append(b[..., 0] == 1)
    return frames, np.stack(mag), np.stack(intra), same


def changed_patches(mag, intra, tau, w, h):
    blk = intra | (mag >= tau)
    px = np.repeat(np.repeat(blk, 8, 0), 8, 1)[:h, :w].astype(np.float32)
    return cv2.resize(px, (vt.GW, vt.GH), interpolation=cv2.INTER_AREA) > 0


def run_sequence(runner, frames, rois, changed, refresh):
    """Toutes les images dans l'ordre ; renvoie prédictions par image et jetons recalculés / RoI moyens."""
    runner.reset()
    preds, nq, nr, valid, prev = [], [], [], None, None
    with torch.inference_mode():
        for t, frame in enumerate(frames):
            roi = rois[t].reshape(-1)
            if refresh and t % refresh == 0 or valid is None:
                q = roi.copy()
            else:
                q = roi & (changed[t].reshape(-1) | ~(valid & prev))
            valid = q.copy() if (refresh and t % refresh == 0) or valid is None else (valid | q)
            prev = roi
            ri, qi = torch.from_numpy(np.where(roi)[0]), torch.from_numpy(np.where(q)[0])
            logits, boxes = runner(frame, ri, qi)
            conf = logits[0].softmax(-1)[:, 0].numpy()
            cx, cy, bw, bh = boxes[0].numpy().T
            preds.append(np.column_stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2, conf]))
            nq.append(len(qi)), nr.append(len(ri))
    return preds, float(np.mean(nq)), float(np.mean(nr))


def accuracy(tau, refresh, qps):
    torch.set_num_threads(4)
    os.makedirs(OUT, exist_ok=True)
    runner = CachedDrop(load_vit("V_drop"))
    rows = []
    for name in SEQS:
        seq = sequence(name)
        labels = load_labels(seq, 240)
        idx = list(range(4, 240, 8))
        for qp in qps:
            maps = np.load(os.path.join(NIGHT, "frames", f"{name}_{SENDER}_qp{qp}.npz"))["qp_maps"]
            frames, mag, intra, same = stream_and_motion(seq, qp, maps)
            rois = [vt.patch_mask(m, seq.width, seq.height) for m in maps]
            changed = [changed_patches(mag[t], intra[t], tau, seq.width, seq.height) for t in range(240)]
            size = os.path.getsize(os.path.join(NIGHT, "streams", f"{name}_{SENDER}_qp{qp}.hevc"))
            for method, ch, r in (("V_drop", [np.ones_like(c) for c in changed], 1), (f"V_drop_cache", changed, refresh)):
                preds, nq, nr = run_sequence(runner, frames, rois, ch, r)
                gt, pr = {}, {}
                for i in idx:
                    lab = labels[i][:, :4] / np.array([seq.width, seq.height] * 2, np.float32)
                    prot = np.repeat(np.repeat(maps[i] == 0, 64, 0), 64, 1)[:seq.height, :seq.width]
                    inside = np.array([prot[int(y0):int(np.ceil(y1)), int(x0):int(np.ceil(x1))].mean() >= 0.5
                                       for x0, y0, x1, y1 in labels[i][:, :4]], bool)
                    gt[str(i)], pr[str(i)] = (lab, inside, 1, 1), preds[i]
                everyone = {k: (b, np.ones(len(b), bool), w, h) for k, (b, _, w, h) in gt.items()}
                rows.append(dict(sequence=name, qp=qp, method=method, tau=tau, refresh=refresh, stream_identical=same,
                                 kbps=size * 8 / 240 * seq.fps / 1000, tokens_recomputed=nq, tokens_roi=nr,
                                 ap_all=score(everyone, pr, True)["ap"], ap_inside=score(gt, pr, True)["ap"]))
                print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
                pd.DataFrame(rows).to_csv(os.path.join(OUT, f"accuracy_tau{tau}_R{refresh}.csv"), index=False)
            del frames


def energy(tau, refresh, qp=37, block=40, rounds=6):
    from vcm.measure import IdleMeter, Stage
    torch.set_num_threads(4)
    runner = CachedDrop(load_vit("V_drop"))
    seqs = []
    for name in SEQS:  # 48 images consécutives par vidéo (après l'image 64, hors image de détection)
        seq = sequence(name)
        maps = np.load(os.path.join(NIGHT, "frames", f"{name}_{SENDER}_qp{qp}.npz"))["qp_maps"]
        frames, mag, intra, _ = stream_and_motion(seq, qp, maps)
        sel = range(64, 112)
        seqs.append(([frames[t] for t in sel], [vt.patch_mask(maps[t], seq.width, seq.height).reshape(-1) for t in sel],
                     [changed_patches(mag[t], intra[t], tau, seq.width, seq.height).reshape(-1) for t in sel]))
        del frames
    def run(cached):
        n = 0
        for xs, rois, chs in seqs:
            runner.reset()
            valid = prev = None
            for t, (x, roi, ch) in enumerate(zip(xs, rois, chs)):
                full = not cached or t % refresh == 0 or valid is None
                q = roi.copy() if full else roi & (ch | ~(valid & prev))
                valid = q.copy() if full else (valid | q)
                prev = roi
                runner(x, torch.from_numpy(np.where(roi)[0]), torch.from_numpy(np.where(q)[0]))
                n += 1
        return n
    rows, idle = [], IdleMeter(windows=3, window_s=1.0, settle_s=1.0)
    with torch.inference_mode():
        run(False), run(True)  # préchauffage
        for r in range(rounds):
            for name in (("V_drop", False), ("V_drop_cache", True))[:: 1 if r % 2 == 0 else -1]:
                power = idle.measure()
                with Stage(energy=True) as st:
                    n = run(name[1])
                u = st.usage
                rows.append(dict(config=name[0], round=r, frames=n, wall_ms=u.wall_s / n * 1000,
                                 net_mj=(u.gross_j - power[0] * u.wall_s) / n * 1000, idle_w=power[0]))
                print(rows[-1], flush=True)
                time.sleep(min(u.wall_s, 5))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, f"energy_tau{tau}_R{refresh}_qp{qp}.csv"), index=False)
    print(df.groupby("config")[["wall_ms", "net_mj"]].agg(["median", "std"]).round(2).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tau", type=int, required=True)
    ap.add_argument("--refresh", type=int, required=True)
    ap.add_argument("--qps", type=int, nargs="+", default=[32, 37, 42])
    ap.add_argument("--energy", action="store_true")
    a = ap.parse_args()
    energy(a.tau, a.refresh) if a.energy else accuracy(a.tau, a.refresh, a.qps)
