# Fichier : colab/4_comparaisons/vcm_vit_cache.py
# Amélioration énergétique de V_drop : CACHE DE LA RoI. V_drop recalcule chaque image tous les jetons de la RoI, même
# quand rien n'y a bougé. Ici, comme CodecSight (§ 3.3 : vecteurs de mouvement du flux, sans entraînement) et avec un
# cache de jetons comme Arena (§ III-C), on ne recalcule que les jetons de la RoI qui ont changé :
#   - patch couvert par un bloc dont le vecteur vaut au moins tau (quarts de pixel) ou codé intra ;
#   - patch entré dans la RoI depuis l'image précédente (pas d'état en cache) ;
#   - tous les patchs de la RoI toutes les R images (rafraîchissement, comme les images I de CodecSight).
# Les autres jetons de la RoI gardent leur état en cache (par couche). L'attention reste limitée à la RoI, comme V_drop :
# lire le cache ne coûte rien de plus. Les jetons de détection et le CLS sont toujours recalculés. Modèle V_drop, sans
# réentraînement. tau et R sont choisis sur le film de validation, puis mesurés sur les films de test.
# Usage : python vcm_vit_cache.py motion | check | tune | test --tau T --refresh R
import argparse
import glob
import os
import sys
import tempfile
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, "/content/vcm")  # sur Colab, tous les scripts sont copiés à plat dans /content/vcm
COLAB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # dossier colab/ du dépôt
sys.path[1:1] = [os.path.join(COLAB, d) for d in sorted(os.listdir(COLAB)) if d[:1].isdigit()]  # scripts voisins
import vcm_vit_tokens as T  # noqa: E402
from vcm_vit_dynamic import DynamicYolos  # noqa: E402

OUT = os.path.join(T.OUT, "cache")
TAUS = (1, 2, 4, 8)                   # quarts de pixel (1 = 0,25 px, le seuil de CodecSight)
REFRESH = (4, 8, 16, 32)              # 32 = jamais dans un clip de 32 images (seulement l'image 0)
N = T.GH * T.GW


# ---------- mouvement par patch, depuis les vecteurs du flux RoI réencodé (identique au flux gardé) ----------
def motion_one(path):
    import vcm_vit_baselines as VB
    d = np.load(path)
    w, h, stem = int(d["width"]), int(d["height"]), os.path.basename(path)[:-4]
    qp = int(d["qp"])
    with tempfile.TemporaryDirectory() as tmp:
        stream, mv = os.path.join(tmp, "s.hevc"), os.path.join(tmp, "mv.bin")
        VB.kvazaar(VB.frames_of(d), w, h, qp, stream, maps=list(d["qp_maps"]), mv=mv)
        same = open(stream, "rb").read() == d["roi_stream"].tobytes()
        raw = np.fromfile(mv, np.int32)
    cols, rows = w // 8, h // 8
    rec = 3 + cols * rows * 3
    changed = {tau: [] for tau in TAUS}
    for t in range(len(d["names"])):
        b = raw[t * rec:(t + 1) * rec][3:].reshape(rows, cols, 3)
        mag, intra = np.hypot(b[..., 1], b[..., 2]), b[..., 0] == 1
        for tau in TAUS:
            blk = intra | ((b[..., 0] == 2) & (mag >= tau))
            px = np.repeat(np.repeat(blk, 8, 0), 8, 1).astype(np.float32)
            changed[tau].append(cv2.resize(px, (T.GW, T.GH), interpolation=cv2.INTER_AREA) > 0)
    return stem, same, {f"tau{k}": np.stack(v) for k, v in changed.items()}


def extract_frames(paths):
    """Images d'origine HollywoodHeads nécessaires (l'archive est sur Drive ; seules celles du test étaient extraites)."""
    import zipfile
    import vcm_vit_baselines as VB
    names = {n + ".jpeg" for p in paths for n in np.load(p)["names"]}
    os.makedirs(VB.HH, exist_ok=True)
    with zipfile.ZipFile(VB.HH_ZIP) as z:
        for m in z.namelist():
            b = os.path.basename(m)
            if "JPEGImages/" in m and b in names and not os.path.exists(os.path.join(VB.HH, b)):
                open(os.path.join(VB.HH, b), "wb").write(z.read(m))


def motion():
    os.makedirs(OUT, exist_ok=True)
    for split in ("val", "test_sweep"):
        paths = sorted(glob.glob(os.path.join(T.NPZ, split, "*.npz")))
        extract_frames(paths)
        out, bad = {}, 0
        with Pool(12) as pool:
            for stem, same, ch in pool.imap_unordered(motion_one, paths):
                bad += not same
                for k, v in ch.items():
                    out[f"{stem}|{k}"] = v
        np.savez_compressed(os.path.join(OUT, f"motion_{split}.npz"), **out)
        print(f"{split} : {len(paths)} flux, {len(paths) - bad} identiques au flux gardé, {bad} différents", flush=True)


# ---------- V_drop avec cache de la RoI ----------
def load_vdrop():
    m = T.build_model("V_drop")
    m.load_state_dict(torch.load(os.path.join(T.OUT, "V_drop", "best.pt"), map_location="cpu"))
    return m.cuda().eval()


def masked_block(layer, h, keys):
    """Bloc YOLOS avec l'attention masquée de V_drop (vcm_vit_tokens.forward) : les clés hors RoI sont retirées AVANT
    le softmax (le bloc « softmax avec politique » de DynamicViT soustrait le maximum sur toutes les clés, y compris
    les clés exclues, et peut faire sous-déborder les poids de la RoI)."""
    import torch.nn.functional as F
    b, length, dim = h.shape
    att = layer.attention.attention
    heads = getattr(att, "num_attention_heads", 3)
    z = layer.layernorm_before(h)
    q, k, v = (f(z).view(b, length, heads, dim // heads).transpose(1, 2) for f in (att.query, att.key, att.value))
    ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=keys[:, None, None, :]).transpose(1, 2).reshape(b, length, dim)
    h = layer.attention.output.dense(ctx) + h
    return layer.output.dense(layer.intermediate(layer.layernorm_after(h))) + h


@torch.no_grad()
def step(model, x, roi, q, mem):
    """roi : (C, N) jetons de la RoI (clés de l'attention, comme V_drop) ; q : (C, N) jetons recalculés (sous-ensemble
    de roi) ; mem : états par couche (None = rien en cache). Les jetons de roi hors q reprennent leur état en cache."""
    vit = model.vit
    c = x.shape[0]
    ones = torch.ones(c, 1, dtype=torch.bool, device=x.device)
    keys = torch.cat([ones, roi, ones.expand(c, T.NDET)], 1)
    rec = torch.cat([ones, q, ones.expand(c, T.NDET)], 1)[..., None]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        h = vit.embeddings(x).float()
        new_mem = []
        for li, layer in enumerate(vit.encoder.layer):
            h = h if mem is None else torch.where(rec, h, mem[li])
            new_mem.append(h)
            h = masked_block(layer, h, keys).float()
        h = h if mem is None else torch.where(rec, h, mem[len(vit.encoder.layer)])
        new_mem.append(h)
        det = vit.layernorm(h)[:, -T.NDET:]
        return (model.class_labels_classifier(det).float(), model.bbox_predictor(det).sigmoid().float()), new_mem


def run_cached(model, frames, rois, changed, refresh):
    """Clips en parallèle, images dans l'ordre. Renvoie les sorties par image et (jetons recalculés, jetons RoI) moyens."""
    mem, valid, prev_roi, outs, nq, nr = None, None, None, [], [], []
    for t, (x, roi, ch) in enumerate(zip(frames, rois, changed)):
        if t % refresh == 0 or mem is None:
            q = roi.clone()
        else:
            q = roi & (ch | ~(valid & prev_roi))
        o, mem = step(model, x, roi, q, mem)
        valid = q if t % refresh == 0 or valid is None else (valid | q)
        prev_roi = roi
        outs.append(o)
        nq.append(float(q.float().sum(1).mean()))
        nr.append(float(roi.float().sum(1).mean()))
    return outs, float(np.mean(nq)), float(np.mean(nr))


def gflops_cached(n_q, n_roi, cfg):
    d, di = cfg.hidden_size, cfg.intermediate_size
    q, k = n_q + 1 + T.NDET, n_roi + 1 + T.NDET
    macs = n_q * 3 * T.P * T.P * d + cfg.num_hidden_layers * (q * 4 * d * d + q * 2 * d * di + 2 * q * k * d)
    return 2 * macs / 1e9


def clip_batches(split, qp=None, size=40):
    """(stems, images par t, masques RoI par t) ; split 'val' (images C_roi/val) ou 'test_sweep' (sweep/qpX/C_roi)."""
    paths = sorted(glob.glob(os.path.join(T.NPZ, split, f"*_qp{qp}.npz" if qp else "*.npz")))
    for i in range(0, len(paths), size):
        part = paths[i:i + size]
        stems = [os.path.basename(p)[:-4] for p in part]
        rois = []
        for p in part:
            d = np.load(p)
            rois.append(np.stack([T.patch_mask(m, int(d["width"]), int(d["height"])) for m in d["qp_maps"]]))
        folder = os.path.join(T.LOCAL, "C_roi", "val", "images") if split == "val" else \
            os.path.join(T.LOCAL, "sweep", f"qp{qp}", "C_roi", "images")
        frames, roi_t = [], []
        for t in range(32):
            frames.append(torch.stack([torch.from_numpy(np.ascontiguousarray(
                T.load_image(os.path.join(folder, f"{s}_{t:02d}.png")).transpose(2, 0, 1))) for s in stems]).cuda())
            roi_t.append(torch.from_numpy(np.stack([r[t].reshape(-1) for r in rois])).cuda())
        yield stems, frames, roi_t, rois, part


def evaluate(split, tau, refresh, qp=None):
    """AP (toutes les têtes et têtes de la RoI) et coût, pour un réglage. Têtes « dans la RoI » : même règle que le test."""
    from vcm_qp_split import score
    model = load_vdrop()
    motion_all = np.load(os.path.join(OUT, f"motion_{split}.npz"))
    preds, gt, nq, nr = {}, {}, [], []
    for stems, frames, rois_t, rois, part in clip_batches(split, qp):
        if tau is None:
            ch = [torch.ones_like(r) for r in rois_t]
        else:
            ch = [torch.from_numpy(np.stack([motion_all[f"{s}|tau{tau}"][t].reshape(-1) for s in stems])).cuda() for t in range(32)]
        outs, a, b = run_cached(model, frames, rois_t, ch, refresh)
        nq.append(a), nr.append(b)
        for t, (logits, boxes) in enumerate(outs):
            conf = logits.softmax(-1)[..., 0].cpu().numpy()
            for s, c_, bx in zip(stems, conf, boxes.cpu().numpy()):
                cx, cy, bw, bh = bx.T
                preds[f"{s}_{t:02d}"] = np.column_stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2, c_])
        for s, p in zip(stems, part):
            d = np.load(p)
            w, h, heads, maps = int(d["width"]), int(d["height"]), d["heads"], d["qp_maps"]
            for t in range(32):
                bx = heads[heads[:, 0] == t][:, 1:]
                bx = bx[(bx[:, 2] > bx[:, 0]) & (bx[:, 3] > bx[:, 1])]
                prot = np.repeat(np.repeat(maps[t] == 0, 64, 0), 64, 1)[:h, :w]
                inside = np.array([prot[int(y0):int(np.ceil(y1)), int(x0):int(np.ceil(x1))].mean() >= 0.5 for x0, y0, x1, y1 in bx], bool)
                gt[f"{s}_{t:02d}"] = (bx / np.array([w, h, w, h], np.float32), inside, 1, 1)
    everyone = {k: (b, np.ones(len(b), bool), w, h) for k, (b, _, w, h) in gt.items()}
    n_q, n_roi = float(np.mean(nq)), float(np.mean(nr))
    return dict(ap_all=score(everyone, preds, True)["ap"], ap_inside=score(gt, preds, True)["ap"], tokens_recomputed=n_q,
                tokens_roi=n_roi, gflops=gflops_cached(n_q, n_roi, model.config))


def check():
    """Sans cache (tau absent : tout recalculé) = V_drop exactement (forward masqué de vcm_vit_tokens)."""
    model = load_vdrop()
    stems, frames, rois_t, _, _ = next(clip_batches("test_sweep", 37, size=4))
    outs, _, _ = run_cached(model, frames[:3], rois_t[:3], [torch.ones_like(r) for r in rois_t[:3]], 1)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        ref = [T.forward(model, f, r)[0].float() for f, r in zip(frames[:3], rois_t[:3])]
    print("cache vide (tout recalculé) vs V_drop :", max((o[0] - r).abs().max().item() for o, r in zip(outs, ref)))


def tune():
    """Validation : V_drop sans cache, puis chaque (tau, R). Choix : le moins de calcul avec AP (têtes de la RoI)
    à 0,3 point au plus de V_drop sur la validation."""
    rows = [dict(tau=None, refresh=1, **evaluate("val", None, 1))]
    print(rows[-1], flush=True)
    for tau in TAUS:
        for r in REFRESH:
            rows.append(dict(tau=tau, refresh=r, **evaluate("val", tau, r)))
            print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
            pd.DataFrame(rows).to_csv(os.path.join(OUT, "tune_val.csv"), index=False)
    df = pd.DataFrame(rows)
    ref = df.iloc[0]
    ok = df[(df.ap_inside >= ref.ap_inside - 0.3) & (df.ap_all >= ref.ap_all - 0.3)]
    best = ok.sort_values("gflops").iloc[0]
    msg = (f"V_drop validation : RoI {ref.ap_inside:.1f}, toutes {ref.ap_all:.1f}, {ref.gflops:.2f} GFLOPs | choisi tau "
           f"{best.tau}, R {best.refresh} : RoI {best.ap_inside:.1f}, toutes {best.ap_all:.1f}, {best.gflops:.2f} GFLOPs")
    print(msg, flush=True)
    open(os.path.join(OUT, "choix.txt"), "w").write(msg + "\n")


def test(tau, refresh):
    """Films de test, balayage de QP : V_drop sans cache (référence, même code) et avec le réglage choisi."""
    sweep = pd.read_csv(os.path.join(T.NPZ, "sweep.csv"))
    rate = {qp: g["roi_bytes"].sum() * 8 / g.frames.sum() * 24 / 1000 for qp, g in sweep.groupby("qp")}
    rows = []
    for qp in sorted(sweep.qp.unique()):
        for name, (t_, r_) in (("V_drop", (None, 1)), (f"V_drop_cache_tau{tau}_R{refresh}", (tau, refresh))):
            rows.append(dict(method=name, qp=int(qp), kbps=rate[qp], **evaluate("test_sweep", t_, r_, qp)))
            print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
            pd.DataFrame(rows).to_csv(os.path.join(OUT, f"test_tau{tau}_R{refresh}.csv"), index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["motion", "check", "tune", "test"])
    ap.add_argument("--tau", type=int)
    ap.add_argument("--refresh", type=int)
    a = ap.parse_args()
    {"motion": motion, "check": check, "tune": tune, "test": lambda: test(a.tau, a.refresh)}[a.mode]()
