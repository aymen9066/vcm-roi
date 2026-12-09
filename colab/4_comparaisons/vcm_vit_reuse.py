# Fichier : colab/4_comparaisons/vcm_vit_reuse.py
# Arena et CodecSight avec RÉUTILISATION des jetons sautés, comme dans leurs systèmes (le 1er essai les jetait) :
#   Arena (§ III-B, III-C) : image clé entière ; ensuite seuls les patchs choisis passent dans le ViT, les autres
#     positions sont remplies par les « memory token pools » (jetons gardés des images précédentes), mis à jour à
#     chaque image et remis à zéro à l'image clé. Le module MFR (décodeur appris, propre à leur Faster R-CNN) n'est pas
#     reproduit (pas de code public).
#   CodecSight (§ 3.3-3.4) : seuls les patchs dynamiques passent dans le ViT ; les régions statiques restent connues
#     par le contexte des images précédentes (cache réutilisé). Pour un détecteur image par image, l'équivalent est de
#     réutiliser le dernier état calculé à chaque position statique. Sans entraînement, comme le papier.
# Adaptation à YOLOS (jetons de détection DANS l'encodeur) : à chaque couche, les jetons choisis, le CLS et les 100
# jetons de détection sont recalculés ; les autres positions gardent leur état mémorisé à cette couche (clés et valeurs
# mises en cache) ; les jetons recalculés voient toute la séquence. Modèle : V_full (entraîné sur images entières).
# Coût compté : projections et MLP pour les seules lignes recalculées, attention de ces lignes sur toute la séquence.
# Usage : python vcm_vit_reuse.py check | arena_closed | eval [--only arena_cl ...]
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, "/content/vcm")  # sur Colab, tous les scripts sont copiés à plat dans /content/vcm
COLAB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # dossier colab/ du dépôt
sys.path[1:1] = [os.path.join(COLAB, d) for d in sorted(os.listdir(COLAB)) if d[:1].isdigit()]  # scripts voisins
import vcm_vit_tokens as T  # noqa: E402
from vcm_vit_dynamic import DynamicYolos  # noqa: E402  (bloc YOLOS écrit à la main, vérifié = Hugging Face)

B = os.path.join(T.OUT, "baselines")
RULES = {  # règle -> dossier d'images décodées (flux propre à la règle), fichier de masques
    "codecsight_mv": "sweep_cs", "codecsight": "sweep_cs", "arena": "sweep_arena", "arena_rgb01": "sweep_arena_rgb01",
    "arena_cl": "sweep_arena_cl", "arena_rgb01_cl": "sweep_arena_rgb01_cl"}  # _cl : boucle fermée (arena_closed_masks)
N, L_ALL = T.GH * T.GW, 1 + T.GH * T.GW + T.NDET


def load_vfull(arm="V_full"):
    m = T.build_model(arm)
    m.load_state_dict(torch.load(os.path.join(T.OUT, arm, "best.pt"), map_location="cpu"))
    return m.cuda().eval()


@torch.no_grad()
def step(model, x, keep, mem):
    """Une image pour C clips : x (C, 3, H, W), keep (C, N) bool (patchs recalculés), mem : états mémorisés par couche
    (None à l'image clé). Renvoie (logits, boîtes) et la nouvelle mémoire."""
    vit = model.vit
    c = x.shape[0]
    ones = torch.ones(c, 1, dtype=torch.bool, device=x.device)
    q = torch.cat([ones, keep, ones.expand(c, T.NDET)], 1)[..., None]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        h = vit.embeddings(x).float()
        new_mem = []
        for li, layer in enumerate(vit.encoder.layer):
            h = h if mem is None else torch.where(q, h, mem[li])
            new_mem.append(h)
            h = DynamicYolos.block(layer, h).float()
        h = h if mem is None else torch.where(q, h, mem[len(vit.encoder.layer)])
        new_mem.append(h)
        det = vit.layernorm(h)[:, -T.NDET:]
        return (model.class_labels_classifier(det).float(), model.bbox_predictor(det).sigmoid().float()), new_mem


def run_clips(model, frames_by_t, masks_by_t):
    mem, outs, rows = None, [], []
    for x, keep in zip(frames_by_t, masks_by_t):
        o, mem = step(model, x, keep, mem)
        outs.append(o)
        rows.append(float(keep.float().sum(1).mean()))
    return outs, float(np.mean(rows))


def gflops_reuse(rows, cfg):
    d, di = cfg.hidden_size, cfg.intermediate_size
    n_q = rows + 1 + T.NDET
    macs = rows * 3 * T.P * T.P * d + cfg.num_hidden_layers * (n_q * 4 * d * d + n_q * 2 * d * di + 2 * n_q * L_ALL * d)
    return 2 * macs / 1e9


def clip_tensors(images, masks, stems):
    """Images groupées par indice d'image t sur tous les clips (même ordre de clips)."""
    frames, keeps = [], []
    for t in range(32):
        paths = [images[(s, t)] for s in stems]
        frames.append(torch.stack([torch.from_numpy(np.ascontiguousarray(T.load_image(p).transpose(2, 0, 1))) for p in paths]).cuda())
        keeps.append(torch.from_numpy(np.stack([masks[s][t].reshape(-1) for s in stems])).cuda())
    return frames, keeps


def check():
    """1) masques pleins : la réutilisation redonne exactement V_full ; 2) masque partiel : les positions non
    recalculées gardent bien leur état mémorisé (sortie différente mais finie)."""
    model = load_vfull()
    imgs = sorted(glob.glob(os.path.join(T.LOCAL, "sweep", "qp37", "B_uniform", "images", "0000_qp37_*.png")))[:3]
    x = torch.stack([torch.from_numpy(np.ascontiguousarray(T.load_image(p).transpose(2, 0, 1))) for p in imgs]).cuda()
    frames = [x[i:i + 1] for i in range(3)]
    full = [torch.ones(1, N, dtype=torch.bool, device="cuda")] * 3
    outs, _ = run_clips(model, frames, full)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        ref = [T.forward(model, f)[0].float() for f in frames]
    print("masques pleins vs V_full (logits) :", max((o[0] - r).abs().max().item() for o, r in zip(outs, ref)))
    part = [full[0], torch.rand(1, N, device="cuda") < 0.3, torch.rand(1, N, device="cuda") < 0.3]
    outs2, rows = run_clips(model, frames, part)
    print("masque partiel : image 0 identique", (outs2[0][0] - outs[0][0]).abs().max().item(),
          "| images 1-2 différentes", round((outs2[2][0] - outs[2][0]).abs().max().item(), 3), "| lignes moyennes", round(rows))
    print("GFLOPs : tout recalculé", round(gflops_reuse(N, model.config), 2), "| 30 %", round(gflops_reuse(0.3 * N, model.config), 2))


def evaluate(arm="V_full", only=None):
    """Modèle `arm` (V_full par défaut) ; nom de test suffixé si ce n'est pas V_full."""
    from vcm_qp_split import score, truth
    model = load_vfull(arm)
    suffix = "" if arm == "V_full" else "_" + arm
    out = os.path.join(B, "eval_reuse.csv")
    rows = pd.read_csv(out).to_dict("records") if os.path.exists(out) else []
    done = {(r["test"], r["qp"]) for r in rows}
    qps = sorted(pd.read_csv(os.path.join(T.NPZ, "sweep.csv")).qp.unique())
    for rule, folder in RULES.items():
        if only and rule not in only:
            continue
        with np.load(os.path.join(B, f"{rule}_masks.npz")) as z:
            masks = {k: z[k] for k in z.files}
        streams = pd.read_csv(os.path.join(B, f"{rule}_streams.csv"))
        for qp in qps:
            if (f"{rule}_reuse{suffix}", qp) in done:
                continue
            s = streams[streams.qp == qp]
            kbps = s.bytes.sum() * 8 / s.frames.sum() * 24 / 1000
            sub = folder.format(qp=qp) if "{qp}" in folder else os.path.join(folder, f"qp{qp}")
            paths = sorted(glob.glob(os.path.join(T.LOCAL, sub, "images", "*.png")))
            images = {(os.path.basename(p)[:-7], int(p[-6:-4])): p for p in paths}
            stems = sorted({k[0] for k in images})
            preds, rows_all = {}, []
            for i in range(0, len(stems), 40):  # 40 clips à la fois
                part = stems[i:i + 40]
                frames, keeps = clip_tensors(images, masks, part)
                outs, r = run_clips(model, frames, keeps)
                rows_all.append(r)
                for t, (logits, boxes) in enumerate(outs):
                    conf = logits.softmax(-1)[..., 0].cpu().numpy()
                    for s_, c_, bx in zip(part, conf, boxes.cpu().numpy()):
                        cx, cy, bw, bh = bx.T
                        preds[f"{s_}_{t:02d}"] = np.column_stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2, c_])
                del frames, keeps
            rec = float(np.mean(rows_all))
            gt = {k: (b / np.array([w, h, w, h], np.float32), inside, 1, 1) for k, (b, inside, w, h) in truth(qp).items()}
            everyone = {k: (b, np.ones(len(b), bool), w, h) for k, (b, _, w, h) in gt.items()}
            for heads, g, group in (("all", everyone, True), ("inside", gt, True), ("outside", gt, False)):
                rows.append(dict(model=arm, test=f"{rule}_reuse{suffix}", stream=rule, qp=int(qp), kbps=kbps, kept_patches=rec,
                                 coarse_tokens=0, gflops=gflops_reuse(rec, model.config), heads=heads, **score(g, preds, group)))
            print({k: (round(v, 1) if isinstance(v, float) else v) for k, v in rows[-3].items()}, flush=True)
            pd.DataFrame(rows).to_csv(out, index=False)


def arena_closed_masks(scale):
    """Arena en boucle fermée : les patchs de l'image t viennent des détections d'ARENA LUI-MÊME (V_full + réutilisation)
    sur l'image t-1 (seuil 0,25), plus les patchs qui changent (images d'origine), tirage p = 0,9 ; image 0 entière.
    La boucle tourne sur les images du flux uniforme au même QP (approximation : pas d'encodage/décodage image par
    image du flux Arena). Les masques servent ensuite à encoder le flux Arena (vcm_vit_baselines.arena_from_masks)."""
    import cv2
    import vcm_vit_baselines as VB
    model = load_vfull()
    masks = {}
    for qp in sorted(pd.read_csv(os.path.join(T.NPZ, "sweep.csv")).qp.unique()):
        paths = VB.test_npz(qp)
        stems = [os.path.basename(p)[:-4] for p in paths]
        for i in range(0, len(stems), 40):
            part, ppart = stems[i:i + 40], paths[i:i + 40]
            luma = []
            for p in ppart:
                d = np.load(p)
                h = int(d["height"])
                luma.append([cv2.resize(f[:h], (T.W, T.H), interpolation=cv2.INTER_AREA) for f in VB.frames_of(d)])
            rngs = [np.random.default_rng(int(s_[:4]) * 100 + qp) for s_ in part]
            mem, prev, ms = None, None, [[] for _ in part]
            for t in range(32):
                x = torch.stack([torch.from_numpy(np.ascontiguousarray(T.load_image(os.path.join(
                    T.LOCAL, "sweep", f"qp{qp}", "B_uniform", "images", f"{s_}_{t:02d}.png")).transpose(2, 0, 1))) for s_ in part]).cuda()
                if t == 0:
                    m = [np.ones((T.GH, T.GW), bool) for _ in part]
                else:
                    m = [VB.pps(prev[j], luma[j][t - 1], luma[j][t], rngs[j], VB.ARENA_F_SCALE[scale]) for j in range(len(part))]
                for j in range(len(part)):
                    ms[j].append(m[j])
                (logits, boxes), mem = step(model, x, torch.from_numpy(np.stack([a.reshape(-1) for a in m])).cuda(), mem)
                conf = logits.softmax(-1)[..., 0].cpu().numpy()
                bx = boxes.cpu().numpy()
                prev = []
                for j in range(len(part)):
                    sel = bx[j][conf[j] >= 0.25]
                    cx, cy, bw, bh = sel.T if len(sel) else (np.zeros(0),) * 4
                    prev.append(np.column_stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2]))
            for j, s_ in enumerate(part):
                masks[s_] = np.stack(ms[j])
        print(f"boucle fermée {scale} QP {qp} : patchs gardés {np.mean([masks[s_][1:].mean() for s_ in stems]):.3f}", flush=True)
    name = "arena_cl" if scale == "u8" else "arena_rgb01_cl"
    np.savez_compressed(os.path.join(B, f"{name}_masks.npz"), **masks)
    VB.arena_from_masks(name, masks)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["check", "eval", "arena_closed"])
    ap.add_argument("--arm", default="V_full")
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    if a.mode == "arena_closed":
        for sc in ("rgb01", "u8"):
            arena_closed_masks(sc)
    elif a.mode == "eval":
        evaluate(a.arm, a.only)
    else:
        check()
