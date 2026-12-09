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
# Usage : python vcm_vit_reuse.py check | eval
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
    "arena_cl": "sweep_arena_cl", "arena_rgb01_cl": "sweep_arena_rgb01_cl",  # _cl : boucle fermée (arena_closed_masks)
    "ours": "sweep/qp{qp}/C_roi",  # notre flux RoI : image 0 entière puis jetons de notre carte de QP (ours_masks)
    # Améliorations (improve) : image clé (image 0) sans pénalité de fond, puis jetons de la RoI avec réutilisation
    "ourskf_A": "sweep_ourskf", "ourskf_B": "sweep_ourskf", "ourskf_C": "sweep_ourskf"}
N, L_ALL = T.GH * T.GW, 1 + T.GH * T.GW + T.NDET


def load_vfull(arm="V_full"):
    m = T.build_model(arm)
    m.load_state_dict(torch.load(os.path.join(T.OUT, arm, "best.pt"), map_location="cpu"))
    return m.cuda().eval()


def step(model, x, keep, mem):
    with torch.no_grad():
        return step_grad(model, x, keep, mem)


def step_grad(model, x, keep, mem):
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
    """Modèle `arm` (V_full, V_drop, ou un modèle entraîné avec mémoire) ; nom de test suffixé si ce n'est pas V_full."""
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


def box_mask(boxes, w, h, m=1):
    """Patchs (grille du ViT) couverts par les boîtes de l'émetteur (pixels), élargis de m patchs (comme Arena)."""
    sel = np.zeros((T.GH, T.GW), bool)
    for x0, y0, x1, y1 in boxes:
        c0, r0 = int(x0 / w * T.W) // T.P - m, int(y0 / h * T.H) // T.P - m
        c1, r1 = int(x1 / w * T.W) // T.P + 1 + m, int(y1 / h * T.H) // T.P + 1 + m
        sel[max(r0, 0):max(r1, 0), max(c0, 0):max(c1, 0)] = True
    return sel


def improve_one(job):
    """Notre flux avec image clé de qualité pleine (carte de l'image 0 à 0), vecteurs écrits ; trois masques :
    A = notre masque actuel (carte de QP + anneau) ; B = patchs des boîtes suivies de l'émetteur (le récepteur les
    retrouve avec le même suiveur et les mêmes vecteurs : seules les boîtes de l'image de détection sont à envoyer) ;
    C = B + blocs qui bougent ou sont codés intra dans l'image (têtes que l'émetteur a manquées)."""
    import tempfile
    import vcm_vit_baselines as VB
    path, qp = job
    d = np.load(path)
    w, h, stem = int(d["width"]), int(d["height"]), os.path.basename(path)[:-4]
    maps = d["qp_maps"].copy()
    maps[0] = 0
    with tempfile.TemporaryDirectory() as tmp:
        stream, mv = os.path.join(tmp, "s.hevc"), os.path.join(tmp, "mv.bin")
        size = VB.kvazaar(VB.frames_of(d), w, h, qp, stream, maps=list(maps), mv=mv)
        VB.decode_to_png(stream, w, h, os.path.join(T.LOCAL, "sweep_ourskf", f"qp{qp}", "images"), stem)
        raw = np.fromfile(mv, np.int32)
    cols, rows_ = w // 8, h // 8
    rec = 3 + cols * rows_ * 3
    sb = d["sender_boxes"]
    out = {"A": [], "B": [], "C": []}
    for t in range(len(d["names"])):
        if t == 0:
            for k in out:
                out[k].append(np.ones((T.GH, T.GW), bool))
            continue
        blocks = raw[t * rec:(t + 1) * rec][3:].reshape(rows_, cols, 3)
        moving = ((np.hypot(blocks[..., 1], blocks[..., 2]) >= 1) & (blocks[..., 0] == 2)) | (blocks[..., 0] == 1)
        mov = cv2_resize_any(np.repeat(np.repeat(moving, 8, 0), 8, 1))
        b = box_mask(sb[sb[:, 0] == t][:, 1:], w, h)
        out["A"].append(T.patch_mask(d["qp_maps"][t], w, h))
        out["B"].append(b)
        out["C"].append(b | mov)
    return stem, size, len(d["names"]), {k: np.stack(v) for k, v in out.items()}


def cv2_resize_any(pixels):
    import cv2
    return cv2.resize(pixels.astype(np.float32), (T.GW, T.GH), interpolation=cv2.INTER_AREA) > 0


def improve():
    from multiprocessing import Pool
    import vcm_vit_baselines as VB
    masks, rows = {"A": {}, "B": {}, "C": {}}, []
    jobs = [(p, qp) for qp in VB.qps() for p in VB.test_npz(qp)]
    with Pool(12) as pool:
        for n, (stem, size, frames, m) in enumerate(pool.imap_unordered(improve_one, jobs), 1):
            rows.append(dict(stem=stem, qp=int(stem.rsplit("_qp", 1)[1]), bytes=size, frames=frames,
                             **{f"kept_{k}": float(v[1:].mean()) for k, v in m.items()}))
            for k in masks:
                masks[k][stem] = m[k]
            if n % 100 == 0:
                print(f"amélioration : {n}/{len(jobs)} flux", flush=True)
    df = pd.DataFrame(rows)
    for k in masks:
        df.to_csv(os.path.join(B, f"ourskf_{k}_streams.csv"), index=False)
        np.savez_compressed(os.path.join(B, f"ourskf_{k}_masks.npz"), **masks[k])
    print("patchs gardés (hors image clé) :", {k: round(df[f"kept_{k}"].mean(), 3) for k in masks}, flush=True)


# ---------- variante D : notre récepteur entraîné à se servir de la mémoire (comme Arena, § III-F) ----------
class PairSet(torch.utils.data.Dataset):
    """Paire (image clé, image t) : image 0 du flux uniforme (identique à l'image clé pleine qualité de notre flux
    amélioré : même image I, même QP, carte nulle), puis image t (1 à 31) du flux RoI avec le masque de jetons `kind`
    (B = boîtes suivies de l'émetteur, A = carte de QP + anneau). Étiquettes : toutes les têtes de l'image t (la
    mémoire porte le reste de la scène). Retournement horizontal identique sur les deux images."""

    def __init__(self, split, kind, train):
        self.npz = sorted(glob.glob(os.path.join(T.NPZ, split, "*.npz")))
        self.split, self.kind, self.train = split, kind, train
        self.meta = {}

    def __len__(self):
        return len(self.npz) * 31

    def __getitem__(self, k):
        import random
        path = self.npz[k // 31]
        stem = os.path.basename(path)[:-4]
        t = 1 + (k % 31)
        if stem not in self.meta:
            d = np.load(path)
            self.meta[stem] = (int(d["width"]), int(d["height"]), d["qp_maps"], d["sender_boxes"])
        w, h, maps, sb = self.meta[stem]
        key = os.path.join(T.LOCAL, "B_uniform", self.split, "images", f"{stem}_00.png")
        cur = os.path.join(T.LOCAL, "C_roi", self.split, "images", f"{stem}_{t:02d}.png")
        mask = box_mask(sb[sb[:, 0] == t][:, 1:], w, h) if self.kind == "B" else T.patch_mask(maps[t], w, h)
        boxes = T.read_labels(cur.replace("/images/", "/labels/")[:-4] + ".txt")
        a, b = T.load_image(key), T.load_image(cur)
        if self.train and random.random() < 0.5:
            a, b, mask = a[:, ::-1], b[:, ::-1], mask[:, ::-1]
            boxes = np.column_stack([1 - boxes[:, 2], boxes[:, 1], 1 - boxes[:, 0], boxes[:, 3]]) if len(boxes) else boxes
        boxes = np.clip(boxes, 0, 1).reshape(-1, 4)
        cxcywh = np.column_stack([(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2,
                                  boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]]).astype(np.float32)
        f = lambda im: torch.from_numpy(np.ascontiguousarray(im.transpose(2, 0, 1)))
        return f(a), f(b), torch.from_numpy(np.ascontiguousarray(mask.reshape(-1))), \
            {"class_labels": torch.zeros(len(cxcywh), dtype=torch.long), "boxes": torch.from_numpy(cxcywh)}


def pair_collate(batch):
    return (torch.stack([b[0] for b in batch]), torch.stack([b[1] for b in batch]), torch.stack([b[2] for b in batch]),
            [b[3] for b in batch])


def train_mem(kind="B", epochs=10, batch=32, lr=5e-5, workers=5, patience=3, min_delta=0.2, limit=None, tag=None):
    """Départ V_full, même optimiseur que V_full / V_drop (AdamW, 5e-5 pour le ViT, 1e-4 pour les têtes, cosinus),
    validation sur le film de validation à chaque époque (paires, réutilisation), arrêt anticipé, meilleure époque."""
    import math, random, time
    from vcm_qp_split import score
    torch.manual_seed(0), random.seed(0), np.random.seed(0)
    arm = tag or f"V_mem{kind}"
    run = os.path.join(T.OUT, arm)
    os.makedirs(run, exist_ok=True)
    model = load_vfull("V_full").train()
    loader = torch.utils.data.DataLoader(PairSet("train", kind, True), batch_size=batch, shuffle=True, num_workers=workers,
                                         collate_fn=pair_collate, drop_last=True, persistent_workers=True, pin_memory=True)
    val = PairSet("val", kind, False)
    val_idx = list(range(0, len(val), 4))  # une paire sur 4 du film de validation
    opt = torch.optim.AdamW([{"params": [p for n, p in model.named_parameters() if n.startswith("vit.")], "lr": lr},
                             {"params": [p for n, p in model.named_parameters() if not n.startswith("vit.")], "lr": lr * 2}],
                            weight_decay=1e-4)
    steps, warm = epochs * len(loader), len(loader)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s_: min(1, (s_ + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s_, steps) / steps)))

    def log(line):
        print(line, flush=True)
        with open(os.path.join(run, "log.txt"), "a") as f:
            f.write(line + "\n")

    def val_ap():
        model.eval()
        preds, gt = {}, {}
        with torch.no_grad():
            for i in range(0, len(val_idx), 64):
                items = [val[j] for j in val_idx[i:i + 64]]
                a, b, m, labels = pair_collate(items)
                _, mem = step(model, a.cuda(), torch.ones_like(m).bool().cuda(), None)
                (logits, boxes), _ = step(model, b.cuda(), m.bool().cuda(), mem)
                conf = logits.softmax(-1)[..., 0].cpu().numpy()
                for j, c_, bx, lab in zip(val_idx[i:i + 64], conf, boxes.cpu().numpy(), labels):
                    cx, cy, bw, bh = bx.T
                    preds[str(j)] = np.column_stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2, c_])
                    lb = lab["boxes"].numpy()
                    gt[str(j)] = (np.column_stack([lb[:, 0] - lb[:, 2] / 2, lb[:, 1] - lb[:, 3] / 2, lb[:, 0] + lb[:, 2] / 2,
                                                   lb[:, 1] + lb[:, 3] / 2]), np.ones(len(lb), bool), 1, 1)
        model.train()
        r = score(gt, preds, True)
        return round(r["ap"], 1), round(r["ap50"], 1)

    if not limit:
        ap0 = val_ap()
        log(f"{arm} départ V_full, masque {kind}, val avant entraînement {ap0}")
    best, bad = -1.0, 0
    for epoch in range(1, epochs + 1):
        t0, tot, n = time.time(), 0.0, 0
        for i, (a, b, m, labels) in enumerate(loader):
            a, b, m = a.cuda(non_blocking=True), b.cuda(non_blocking=True), m.cuda(non_blocking=True).bool()
            labels = [{k: v.cuda() for k, v in l.items()} for l in labels]
            _, mem = step(model, a, torch.ones_like(m), None)          # image clé : sans gradient (mémoire)
            (logits, boxes), _ = step_grad(model, b, m, mem)          # image t : gradient
            loss, _, _ = model.loss_function(logits, labels, b.device, boxes, model.config, None, None)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
            opt.step()
            sched.step()
            tot, n = tot + loss.item(), n + 1
            if limit and i + 1 >= limit:
                return (time.time() - t0) / n
        ap = val_ap()
        line = f"{arm} epoch {epoch}/{epochs} loss {tot / n:.3f} {time.time() - t0:.0f}s val {ap}"
        if ap[0] > best + min_delta:
            best, bad = ap[0], 0
            torch.save(model.state_dict(), os.path.join(run, "best.pt"))
            line += " best"
        else:
            bad += 1
        log(line)
        if bad >= patience:
            log(f"{arm} décision : pas de progrès de plus de {min_delta} AP depuis {patience} époques, arrêt (meilleur {best})")
            break


def ours_masks():
    """Notre récepteur avec la même réutilisation : image 0 calculée entière, ensuite seulement les patchs de notre RoI
    (masque de V_drop : blocs au QP de base + un anneau), les autres positions gardent leur état mémorisé."""
    masks, rows = {}, []
    for p in sorted(glob.glob(os.path.join(T.NPZ, "test_sweep", "*.npz"))):
        d = np.load(p)
        w, h, stem = int(d["width"]), int(d["height"]), os.path.basename(p)[:-4]
        m = np.stack([T.patch_mask(d["qp_maps"][i], w, h) for i in range(len(d["names"]))])
        m[0] = True
        masks[stem] = m
        rows.append(dict(stem=stem, qp=int(d["qp"]), bytes=len(d["roi_stream"]), frames=len(d["names"]), kept=float(m[1:].mean())))
    np.savez_compressed(os.path.join(B, "ours_masks.npz"), **masks)
    pd.DataFrame(rows).to_csv(os.path.join(B, "ours_streams.csv"), index=False)
    print("nos masques :", len(masks), "clips, patchs gardés", round(float(np.mean([r["kept"] for r in rows])), 3), flush=True)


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
    ap.add_argument("mode", choices=["check", "eval", "arena_closed", "ours", "improve", "train_mem", "time_mem"])
    ap.add_argument("--kind", default="B")
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--tag")
    ap.add_argument("--arm", default="V_full")
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    m = a.mode
    if m == "arena_closed":
        for sc in ("rgb01", "u8"):
            arena_closed_masks(sc)
    elif m == "ours":
        ours_masks()
        evaluate()
    elif m == "improve":
        improve()
    elif m == "eval":
        evaluate(a.arm, a.only)
    elif m == "train_mem":
        train_mem(a.kind, epochs=a.epochs, lr=a.lr, tag=a.tag)
    elif m == "time_mem":
        print("s/pas :", round(train_mem(a.kind, limit=20), 2), flush=True)
    else:
        check()
