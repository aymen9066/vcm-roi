# Fichier : colab/3_vit_jetons_roi/vcm_vit_tokens.py
# Test ViT « le récepteur ne calcule que la RoI » : YOLOS-Tiny (COCO) affiné sur HollywoodHeads, avec abandon des
# patchs 16x16 hors de la RoI de l'émetteur. La carte de QP du flux RoI (gratuite au récepteur) dit quels patchs garder.
#   V_full : affiné sur les images du flux uniforme, image entière.
#   V_drop : affiné moitié sur uniforme image entière, moitié sur flux RoI avec les patchs hors RoI abandonnés. Dans ce
#            cas, les têtes qui tombent surtout dans les patchs abandonnés sont retirées des étiquettes (leçon du test
#            YOLO : demander au modèle des têtes invisibles le rend moins sûr de lui partout).
#   V_mix  : comme V_drop, mais le fond n'est pas abandonné : il est vu en jetons grossiers (image réduite 2x, un jeton
#            couvre 32x32 px), plus un vecteur d'échelle appris. Le fond à QP de base + 12 a déjà perdu ses détails fins,
#            le regarder en basse résolution coûte 4x moins pour presque rien de perdu. Étiquettes en mode RoI : on garde
#            les têtes du fond assez grandes pour rester visibles (côté >= 48 px), on retire les petites.
# Abandon = masque d'attention : les jetons gardés et les jetons de détection ne voient jamais les jetons abandonnés,
# ce qui donne exactement la sortie d'un modèle qui ne les calcule pas. Le coût (GFLOPs) est compté sur les jetons gardés.
# Usage : python vcm_vit_tokens.py train --arm V_full|V_drop|V_mix --epochs 15
#         python vcm_vit_tokens.py check          (forward masqué = forward Hugging Face, temps d'une époque)
#         python vcm_vit_tokens.py eval            (balayage de test, sortie Drive vcm_roi_colab/vit/eval.csv)
import argparse
import glob
import math
import os
import random
import sys
import time

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

LOCAL, NPZ = "/content/qp_data", "/content/npz"
D = "/content/drive/MyDrive/vcm_roi_colab"
OUT = os.path.join(D, "vit")
W, H, P = 640, 288, 16                     # entrée fixe (HollywoodHeads ~528x224), 40x18 = 720 patchs
GW, GH = W // P, H // P
CW, CH = GW // 2, GH // 2                  # grille grossière du fond (V_mix) : 20x9 jetons de 32x32 px
SMALL_HEAD = 48                             # V_mix : têtes du fond gardées dans les étiquettes si côté >= 48 px
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
DILATE = 1                                  # un anneau de patchs autour de la RoI, pour le contexte
NDET = 100


# ---------- masques de patchs à partir de la carte de QP ----------
def patch_mask(qp_map, w, h):
    """Patchs (GH x GW, après redimensionnement en W x H) qui touchent une LCU au QP de base, plus un anneau."""
    protected = np.repeat(np.repeat(qp_map == 0, 64, 0), 64, 1)[:h, :w].astype(np.float32)
    small = cv2.resize(protected, (GW, GH), interpolation=cv2.INTER_AREA) > 0
    if DILATE:
        small = cv2.dilate(small.astype(np.uint8), np.ones((2 * DILATE + 1,) * 2, np.uint8)) > 0
    return small


_maps = {}


def qp_map(split, stem, i):
    """Carte de QP de l'image i du clip (split train / val / test_sweep ; stem 0000, ou 0000_qp37 pour le test)."""
    if (split, stem) not in _maps:
        d = np.load(os.path.join(NPZ, split, stem + ".npz"))
        _maps[(split, stem)] = (d["qp_maps"], int(d["width"]), int(d["height"]))
    maps, w, h = _maps[(split, stem)]
    return maps[i], w, h


def mask_for(image_path):
    split = "train" if "/train/" in image_path else "val" if "/val/" in image_path else "test_sweep"
    stem, i = os.path.basename(image_path)[:-4].rsplit("_", 1)
    m, w, h = qp_map(split, stem, int(i))
    return patch_mask(m, w, h)


# ---------- données ----------
def read_labels(path):
    """Étiquettes YOLO (cx cy w h normalisés) -> x0 y0 x1 y1 normalisés."""
    a = np.loadtxt(path, ndmin=2) if os.path.exists(path) and os.path.getsize(path) else np.zeros((0, 5))
    cx, cy, bw, bh = a[:, 1], a[:, 2], a[:, 3], a[:, 4]
    return np.column_stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2]).astype(np.float32)


def load_image(path, size=False):
    raw = cv2.imread(path)
    im = cv2.resize(raw[..., ::-1], (W, H), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255
    return ((im - MEAN) / STD, raw.shape[:2]) if size else (im - MEAN) / STD


def coarse_from(fine):
    """Jetons grossiers du fond : une case 2x2 de patchs fins, gardée si au moins un de ses 4 patchs est abandonné."""
    return ~fine.reshape(CH, 2, CW, 2).all(axis=(1, 3))


def mix_mask(fine):
    return np.concatenate([fine.reshape(-1), coarse_from(fine).reshape(-1)])


FULL_MIX = np.concatenate([np.ones(GH * GW, bool), np.zeros(CH * CW, bool)])


def kept_fraction(boxes, mask):
    """Part de chaque boîte (normalisée) qui tombe dans les patchs gardés."""
    full = np.repeat(np.repeat(mask, P, 0), P, 1)
    out = []
    for x0, y0, x1, y1 in boxes:
        a, b = int(x0 * W), int(math.ceil(x1 * W))
        c, d = int(y0 * H), int(math.ceil(y1 * H))
        region = full[max(c, 0):max(d, c + 1), max(a, 0):max(b, a + 1)]
        out.append(region.mean() if region.size else 0)
    return np.array(out)


class TrainSet(torch.utils.data.Dataset):
    def __init__(self, split, arm):
        self.images = sorted(glob.glob(os.path.join(LOCAL, "B_uniform", split, "images", "*.png")))
        self.arm, self.train = arm, split == "train"

    def __len__(self):
        return len(self.images)

    def __getitem__(self, k):
        path = self.images[k]
        drop = self.arm in ("V_drop", "V_mix") and (random.random() < 0.5 if self.train else k % 2 == 1)
        if drop:
            path = path.replace("/B_uniform/", "/C_roi/")
        boxes = read_labels(path.replace("/images/", "/labels/")[:-4] + ".txt")
        image, (h0, w0) = load_image(path, size=True)
        mask = mask_for(path) if drop else np.ones((GH, GW), bool)
        if drop and len(boxes):
            keep = kept_fraction(boxes, mask) >= 0.5
            if self.arm == "V_mix":
                keep |= np.sqrt((boxes[:, 2] - boxes[:, 0]) * w0 * (boxes[:, 3] - boxes[:, 1]) * h0) >= SMALL_HEAD
            boxes = boxes[keep]
        if self.train and random.random() < 0.5:
            image, mask = image[:, ::-1], mask[:, ::-1]
            boxes = np.column_stack([1 - boxes[:, 2], boxes[:, 1], 1 - boxes[:, 0], boxes[:, 3]]) if len(boxes) else boxes
        boxes = np.clip(boxes, 0, 1).reshape(-1, 4)
        cxcywh = np.column_stack([(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2,
                                  boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]]).astype(np.float32)
        return (torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))),
                torch.from_numpy(np.ascontiguousarray((mix_mask(mask) if drop else FULL_MIX) if self.arm == "V_mix"
                                                      else mask.reshape(-1))),
                {"class_labels": torch.zeros(len(cxcywh), dtype=torch.long), "boxes": torch.from_numpy(cxcywh)})


def collate(batch):
    return torch.stack([b[0] for b in batch]), torch.stack([b[1] for b in batch]), [b[2] for b in batch]


# ---------- modèle ----------
def build_model(arm=None):
    from transformers import YolosForObjectDetection
    coco = YolosForObjectDetection.from_pretrained("hustvl/yolos-tiny")
    model = YolosForObjectDetection.from_pretrained("hustvl/yolos-tiny", num_labels=1, ignore_mismatched_sizes=True)
    # Tête de classe : on part de la tête COCO, lignes « person » (1) et « pas d'objet » (91)
    src, dst = coco.class_labels_classifier.layers, model.class_labels_classifier.layers
    with torch.no_grad():
        for i in range(len(dst) - 1):
            dst[i].load_state_dict(src[i].state_dict())
        dst[-1].weight.copy_(src[-1].weight[[1, 91]])
        dst[-1].bias.copy_(src[-1].bias[[1, 91]])
    if arm == "V_mix":
        model.coarse_embed = torch.nn.Parameter(torch.zeros(1, 1, model.config.hidden_size))
    return model


def forward(model, x, keep=None):
    """Forward YOLOS, avec masque d'attention sur les patchs (keep : B x 720, True = gardé). V_mix : keep fait
    B x (720 + 180), les 180 derniers étant les jetons grossiers du fond (image réduite 2x, même projection de patch)."""
    vit = model.vit
    h = vit.embeddings(x)
    if keep is not None and keep.shape[1] > GH * GW:
        e = vit.embeddings
        small = F.interpolate(x, scale_factor=0.5, mode="bilinear", antialias=True)
        pos = e.interpolation(e.position_embeddings, (H // 2, W // 2))[:, 1:1 + CH * CW]
        coarse = e.patch_embeddings(small) + pos + model.coarse_embed
        h = torch.cat([h[:, :1 + GH * GW], coarse.to(h.dtype), h[:, -NDET:]], 1)
    b, length, dim = h.shape
    heads = model.config.num_attention_heads
    mask = None
    if keep is not None:
        ones = torch.ones(b, 1, dtype=torch.bool, device=x.device)
        mask = torch.cat([ones, keep, ones.expand(b, NDET)], 1)[:, None, None, :]
    for layer in vit.encoder.layer:
        att = layer.attention.attention
        z = layer.layernorm_before(h)
        q, k, v = (f(z).view(b, length, heads, dim // heads).transpose(1, 2) for f in (att.query, att.key, att.value))
        ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=mask).transpose(1, 2).reshape(b, length, dim)
        h = layer.attention.output.dense(ctx) + h
        h = layer.output.dense(layer.intermediate(layer.layernorm_after(h))) + h
    h = vit.layernorm(h)[:, -NDET:]
    return model.class_labels_classifier(h), model.bbox_predictor(h).sigmoid()


def gflops(kept_patches, cfg, coarse=0):
    """GFLOPs d'un passage avec n patchs gardés (+ jetons grossiers, + CLS + 100 jetons de détection)."""
    d, di, n = cfg.hidden_size, cfg.intermediate_size, kept_patches + coarse + 1 + NDET
    macs = (kept_patches + coarse) * 3 * P * P * d + cfg.num_hidden_layers * (n * 4 * d * d + n * 2 * d * di + 2 * n * n * d)
    return 2 * macs / 1e9


# ---------- précision ----------
sys.path.insert(0, "/content/vcm")  # sur Colab, tous les scripts sont copiés à plat dans /content/vcm
COLAB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # dossier colab/ du dépôt
sys.path[1:1] = [os.path.join(COLAB, d) for d in sorted(os.listdir(COLAB)) if d[:1].isdigit()]  # scripts voisins


def predictions(model, images, masks, batch=64):
    preds = {}
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for s in range(0, len(images), batch):
            x = torch.stack([torch.from_numpy(np.ascontiguousarray(load_image(p).transpose(2, 0, 1)))
                             for p in images[s:s + batch]]).cuda()
            keep = None if masks is None else torch.from_numpy(np.stack(masks[s:s + batch]).reshape(len(x), -1)).cuda()
            logits, boxes = forward(model, x, keep)
            conf = logits.float().softmax(-1)[..., 0].cpu().numpy()
            boxes = boxes.float().cpu().numpy()
            for p, c, bx in zip(images[s:s + batch], conf, boxes):
                cx, cy, bw, bh = bx.T
                preds[os.path.basename(p)[:-4]] = np.column_stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2, c])
    return preds


def val_ap(model, arm):
    """AP50-95 et AP50 sur le film de validation (toutes les têtes ; V_drop : aussi RoI + masque)."""
    from vcm_qp_split import score
    images = sorted(glob.glob(os.path.join(LOCAL, "B_uniform", "val", "images", "*.png")))
    gt = {os.path.basename(p)[:-4]: (read_labels(p.replace("/images/", "/labels/")[:-4] + ".txt"), None, 1, 1)
          for p in images}
    gt = {k: (b, np.ones(len(b), bool), w, h) for k, (b, _, w, h) in gt.items()}
    out = {"full": score(gt, predictions(model, images, None), True)}
    model.train()
    if arm in ("V_drop", "V_mix"):
        roi = [p.replace("/B_uniform/", "/C_roi/") for p in images]
        masks = [mask_for(p) if arm == "V_drop" else mix_mask(mask_for(p)) for p in roi]
        out["roi_" + arm[2:]] = score(gt, predictions(model, roi, masks), True)
    return {k: (round(v["ap"], 1), round(v["ap50"], 1)) for k, v in out.items()}


# ---------- entraînement ----------
def train(arm, epochs, batch, lr, workers, limit=None):
    torch.manual_seed(0), random.seed(0), np.random.seed(0)
    model = build_model(arm).cuda()
    data = TrainSet("train", arm)
    loader = torch.utils.data.DataLoader(data, batch_size=batch, shuffle=True, num_workers=workers, collate_fn=collate,
                                         drop_last=True, persistent_workers=True, pin_memory=True)
    opt = torch.optim.AdamW([{"params": [p for n, p in model.named_parameters() if n.startswith("vit.")], "lr": lr},
                             {"params": [p for n, p in model.named_parameters() if not n.startswith("vit.")],
                              "lr": lr * 2}], weight_decay=1e-4)
    steps = epochs * len(loader)
    warm = len(loader)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    run = os.path.join(OUT, arm)
    os.makedirs(run, exist_ok=True)
    log = open(os.path.join(run, "log.txt"), "a")
    best = -1.0
    for epoch in range(1, epochs + 1):
        model.train()
        t0, total, n = time.time(), 0.0, 0
        for i, (x, keep, labels) in enumerate(loader):
            x, keep = x.cuda(non_blocking=True), keep.cuda(non_blocking=True)
            labels = [{k: v.cuda() for k, v in l.items()} for l in labels]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, boxes = forward(model, x, None if arm == "V_full" else keep)
            loss, parts, _ = model.loss_function(logits.float(), labels, x.device, boxes.float(), model.config, None, None)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
            opt.step()
            sched.step()
            total, n = total + loss.item(), n + 1
            if limit and i + 1 >= limit:
                break
        line = f"{arm} epoch {epoch}/{epochs} loss {total / n:.3f} {time.time() - t0:.0f}s"
        if epoch % 3 == 0 or epoch == epochs:
            # Choix du point d'arrêt sur le film de validation : image entière pour V_full, mode RoI pour les autres
            val = val_ap(model, arm)
            line += f" val {val}"
            key = "full" if arm == "V_full" else "roi_" + arm[2:]
            if val[key][0] > best:
                best = val[key][0]
                torch.save(model.state_dict(), os.path.join(run, "best.pt"))
                line += " best"
            torch.save(model.state_dict(), os.path.join(run, "last.pt"))
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()
        if limit:
            return time.time() - t0


# ---------- évaluation sur le balayage de test ----------
def evaluate(only_arm=None, only_test=None):
    from vcm_qp_split import score, truth
    model_cfg = build_model().config

    def finished(arm):
        lines = [l for l in open(os.path.join(OUT, arm, "log.txt")).read().splitlines() if " epoch " in l] \
            if os.path.exists(os.path.join(OUT, arm, "log.txt")) else []
        if not lines:
            return False
        done, total = lines[-1].split(" epoch ")[1].split()[0].split("/")
        return done == total
    sweep = pd.read_csv(os.path.join(NPZ, "sweep.csv"))
    rate = {(qp, s): g[f"{s}_bytes"].sum() * 8 / g.frames.sum() * 24 / 1000
            for qp, g in sweep.groupby("qp") for s in ("uniform", "roi")}
    # Un fichier par processus (modèle, test) pour évaluer en parallèle ; on saute ce qui est déjà dans un fichier
    out = os.path.join(OUT, "eval.csv" if not only_arm else f"eval_{only_arm}_{only_test or 'all'}.csv")
    rows = pd.read_csv(out).to_dict("records") if os.path.exists(out) else []
    done = {(r["model"], r["test"], r["qp"]) for f in glob.glob(os.path.join(OUT, "eval*.csv"))
            for r in pd.read_csv(f).to_dict("records")}
    rng = np.random.default_rng(0)
    tests = {"V_full": [("uniform_full", "uniform", None), ("roi_full", "roi", None)],
             "V_drop": [("roi_roimask", "roi", "roi"), ("roi_randommask", "roi", "random"),
                        ("uniform_full", "uniform", None), ("uniform_roimask", "uniform", "roi")],
             "V_mix": [("roi_mix", "roi", "mix"), ("uniform_full", "uniform", None)]}
    for arm, cases in tests.items():
        cases = [c for c in cases if only_test in (None, c[0])]
        if (only_arm and arm != only_arm) or not cases or not finished(arm) or all((arm, t, q) in done for t, _, _ in cases for q in sweep.qp.unique()):
            continue
        model = build_model(arm)
        model.load_state_dict(torch.load(os.path.join(OUT, arm, "best.pt"), map_location="cpu"))
        model = model.cuda()
        for qp in sorted(sweep.qp.unique()):
            gt = truth(qp)
            gt = {k: (b / np.array([w, h, w, h], np.float32), inside, 1, 1) for k, (b, inside, w, h) in gt.items()}
            for test, stream, kind in cases:
                if (arm, test, qp) in done:
                    continue
                folder = "B_uniform" if stream == "uniform" else "C_roi"
                images = sorted(glob.glob(os.path.join(LOCAL, "sweep", f"qp{qp}", folder, "images", "*.png")))
                masks, coarse = None, 0
                if kind:
                    masks = [mask_for(p) for p in images]
                    if kind == "random":
                        masks = [np.isin(np.arange(GH * GW), rng.choice(GH * GW, m.sum(), replace=False)).reshape(GH, GW)
                                 for m in masks]
                kept = np.mean([m.sum() for m in masks]) if masks else GH * GW
                if kind == "mix":
                    coarse = np.mean([coarse_from(m).sum() for m in masks])
                    masks = [mix_mask(m) for m in masks]
                preds = predictions(model, images, masks)
                everyone = {k: (b, np.ones(len(b), bool), w, h) for k, (b, _, w, h) in gt.items()}
                for heads, g, group in (("all", everyone, True), ("inside", gt, True), ("outside", gt, False)):
                    rows.append(dict(model=arm, test=test, stream=stream, qp=int(qp), kbps=rate[(qp, stream)],
                                     kept_patches=kept, coarse_tokens=coarse, gflops=gflops(kept, model_cfg, coarse),
                                     heads=heads,
                                     **score(g, preds, group)))
                print({k: (round(v, 1) if isinstance(v, float) else v) for k, v in rows[-3].items()}, flush=True)
                pd.DataFrame(rows).to_csv(out, index=False)


def check():
    """Forward masqué sans masque = forward Hugging Face ; masque = abandon réel ; temps d'une époque."""
    model = build_model().cuda().eval()
    data = TrainSet("train", "V_drop")
    x, keep, _ = collate([data[i] for i in range(4)])
    x, keep = x.cuda(), keep.cuda()
    with torch.no_grad():
        ref = model(pixel_values=x)
        logits, boxes = forward(model, x)
        print("no mask vs HF: logits", (logits - ref.logits).abs().max().item(), "boxes", (boxes - ref.pred_boxes).abs().max().item())
        # abandon réel sur une image : on retire les jetons, on compare au masque
        i = int(torch.argmin(keep.sum(1)))
        logits_m, boxes_m = forward(model, x[i:i + 1], keep[i:i + 1])
        vit = model.vit
        h = vit.embeddings(x[i:i + 1])
        idx = torch.cat([torch.zeros(1, dtype=torch.long, device=x.device), 1 + torch.where(keep[i])[0],
                         torch.arange(1 + GH * GW, h.shape[1], device=x.device)])
        h = h[:, idx]
        for layer in vit.encoder.layer:
            h = layer(h)
        h = vit.layernorm(h)[:, -NDET:]
        print("mask vs real drop: logits", (model.class_labels_classifier(h) - logits_m).abs().max().item(),
              "kept", int(keep[i].sum()), "of", GH * GW)
    print("GFLOPs full", round(gflops(GH * GW, model.config), 2), "half", round(gflops(GH * GW // 2, model.config), 2))
    print("mean kept share on 200 train ROI frames",
          np.mean([mask_for(p.replace("/B_uniform/", "/C_roi/")).mean() for p in data.images[::96]]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["train", "eval", "check", "checkmix", "time"])
    parser.add_argument("--arm", default="V_full")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--test")
    a = parser.parse_args()
    if a.mode == "check":
        check()
    elif a.mode == "checkmix":
        model = build_model("V_mix").cuda().eval()
        data = TrainSet("train", "V_mix")
        x, keep, labels = collate([data[i] for i in range(16)])
        with torch.no_grad():
            logits, boxes = forward(model, x.cuda(), keep.cuda())
        fine, coarse = keep[:, :GH * GW].sum(1).float(), keep[:, GH * GW:].sum(1).float()
        print("V_mix ok", tuple(logits.shape), "fine kept", fine.tolist(), "coarse kept", coarse.tolist(),
              "labels", [len(l["boxes"]) for l in labels])
        print("GFLOPs full", round(gflops(GH * GW, model.config), 2), "typical mix",
              round(gflops(0.32 * GH * GW, model.config, 0.75 * CH * CW), 2))
    elif a.mode == "time":
        print("100 steps:", round(train(a.arm, 1, a.batch, a.lr, a.workers, limit=100), 1), "s", flush=True)
    elif a.mode == "train":
        train(a.arm, a.epochs, a.batch, a.lr, a.workers)
    else:
        evaluate(a.arm if a.test else None, a.test)
