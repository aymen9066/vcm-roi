# Fichier : colab/4_comparaisons/vcm_vit_dynamic.py
# Comparaison avec DynamicViT (Rao et al., NeurIPS 2021, code officiel github.com/raoyongming/DynamicViT, MIT) sur
# notre YOLOS-Tiny HollywoodHeads. DynamicViT choisit les jetons À GARDER au récepteur, d'après le contenu : un petit
# prédicteur (PredictorLG du code officiel) note chaque jeton à quelques couches et on ne garde que les mieux notés.
# Notre V_drop choisit les jetons à l'ÉMETTEUR (carte de QP) et le flux RoI coûte aussi moins de bits. Ici DynamicViT
# reçoit l'image entière (flux uniforme) : c'est la comparaison « élaguer au récepteur » contre « élaguer à l'émetteur ».
#
# Repris tel quel du code officiel : PredictorLG (local + global pondéré par la politique), décision Gumbel-softmax dure
# à l'entraînement, attention « softmax_with_policy » (un jeton abandonné ne voit que lui-même et n'est vu par personne),
# ratios cumulés rho, rho^2, rho^3, perte de ratio (poids 2, moyenne des étapes), distillation (poids 0,5) depuis le
# modèle non élagué gelé, et à l'inférence on garde vraiment les top-k jetons (les autres sont retirés du calcul).
# Adapté à la détection : la perte de tâche est celle de YOLOS (appariement hongrois) ; la distillation porte sur les
# logits de classe des 100 jetons de détection (KL) et sur les jetons d'image gardés à la dernière couche (KL, comme le
# code officiel). Le jeton CLS et les 100 jetons de détection ne sont jamais élagués. Pas de 30 époques comme le papier
# (ImageNet) mais 10 : les prédicteurs, partis de zéro, ont un pas d'apprentissage 10 fois plus grand que le ViT.
# Départ : notre V_full (best.pt), aussi enseignant. Deux réglages :
#   D_rho07 : couches 3, 6, 9 et rho = 0,7 (réglage du papier, environ -35 % de calcul) ;
#   D_match : couches 1, 4, 7 et rho = 0,5 (50 / 25 / 12,5 %), calcul moyen proche de V_drop (environ 32 % des jetons).
# Usage : python vcm_vit_dynamic.py check | time --cfg D_match | train --cfg D_match --epochs 10 | eval --cfg D_match
import argparse
import glob
import math
import os
import random
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/content/vcm")  # sur Colab, tous les scripts sont copiés à plat dans /content/vcm
COLAB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # dossier colab/ du dépôt
sys.path[1:1] = [os.path.join(COLAB, d) for d in sorted(os.listdir(COLAB)) if d[:1].isdigit()]  # scripts voisins
import vcm_vit_tokens as T  # noqa: E402

CONFIGS = {"D_rho07": dict(locs=(3, 6, 9), rho=0.7), "D_match": dict(locs=(1, 4, 7), rho=0.5)}
OUT = os.path.join(T.OUT, "dynamic_v2")  # 2e entraînement, recette officielle (le 1er reste dans dynamic/)
N = T.GH * T.GW  # 720 jetons d'image
RATIO_W, DISTILL_W = 2.0, 0.5


class PredictorLG(nn.Module):
    """Code officiel DynamicViT : caractéristique locale + moyenne globale des jetons gardés -> log(garder, jeter)."""

    def __init__(self, dim):
        super().__init__()
        self.in_conv = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU())
        self.out_conv = nn.Sequential(nn.Linear(dim, dim // 2), nn.GELU(), nn.Linear(dim // 2, dim // 4), nn.GELU(),
                                      nn.Linear(dim // 4, 2), nn.LogSoftmax(dim=-1))

    def forward(self, x, policy):
        x = self.in_conv(x)
        b, n, c = x.shape
        local = x[:, :, :c // 2]
        glob_ = (x[:, :, c // 2:] * policy).sum(1, keepdim=True) / policy.sum(1, keepdim=True).clamp_min(1e-6)
        return self.out_conv(torch.cat([local, glob_.expand(b, n, c // 2)], -1))


class DynamicYolos(nn.Module):
    def __init__(self, base, locs, rho):
        super().__init__()
        self.base, self.locs = base, tuple(locs)
        self.ratios = [rho ** (i + 1) for i in range(len(locs))]
        self.predictors = nn.ModuleList([PredictorLG(base.config.hidden_size) for _ in locs])

    @staticmethod
    def block(layer, h, policy=None):
        """Bloc YOLOS ; policy (B x L, 1 = gardé) -> softmax_with_policy du code officiel."""
        b, length, dim = h.shape
        att = layer.attention.attention
        heads = getattr(att, "num_attention_heads", 3)  # YOLOS-Tiny : 3 têtes
        z = layer.layernorm_before(h)
        q, k, v = (f(z).view(b, length, heads, dim // heads).transpose(1, 2) for f in (att.query, att.key, att.value))
        if policy is None:
            ctx = F.scaled_dot_product_attention(q, k, v)
        else:
            a = (q @ k.transpose(-2, -1)).float() * (dim // heads) ** -0.5
            p = policy[:, None, None, :].float()
            eye = torch.eye(length, device=h.device)[None, None]
            p = p + (1 - p) * eye
            a = (a - a.max(-1, keepdim=True).values).exp() * p
            a = (a + 1e-6 / length) / (a.sum(-1, keepdim=True) + 1e-6)
            ctx = a.to(v.dtype) @ v
        ctx = ctx.transpose(1, 2).reshape(b, length, dim)
        h = layer.attention.output.dense(ctx) + h
        return layer.output.dense(layer.intermediate(layer.layernorm_after(h))) + h

    def forward(self, x, mode="train"):
        """mode train : politique Gumbel + attention masquée (toutes les longueurs fixes).
        mode infer : vrais top-k, les jetons retirés ne sont plus calculés. Renvoie logits, boîtes, décisions, jetons."""
        vit, model = self.base.vit, self.base
        h = vit.embeddings(x)
        b = h.shape[0]
        ones = torch.ones(b, 1, device=x.device, dtype=h.dtype)
        policy = torch.ones(b, N, 1, device=x.device, dtype=h.dtype)
        decisions, kept = [], []
        for li, layer in enumerate(vit.encoder.layer):
            if li in self.locs:
                s = self.locs.index(li)
                if mode == "train":
                    score = self.predictors[s](h[:, 1:1 + N], policy).float()
                    hard = F.gumbel_softmax(score, hard=True)[:, :, 0:1].to(h.dtype) * policy
                    decisions.append(hard)
                    policy = hard
                else:
                    n_now = h.shape[1] - 1 - T.NDET
                    score = self.predictors[s](h[:, 1:1 + n_now], torch.ones(b, n_now, 1, device=x.device, dtype=h.dtype))
                    k = max(1, int(N * self.ratios[s]))
                    idx = torch.argsort(score[:, :, 0].float(), dim=1, descending=True)[:, :k]
                    patches = torch.gather(h[:, 1:1 + n_now], 1, idx[..., None].expand(-1, -1, h.shape[2]))
                    h = torch.cat([h[:, :1], patches, h[:, -T.NDET:]], 1)
                    kept.append(k)
            full = torch.cat([ones, policy[..., 0], ones.expand(b, T.NDET)], 1) if (mode == "train" and decisions) else None
            h = self.block(layer, h, full)
        h = vit.layernorm(h)
        det = h[:, -T.NDET:]
        return model.class_labels_classifier(det), model.bbox_predictor(det).sigmoid(), decisions, h[:, 1:1 + N] if mode == "train" else None, kept


def build(cfg):
    base = T.build_model()
    base.load_state_dict(torch.load(os.path.join(T.OUT, "V_full", "best.pt"), map_location="cpu"))
    return DynamicYolos(base, **CONFIGS[cfg])


def teacher():
    t = T.build_model()
    t.load_state_dict(torch.load(os.path.join(T.OUT, "V_full", "best.pt"), map_location="cpu"))
    return t.cuda().eval().requires_grad_(False)


def teacher_out(t, x):
    """Logits des jetons de détection et jetons d'image finaux du modèle non élagué."""
    vit = t.vit
    h = vit.embeddings(x)
    for layer in vit.encoder.layer:
        h = DynamicYolos.block(layer, h)
    h = vit.layernorm(h)
    return t.class_labels_classifier(h[:, -T.NDET:]), h[:, 1:1 + N]


def gflops(tokens_per_layer, cfg):
    """GFLOPs : projection de tous les patchs (l'image entière est reçue), couches avec leur nombre de jetons, prédicteurs."""
    d, di = cfg.hidden_size, cfg.intermediate_size
    macs = N * 3 * T.P * T.P * d
    for n_img in tokens_per_layer:
        n = n_img + 1 + T.NDET
        macs += n * 4 * d * d + n * 2 * d * di + 2 * n * n * d
    return 2 * macs / 1e9


def layer_tokens(cfg):
    locs, rho = CONFIGS[cfg]["locs"], CONFIGS[cfg]["rho"]
    out, n = [], N
    for li in range(12):
        if li in locs:
            n = int(N * rho ** (locs.index(li) + 1))
        out.append(n)
    return out


def predictor_gflops(cfg, d=192):
    per_token = d * d + d * d // 2 + d // 2 * d // 4 + d // 4 * 2
    n_in = [N] + [int(N * CONFIGS[cfg]["rho"] ** (i + 1)) for i in range(len(CONFIGS[cfg]["locs"]) - 1)]
    return 2 * per_token * sum(n_in) / 1e9


# ---------- entraînement (reprend après une coupure : ckpt.pt sur Drive à chaque époque) ----------
def train(cfg, epochs, batch, lr, workers, limit=None, freeze=5, patience=3, min_delta=0.2, ratio_w=RATIO_W, bb_mult=0.01, tag=None):
    """Recette officielle (papier § 4 et annexe ; README du dépôt) : départ du modèle entraîné (V_full) et prédicteurs
    neufs ; dos du réseau GELÉ les `freeze` premières époques ; taux du prédicteur 1e-3 x lot / 1024, dos à 0,01 x ce
    taux ; distillation 0,5 ; jusqu'à 30 époques. Deux écarts, constatés au 1er essai (07/12, journal D_match_essai1) :
    la perte de détection domine la perte de ratio au poids 2 (le prédicteur se remet à tout garder dès l'époque 2),
    d'où le poids 5 que le papier utilise pour DeiT-B ; et le taux 1e-3 x 32 / 1024 laisse le dos à 3e-7 alors que nous
    avons 66 fois moins d'exemples qu'ImageNet, d'où un taux de prédicteur 10 fois plus grand (dos toujours à 0,01 x).
    Garde-fous : à la fin du gel, si un ratio gardé s'écarte de plus de 0,05 de sa cible, gel prolongé (2 époques au
    plus) ; validation à chaque époque (élagage réel de l'inférence), arrêt quand le meilleur AP ne progresse plus de
    min_delta pendant `patience` époques après le dégel ; meilleure époque gardée ; arrêt si la perte n'est pas finie."""
    torch.manual_seed(0), random.seed(0), np.random.seed(0)
    run = os.path.join(OUT, tag or cfg)
    os.makedirs(run, exist_ok=True)
    model, tch = build(cfg).cuda(), teacher()
    data = T.TrainSet("train", "V_full")
    loader = torch.utils.data.DataLoader(data, batch_size=batch, shuffle=True, num_workers=workers, collate_fn=T.collate,
                                         drop_last=True, persistent_workers=True, pin_memory=True)
    plr = lr if lr else 1e-3 * batch / 1024
    base = [p for n, p in model.named_parameters() if n.startswith("base.")]
    opt = torch.optim.AdamW([{"params": base, "lr": plr * bb_mult}, {"params": list(model.predictors.parameters()), "lr": plr}],
                            weight_decay=1e-4)
    steps, warm = epochs * len(loader), len(loader)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    st = dict(epoch=0, best=-1.0, bad=0, ratio_w=ratio_w, freeze_until=freeze, ratio_hist=[], stopped=False)
    ckpt = os.path.join(run, "ckpt.pt")
    if os.path.exists(ckpt) and not limit:
        c = torch.load(ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(c["model"]), opt.load_state_dict(c["opt"]), sched.load_state_dict(c["sched"])
        st = c["state"]
        print(f"reprise après l'époque {st['epoch']}", flush=True)

    def log(line):  # ouvert et fermé à chaque ligne : Drive l'envoie tout de suite
        print(line, flush=True)
        with open(os.path.join(run, "log.txt"), "a") as f:
            f.write(line + "\n")

    if st["epoch"] == 0 and not limit:
        log(f"{tag or cfg} départ : V_full + prédicteurs neufs, taux prédicteur {plr:.2e}, dos {plr * bb_mult:.2e}, gel {freeze} époques, "
            f"ratio {st['ratio_w']}, cibles {[round(r, 3) for r in model.ratios]}")
    for epoch in range(st["epoch"] + 1, epochs + 1):
        if st["stopped"]:
            break
        frozen = epoch <= st["freeze_until"]
        for p in base:
            p.requires_grad_(not frozen)
        model.train()
        if frozen:
            model.base.eval()  # dos gelé : pas de dropout ni de mise à jour
        t0, sums, n, kept_sum = time.time(), np.zeros(5), 0, np.zeros(len(model.ratios))
        for i, (x, _, labels) in enumerate(loader):
            x = x.cuda(non_blocking=True)
            labels = [{k: v.cuda() for k, v in l.items()} for l in labels]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, boxes, decisions, tokens, _ = model(x, "train")
                with torch.no_grad():
                    t_logits, t_tokens = teacher_out(tch, x)
            det, _, _ = model.base.loss_function(logits.float(), labels, x.device, boxes.float(), model.base.config, None, None)
            ratio = sum(((d.float().mean((1, 2)) - r) ** 2).mean() for d, r in zip(decisions, model.ratios)) / len(decisions)
            cls_kl = F.kl_div(F.log_softmax(logits.float(), -1), F.log_softmax(t_logits.float(), -1),
                              reduction="batchmean", log_target=True) / T.NDET
            m = decisions[-1][..., 0] > 0.5
            tok_kl = F.kl_div(F.log_softmax(tokens[m].float(), -1), F.log_softmax(t_tokens[m].float(), -1),
                              reduction="batchmean", log_target=True) if m.any() else torch.zeros((), device=x.device)
            loss = det + st["ratio_w"] * ratio + DISTILL_W * (cls_kl + tok_kl)
            if not torch.isfinite(loss):
                log(f"{cfg} époque {epoch} pas {i} : perte non finie, arrêt (reprendre depuis le dernier point de reprise)")
                raise SystemExit(1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
            opt.step()
            sched.step()
            sums += [loss.item(), det.item(), ratio.item(), cls_kl.item(), tok_kl.item()]
            kept_sum += [float(d.detach().float().mean()) for d in decisions]
            n += 1
            if limit and i + 1 >= limit:
                return (time.time() - t0) / n, [round(k / n, 3) for k in kept_sum], [p.grad is None for p in base[:3]]
        kept = [round(k / n, 3) for k in kept_sum]
        st["ratio_hist"].append(sums[2] / n)
        ap = val_ap(model)
        line = (f"{cfg} epoch {epoch}/{epochs} {'GELÉ ' if frozen else ''}loss {sums[0] / n:.3f} det {sums[1] / n:.3f} "
                f"ratio {sums[2] / n:.4f} kl {sums[3] / n:.3f}/{sums[4] / n:.3f} kept {kept} {time.time() - t0:.0f}s val {ap}")
        if ap[0] > st["best"] + (min_delta if not frozen else 0):
            st["best"], st["bad"] = ap[0], 0
            torch.save(model.state_dict(), os.path.join(run, "best.pt"))
            line += " best"
        elif not frozen:
            st["bad"] += 1
        log(line)
        # garde-fou 2 : ratios atteints à la fin du gel ?
        if frozen and epoch == st["freeze_until"]:
            off = max(abs(k - r) for k, r in zip(kept, model.ratios))
            if off > 0.05 and st["freeze_until"] < freeze + 2:
                st["freeze_until"] += 1
                log(f"{cfg} décision : écart de ratio {off:.3f} > 0,05 à la fin du gel : gel prolongé d'une époque")
        # garde-fou 3 : arrêt anticipé après le dégel
        if not frozen and st["bad"] >= patience:
            st["stopped"] = True
            log(f"{cfg} décision : pas de progrès de plus de {min_delta} AP depuis {patience} époques : arrêt, meilleur AP {st['best']}")
        st["epoch"] = epoch
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), state=st), ckpt + ".part")
        os.replace(ckpt + ".part", ckpt)


# ---------- précision ----------
def predictions(model, images, batch=64):
    preds = {}
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for s in range(0, len(images), batch):
            x = torch.stack([torch.from_numpy(np.ascontiguousarray(T.load_image(p).transpose(2, 0, 1)))
                             for p in images[s:s + batch]]).cuda()
            logits, boxes, _, _, _ = model(x, "infer")
            conf = logits.float().softmax(-1)[..., 0].cpu().numpy()
            for p, c, bx in zip(images[s:s + batch], conf, boxes.float().cpu().numpy()):
                cx, cy, bw, bh = bx.T
                preds[os.path.basename(p)[:-4]] = np.column_stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2, c])
    return preds


def val_ap(model):
    from vcm_qp_split import score
    images = sorted(glob.glob(os.path.join(T.LOCAL, "B_uniform", "val", "images", "*.png")))
    gt = {os.path.basename(p)[:-4]: T.read_labels(p.replace("/images/", "/labels/")[:-4] + ".txt") for p in images}
    gt = {k: (b, np.ones(len(b), bool), 1, 1) for k, b in gt.items()}
    r = score(gt, predictions(model, images), True)
    model.train()
    return round(r["ap"], 1), round(r["ap50"], 1)


def evaluate(cfg, tag=None):
    """Balayage de test (mêmes images, étiquettes, débits et score que vcm_vit_tokens.evaluate) sur les flux uniforme
    et RoI ; DynamicViT n'utilise jamais la carte de QP."""
    from vcm_qp_split import score, truth
    model = build(cfg)
    model.load_state_dict(torch.load(os.path.join(OUT, tag or cfg, "best.pt"), map_location="cpu"))
    model = model.cuda()
    sweep = pd.read_csv(os.path.join(T.NPZ, "sweep.csv"))
    rate = {(qp, s): g[f"{s}_bytes"].sum() * 8 / g.frames.sum() * 24 / 1000 for qp, g in sweep.groupby("qp") for s in ("uniform", "roi")}
    tokens = layer_tokens(cfg)
    g = gflops(tokens, model.base.config) + predictor_gflops(cfg)
    rows = []
    for qp in sorted(sweep.qp.unique()):
        gt = truth(qp)
        gt = {k: (b / np.array([w, h, w, h], np.float32), inside, 1, 1) for k, (b, inside, w, h) in gt.items()}
        everyone = {k: (b, np.ones(len(b), bool), w, h) for k, (b, _, w, h) in gt.items()}
        for stream, folder in (("uniform", "B_uniform"), ("roi", "C_roi")):
            images = sorted(glob.glob(os.path.join(T.LOCAL, "sweep", f"qp{qp}", folder, "images", "*.png")))
            preds = predictions(model, images)
            for heads, gtt, group in (("all", everyone, True), ("inside", gt, True), ("outside", gt, False)):
                rows.append(dict(model=cfg, test=f"{stream}_dynamic", stream=stream, qp=int(qp), kbps=rate[(qp, stream)],
                                 kept_patches=float(np.mean(tokens)), coarse_tokens=0, gflops=g, heads=heads, **score(gtt, preds, group)))
            print({k: (round(v, 1) if isinstance(v, float) else v) for k, v in rows[-3].items()}, flush=True)
            pd.DataFrame(rows).to_csv(os.path.join(OUT, f"eval_{tag or cfg}.csv"), index=False)


def check():
    """1) sans élagage (politique pleine), notre bloc = forward de vcm_vit_tokens ; 2) l'attention masquée avec une
    politique = le modèle où les jetons sont vraiment retirés (sorties des jetons de détection) ; 3) GFLOPs."""
    model = build("D_match").cuda().eval()
    data = T.TrainSet("train", "V_full")
    x, _, _ = T.collate([data[i] for i in range(2)])
    x = x.cuda()
    with torch.no_grad():
        ref_logits, _ = T.forward(model.base, x)
        vit = model.base.vit
        h = vit.embeddings(x)
        full = torch.ones(2, h.shape[1], device=x.device)
        a, b = h, h
        for layer in vit.encoder.layer:
            a, b = model.block(layer, a, full), model.block(layer, b)
        print("politique pleine vs sans politique:", (a - b).abs().max().item(),
              "| vs vcm_vit_tokens:", (model.base.class_labels_classifier(vit.layernorm(b)[:, -T.NDET:]) - ref_logits).abs().max().item())
        keep = torch.rand(N, device=x.device) < 0.3
        pol = torch.cat([torch.ones(1, device=x.device), keep.float(), torch.ones(T.NDET, device=x.device)])[None].expand(2, -1)
        idx = torch.cat([torch.zeros(1, dtype=torch.long, device=x.device), 1 + torch.where(keep)[0],
                         torch.arange(1 + N, h.shape[1], device=x.device)])
        m, r = h, h[:, idx]
        for layer in vit.encoder.layer:
            m, r = model.block(layer, m, pol), model.block(layer, r)
        print("masque vs vrai retrait (jetons de détection):", (m[:, -T.NDET:] - r[:, -T.NDET:]).abs().max().item())
    for c in CONFIGS:
        t = layer_tokens(c)
        print(c, "jetons par couche", t, "moyenne", round(np.mean(t) / N, 3), "GFLOPs",
              round(gflops(t, model.base.config) + predictor_gflops(c), 2))
    print("V_full GFLOPs", round(gflops([N] * 12, model.base.config), 2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["check", "time", "train", "eval"])
    ap.add_argument("--cfg", default="D_match", choices=list(CONFIGS))
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=0, help="taux du prédicteur ; 0 = 1e-3 x lot / 1024 (papier)")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--ratio-w", type=float, default=RATIO_W)
    ap.add_argument("--bb-mult", type=float, default=0.01, help="taux du dos = bb_mult x taux du prédicteur")
    ap.add_argument("--freeze", type=int, default=5)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--tag", help="dossier du run (recherche d'hyperparamètres)")
    ap.add_argument("--out", help="dossier de sortie sous vit/ (défaut dynamic_v2)")
    a = ap.parse_args()
    if a.out:
        OUT = os.path.join(T.OUT, a.out)
    if a.mode == "check":
        check()
    elif a.mode == "time":
        sec, kept, frozen_grads = train(a.cfg, 30, a.batch, a.lr, a.workers, limit=30)
        print(a.cfg, "s/pas:", round(sec, 2), "| gardés", kept, "| dos sans gradient (gelé) :", frozen_grads, flush=True)
    elif a.mode == "train":
        train(a.cfg, a.epochs, a.batch, a.lr, a.workers, freeze=a.freeze, patience=a.patience, ratio_w=a.ratio_w,
              bb_mult=a.bb_mult, tag=a.tag)
    else:
        evaluate(a.cfg, a.tag)
