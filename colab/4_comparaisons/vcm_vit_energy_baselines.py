# Fichier : colab/4_comparaisons/vcm_vit_energy_baselines.py   (tourne sur le portable, pas sur Colab)
# Énergie du récepteur pour les comparaisons demandées (DynamicViT, règles d'Arena et de CodecSight), même protocole que
# colab/3_vit_jetons_roi/vcm_vit_energy.py : CPU du portable, PyTorch fp32, image par image, jetons vraiment retirés, énergie RAPL nette
# (brute - puissance de repos x durée), ordre des configurations tourné à chaque tour.
#   vit_full_uniform    : V_full, flux uniforme QP 42, 720 jetons (référence, déjà mesurée le 22/11 et le 01/12)
#   vit_drop_roi        : V_drop, jetons de notre RoI (carte de QP du flux RoI QP 37)
#   reuse_codecsight_mv, reuse_arena_cl, reuse_arena_rgb01_cl : réutilisation des jetons sautés (règles CodecSight et
#     Arena en boucle fermée). Image courante seulement ; l'image clé / I coûte comme vit_full_uniform (pondérer 1/16
#     pour CodecSight, 1/32 pour Arena). Le coût ne dépend que du nombre de jetons, pas des poids.
#   vit_drop_cache : notre V_drop + cache de la RoI (images consécutives, rafraîchissements compris)
#   dyn_D_rho07 : DynamicViT (réglé sur la validation), image entière du flux uniforme QP 42, top-k réel aux couches d'élagage
# Le coût d'un ViT ne dépend que du nombre de jetons : les règles utilisent les mêmes images, avec leurs propres listes
# de jetons. Résultats : results_colab/vit_20261207/laptop_energy/<date>/energy.csv
# Usage : .venv/bin/python colab/4_comparaisons/vcm_vit_energy_baselines.py [--frames 96] [--rounds 5] [--dry]
import argparse
import datetime
import glob
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # racine du dépôt
sys.path[:0] = [os.path.join(ROOT, "colab", d) for d in sorted(os.listdir(os.path.join(ROOT, "colab"))) if d[:1].isdigit()]
sys.path.insert(0, os.path.join(ROOT, "partanen"))
import vcm_vit_energy as ve  # noqa: E402
import vcm_vit_tokens as vt  # noqa: E402
from vcm.measure import IdleMeter, Stage, machine_load  # noqa: E402
from vcm_vit_dynamic import CONFIGS, DynamicYolos  # noqa: E402

RES = os.path.join(ROOT, "results_colab", "vit_20261207")


def sample(qp, stream, count):
    """(stem, indice, image RVB, masque de notre RoI) : 4 images par clip, clips répartis sur le jeu de test."""
    out = []
    paths = sorted(glob.glob(os.path.join(ve.NPZ, f"*_qp{qp}.npz")))
    for path in paths[::max(1, len(paths) * 4 // count)]:
        d = np.load(path)
        w, h = int(d["width"]), int(d["height"])
        decoded = ve.decode(d[f"{stream}_stream"], w, h)
        for i in (5, 10, 20, 30):  # aucune image clé (0) ni image I de CodecSight (16) : coût des images courantes
            out.append((os.path.basename(path)[:-4], i, decoded[i], vt.patch_mask(d["qp_maps"][i], w, h)))
        if len(out) >= count:
            break
    return out[:count]


DYN = os.path.join(RES, "dynamic_final")  # DynamicViT final, réglé sur la validation (seul D_rho07)


def load_dynamic(cfg):
    model = DynamicYolos(vt.build_model(), **CONFIGS[cfg])
    model.load_state_dict(torch.load(os.path.join(DYN, cfg, "best.pt"), map_location="cpu"))
    return model.eval()


class ReuseVit:
    """Arena / CodecSight avec réutilisation (colab/4_comparaisons/vcm_vit_reuse.py), en vrai calcul partiel : seuls les patchs choisis,
    le CLS et les jetons de détection passent par les projections et le MLP ; clés et valeurs des autres positions
    viennent d'un cache par couche (mis à jour sur place pour les lignes recalculées). Le coût ne dépend que du nombre
    de lignes : un cache préparé une fois sur une image entière suffit pour la mesure."""

    def __init__(self, model, x_full):
        self.e, self.m = ve.DroppedVit(model), model
        self.heads = model.config.num_attention_heads
        self.cache = []
        with torch.inference_mode():
            h = torch.cat([self.e.cls, (torch.nn.functional.unfold(x_full, vt.P, stride=vt.P)[0].T @ self.e.w + self.e.b
                                         + self.e.pos)[None], self.e.det], 1)
            for layer in model.vit.encoder.layer:
                k, v = self._kv(layer, layer.layernorm_before(h))
                self.cache.append((k.clone(), v.clone()))
                h = layer(h)

    def _split(self, t):
        return t.view(1, t.shape[1], self.heads, -1).transpose(1, 2)

    def _kv(self, layer, z):
        att = layer.attention.attention
        return self._split(att.key(z)), self._split(att.value(z))

    def __call__(self, x, keep):
        n = vt.GH * vt.GW
        patches = torch.nn.functional.unfold(x, vt.P, stride=vt.P)[0].T[keep]
        h = torch.cat([self.e.cls, (patches @ self.e.w + self.e.b + self.e.pos[keep])[None], self.e.det], 1)
        idx = torch.cat([torch.zeros(1, dtype=torch.long), 1 + keep, torch.arange(1 + n, 1 + n + vt.NDET)])
        for layer, (kc, vc) in zip(self.m.vit.encoder.layer, self.cache):
            att = layer.attention.attention
            z = layer.layernorm_before(h)
            k, v = self._kv(layer, z)
            kc[:, :, idx], vc[:, :, idx] = k, v
            ctx = torch.nn.functional.scaled_dot_product_attention(self._split(att.query(z)), kc, vc)
            h = layer.attention.output.dense(ctx.transpose(1, 2).reshape(1, len(idx), -1)) + h
            h = layer.output.dense(layer.intermediate(layer.layernorm_after(h))) + h
        h = self.m.vit.layernorm(h)[:, -vt.NDET:]
        return self.m.class_labels_classifier(h), self.m.bbox_predictor(h).sigmoid()


class CachedSequence:
    """V_drop + cache de la RoI (colab/4_comparaisons/vcm_vit_cache.py, réglage choisi sur la validation : tau 8 = 2 px, R 16), en vrai
    calcul partiel avec cache de clés / valeurs. Le cache dépend de l'ordre des images : on parcourt en boucle 6 clips de
    test QP 37, images 0 à 31 dans l'ordre (image 0 et 16 : toute la RoI ; ensuite seulement les jetons qui ont changé).
    Le coût moyen par image inclut donc les rafraîchissements, à leur vraie fréquence."""

    def __init__(self, model, n_clips=6, tau=8, refresh=16, cache=True):
        from torch.nn import functional as F_
        self.F, self.m, self.e = F_, model, ve.DroppedVit(model)
        self.heads, self.refresh = model.config.num_attention_heads, refresh
        motion = np.load(os.path.join(RES, "cache", "motion_test_sweep.npz"))
        paths = sorted(glob.glob(os.path.join(ve.NPZ, "*_qp37.npz")))
        self.seq = []  # (entrée, indices RoI, indices recalculés)
        for path in paths[::max(1, len(paths) // n_clips)][:n_clips]:
            d = np.load(path)
            w, h, stem = int(d["width"]), int(d["height"]), os.path.basename(path)[:-4]
            frames = ve.decode(d["roi_stream"], w, h)
            valid = prev = None
            for t in range(len(frames)):
                roi = vt.patch_mask(d["qp_maps"][t], w, h).reshape(-1)
                if not cache or t % refresh == 0 or valid is None:  # cache=False : V_drop, mêmes images, même code
                    q = roi.copy()
                else:
                    q = roi & (motion[f"{stem}|tau{tau}"][t].reshape(-1) | ~(valid & prev))
                valid = q.copy() if t % refresh == 0 or valid is None else (valid | q)
                prev = roi
                self.seq.append((ve.vit_input(frames[t]), torch.from_numpy(np.where(roi)[0]), torch.from_numpy(np.where(q)[0])))
            del frames
        self.mean_recomputed = float(np.mean([len(q) for _, _, q in self.seq]))
        n, dim = vt.GH * vt.GW, model.config.hidden_size
        self.k = [torch.zeros(1, self.heads, n, dim // self.heads) for _ in model.vit.encoder.layer]
        self.v = [torch.zeros_like(k) for k in self.k]
        self.pos = 0

    def _split(self, t):
        return t.view(1, t.shape[1], self.heads, -1).transpose(1, 2)

    def next(self):
        x, roi, q = self.seq[self.pos]
        self.pos = (self.pos + 1) % len(self.seq)
        e, F_ = self.e, self.F
        patches = F_.unfold(x, vt.P, stride=vt.P)[0].T[q]
        h = torch.cat([e.cls, (patches @ e.w + e.b + e.pos[q])[None], e.det], 1)
        nq = len(q)
        for li, layer in enumerate(self.m.vit.encoder.layer):
            att = layer.attention.attention
            z = layer.layernorm_before(h)
            k_new, v_new = self._split(att.key(z)), self._split(att.value(z))
            self.k[li][:, :, q], self.v[li][:, :, q] = k_new[:, :, 1:1 + nq], v_new[:, :, 1:1 + nq]
            keys = torch.cat([k_new[:, :, :1], self.k[li][:, :, roi], k_new[:, :, 1 + nq:]], 2)
            vals = torch.cat([v_new[:, :, :1], self.v[li][:, :, roi], v_new[:, :, 1 + nq:]], 2)
            ctx = F_.scaled_dot_product_attention(self._split(att.query(z)), keys, vals)
            h = layer.attention.output.dense(ctx.transpose(1, 2).reshape(1, h.shape[1], -1)) + h
            h = layer.output.dense(layer.intermediate(layer.layernorm_after(h))) + h
        h = self.m.vit.layernorm(h)[:, -vt.NDET:]
        return self.m.class_labels_classifier(h), self.m.bbox_predictor(h).sigmoid()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--frames", type=int, default=96)
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--block", type=int, default=40)
    p.add_argument("--dry", action="store_true")
    p.add_argument("--only", nargs="*", help="seulement ces configurations")
    a = p.parse_args()
    free_gb = int([l for l in open("/proc/meminfo") if l.startswith("MemAvailable")][0].split()[1]) / 1e6
    if free_gb < 3.0:
        sys.exit(f"only {free_gb:.1f} GB free: close some applications first")
    torch.set_num_threads(4)
    roi, uni = sample(37, "roi", a.frames), sample(42, "uniform", a.frames)
    rules = {k: np.load(os.path.join(RES, "baselines", f"{k}_masks.npz"))
             for k in ("codecsight_mv", "arena_cl", "arena_rgb01_cl")}
    vits = {arm: ve.load_vit(arm) for arm in ("V_full", "V_drop")}
    run = {arm: ve.DroppedVit(m) for arm, m in vits.items()}
    dyn = {c: load_dynamic(c) for c in CONFIGS if os.path.exists(os.path.join(DYN, c, "best.pt"))}

    x_roi = [ve.vit_input(f) for _, _, f, _ in roi]
    x_uni = [ve.vit_input(f) for _, _, f, _ in uni]
    keep = {"roi": [torch.from_numpy(np.where(m.reshape(-1))[0]) for _, _, _, m in roi]}
    for k, masks in rules.items():
        keep[k] = [torch.from_numpy(np.where(masks[s][i].reshape(-1))[0]) for s, i, _, _ in roi]
    dyn_tokens = {c: float(np.mean([n for n in __import__("vcm_vit_dynamic").layer_tokens(c)])) for c in CONFIGS}
    configs = {
        "vit_full_uniform": (lambda i: run["V_full"](x_uni[i]), vt.GH * vt.GW),
        "vit_drop_roi": (lambda i: run["V_drop"](x_roi[i], keep["roi"][i]), np.mean([len(k) for k in keep["roi"]])),
    }
    reuse = ReuseVit(vits["V_full"], x_uni[0])
    for k in ("codecsight_mv", "arena_cl", "arena_rgb01_cl"):  # images courantes ; l'image clé coûte vit_full_uniform
        configs[f"reuse_{k}"] = (lambda i, k=k: reuse(x_roi[i], keep[k][i]), np.mean([len(t) for t in keep[k]]))
    cached = CachedSequence(vits["V_drop"])
    configs["vit_drop_cache"] = (lambda i: cached.next(), cached.mean_recomputed)
    plain = CachedSequence(vits["V_drop"], cache=False)  # référence exacte du cache : mêmes clips, mêmes images, ordre
    configs["vit_drop_seq"] = (lambda i: plain.next(), plain.mean_recomputed)
    if a.only:
        configs = {k: v for k, v in configs.items() if k in a.only}
    for c in dyn:  # seulement les DynamicViT déjà entraînés
        configs[f"dyn_{c}"] = (lambda i, c=c: dyn[c](x_uni[i], "infer"), dyn_tokens[c])
    rows, idle, n = [], IdleMeter(windows=3, window_s=1.0, settle_s=1.0), len(roi)
    with torch.inference_mode():
        for f, _ in configs.values():
            for i in range(10):
                f(i)
        for r in range(a.rounds):
            order = list(configs)[r % len(configs):] + list(configs)[:r % len(configs)]
            for name in order:
                f, kept = configs[name]
                start = (r * a.block * 3) % max(n - a.block, 1)
                power = (float("nan"),) if a.dry else idle.measure()
                with Stage(energy=not a.dry) as stage:
                    for i in range(start, start + a.block):
                        f(i % n)
                u = stage.usage
                rows.append(dict(config=name, round=r, frames=a.block, wall_ms=u.wall_s / a.block * 1000,
                                 gross_mj=u.gross_j / a.block * 1000, idle_w=power[0],
                                 net_mj=(u.gross_j - power[0] * u.wall_s) / a.block * 1000, mean_tokens=kept, load=machine_load()))
                print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
                time.sleep(min(u.wall_s, 5))
    out = os.path.join(RES, "laptop_energy", datetime.datetime.now().strftime("%Y%m%d_%H%M%S") + ("_dry" if a.dry else ""))
    os.makedirs(out, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "energy.csv"), index=False)
    print(df.groupby("config")[["wall_ms", "net_mj", "idle_w", "mean_tokens"]].agg(["median", "std"]).round(2).to_string())
    print("saved to", out)


if __name__ == "__main__":
    main()
