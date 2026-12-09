# Fichier : colab/4_comparaisons/vcm_vit_compare.py   (portable)
# Méthodes finales : ViT complet, V_drop, V_drop + cache de la RoI, DynamicViT (rho 0,7, réglé sur la validation),
# CodecSight et Arena (boucle fermée) avec réutilisation des jetons. Énergie : colab/4_comparaisons/vcm_vit_energy_baselines.py.
# Réunit les résultats du test ViT (22/11 : V_full, V_drop) et des comparaisons du 07/12 (DynamicViT, règles d'Arena et
# de CodecSight) : tableau à débit égal (interpolation sur log débit) et figures précision-débit et précision-calcul.
# Entrées (copiées depuis Drive vcm_roi_colab/vit/) : results_colab/vit_20261122/eval_all.csv,
#   results_colab/vit_20261207/dynamic_final/eval_D_rho07.csv (DynamicViT final, réglages choisis sur la validation),
#   results_colab/vit_20261207/cache/test_tau8_R16.csv (V_drop + cache de la RoI),
#   results_colab/vit_20261207/baselines/eval_baselines.csv (règles sans réutilisation) et eval_reuse.csv
# Sorties : results_colab/vit_20261207/compare_equal_bitrate.csv, compare_*.png
# Usage : python colab/4_comparaisons/vcm_vit_compare.py
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # racine du dépôt
OLD, NEW = os.path.join(ROOT, "results_colab", "vit_20261122"), os.path.join(ROOT, "results_colab", "vit_20261207")

# (modèle, test) -> nom affiché, et où sont choisis les jetons
METHODS = {
    ("V_full", "uniform_full"): ("ViT complet, flux uniforme", "aucun élagage"),
    ("V_drop", "roi_roimask"): ("Notre méthode (carte de QP, flux RoI)", "émetteur"),
    ("V_drop", "roi_cache"): ("Notre méthode + cache de la RoI (tau 2 px, R 16)", "émetteur + vecteurs du flux"),
    ("D_rho07", "uniform_dynamic"): ("DynamicViT (rho = 0,7, réglé sur la validation), flux uniforme", "récepteur, contenu"),
    ("V_full", "codecsight_mv_reuse"): ("CodecSight (vecteurs, réutilisation)", "récepteur, vecteurs + mémoire"),
    ("V_full", "arena_cl_reuse"): ("Arena, F en 0-255 (boucle fermée, réutilisation)", "émetteur, retour du récepteur + mémoire"),
    ("V_full", "arena_rgb01_cl_reuse"): ("Arena, F en RVB 0-1 (boucle fermée, réutilisation)", "émetteur, retour du récepteur + mémoire"),
}
TARGETS = (130.0, 65.0)  # kb/s : notre flux RoI aux QP 32 et 37 (129 et 69 kb/s)


def load():
    parts = [pd.read_csv(os.path.join(OLD, "eval_all.csv"))]
    parts += [pd.read_csv(os.path.join(NEW, "dynamic_final", "eval_D_rho07.csv"))]  # DynamicViT final (recherche sur la validation)
    for f in ("eval_baselines.csv", "eval_reuse.csv"):
        f = os.path.join(NEW, "baselines", f)
        if os.path.exists(f):
            parts.append(pd.read_csv(f))
    c = pd.read_csv(os.path.join(NEW, "cache", "test_tau8_R16.csv"))  # cache de la RoI (vcm_vit_cache.py test)
    c = c[c.method != "V_drop"]
    for heads, col in (("all", "ap_all"), ("inside", "ap_inside")):
        parts.append(pd.DataFrame(dict(model="V_drop", test="roi_cache", qp=c.qp, kbps=c.kbps, gflops=c.gflops, heads=heads, ap=c[col])))
    e = pd.concat(parts, ignore_index=True)
    return e[[(m, t) in METHODS for m, t in zip(e.model, e.test)]].drop_duplicates(["model", "test", "qp", "heads"])


def energy():
    """Énergie nette du ViT par image sur le portable (médiane RAPL, colab/4_comparaisons/vcm_vit_energy_baselines.py, 08/12).
    Méthodes à mémoire : image courante + image clé / I entière à sa vraie fréquence (CodecSight 1/16, Arena 1/32).
    Cache de la RoI : rapport mesuré sur les mêmes suites d'images que V_drop (run du 08/12 06:04), appliqué à V_drop."""
    d = os.path.join(NEW, "laptop_energy")
    main_ = pd.read_csv(os.path.join(d, "20261208_055346", "energy.csv")).groupby("config").net_mj.median()
    pair = pd.read_csv(os.path.join(d, "20261208_060421", "energy.csv")).groupby("config").net_mj.median()
    full = main_["vit_full_uniform"]
    key = lambda name, k: (1 / k) * full + (1 - 1 / k) * main_[name]
    m = {METHODS[("V_full", "uniform_full")][0]: full,
         METHODS[("V_drop", "roi_roimask")][0]: main_["vit_drop_roi"],
         METHODS[("V_drop", "roi_cache")][0]: main_["vit_drop_roi"] * pair["vit_drop_cache"] / pair["vit_drop_seq"],
         METHODS[("D_rho07", "uniform_dynamic")][0]: main_["dyn_D_rho07"],
         METHODS[("V_full", "codecsight_mv_reuse")][0]: key("reuse_codecsight_mv", 16),
         METHODS[("V_full", "arena_cl_reuse")][0]: key("reuse_arena_cl", 32),
         METHODS[("V_full", "arena_rgb01_cl_reuse")][0]: key("reuse_arena_rgb01_cl", 32)}
    return {k: round(float(v), 1) for k, v in m.items()}


def at_rate(g, kbps, col):
    g = g.sort_values("kbps")
    if not g.kbps.min() <= kbps <= g.kbps.max():
        return np.nan
    return float(np.interp(np.log(kbps), np.log(g.kbps), g[col]))


def main():
    e = load()
    rows = []
    for (m, t), (label, where) in METHODS.items():
        g = e[(e.model == m) & (e.test == t)]
        if g.empty:
            continue
        row = dict(method=label, tokens_chosen=where, gflops=round(g.gflops.mean(), 2))
        for k in TARGETS:
            for heads in ("all", "inside", "outside"):
                row[f"ap_{heads}_{k:.0f}kbps"] = round(at_rate(g[g.heads == heads], k, "ap"), 1)
        rows.append(row)
    t = pd.DataFrame(rows)
    t["energy_mj"] = [energy().get(r["method"], np.nan) for r in rows]
    t.to_csv(os.path.join(NEW, "compare_equal_bitrate.csv"), index=False)
    print(t.to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for ax, heads, title in zip(axes, ("all", "inside"), ("Toutes les têtes", "Têtes dans notre RoI")):
        for (m, tt), (label, _) in METHODS.items():
            g = e[(e.model == m) & (e.test == tt) & (e.heads == heads)].sort_values("kbps")
            if len(g):
                ours = m == "V_drop" and tt == "roi_roimask"
                ax.plot(g.kbps, g.ap, marker="o", ms=4, lw=2.6 if ours else 1.4, label=f"{label} ({g.gflops.mean():.1f} GFLOPs)",
                        **({"color": "k"} if ours else {}))
        ax.set_xscale("log")
        ax.set_xlabel("Débit (kb/s, échelle log)")
        ax.set_title(title)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("AP@[.5:.95]")
    axes[1].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(NEW, "compare_ap_vs_bitrate.png"), dpi=150)

    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    for r in rows:
        ax.scatter(r["gflops"], r["ap_inside_130kbps"], s=50)
        ax.annotate(r["method"], (r["gflops"], r["ap_inside_130kbps"]), fontsize=7, xytext=(4, 3), textcoords="offset points")
    ax.set_xlabel("Calcul du ViT (GFLOPs par image)")
    ax.set_ylabel("AP têtes dans la RoI, à 130 kb/s")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(NEW, "compare_ap_vs_gflops.png"), dpi=150)
    print("figures :", NEW)


if __name__ == "__main__":
    main()
