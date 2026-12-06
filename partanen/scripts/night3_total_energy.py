# Fichier : partanen/scripts/night3_total_energy.py
# Nuit 3 : énergie totale de la chaîne par image (sans transmission), MESURÉE, pour chaque modèle de tâche et chaque
# fréquence de la tâche au récepteur (K = 1, 8, 16), uniforme contre RoI, en barres empilées par étape, avec le mAP.
# Données : summary/energy_qp32_37.csv (summarize.py : énergie nette, moyenne des répétitions) et quality.csv (mAP,
# dont la tâche une image sur K mesurée dans la passe de précision). Moyenne des 7 vidéos, ou d'une résolution.
#   Deux modes (relecture du code du 01/12 : ne pas mettre la précision à débit égal sur une barre d'énergie mesurée à un
#   autre QP) :
#   - même QP (défaut) : uniforme et RoI au même QP, énergie et mAP au même QP ;
#   - --pair : débit à peu près égal, deux points MESURÉS : RoI à --qp (32) contre uniforme à --qp + 5 (37) ; chaque
#     barre porte l'énergie et le mAP de son propre QP, et le débit est écrit dessous.
# Usage : python partanen/scripts/night3_total_energy.py <dossier du run> [night3] [--qp 37] [--resolution 1080p]
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

SENDERS = {"uniform": "U", "yolo_k64_track_qpmap": "ROI"}
MODELS = [("head_n", "YOLOv8n"), ("head_s", "YOLOv8s"), ("head_m", "YOLOv8m")]
KS = [(1, "every frame"), (8, "1 in 8"), (16, "1 in 16")]
STAGES = [("E_roi", "E_roi (finding the ROI)", "#CC79A7"), ("E_alloc", "E_alloc (QP map)", "#F0E442"),
          ("E_enc", "E_enc (encoding)", "#0072B2"), ("E_dec", "E_dec (decoding)", "#56B4E9"),
          ("task", "E_task (task model, + tracking if K > 1)", "#E69F00")]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("config", nargs="?", default="night3")
    p.add_argument("--qp", type=int, default=37)
    p.add_argument("--resolution")
    p.add_argument("--pair", action="store_true", help="RoI à --qp contre uniforme à --qp + 5 (débit à peu près égal)")
    a = p.parse_args()
    data = os.path.join(a.run, a.config)
    out = os.path.join(data, "night3_figures")
    e = pd.read_csv(os.path.join(data, "summary", "energy_qp32_37.csv"))
    q = pd.read_csv(os.path.join(data, "quality.csv"))
    if a.resolution:
        e, q = e[e.resolution == a.resolution], q[q.resolution == a.resolution]
    qp_of = {"uniform": a.qp + 5 if a.pair else a.qp, "yolo_k64_track_qpmap": a.qp}
    e = e.groupby(["method", "qp"]).mean(numeric_only=True)
    acc = q.groupby(["method", "qp"]).mean(numeric_only=True)
    rows = []
    for method in SENDERS:
        for model, mname in MODELS:
            for k, kname in KS:
                tag = model if k == 1 else f"rx{k}_{model}"
                mq = qp_of[method]
                row = dict(method=method, qp=mq, model=mname, K=k,
                           **{s: max(e.loc[(method, mq), s], 0) for s, _, _ in STAGES[:4]},
                           task=e.loc[(method, mq), f"E_task_{tag}"], mAP=acc.loc[(method, mq), f"map_{tag}"],
                           kbps=acc.loc[(method, mq), "bitrate_kbps"])
                row["total"] = sum(row[s] for s, _, _ in STAGES)
                rows.append(row)
    t = pd.DataFrame(rows)
    base = t[t.K == 1].set_index(["method", "model"]).total
    t["vs_K1_pct"] = [100 * (r.total / base[(r.method, r.model)] - 1) for r in t.itertuples()]
    tag = (f"pair_roi{a.qp}_uni{a.qp + 5}" if a.pair else f"qp{a.qp}") + (f"_{a.resolution}" if a.resolution else "")
    t.round(2).to_csv(os.path.join(out, f"10_total_energy_{tag}.csv"), index=False)

    # Taille pensée pour une page A4 (16 cm de large) : le texte reste lisible une fois réduit
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.alpha": .3, "figure.dpi": 140, "savefig.bbox": "tight"})
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 4.6))
    for ax, (_, mname) in zip(axs, MODELS):
        part, x, pos, labels = t[t.model == mname], 0, [], []
        for k, kname in KS:
            start = x
            for method, short in SENDERS.items():
                r = part[(part.K == k) & (part.method == method)].iloc[0]
                bottom = 0
                for s, _, color in STAGES:
                    ax.bar(x, r[s], bottom=bottom, color=color, width=.8, edgecolor="white", linewidth=.6,
                           hatch="//" if method == "uniform" else None, alpha=.75 if method == "uniform" else 1)
                    bottom += r[s]
                text = f"{r.mAP:.1f}"
                if k > 1:
                    text += f"\n{r.vs_K1_pct:+.0f}%"
                ax.text(x, bottom, text, ha="center", va="bottom", fontsize=8.5)
                pos.append(x)
                labels.append(short)
                x += 1
            ax.text((start + x - 1) / 2, -0.09, kname, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=9.5)
            x += .7
        ax.set_xticks(pos, labels, fontsize=8.5)
        ax.set_title(mname, loc="left", fontweight="bold", fontsize=10)
        ax.set_ylim(0, part.total.max() * 1.25)
        ax.set_ylabel("energy per frame (mJ)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in STAGES]
    handles += [plt.Rectangle((0, 0), 1, 1, facecolor="#bbbbbb", hatch="//", alpha=.75, edgecolor="white"),
                plt.Rectangle((0, 0), 1, 1, facecolor="#777777")]
    fig.legend(handles, [n for _, n, _ in STAGES] + ["U = uniform coding (hatched)", "ROI = ROI coding (solid)"],
               loc="lower center", ncol=3, fontsize=9, frameon=False, bbox_to_anchor=(.5, -.13))
    where = a.resolution or "mean of 7 videos (360p-1080p)"
    if a.pair:
        kb = t.groupby("method").kbps.first()
        title = (f"Night 3, measured, about equal bitrate, {where}: U = uniform QP {a.qp + 5} ({kb['uniform']:.0f} kb/s), "
                 f"ROI = ROI QP {a.qp} ({kb[[m for m in kb.index if m != 'uniform'][0]]:.0f} kb/s). "
                 "Above each bar: mAP at its own QP; change against K = 1")
    else:
        title = (f"Night 3, measured, same QP ({a.qp}): total energy per frame (no transmission), {where}. "
                 "Above each bar: mAP; change against K = 1")
    fig.suptitle(title.replace(". Above", ".\nAbove"), fontsize=10, x=.01, ha="left")
    fig.tight_layout()
    fig.savefig(os.path.join(out, f"10_total_energy_{tag}.png"))
    fig.savefig(os.path.join(out, f"10_total_energy_{tag}.pdf"))
    print(t[["method", "qp", "kbps", "model", "K", "E_roi", "E_enc", "E_dec", "task", "total", "vs_K1_pct", "mAP"]]
          .round(1).to_string(index=False))


if __name__ == "__main__":
    main()
