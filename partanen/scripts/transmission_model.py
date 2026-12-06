# Fichier : partanen/scripts/transmission_model.py
# Énergie de transmission simulée : chaque bit envoyé coûte c joules (émission à l'émetteur + réception au récepteur).
# On ajoute c x bits par image à l'énergie mesurée de l'émetteur (E_roi + E_alloc + E_enc) et du décodage, et on
# balaie c sur trois ordres de grandeur. Seuil de rentabilité : c* = surcoût de calcul de la RoI / bits économisés.
# Quel coût par bit ? Le coût MARGINAL de la radio du téléphone : l'énergie en plus pour chaque bit en plus, la radio
# étant de toute façon allumée (une vidéo à 60 images/s envoie un paquet toutes les 16 ms : la radio ne s'endort pas
# entre deux images, ni en uniforme ni en RoI ; sa puissance de base, la même pour les deux, s'annule). Périmètre : les
# appareils seulement (émetteur + récepteur), pas l'infrastructure du réseau (station de base, cœur), dont l'énergie
# est surtout fixe et partagée. Valeurs (mW par Mbit/s = nJ/bit, montée à l'émetteur + descente au
# récepteur) :
#   - 4G LTE : pentes mesurées par Narayanan et al. (SIGCOMM 2021, table des pentes du modèle linéaire puissance-débit) :
#     montée 57,99 (S10) à 80,21 (S20U), descente 13,38 à 14,55 -> 71 à 95, repère 83 nJ/bit.
#   - 5G bande basse (S20U) : 29,15 + 13,52 ≈ 43 nJ/bit.
#   - 5G mmWave : 5,27 + 2,06 (S10) à 9,42 + 1,81 (S20U) -> 7 à 11, repère 9 nJ/bit.
#   - Wi-Fi 6 : 5,1 nJ/bit en montée sur Galaxy S10 (Liu et Choi, SIGMETRICS 2023 ; puissance ÷ débit à haut débit,
#     une seule direction) : repère 5 nJ/bit, plutôt une borne basse.
#   - LoRa (SF7, 125 kHz) : SX1276 à +13 dBm ≈ 29 mA x 3,3 V ≈ 96 mW pour 5,47 kbit/s -> ≈ 17,5 µJ/bit (calcul sur fiche
#     technique) ; ne peut pas porter ces flux (100 à 2 400 kbit/s) : repère seulement.
#   - Filaire (Ethernet, fibre) : pas de radio ; la puissance de l'interface dépend très peu du débit : coût marginal à
#     l'appareil proche de zéro (non tracé sur l'échelle logarithmique).
# Données : énergie de l'émetteur et du décodage (QP 32 et 37) et débits mesurés, lus dans summary/all_results.csv.
# Usage : python partanen/scripts/transmission_model.py <dossier night> <dossier de sortie>
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# nJ/bit, montée + descente ; (nom, coût, couleur)
LINKS = {"Wi-Fi 6": (5.0, "#009E73"), "5G mmWave": (9.0, "#56B4E9"), "5G low-band": (43.0, "#CC79A7"),
         "4G LTE": (83.0, "#E69F00"), "LoRa*": (17500.0, "#882255")}
METHODS = {"uniform": ("uniform coding", dict(color="#333333", ls="--")),
           "yolo_k64_track_qpmap": ("ROI coding (K = 64 + tracker)", dict(color="#0072B2", ls="-")),
           "yolo_k64_track_c05_qpmap": ("ROI coding, sender conf 0.05", dict(color="#56B4E9", ls="-."))}
FPS = 60


def table(night):
    """Par résolution, méthode et QP : énergie de l'émetteur + décodage (mJ/image) et kbit par image."""
    e = pd.read_csv(os.path.join(night, "summary", "all_results.csv"))
    e = e[(e.receiver == "all") & e.E_sender.notna() & e.method.isin(METHODS)]
    e = e.groupby(["resolution", "method", "qp"])[["E_sender", "E_dec", "bitrate_kbps"]].mean().reset_index()
    e["E_chain"] = e.E_sender + e.E_dec
    e["kbit_per_frame"] = e.bitrate_kbps / FPS
    return e


def main():
    night, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.alpha": .3, "figure.dpi": 130, "savefig.bbox": "tight"})
    t = table(night)
    c = np.logspace(0, 4.4, 220)  # 1 nJ/bit à 25 µJ/bit
    rows = []
    for qp in sorted(t.qp.unique()):
        part = t[t.qp == qp]
        resolutions = [r for r in ("360p", "720p", "1080p") if r in set(part.resolution)]
        fig, axs = plt.subplots(1, len(resolutions), figsize=(3.6 * len(resolutions), 3.8), squeeze=False)
        for ax, res in zip(axs[0], resolutions):
            uni = part[(part.resolution == res) & (part.method == "uniform")].iloc[0]
            for method, (label, style) in METHODS.items():
                r = part[(part.resolution == res) & (part.method == method)]
                if r.empty:
                    continue
                r = r.iloc[0]
                total = r.E_chain + r.kbit_per_frame * 1000 * c * 1e-6  # mJ
                ax.plot(c, total, label=label, lw=2.2, **style)
                if method != "uniform":
                    extra, saved = r.E_chain - uni.E_chain, (uni.kbit_per_frame - r.kbit_per_frame) * 1000
                    breakeven = extra / saved * 1e6 if saved > 0 else np.nan  # nJ/bit
                    row = dict(qp=qp, resolution=res, method=method, E_chain_uniform=uni.E_chain, E_chain_roi=r.E_chain,
                               kbit_uniform=uni.kbit_per_frame, kbit_roi=r.kbit_per_frame, breakeven_nj_per_bit=breakeven)
                    for link, (cost, _) in LINKS.items():
                        e_uni = uni.E_chain + uni.kbit_per_frame * 1000 * cost * 1e-6
                        e_roi = r.E_chain + r.kbit_per_frame * 1000 * cost * 1e-6
                        row[f"change_pct_{link}"] = 100 * (e_roi / e_uni - 1)
                    rows.append(row)
                    if 0 < breakeven < c[-1]:
                        y = r.E_chain + r.kbit_per_frame * breakeven * 1e-3
                        ax.plot([breakeven], [y], marker="o", ms=8, color=style["color"], mec="white", zorder=5)
                        if method == "yolo_k64_track_qpmap":  # une seule étiquette par panneau (sinon elles se chevauchent)
                            ax.annotate(f"break-even\n{breakeven / 1000:.1f} µJ/bit", (breakeven, y), xytext=(-10, 18),
                                        textcoords="offset points", ha="right", fontsize=9, color=style["color"],
                                        bbox=dict(boxstyle="round,pad=.2", fc="white", ec="none", alpha=.9))
            for link, (cost, color) in LINKS.items():
                ax.axvline(cost, color=color, lw=2.2, alpha=.85, zorder=1, 
                           label=f"{link}: {cost:,.0f} nJ/bit" if res == resolutions[0] else None)
            ax.set_xscale("log")
            from matplotlib.ticker import FuncFormatter
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.set_title(f"{res}, QP {qp}: uniform {uni.bitrate_kbps:.0f} kb/s", fontsize=10)
            ax.set_xlabel("link energy (nJ/bit)")
        axs[0][0].set_ylabel("sender + decoding + link (mJ per frame)")
        handles, labels = axs[0][0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=9, frameon=False, bbox_to_anchor=(.5, -.22))
        fig.suptitle("Simulated: E = E_sender + E_dec + c x bits per frame, c = marginal radio energy per bit (send + "
                     "receive).\nLines: measured smartphone slopes (4G, 5G: Narayanan et al. 2021; Wi-Fi 6: Liu & Choi "
                     "2023); *LoRa cannot carry these bitrates. Wired: c ≈ 0. Dot: break-even c.", fontsize=10, y=1.1)
        fig.savefig(os.path.join(out, f"transmission_qp{qp}.png"))
        fig.savefig(os.path.join(out, f"transmission_qp{qp}.pdf"))
        plt.close(fig)
    df = pd.DataFrame(rows).round(2)
    df.to_csv(os.path.join(out, "transmission_breakeven.csv"), index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
