# Fichier : colab/2_yolo_carte_qp/vcm_qp_eval.py
# Test CNN « YOLO qui lit la carte de QP » : évaluation des bras sur les clips de test (films 14 et 15 de
# HollywoodHeads, têtes vérifiées à la main), à chaque QP fixe, sur les deux flux.
#   B (affiné uniforme)  : sur flux uniforme (B_uniform) et sur flux RoI (C_roi)
#   C (affiné RoI, RVB)  : sur flux RoI (C_roi) et sur flux uniforme (C_on_uniform)
#   D (RoI + carte QP)   : sur flux RoI avec sa carte (D_roi_qp), RoI avec carte plate (E_roi_flatmap),
#                          flux uniforme avec sa carte plate (D_on_uniform)
#   A (YOLOv8n COCO, non affiné, classe « person » exclue) n'est pas évalué : il ne détecte pas de têtes.
# Débit : octets des flux de sweep.csv, à 24 images/s. Sortie : Drive, vcm_roi_colab/eval.csv
# Usage : python vcm_qp_eval.py
import glob
import os

import pandas as pd

LOCAL, D = "/content/qp_data", "/content/drive/MyDrive/vcm_roi_colab"
TESTS = {"B_uniform": [("B_uniform", "uniform"), ("C_roi", "roi")],
         "C_roi": [("C_roi", "roi"), ("C_on_uniform", "uniform")],
         "D_roi_qp": [("D_roi_qp", "roi"), ("E_roi_flatmap", "roi"), ("D_on_uniform", "uniform")]}


def main():
    from ultralytics import YOLO
    sweep = pd.read_csv(os.path.join(D, "qp_data", "sweep.csv"))
    rate = {}
    for qp, g in sweep.groupby("qp"):
        frames = g.frames.sum()
        rate[(qp, "uniform")] = g.uniform_bytes.sum() * 8 / frames * 24 / 1000
        rate[(qp, "roi")] = g.roi_bytes.sum() * 8 / frames * 24 / 1000
    out = os.path.join(D, "eval.csv")
    rows = pd.read_csv(out).to_dict("records") if os.path.exists(out) else []
    done = {(r["run"], r["test"], r["qp"]) for r in rows}
    for weights in sorted(glob.glob(os.path.join(D, "runs", "*", "weights", "best.pt"))):
        run = weights.split("/")[-3]
        arm, size, seed = run.rsplit("_", 2)
        model = YOLO(weights)
        for test, stream in TESTS[arm]:
            for qp in sorted(sweep.qp.unique()):
                if (run, test, qp) in done:
                    continue
                folder = os.path.join(LOCAL, "sweep", f"qp{qp}", test)
                yaml = os.path.join(LOCAL, f"eval_{test}_{qp}.yaml")
                open(yaml, "w").write(f"path: {folder}\ntrain: images\nval: images\nnames: {{0: head}}\n"
                                      f"channels: {4 if test.startswith(('D', 'E')) else 3}\n")
                m = model.val(data=yaml, imgsz=int(size), batch=64, verbose=False, plots=False)
                rows.append(dict(run=run, arm=arm, size=int(size), seed=int(seed[1:]), test=test, stream=stream,
                                 qp=int(qp), kbps=rate[(qp, stream)], map=m.box.map * 100, map50=m.box.map50 * 100,
                                 precision=m.box.mp * 100, recall=m.box.mr * 100))
                print(rows[-1], flush=True)
                pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == "__main__":
    main()
