# Fichier : colab/2_yolo_carte_qp/vcm_qp_split.py
# Test CNN « YOLO qui lit la carte de QP » : précision séparée pour les têtes DANS la RoI de l'émetteur et HORS RoI.
# La chaîne RoI abandonne par construction les têtes que l'émetteur n'a pas vues (codées au QP de base + 12) ; la
# question juste pour un modèle de tâche est donc sa précision sur les têtes dans la RoI, et à part, ce qu'il récupère
# hors RoI.
#   Tête « dans la RoI » : au moins la moitié de sa boîte tombe dans des LCU au QP de base (carte de QP du flux RoI du
#   même clip). Sur le flux uniforme, on garde la même partition (têtes que la RoI aurait protégées), pour comparer.
#   Score avec zones ignorées (comme les régions « ignore » de COCO) : pour le groupe « dans », une prédiction qui
#   tombe sur une tête « hors » n'est ni un vrai ni un faux positif, et inversement.
#   AP50, AP50-95 (COCO, 101 points), rappel et précision au seuil de confiance 0,25 (IoU 0,5).
# Prédictions : passe de validation d'Ultralytics (save_txt), pour lire les images 4 canaux exactement comme vcm_qp_eval.
# Sortie : Drive, vcm_roi_colab/split.csv ; prédictions gardées dans /content/split_preds.
# Usage : python vcm_qp_split.py [--runs B_uniform_640_s0 ...] [--qps 37]
import argparse
import glob
import os

import numpy as np
import pandas as pd

LOCAL, D = "/content/qp_data", "/content/drive/MyDrive/vcm_roi_colab"
PREDS = "/content/split_preds"
TESTS = {"B_uniform": [("B_uniform", "uniform"), ("C_roi", "roi")],
         "C_roi": [("C_roi", "roi"), ("C_on_uniform", "uniform")],
         "D_roi_qp": [("D_roi_qp", "roi"), ("E_roi_flatmap", "roi"), ("D_on_uniform", "uniform")]}
THRESHOLDS = np.linspace(0.5, 0.95, 10)
CONF = 0.25


def truth(qp):
    """Pour chaque image de test au QP donné : boîtes des têtes (pixels) et appartenance à la RoI."""
    out = {}
    for path in sorted(glob.glob(os.path.join(D, "qp_data", "test_sweep", f"*_qp{qp}.npz"))):
        d = np.load(path)
        stem, w, h, heads, maps = os.path.basename(path)[:-4], int(d["width"]), int(d["height"]), d["heads"], d["qp_maps"]
        for i in range(len(d["names"])):
            boxes = heads[heads[:, 0] == i][:, 1:]
            boxes = boxes[(boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])]
            protected = np.repeat(np.repeat(maps[i] == 0, 64, 0), 64, 1)[:h, :w]
            inside = np.array([protected[int(y0):int(np.ceil(y1)), int(x0):int(np.ceil(x1))].mean() >= 0.5
                               for x0, y0, x1, y1 in boxes], bool)
            out[f"{stem}_{i:02d}"] = (boxes, inside, w, h)
    return out


def predictions(folder, gt):
    """Prédictions sauvées par Ultralytics (cls x y w h conf, normalisées) -> boîtes en pixels + confiance."""
    path = os.path.join(folder, "labels")
    preds = {}
    for f in glob.glob(os.path.join(path, "*.txt")):
        a = np.loadtxt(f, ndmin=2)
        if len(a):
            stem = os.path.basename(f)[:-4]
            _, _, iw, ih = gt[stem]
            x, y, bw, bh, conf = a[:, 1] * iw, a[:, 2] * ih, a[:, 3] * iw, a[:, 4] * ih, a[:, 5]
            preds[stem] = np.column_stack([x - bw / 2, y - bh / 2, x + bw / 2, y + bh / 2, conf])
    return preds


def iou(a, b):
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    x0, y0 = np.maximum(a[:, None, 0], b[None, :, 0]), np.maximum(a[:, None, 1], b[None, :, 1])
    x1, y1 = np.minimum(a[:, None, 2], b[None, :, 2]), np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    area = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter)


def score(gt, preds, group):
    """AP par seuil d'IoU pour les têtes du groupe (True = dans la RoI), les autres têtes étant des zones ignorées."""
    n_gt = sum(int((inside == group).sum()) for _, inside, _, _ in gt.values())
    ap, rec, prec = [], None, None
    for t in THRESHOLDS:
        confs, hits = [], []
        for stem, (boxes, inside, _, _) in gt.items():
            p = preds.get(stem, np.zeros((0, 5)))
            p = p[np.argsort(-p[:, 4])]
            keep, ign = boxes[inside == group], boxes[inside != group]
            m_keep, m_ign = iou(p[:, :4], keep), iou(p[:, :4], ign)
            used = np.zeros(len(keep), bool)
            for k in range(len(p)):
                cand = np.where(~used & (m_keep[k] >= t))[0] if len(keep) else []
                if len(cand):
                    used[cand[np.argmax(m_keep[k, cand])]] = True
                    confs.append(p[k, 4]); hits.append(1)
                elif len(ign) and m_ign[k].max() >= t:
                    continue  # tombe sur une tête de l'autre groupe : ignorée
                else:
                    confs.append(p[k, 4]); hits.append(0)
        order = np.argsort(-np.array(confs))
        hits, confs = np.array(hits)[order], np.array(confs)[order]
        tp, fp = np.cumsum(hits), np.cumsum(1 - hits)
        recall, precision = tp / max(n_gt, 1), tp / np.maximum(tp + fp, 1)
        envelope = np.maximum.accumulate(precision[::-1])[::-1] if len(precision) else precision
        points = np.linspace(0, 1, 101)
        idx = np.searchsorted(recall, points, side="left")
        ap.append(np.mean([envelope[i] if i < len(envelope) else 0 for i in idx]))
        if t == 0.5:
            sel = confs >= CONF
            rec, prec = hits[sel].sum() / max(n_gt, 1), hits[sel].sum() / max(sel.sum(), 1)
    return dict(n_heads=n_gt, ap50=ap[0] * 100, ap=np.mean(ap) * 100, recall=rec * 100, precision=prec * 100)


def main():
    from ultralytics import YOLO
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="*")
    parser.add_argument("--qps", nargs="*", type=int)
    args = parser.parse_args()
    sweep = pd.read_csv(os.path.join(D, "qp_data", "sweep.csv"))
    rate = {}
    for qp, g in sweep.groupby("qp"):
        rate[(qp, "uniform")] = g.uniform_bytes.sum() * 8 / g.frames.sum() * 24 / 1000
        rate[(qp, "roi")] = g.roi_bytes.sum() * 8 / g.frames.sum() * 24 / 1000
    qps = args.qps or sorted(sweep.qp.unique())
    out = os.path.join(D, "split.csv")
    rows = pd.read_csv(out).to_dict("records") if os.path.exists(out) else []
    done = {(r["run"], r["test"], r["qp"]) for r in rows}
    gts = {qp: truth(qp) for qp in qps}
    for weights in sorted(glob.glob(os.path.join(D, "runs", "*", "weights", "best.pt"))):
        run = weights.split("/")[-3]
        if args.runs and run not in args.runs:
            continue
        arm, size, seed = run.rsplit("_", 2)
        model = None
        for test, stream in TESTS[arm]:
            for qp in qps:
                if (run, test, qp) in done:
                    continue
                name = f"{run}_{test}_qp{qp}"
                folder = os.path.join(PREDS, name)
                if not os.path.exists(os.path.join(folder, "complete")):
                    model = model or YOLO(weights)
                    yaml = os.path.join(LOCAL, f"split_{test}_{qp}.yaml")
                    open(yaml, "w").write(f"path: {LOCAL}/sweep/qp{qp}/{test}\ntrain: images\nval: images\n"
                                          f"names: {{0: head}}\nchannels: {4 if test.startswith(('D', 'E')) else 3}\n")
                    model.val(data=yaml, imgsz=int(size), batch=64, verbose=False, plots=False, save_txt=True,
                              save_conf=True, project=PREDS, name=name, exist_ok=True)
                    open(os.path.join(folder, "complete"), "w").write("ok")
                preds = predictions(folder, gts[qp])
                for group, label in ((True, "inside"), (False, "outside")):
                    rows.append(dict(run=run, arm=arm, size=int(size), seed=int(seed[1:]), test=test, stream=stream,
                                     qp=int(qp), kbps=rate[(qp, stream)], heads=label, **score(gts[qp], preds, group)))
                    print({k: (round(v, 1) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
                pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == "__main__":
    main()
