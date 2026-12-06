# Fichier : partanen/vcm/fidelity.py
# Mesures machine à machine : la vidéo décodée est jugée par la machine, pas par un humain.
#
# Référence : ce que le modèle voit sur la vidéo d'origine, non compressée. On mesure alors ce que la compression a
# changé pour la machine, séparément de la qualité propre du modèle (un petit modèle rate des têtes même sans
# compression). La comparaison croisée « petit modèle sur vidéo VCM » contre « gros modèle sur vidéo d'origine »
# dit jusqu'où un modèle de tâche plus léger peut remplacer le gros, ce qui prépare l'allègement de la tâche.
import numpy as np

from .task import mean_average_precision

OPERATING_CONFIDENCE = 0.25  # seuil d'usage réel : les détections retenues par une application


def iou_matrix(a, b):
    """IoU entre chaque boîte de a (n, >=4) et de b (m, >=4)."""
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)), dtype=np.float32)
    x0 = np.maximum(a[:, None, 0], b[None, :, 0])
    y0 = np.maximum(a[:, None, 1], b[None, :, 1])
    x1 = np.minimum(a[:, None, 2], b[None, :, 2])
    y1 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = (x1 - x0).clip(0) * (y1 - y0).clip(0)
    area = lambda boxes: (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter).clip(1e-6)


def match(predictions, references, threshold=0.5):
    """Appariement glouton par score décroissant, comme COCO : liste de (prédiction, référence, IoU)."""
    order = np.argsort(-predictions[:, 4]) if len(predictions) else []
    ious = iou_matrix(predictions, references)
    used, pairs = set(), []
    for p in order:
        candidates = [(ious[p, r], r) for r in range(len(references)) if r not in used and ious[p, r] >= threshold]
        if candidates:
            best_iou, r = max(candidates)
            used.add(r)
            pairs.append((p, r, float(best_iou)))
    return pairs


def agreement(predictions, references):
    """Accord au seuil d'usage entre deux listes de détections par image (prédiction et référence en (n, 6)).
    Renvoie précision, rappel et F1 (IoU >= 0,5), IoU moyen des paires, dérive du score et erreur de compte."""
    true, predicted, expected, ious, drifts, count_errors = 0, 0, 0, [], [], []
    for pred, ref in zip(predictions, references):
        pred = pred[pred[:, 4] >= OPERATING_CONFIDENCE]
        ref = ref[ref[:, 4] >= OPERATING_CONFIDENCE] if ref.shape[1] > 4 else ref
        pairs = match(pred, ref)
        true, predicted, expected = true + len(pairs), predicted + len(pred), expected + len(ref)
        ious += [iou for _, _, iou in pairs]
        if ref.shape[1] > 4:
            drifts += [pred[p, 4] - ref[r, 4] for p, r, _ in pairs]
        count_errors.append(abs(len(pred) - len(ref)))
    precision = true / predicted if predicted else float("nan")
    recall = true / expected if expected else float("nan")
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    return {"precision": precision * 100, "recall": recall * 100, "f1": f1 * 100,
            "matched_iou": float(np.mean(ious)) * 100 if ious else float("nan"),
            "score_drift": float(np.mean(drifts)) if drifts else float("nan"),
            "count_error": float(np.mean(count_errors))}


def head_mask(boxes, geometry, grid):
    """Cellules d'une carte (grid x grid) couvertes par les boîtes, après le letterbox 640x640."""
    scale, left, top = geometry
    cell = 640 / grid
    mask = np.zeros((grid, grid), dtype=bool)
    for x0, y0, x1, y1 in boxes[:, :4]:
        c0, r0 = int((x0 * scale + left) // cell), int((y0 * scale + top) // cell)
        c1, r1 = int(np.ceil((x1 * scale + left) / cell)), int(np.ceil((y1 * scale + top) / cell))
        mask[max(r0, 0):min(r1, grid), max(c0, 0):min(c1, grid)] = True
    return mask


def feature_metrics(decoded, original, reference, geometry, prefix):
    """Niveau 3 : écart des cartes de caractéristiques, vidéo décodée contre originale, même modèle.
    Erreur relative (%) = ||F_décodé - F_original||² / ||F_original||², par image puis moyenne.
    Sur toute l'image (P3, P4, P5 et leur moyenne) et dans les têtes seules : le fond, volontairement dégradé par
    les méthodes RoI, ne compte pas dans la seconde. Têtes = détections du modèle sur l'original au seuil d'usage."""
    whole = {level: [] for level in original[0]}
    heads = []
    for dec, orig, ref in zip(decoded, original, reference):
        ref = ref[ref[:, 4] >= OPERATING_CONFIDENCE]
        in_heads = [0.0, 0.0]
        for level in orig:
            a, b = dec[level].astype(np.float32), orig[level].astype(np.float32)
            error, energy = ((a - b) ** 2).sum(axis=0), (b ** 2).sum(axis=0)
            whole[level].append(error.sum() / max(energy.sum(), 1e-12))
            if len(ref):
                mask = head_mask(ref, geometry, b.shape[-1])
                in_heads[0] += error[mask].sum() / max(energy[mask].sum(), 1e-12)
                in_heads[1] += 1
        if in_heads[1]:
            heads.append(in_heads[0] / in_heads[1])
    out = {f"{prefix}_feat_err_{level}": float(np.mean(values)) * 100 for level, values in whole.items()}
    out[f"{prefix}_feat_err"] = float(np.mean([out[f"{prefix}_feat_err_{level}"] for level in whole]))
    out[f"{prefix}_feat_err_heads"] = float(np.mean(heads)) * 100 if heads else float("nan")
    return out


def machine_metrics(predictions, reference, width, height, prefix):
    """mAP de la prédiction contre une référence machine (ses détections au seuil d'usage), puis l'accord."""
    kept = [r[r[:, 4] >= OPERATING_CONFIDENCE] for r in reference]
    map_all, map_50 = mean_average_precision(kept, predictions, width, height)
    out = {f"{prefix}_map": map_all, f"{prefix}_map50": map_50}
    out |= {f"{prefix}_{key}": value for key, value in agreement(predictions, reference).items()}
    return out
