# Fichier : partanen/vcm/quality.py
# Qualité d'image pour l'humain : PSNR et SSIM de la luminance, sur toute l'image, dans les têtes et dans le fond.
#
# Les têtes sont les boîtes de référence (sans marge), les mêmes pour toutes les méthodes : on voit ainsi que la RoI
# garde sa qualité pendant que le fond la perd, et en quoi un flou (Gaussian) diffère d'un QP plus élevé (QpMap).
import cv2
import numpy as np

PSNR_CAP = 100.0  # images identiques : PSNR infini, plafonné pour rester moyennable


def head_mask(labels, width, height):
    mask = np.zeros((height, width), dtype=bool)
    for x0, y0, x1, y1 in labels[:, :4]:
        mask[max(0, int(y0)):int(np.ceil(y1)), max(0, int(x0)):int(np.ceil(x1))] = True
    return mask


def psnr(squared_error):
    mse = float(squared_error.mean()) if squared_error.size else float("nan")
    return PSNR_CAP if mse == 0 else 10 * np.log10(255 ** 2 / mse)


def ssim_map(a, b):
    """Carte SSIM (Wang et al. 2004) : fenêtre gaussienne 11x11, sigma 1,5."""
    a, b = a.astype(np.float32), b.astype(np.float32)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    blur = lambda x: cv2.GaussianBlur(x, (11, 11), 1.5)
    mu_a, mu_b = blur(a), blur(b)
    var_a, var_b, cov = blur(a * a) - mu_a ** 2, blur(b * b) - mu_b ** 2, blur(a * b) - mu_a * mu_b
    return ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (var_a + var_b + c2))


def frame_quality(original_y, decoded_y, mask):
    """PSNR (dB) et SSIM d'une image : toute l'image, têtes, fond. NaN pour une zone vide."""
    error = (original_y.astype(np.float32) - decoded_y.astype(np.float32)) ** 2
    similarity = ssim_map(original_y, decoded_y)
    out = {"psnr": psnr(error), "ssim": float(similarity.mean())}
    for zone, where in (("heads", mask), ("background", ~mask)):
        out[f"psnr_{zone}"] = psnr(error[where]) if where.any() else float("nan")
        out[f"ssim_{zone}"] = float(similarity[where].mean()) if where.any() else float("nan")
    return out


def clip_quality(originals_y, decoded_y, labels, width, height):
    """Moyenne sur les images évaluées."""
    rows = [frame_quality(o, d, head_mask(l, width, height)) for o, d, l in zip(originals_y, decoded_y, labels)]
    return {key: float(np.nanmean([r[key] for r in rows])) for key in rows[0]}
