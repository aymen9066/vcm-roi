# Fichier : partanen/vcm/metrics.py
# BD-rate sur le mAP, repris de la réplication de Różek (colab/rozek_lib.py).
# Avec seulement 5 QP et un mAP bruité sur 30 images, c'est un indicateur de tendance, pas une mesure fine.
import numpy as np
from scipy.optimize import minimize


def monotonic_cubic(x, y):
    """Cubique de la Sect. 6.2 (Eq. 4) : f' >= 0 et f'' <= 0 sur l'intervalle (réimplémentation)."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    grid = np.linspace(x.min(), x.max(), 41)
    basis = np.stack([np.ones_like(x), x, x ** 2, x ** 3], axis=1)
    d1 = np.stack([np.zeros_like(grid), np.ones_like(grid), 2 * grid, 3 * grid ** 2], axis=1)
    d2 = np.stack([np.zeros_like(grid), np.zeros_like(grid), 2 * np.ones_like(grid), 6 * grid], axis=1)
    start = np.array([y.mean(), 0.0, 0.0, 0.0])
    res = minimize(lambda c: np.sum((basis @ c - y) ** 2), start, jac=lambda c: 2 * basis.T @ (basis @ c - y),
                   method="SLSQP", options=dict(maxiter=500, ftol=1e-9),
                   constraints=[dict(type="ineq", fun=lambda c: d1 @ c, jac=lambda c: d1),
                                dict(type="ineq", fun=lambda c: -d2 @ c, jac=lambda c: -d2)])
    return res.x


def sampled_curve(x, y, center):
    """Cubique ajustée sur la courbe, échantillonnée sur son intervalle de débit."""
    c = monotonic_cubic(x - center, y)
    grid = np.linspace(np.min(x) - center, np.max(x) - center, 2001)
    return grid, c[0] + c[1] * grid + c[2] * grid ** 2 + c[3] * grid ** 3


def bd_rate(rate_anchor, map_anchor, rate_test, map_test):
    """BD-rate (%) à mAP égal ; négatif = gain. NaN si les courbes ne se recouvrent pas."""
    xa, xt = np.log10(rate_anchor), np.log10(rate_test)
    center = (np.mean(xa) + np.mean(xt)) / 2
    ga, ya = sampled_curve(xa, map_anchor, center)
    gt, yt = sampled_curve(xt, map_test, center)
    low, high = max(ya.min(), yt.min()), min(ya.max(), yt.max())
    if not high > low:
        return float("nan")
    levels = np.linspace(low, high, 1001)
    inv_a = np.interp(levels, np.maximum.accumulate(ya), ga)
    inv_t = np.interp(levels, np.maximum.accumulate(yt), gt)
    return float((10 ** np.mean(inv_t - inv_a) - 1) * 100)


