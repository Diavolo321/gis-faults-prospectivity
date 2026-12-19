"""Четыре оценки весов по структуре факторов (формулы 239–240)."""

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_selection import mutual_info_regression
from sklearn.inspection import permutation_importance
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

SEED = 0
GMM_K = range(3, 13)
VARIO_MAX_LAG = 100


def norm(w):
    w = np.clip(np.asarray(w, float), 0, None)
    return w / w.sum() if w.sum() > 0 else np.full(len(w), 1 / len(w))


def w_critic(c):
    """CRITIC: вес = изменчивость × несогласованность с другими факторами."""
    with np.errstate(divide='ignore', invalid='ignore'):
        r = np.nan_to_num(np.corrcoef(c, rowvar=False))
    np.fill_diagonal(r, 1)
    return norm(c.std(0) * (1 - r).sum(0))


def info_coef(c, n_sub=3000, seed=SEED):
    """Матрица информационных коэффициентов r_I = √(1 − e^(−2·MI)), MI — оценка Краскова."""
    rng = np.random.default_rng(seed)
    x = c[rng.choice(len(c), min(n_sub, len(c)), replace=False)]
    k = x.shape[1]
    r = np.eye(k)
    for i in range(k):
        mi = mutual_info_regression(np.delete(x, i, 1), x[:, i], n_neighbors=3, random_state=seed)
        r[i, np.arange(k) != i] = np.sqrt(1 - np.exp(-2 * mi))
    return (r + r.T) / 2


def w_mi_unique(c, seed=SEED):
    """Уникальность: 1 − средняя информационная связь фактора с остальными. Дубль получает малый вес."""
    r = info_coef(c, seed=seed)
    k = len(r)
    return norm(1 - (r.sum(1) - 1) / (k - 1))


def cluster_by_k(c, seed=SEED, n_sub=4000, ks=GMM_K):
    """Перестановочная важность факторов на отдельной подвыборке для каждого k."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(c), min(2 * n_sub, len(c)), replace=False)
    fit, test = idx[:len(idx) // 2], idx[len(idx) // 2:]
    z = StandardScaler().fit(c[fit])
    zf, zt = z.transform(c[fit]), z.transform(c[test])
    ws = {}
    for k in ks:
        gmm = GaussianMixture(k, random_state=seed, n_init=2).fit(zf)
        gb = HistGradientBoostingClassifier(max_depth=4, max_iter=150, random_state=seed)
        gb.fit(c[fit], gmm.predict(zf))
        pi = permutation_importance(gb, c[test], gmm.predict(zt), n_repeats=5, random_state=seed)
        ws[k] = norm(pi.importances_mean)
    return ws


def variogram(img, max_lag=VARIO_MAX_LAG):
    """Эмпирическая вариограмма γ(h) по строкам и столбцам сетки, h = 1…max_lag ячеек; NaN — вне маски."""
    g = []
    for h in range(1, max_lag + 1):
        d = np.concatenate([(img[:, h:] - img[:, :-h]).ravel(), (img[h:, :] - img[:-h, :]).ravel()])
        valid = d[np.isfinite(d)]
        g.append(np.mean(valid ** 2) / 2 if valid.size else np.nan)
    return np.array(g)


def vario_range(img, max_lag=VARIO_MAX_LAG, sill=0.95):
    """Практический радиус: первый шаг, на котором γ(h) достигает 95 % дисперсии (порога)."""
    g = variogram(img, max_lag)
    hit = np.flatnonzero(g >= sill * np.nanvar(img))
    return (hit[0] + 1 if len(hit) else max_lag)
