"""Расчёт карты, объяснение вклада и оценка устойчивости."""

import numpy as np
from threadpoolctl import threadpool_limits

from . import weights as W
from .grid import raster, top_decile


FACTORS = ("lyth", "struct", "paleo", "tect_nw", "tect_ne", "magm")


def estimate(c, row, col, shape, seed=0):
    with threadpool_limits(limits=1):
        cluster = W.cluster_by_k(c, seed=seed)
    radii = [W.vario_range(raster(v, row, col, shape)) for v in c.T]
    weights = {"critic": W.w_critic(c), "mi_unique": W.w_mi_unique(c, seed),
               "cluster_gb": W.norm(np.mean(list(cluster.values()), axis=0)),
               "variogram": W.norm(radii)}
    return weights, cluster


def ensemble(weights):
    return W.norm(np.mean(list(weights.values()), axis=0))


def explain(c, weights, i):
    score = c @ weights
    threshold = float(np.quantile(score, .9))
    deficit = max(0., threshold - score[i])
    delta = np.divide(deficit, weights, out=np.full_like(weights, np.nan), where=weights > 0)
    target = c[i] + delta
    maximum = c.max(axis=0)
    # A rank can fall in a gap between tied groups.
    attained = np.full_like(target, np.nan)
    for j, column in enumerate(c.T):
        possible = column[column >= target[j]]
        if possible.size:
            attained[j] = possible.min()
    return {
        "maximum": maximum, "next_observed": attained,
        "max_gain": weights * (maximum - c[i]),
        "score": float(score[i]), "threshold": threshold, "inside": bool(score[i] >= threshold),
        "contribution": c[i] * weights, "closeness": c[i], "required_change": delta,
        "target": target, "reachable": np.isfinite(attained),
    }


def stability(c, weights, draws=2000):
    """Доля верхних децилей при w ~ Dir(30 * w̄)."""
    positive = weights > 0
    samples = np.zeros((draws, len(weights)))
    samples[:, positive] = np.random.default_rng(0).dirichlet(30 * weights[positive], draws)
    hits = np.zeros(len(c), dtype=int)
    with threadpool_limits(limits=1):
        for batch in np.array_split(samples, 8):
            hits += top_decile(c @ batch.T).sum(axis=1)
    return hits / draws
