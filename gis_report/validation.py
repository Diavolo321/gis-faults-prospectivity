"""Сопоставление готовых карт с эталонами и записями о золоте."""

import numpy as np
from scipy.stats import kendalltau
from sklearn.metrics import roc_auc_score

from .grid import ranks, raster, top_decile


def compare(score, reference):
    ours, theirs = top_decile(score), top_decile(reference)
    common = int(np.count_nonzero(ours & theirs))
    return {"tau": float(kendalltau(score, reference).statistic),
            "common": common, "ours": int(ours.sum()), "reference": int(theirs.sum()),
            "overlap": common / int(theirs.sum())}


def shift_distribution(image, measure, draws=300, min_cells=20):
    rng = np.random.default_rng(0)
    nr, nc = image.shape
    if nr // 2 < min_cells and nc // 2 < min_cells:
        raise ValueError("Сетка слишком мала для сдвигов заданной величины")
    collected = []
    for _ in range(200000):
        dr, dc = rng.integers(nr), rng.integers(nc)
        if min(dr, nr - dr) < min_cells and min(dc, nc - dc) < min_cells:
            continue
        metric = measure(np.roll(image, (dr, dc), (0, 1)))
        if metric is not None:
            collected.append(metric)
            if len(collected) == draws:
                return np.asarray(collected)
    raise ValueError(f"Допустимых сдвигов {len(collected)} из {draws}")


def zone_test(values, mask, row, col, shape, selection):
    y = mask[selection]
    r, c = row[selection], col[selection]
    original = roc_auc_score(y, values[selection])

    def measure(shifted):
        v = shifted[r, c]
        valid = np.isfinite(v)
        if valid.mean() < .5 or y[valid].all() or not y[valid].any():
            return None
        return roc_auc_score(y[valid], v[valid])

    distribution = shift_distribution(raster(ranks(values), row, col, shape), measure)
    return {"auc": float(original), "at_least_observed": int((distribution >= original).sum()),
            "draws": len(distribution), "median": float(np.median(distribution)),
            "fraction": float((distribution >= original).mean())}, distribution


def source_best(image, catchments):
    flat = image.ravel()
    result = []
    for cells in catchments:
        values = flat[cells]
        values = values[np.isfinite(values)]
        result.append(values.max() if len(values) else np.nan)
    return np.asarray(result)


def gold_test(score, row, col, shape, catchments):
    image = raster(score, row, col, shape)
    thresholds = np.quantile(score, [.9, .8, .7])
    best = source_best(image, catchments)
    covered = np.isfinite(best)

    catchments = [g for g, ok in zip(catchments, covered) if ok]

    def measure(shifted):
        v = source_best(shifted, catchments)
        valid = np.isfinite(v)
        return float((v[valid] >= thresholds[0]).mean()) if valid.mean() >= .7 else None

    null = shift_distribution(image, measure, draws=500)
    hit = best >= thresholds[0]
    return {"records": int(covered.sum()), "top10": int(hit.sum()),
            "top20": int((best >= thresholds[1]).sum()), "top30": int((best >= thresholds[2]).sum()),
            "shift_fraction": float((null >= measure(image)).mean())}, hit[covered]


def paired_gold(base, added, draws=2000):
    changed = added.astype(int) - base
    rng = np.random.default_rng(0)
    diffs = rng.choice(changed, size=(draws, len(changed)), replace=True).sum(axis=1)
    return {"difference": int(changed.sum()),
            "paired_bootstrap_95": np.quantile(diffs, [.025, .975]).tolist()}
