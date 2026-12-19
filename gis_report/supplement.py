"""Дополнительные проверки статьи. Запуск после основного расчёта."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kendalltau
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from . import prospectivity as P, validation as V, weights
from .grid import closeness, raster, top_decile

LABELS = ['Фации', 'Коры', 'Палеодолины', 'Зоны СЗ', 'Зоны СВ', 'Дайки']


def grouped_interval(delta, groups):
    _, index = np.unique(groups, return_inverse=True)
    total = np.bincount(index, weights=delta)
    size = np.bincount(index)
    sample = np.random.default_rng(0).integers(len(total), size=(10000, len(total)))
    rate = total[sample].sum(1) / size[sample].sum(1)
    return dict(groups=len(size), change=delta.sum(), low=np.quantile(rate, .025),
                high=np.quantile(rate, .975))


def compare_maps(c, w, ref, area):
    rows = []
    for name, score in [('ensemble', c @ w), ('equal', c.mean(1))]:
        for pct in [5, 10, 15, 20, 30]:
            selected = score >= np.quantile(score, 1 - pct / 100)
            target = ref >= np.quantile(ref, 1 - pct / 100)
            rows.append(dict(area=area, method=name, pct=pct, cells=len(ref),
                             tau=kendalltau(score, ref).statistic,
                             overlap=(target & selected).sum() / target.sum()))
    return rows


def uncertainty(c, w, out):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
    results = []
    for name, center in [('ensemble', w), ('equal', np.ones(6) / 6)]:
        for concentration in [10, 30, 100]:
            draws = np.random.default_rng(0).dirichlet(center * concentration, 2000)
            counts = np.zeros_like(c)
            frequency = np.zeros(len(c))
            for batch in np.array_split(draws, 40):
                frequency += top_decile(c @ batch.T).sum(1)
                leader = np.argmax(c[:, None, :] * batch, axis=2)
                for j in range(6):
                    counts[:, j] += (leader == j).sum(1)
            stable = frequency >= 1800
            dominant = counts.max(1) >= 1800
            results.append(dict(method=name, k=concentration, stable=stable.sum(),
                                both=(stable & dominant).sum(),
                                original=(stable & top_decile(c @ center)).sum()))
            if name == 'ensemble' and concentration == 30:
                pd.DataFrame(counts / 2000, columns=P.FACTORS).to_csv(
                    out / 'leader_frequency.csv', index=False)
                axes[1].hist(counts[stable].max(1) / 2000, bins=np.linspace(0, 1, 21),
                             color='#276387')
                axes[1].axvline(.9, color='#963f21', linestyle='--')
    table = pd.DataFrame(results)
    table.to_csv(out / 'uncertainty.csv', index=False)
    for name, label in [('ensemble', 'Средние веса'), ('equal', 'Равные веса')]:
        sub = table[table.method == name]
        axes[0].plot(sub.k, sub.stable * .25, 'o-', label=label)
    axes[0].set(xlabel='Концентрация', ylabel='Площадь устойчивого отбора, км²',
                xticks=[10, 30, 100])
    axes[0].legend()
    axes[1].set(xlabel='Частота преобладания одного фактора', ylabel='Число устойчивых ячеек')
    fig.savefig(out / 'explanation.png', dpi=240)
    plt.close(fig)


def run(data, out):
    a = np.load(data / 'anabar.npz')
    ref = np.load(data / 'anabar_reference.npz')
    row, col, shape = (a[k] for k in ('row', 'col', 'shape'))
    c = closeness(a['distances'])
    table = pd.read_csv(out / 'anabar_weights.csv', float_precision='round_trip')
    w = table.ensemble.to_numpy()
    score = c @ w
    checks = compare_maps(c, w, ref['score'], 'anabar')
    adjacent = np.load(data / 'adjacent.npz')
    adj_check = np.load(data / 'adj_check.npz')
    sel = adjacent['selection']
    checks += compare_maps(closeness(adj_check['distances'][sel]), w,
                           adj_check['score'][sel], 'adjacent')
    pd.DataFrame(checks).to_csv(out / 'areas.csv', index=False)
    grid = raster(score, row, col, shape)
    i = np.flatnonzero((row == 80) & (col == 96))[0]
    observed = P.explain(c, w, i)
    for j, target in enumerate(observed['next_observed']):
        if np.isfinite(target):
            assert target in c[:, j]
            assert observed['score'] + w[j] * (target - observed['closeness'][j]) >= observed['threshold'] - 1e-14
        else:
            assert observed['target'][j] > c[:, j].max()
    threshold = np.quantile(score, .9)
    # Closest pair in score among edge-sharing cells across the cut.
    index = raster(np.arange(len(c)), row, col, shape)
    pairs = []
    for axis in (0, 1):
        for r, s in np.argwhere(np.diff(grid >= threshold, axis=axis)):
            left = index[r, s]
            right = index[r + int(axis == 0), s + int(axis == 1)]
            if np.isfinite(left + right):
                lo, hi = sorted((int(left), int(right)), key=score.__getitem__)
                pairs.append((score[hi] - score[lo], lo, hi))
    gap, lo, hi = min(pairs)
    contrast = (c[hi] - c[lo]) * w
    pd.DataFrame(dict(factor=P.FACTORS, difference=contrast, gap=gap,
                      low_row=row[lo], low_col=col[lo], high_row=row[hi], high_col=col[hi],
                      low_score=score[lo], high_score=score[hi])).to_csv(out / 'pair.csv', index=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), layout='constrained')
    axes[0].barh(LABELS, (c.max(0) - c[i]) * w, color='#276387')
    axes[0].axvline(threshold - score[i], color='#963f21', linestyle='--', label='Дефицит балла')
    axes[0].legend()
    axes[0].set_xlabel('Максимальный прирост балла в ячейке (80, 96)')
    axes[1].barh(LABELS, contrast, color=np.where(contrast > 0, '#276387', '#963f21'))
    axes[1].axvline(0, color='black', linewidth=.6)
    axes[1].set_xlabel('Разность вкладов в соседних ячейках')
    fig.savefig(out / 'limits.png', dpi=240)
    plt.close(fig)
    perturb = []
    # Keep rank dispersion fixed, change only the correlation matrix.
    raw_corr = np.corrcoef(a['distances'], rowvar=False)
    alternative = weights.norm(c.std(0) * (1 - raw_corr).sum(0))
    alt_w = w + (alternative - table.critic.to_numpy()) / 4
    perturb.append(dict(method='raw_correlation', **V.compare(c @ alt_w, score)))
    idx = np.random.default_rng(0).choice(len(c), 8000, replace=False)
    train, test = np.split(idx, 2)
    scaler = StandardScaler().fit(c[train])
    for k in range(3, 13):
        model = GaussianMixture(k, random_state=0, n_init=2).fit(scaler.transform(c[train]))
        labels = model.predict(scaler.transform(c[test]))
        inside = a['distances'][test, 4] == 0
        # Purity of each predicted cluster with respect to NE membership.
        majority = sum(max(np.bincount(inside[labels == j].astype(int), minlength=2))
                       for j in range(k))
        perturb.append(dict(method='cluster', k=k, purity=majority / len(test),
                            baseline=max(inside.mean(), 1 - inside.mean())))
    for sill in [.9, .95, 1.0]:
        radii = [weights.vario_range(raster(v, row, col, shape), sill=sill) for v in c.T]
        changed = w + (weights.norm(radii) - table.variogram.to_numpy()) / 4
        perturb.append(dict(sill=sill, **V.compare(c @ changed, score)))
    for j, factor in enumerate(P.FACTORS):
        for method, center in [('ensemble', w), ('equal', np.ones(6)/6)]:
            v = center.copy()
            v[j] = 0
            perturb.append(dict(removed=factor, method=method,
                                **V.compare(c @ weights.norm(v), c @ center)))
    pd.DataFrame(perturb).to_csv(out / 'perturb.csv', index=False)
    groups = np.split(ref['gold_cells'], ref['gold_offsets'][1:-1])
    valid = np.isfinite(V.source_best(grid, groups))
    keys = [tuple(sorted(g)) for g, ok in zip(groups, valid) if ok]
    unique = list(dict.fromkeys(keys))
    ids = np.array([unique.index(k) for k in keys])
    first = np.unique(ids, return_index=True)[1]
    bedrock = ref['gold_kind'][valid] == 'коренные'
    records = []
    hits = {}
    maps = pd.read_csv(out / 'anabar_variant_maps.csv', float_precision='round_trip').drop(columns=['row', 'col'])
    maps['equal'] = c.mean(1)
    for name, values in maps.items():
        best = V.source_best(raster(values.to_numpy(), row, col, shape), groups)[valid]
        hit = best >= np.quantile(values, .9)
        hits[name] = hit.astype(int)
        records.append(dict(name=name, all=hit.sum(), bedrock=hit[bedrock].sum(),
                            distinct=hit[first].sum(), units=len(first)))
    pd.DataFrame(records).to_csv(out / 'gold_groups.csv', index=False)
    delta = hits['geology_nw'] - hits['geology']
    intervals = [dict(area='anabar', **grouped_interval(delta, ids))]
    # All records linked through at least one shared cell form a single block.
    components = np.arange(len(keys))
    for j, current in enumerate(keys):
        for other in range(j):
            if not set(current).isdisjoint(keys[other]):
                components[components == components[j]] = components[other]
    intervals.append(dict(area='anabar_overlap', **grouped_interval(delta, components)))
    pd.DataFrame(dict(kind=ref['gold_kind'][valid], group=ids, component=components,
                      change=delta, **hits)).to_csv(out / 'paired_records.csv', index=False)
    uncertainty(c, w, out)
    pine = np.load(data / 'pine.npz')
    chosen = np.load(data / 'pine_reference.npz')['uau']
    r, s = pine['row'][chosen], pine['col'][chosen]
    pine_hits = []
    shifts = []
    for name in ['geology', 'geology_nw']:
        v = np.load(out / f'pine_{name}.npy')
        image = raster(v, pine['row'], pine['col'], pine['shape'])
        cutoff = np.quantile(v, .9)
        hit = v[chosen] >= cutoff
        pine_hits.append(hit.astype(int))

        def measure(moved):
            values = moved[r, s]
            ok = np.isfinite(values)
            if ok.mean() >= .7:
                return (values[ok] >= cutoff).mean()
            return None

        null = V.shift_distribution(image, measure, draws=500)
        shifts.append(dict(method=name, hits=hit.sum(), count=(null >= hit.mean()).sum()))
    pd.DataFrame(shifts).to_csv(out / 'pine_shift.csv', index=False)
    for width in [1, 20, 50, 100]:
        block = (r // width) * image.shape[1] + s // width
        intervals.append(dict(area='pine', width=width,
                              **grouped_interval(pine_hits[1] - pine_hits[0], block)))
    pd.DataFrame(intervals).to_csv(out / 'intervals.csv', index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=Path('data'))
    parser.add_argument('--out', type=Path, default=Path('out'))
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.data, args.out)
