"""Веса пяти слоёв, разложение балла, устойчивость отбора, локальный пример и чувствительность."""
import json

import numpy as np
from scipy.stats import kendalltau
from threadpoolctl import threadpool_limits

import pandas as pd

from ggk200 import RESULTS
from gis_report import prospectivity as P, weights as W
from gis_report.grid import closeness, raster, top_decile

a = dict(np.load(RESULTS / "anabar_ggk.npz"))
row, col, shape = a["row"], a["col"], tuple(a["shape"])
dist = a["distances"]
F = [str(x) for x in a["factors"]]
k = len(F)
c = closeness(dist)
N = len(c)
R = {"N": N, "factors": F}

methods, by_k = P.estimate(c, row, col, shape)
w = P.ensemble(methods)
eq = np.full(k, 1 / k)
score, s_eq = c @ w, c @ eq
R["weights"] = {m: v.tolist() for m, v in {**methods, "ensemble": w}.items()}
R["mi_coef"] = W.info_coef(c).tolist()
R["spearman"] = np.corrcoef(c, rowvar=False).tolist()
R["zero_cells"] = [int((d == 0).sum()) for d in dist.T]
R["zero_cells_250"] = [int((d < 250).sum()) for d in dist.T]
R["max_closeness"] = c.max(0).tolist()
R["max_decomposition_error"] = float(np.abs((c * w).sum(1) - score).max())


def overlap(s1, s2, pct=10):
    a1 = s1 >= np.quantile(s1, 1 - pct / 100)
    a2 = s2 >= np.quantile(s2, 1 - pct / 100)
    return int((a1 & a2).sum()), int(a2.sum()), int(a1.sum())


R["tau_ens_eq"] = float(kendalltau(score, s_eq).statistic)
R["overlap_pct"] = {p: overlap(score, s_eq, p) for p in (5, 10, 15, 20, 30)}
top = top_decile(score)
R["top_cells"] = int(top.sum())
R["threshold"] = float(np.quantile(score, .9))
for m, v in methods.items():
    s = c @ v
    R.setdefault("by_method", {})[m] = {"tau": float(kendalltau(score, s).statistic),
                                        "overlap": overlap(s, score)}
without = P.ensemble({m: v for m, v in methods.items() if m != "cluster_gb"})
R["no_cluster"] = {"weights": without.tolist(), "overlap": overlap(c @ without, score)}
R["cluster_by_k"] = {int(kk): v.tolist() for kk, v in by_k.items()}
seeds = [methods["cluster_gb"]]
with threadpool_limits(limits=1):
    for sd in range(1, 5):
        seeds.append(W.norm(np.mean(list(W.cluster_by_k(c, seed=sd).values()), axis=0)))
seeds = np.array(seeds)
rest = sum(v for m, v in methods.items() if m != "cluster_gb")
R["seed_range_cluster"] = float(np.ptp(seeds, 0).max())
R["seed_range_ensemble"] = float(np.ptp((seeds + rest) / 4, 0).max())
halves = {}
for axis, lo, hi in (("col", "запад", "восток"), ("row", "юг", "север")):
    coord = a[axis]
    half = coord <= np.median(coord)
    for name, m in ((lo, half), (hi, ~half)):
        hw, _ = P.estimate(c[m], row[m], col[m], shape)
        s = c @ P.ensemble(hw)
        halves[name] = {"tau": float(kendalltau(score, s).statistic), "overlap": overlap(s, score)}
R["halves"] = halves

# чувствительность
radii = {}
for sill in (.90, 1.0):
    r = [W.vario_range(raster(v, row, col, shape), sill=sill) for v in c.T]
    alt = dict(methods, variogram=W.norm(r))
    radii[str(sill)] = overlap(c @ P.ensemble(alt), score)
R["vario_sill"] = radii
alt = dict(methods, critic=W.w_critic(dist))
R["critic_distances"] = overlap(c @ P.ensemble(alt), score)
drop = {}
for j, f in enumerate(F):
    for name, base in (("ensemble", w), ("equal", eq)):
        v = base.copy(); v[j] = 0
        drop.setdefault(f, {})[name] = overlap(c @ (v / v.sum()), c @ base)
R["drop_one"] = drop

# устойчивость
stab = {}
lead_store = None
for name, center in (("ensemble", w), ("equal", eq)):
    for conc in (10, 30, 100):
        draws = np.random.default_rng(0).dirichlet(center * conc, 2000)
        counts = np.zeros_like(c)
        freq = np.zeros(N)
        with threadpool_limits(limits=1):
            for b in np.array_split(draws, 40):
                freq += top_decile(c @ b.T).sum(1)
                leader = np.argmax(c[:, None, :] * b, axis=2)
                for j in range(k):
                    counts[:, j] += (leader == j).sum(1)
        stable = freq >= 1800
        dominant = counts.max(1) >= 1800
        stab[f"{name}_{conc}"] = {"stable": int(stable.sum()), "both": int((stable & dominant).sum()),
                                  "in_top": int((stable & top_decile(c @ center)).sum())}
        if name == "ensemble" and conc == 30:
            frequency = freq / 2000
            lead = counts / 2000
            mx = lead[stable].max(1)
            stab["leader_max"] = [float(mx.min()), float(np.median(mx)), float(mx.max())]
            stab["leader_counts"] = np.bincount(lead[stable].argmax(1), minlength=k).tolist()
            lead_store = lead
R["stability"] = stab
R["stable_km2"] = float((frequency >= .9).sum() * .25)

# локальный пример: вне отбора, ведущий слой исчерпан, при одном из способов ячейка в отборе
thr = R["threshold"]
contrib = c * w
lead_j = contrib.argmax(1)
saturated = c[np.arange(N), lead_j] >= c.max(0)[lead_j] - 1e-12
inside_any = np.zeros(N, bool)
for v in methods.values():
    s = c @ v
    inside_any |= s >= np.quantile(s, .9)
cand = np.flatnonzero((score < thr) & saturated & inside_any)
# среди кандидатов: больше всего исчерпанных слоёв, затем наименьший дефицит
n_sat = np.array([(c[j] >= c.max(0) - 1e-12).sum() for j in cand])
pick = cand[n_sat == n_sat.max()]
i = pick[np.argmin(thr - score[pick])]
ex = P.explain(c, w, i)
R["example"] = {"row": int(row[i]), "col": int(col[i]), "dist": dist[i].tolist(),
                **{kk: (v.tolist() if isinstance(v, np.ndarray) else v) for kk, v in ex.items()}}
per = {}
for m, v in {**methods, "equal": eq}.items():
    s = c @ v
    per[m] = {"contrib": (c[i] * v).tolist(), "score": float(s[i]),
              "threshold": float(np.quantile(s, .9))}
R["example_methods"] = per
R["n_candidates"] = int(len(cand))

# пара соседних ячейок по разные стороны порога с наименьшей разностью
grid = raster(np.arange(N), row, col, shape)
best = None
for dr, dc in ((0, 1), (1, 0)):
    g1, g2 = grid[:shape[0] - dr, :shape[1] - dc], grid[dr:, dc:]
    ok = np.isfinite(g1) & np.isfinite(g2)
    i1, i2 = g1[ok].astype(int), g2[ok].astype(int)
    cross = (score[i1] >= thr) != (score[i2] >= thr)
    for p, q in zip(i1[cross], i2[cross]):
        d = abs(score[p] - score[q])
        if best is None or d < best[0]:
            best = (d, p, q)
_, p, q = best
hi_, lo_ = (p, q) if score[p] >= score[q] else (q, p)
R["pair"] = {"hi": [int(row[hi_]), int(col[hi_])], "lo": [int(row[lo_]), int(col[lo_])],
             "score_hi": float(score[hi_]), "score_lo": float(score[lo_]),
             "diff": (contrib[hi_] - contrib[lo_]).tolist(), "dist_hi": dist[hi_].tolist(),
             "dist_lo": dist[lo_].tolist()}

np.savez_compressed(RESULTS / "result.npz", score=score, s_eq=s_eq, freq=frequency, lead=lead_store,
                    c=c, w=w, row=row, col=col, shape=np.array(shape), example=i, hi=hi_, lo=lo_)
(RESULTS / "result.json").write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")

# таблицы
cells = pd.DataFrame({"row": row, "col": col, "x": a["x"].round(1), "y": a["y"].round(1)})
for j, f in enumerate(F):
    cells[f"d_{f}"] = dist[:, j].round(1)
for j, f in enumerate(F):
    cells[f"c_{f}"] = c[:, j].round(6)
cells["score"], cells["score_equal"] = score.round(6), s_eq.round(6)
cells["top_decile"] = top.astype(int)
cells["selection_frequency"] = frequency.round(4)
for j, f in enumerate(F):
    cells[f"leader_{f}"] = lead_store[:, j].round(4)
cells.to_csv(RESULTS / "cells.csv", index=False)
pd.DataFrame(R["weights"], index=F).round(4).rename_axis("layer").to_csv(RESULTS / "weights.csv")
ex = R["example"]
pd.DataFrame({key: ex[key] for key in ("dist", "closeness", "contribution", "target", "maximum",
                                       "next_observed", "max_gain")}, index=F).rename_axis("layer") \
    .to_csv(RESULTS / "example_cell.csv")
pd.DataFrame([{"weights": m, "score": v["score"], "threshold": v["threshold"],
               **{f: x for f, x in zip(F, v["contrib"])}} for m, v in R["example_methods"].items()]) \
    .to_csv(RESULTS / "example_by_method.csv", index=False)
pd.DataFrame([{"center": key.split("_")[0], "concentration": int(key.split("_")[1]), **v}
              for key, v in R["stability"].items() if key.split("_")[-1].isdigit()]) \
    .to_csv(RESULTS / "stability.csv", index=False)
pd.DataFrame([{"layer": f, "kept_ensemble": v["ensemble"][0], "kept_equal": v["equal"][0],
               "top_cells": v["ensemble"][1]} for f, v in R["drop_one"].items()]) \
    .to_csv(RESULTS / "drop_one.csv", index=False)
print(f"веса {np.round(w, 4)}, верхний дециль {R['top_cells']}, устойчиво {R['stable_km2']} км², "
      f"пример ({ex['row']}, {ex['col']})")
