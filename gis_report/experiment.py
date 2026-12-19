"""Воспроизведение экспериментов § 4.2 на трёх территориях."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from . import fields, figures, prospectivity as P, validation as V, weights, zones
from .grid import closeness, nearest_distances, ranks, raster, top_decile


def load(directory, name):
    with np.load(directory / f"{name}.npz") as arrays:
        return dict(arrays)


def csv(path, data):
    pd.DataFrame(data).to_csv(path, index=False, encoding="utf-8-sig")


def audit_zones(inputs, out):
    results, shifts, sensitivity, line_stats, hypotheses = [], [], [], [], []
    for area in ("anabar", "adjacent", "pine"):
        a = load(inputs, area)
        ref = load(inputs, f"{area}_reference")
        row, col, shape = (a[k] for k in ("row", "col", "shape"))
        selected = a.get("selection", np.ones(len(row), dtype=bool))
        r, c = a["field_row"], a["field_col"]
        mag, grav = a["magnetic"], a["gravity"]
        scores, parts, lines = zones.calculate(mag, grav, a["dykes"], r, c, row, col)
        extra, nulls = {}, {}
        tests = {"nw": "nw", "ne": "ne", "ne_gravity": "ne",
                 **dict.fromkeys(zones.NW, "nw"), **dict.fromkeys(zones.NE, "ne")}
        for name, direction in tests.items():
            values = scores[name] if name in scores else parts[name]
            mask = ref[f"zone_{direction}"]
            auc = roc_auc_score(mask[selected], values[selected])
            record = {"territory": area, "indicator": name, "zone": direction, "auc": auc}
            if name in ("nw", "ne") or (area == "anabar" and name == "nw_magnetic_edges"):
                result, null = V.zone_test(values, mask, row, col, shape, selected)
                record.update(result)
                nulls[name] = null
                shifts.extend({"territory": area, "indicator": name, "draw": i, "auc": x}
                              for i, x in enumerate(null, 1))
            results.append(record)
            extra[name] = auc

        if area in ("anabar", "adjacent"):
            for name, settings in zones.NW_VARIANTS.items():
                comp = parts if not settings else zones.magnetic_components(mag, r, c, **settings)[0]
                score = zones.combine(comp, zones.NW)
                sensitivity.append({"territory": area, "setting": name,
                                    "auc": roc_auc_score(ref["zone_nw"][selected], score[selected])})

        if area == "anabar":
            figures.fault_maps(out / "176_zones.png",
                               [raster(scores[n], row, col, shape) for n in ("nw", "ne")],
                               [raster(ref[f"zone_{n}"], row, col, shape) for n in ("nw", "ne")])
            magnetic_rank = raster(ranks(parts["nw_magnetic_edges"]), row, col, shape)
            # Иллюстративный сдвиг рисунка 177: 39 км к северу и 20 км к востоку.
            shift_km = (39, 20)
            shift_cells = tuple(int(km * 1000 / fields.STEP_M) for km in shift_km)
            shifted = np.roll(magnetic_rank, shift_cells, (0, 1))
            samples = shifted[row, col]
            covered = np.isfinite(samples)
            shifted_auc = roc_auc_score(ref["zone_nw"][covered], samples[covered])
            figures.shift(out / "177_shift.png", magnetic_rank,
                          np.where(np.isfinite(magnetic_rank), shifted, np.nan),
                          raster(ref["zone_nw"], row, col, shape),
                          extra["nw_magnetic_edges"], shifted_auc, shift_km, nulls["nw_magnetic_edges"])
            maps = zones.hypothesis_fields(mag, grav, r, c)
            layer = load(inputs, "anabar_lineaments")
            for src in ("relief", "landsat", "rivers", "dykes"):
                geometry = layer.get(f"{src}_grid", layer["geology_grid"])
                obj = layer[src]
                if src in ("relief", "landsat"):
                    obj = zones.image_lines(obj, geometry[2])
                products = zones.lineament_density(obj, geometry, a["origin"], shape,
                                                  az_sigma=6 if src == "dykes" else 3)
                maps.update({f"{src}_{k}": v[row, col] for k, v in products.items()})
            for indicator, vector in maps.items():
                hypotheses.append({"indicator": indicator, **{
                    f"auc_{name}": roc_auc_score(ref[f"zone_{name}"], vector) for name in ("nw", "ne")
                }})

        if area == "pine":
            for direction, line in lines.items():
                hit = line[r, c]
                matching = ref[f"zone_{direction}"]
                overall = ref["zone_any"]
                line_stats.append({"direction": direction, "line_cells": int(hit.sum()),
                                   "enrichment_matching_strike": float(matching[hit].mean() / matching.mean()),
                                   "enrichment_any_fault": float(overall[hit].mean() / overall.mean())})
        np.savez_compressed(out / f"{area}_zones.npz", row=row, col=col, shape=shape, **scores, **parts,
                            field_row=r, field_col=c, magnetic_lines_nw=lines["nw"], magnetic_lines_ne=lines["ne"])
        print(f"{area}: AUC СЗ {extra['nw']:.3f}, СВ {extra['ne']:.3f}", flush=True)

    csv(out / "zone_validation.csv", results)
    csv(out / "zone_shifts.csv", shifts)
    csv(out / "nw_parameter_sensitivity.csv", sensitivity)
    csv(out / "anabar_hypotheses.csv", hypotheses)
    csv(out / "pine_line_enrichment.csv", line_stats)


def assemble(c, a):
    return P.estimate(c, a["row"], a["col"], a["shape"])


def geology_distances(a):
    if "distances" in a:
        return a["distances"]
    return nearest_distances(a["object_masks"], a["row"], a["col"], fields.STEP_M)


def audit_gold(variant_maps, a, ref, out):
    row, col, shape = (a[k] for k in ("row", "col", "shape"))
    catchments = np.split(ref["gold_cells"], ref["gold_offsets"][1:-1])
    results, hits = [], {}
    for variant, score in variant_maps.items():
        record, hits[variant] = V.gold_test(score, row, col, shape, catchments)
        results.append({"variant": variant, **record, "tau_expert": V.compare(score, ref["score"])["tau"]})
        print(f"Анабар: {variant}, Au {record['top10']}/{record['records']}", flush=True)
    csv(out / "anabar_gold.csv", results)
    figures.gold(out / "182_gold.png", results)
    return V.paired_gold(hits["geology"], hits["geology_nw"])


def stability_of_weights(c, a, methods, cluster, score, out):
    without = P.ensemble({k: w for k, w in methods.items() if k != "cluster_gb"})
    no_cluster = V.compare(c @ without, score)
    seed_weights = [methods["cluster_gb"]]
    with threadpool_limits(limits=1):
        for seed in range(1, 5):
            per_k = weights.cluster_by_k(c, seed=seed)
            seed_weights.append(weights.norm(np.mean(list(per_k.values()), axis=0)))
    sweeps = np.array(seed_weights)
    mean_sweeps = (sweeps + sum(w for k, w in methods.items() if k != "cluster_gb")) / 4
    csv(out / "cluster_weights_by_seed.csv", [dict(seed=i, **dict(zip(P.FACTORS, w)))
                                             for i, w in enumerate(sweeps)])
    csv(out / "cluster_weights_by_k.csv", [dict(k=k, **dict(zip(P.FACTORS, w)))
                                          for k, w in cluster.items()])
    half_rows = []
    for axis, low, high in (("col", "west", "east"), ("row", "south", "north")):
        coord = a[axis]
        half = coord <= np.median(coord)
        for name, mask in ((low, half), (high, ~half)):
            half_weights, _ = P.estimate(c[mask], a["row"][mask], a["col"][mask], a["shape"])
            half_rows.append({"half": name, **V.compare(c @ P.ensemble(half_weights), score)})
    csv(out / "half_sheet_stability.csv", half_rows)
    return {
        "no_cluster_overlap": no_cluster["overlap"], "no_cluster_ne_weight": float(without[4]),
        "max_cluster_seed_range": float(np.ptp(sweeps, axis=0).max()),
        "max_ensemble_seed_range": float(np.ptp(mean_sweeps, axis=0).max()),
        "half_tau": {row["half"]: row["tau"] for row in half_rows},
    }


def audit_anabar(inputs, out):
    a = load(inputs, "anabar")
    ref = load(inputs, "anabar_reference")
    fault_scores = load(out, "anabar_zones")
    row, col, shape = (a[k] for k in ("row", "col", "shape"))
    distances = geology_distances(a)
    c = closeness(distances)
    methods, by_k = assemble(c, a)
    w = P.ensemble(methods)
    score = c @ w
    weights_table = {**methods, "ensemble": w}
    csv(out / "anabar_weights.csv", [dict(factor=factor, **{k: v[i] for k, v in weights_table.items()})
                                     for i, factor in enumerate(P.FACTORS)])
    figures.weights(out / "178_weights.png", weights_table)
    ours, theirs = top_decile(score), top_decile(ref["score"])
    figures.comparison(out / "179_comparison.png", raster(ranks(score), row, col, shape),
                       raster(ranks(ref["score"]), row, col, shape),
                       raster(ours.astype(int) + 2 * theirs, row, col, shape))
    summary = {"ensemble": V.compare(score, ref["score"]),
               "equal": V.compare(c.mean(axis=1), ref["score"]),
               "max_decomposition_error": float(np.abs((c * w).sum(axis=1) - score).max())}
    print(f"Анабар: τ {summary['ensemble']['tau']:.3f}, общих ячеек {summary['ensemble']['common']}",
          flush=True)

    index = np.flatnonzero((row == 80) & (col == 96))
    if len(index) != 1:
        raise ValueError("В исходных данных нет ячейки (80, 96) из рисунка 180")
    explanation = P.explain(c, w, index[0])
    csv(out / "anabar_local_explanation.csv", {"factor": P.FACTORS, "weight": w, **explanation})
    figures.contributions(out / "180_local.png", explanation["contribution"],
                          explanation["score"], explanation["threshold"])
    summary["local_example"] = {
        "row": 80, "col": 96, "score": explanation["score"], "threshold": explanation["threshold"],
        "ne_initial": float(explanation["closeness"][4]), "ne_target": float(explanation["target"][4]),
    }
    profiles = []
    for label, selection in (("expert_only", theirs & ~ours), ("ensemble_only", ours & ~theirs)):
        for i, name in enumerate(P.FACTORS):
            profiles.append({"group": label, "factor": name, "cells": int(selection.sum()),
                             "mean_closeness": c[selection, i].mean(),
                             "share_of_group_score": (c[selection, i] * w[i]).sum() / score[selection].sum()})
    csv(out / "anabar_disagreements.csv", profiles)

    frequency = P.stability(c, w)
    summary["stable_km2"] = float((frequency >= .9).sum() * (fields.STEP_M / 1000) ** 2)
    figures.stable(out / "181_stability.png", raster(frequency, row, col, shape))
    summary.update(stability_of_weights(c, a, methods, by_k, score, out))
    columns = {"row": row, "col": col, "score": score, "expert": ref["score"],
               "top10": ours, "expert_top10": theirs, "selection_frequency": frequency}
    for i, name in enumerate(P.FACTORS):
        columns[f"distance_{name}"] = distances[:, i]
        columns[f"closeness_{name}"] = c[:, i]
        columns[f"contribution_{name}"] = c[:, i] * w[i]
    csv(out / "anabar_prospectivity.csv", columns)

    geology = c[:, [0, 1, 5]]
    nw, ne, ne_grav = (fault_scores[k] for k in ("nw", "ne", "ne_gravity"))
    variants = {"geology": geology, "geology_expert_zones": np.column_stack((geology, c[:, 3:5])),
                "geology_nw": np.column_stack((geology, nw)),
                "geology_nw_ne": np.column_stack((geology, nw, ne)),
                "geology_nw_ne_gravity": np.column_stack((geology, nw, ne_grav)),
                "six_factors": c}
    variant_maps = {}
    for variant, values in variants.items():
        variant_maps[variant] = score if variant == "six_factors" else values @ P.ensemble(assemble(values, a)[0])
        print(f"Анабар: рассчитана карта {variant}", flush=True)
    csv(out / "anabar_variant_maps.csv", {"row": row, "col": col, **variant_maps})
    summary["paired_gold"] = audit_gold(variant_maps, a, ref, out)
    crust = a["distances"][:, 1] == 0
    equivalent = nw >= np.quantile(nw, 1 - ref["zone_nw"].mean())
    summary["crust_in_nw_at_equal_area"] = float(equivalent[crust].mean())
    return summary


def audit_pine(inputs, out):
    a = load(inputs, "pine")
    ref = load(inputs, "pine_reference")
    nw = load(out, "pine_zones")["nw"]
    c = closeness(geology_distances(a))
    chosen = ref["uau"]
    rows = []
    for name, values in (("geology", c), ("geology_nw", np.column_stack((c, nw)))):
        score = values @ P.ensemble(assemble(values, a)[0])
        score += np.random.default_rng(1).random(len(score)) * 1e-9
        np.save(out / f"pine_{name}.npy", score)
        hit = int(top_decile(score)[chosen].sum())
        rows.append({"variant": name, "uau_cells": len(chosen), "top10": hit, "fraction": hit / len(chosen)})
        print(f"Pine Creek: {name}, U–Au {hit}/{len(chosen)}", flush=True)
    csv(out / "pine_uau.csv", rows)
    return rows


def run(inputs: Path, out: Path, stage: str):
    out.mkdir(parents=True, exist_ok=True)
    if stage in ("all", "zones"):
        audit_zones(inputs, out)
    if stage in ("all", "prospectivity"):
        summary = audit_anabar(inputs, out)
        summary["pine_uau"] = audit_pine(inputs, out)
        (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
