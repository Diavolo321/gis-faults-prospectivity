"""Однократный перенос исходных слоёв из рабочего проекта, без расчёта показателей."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt


FACTORS = ("lyth", "struct", "paleo", "tect_nw", "tect_ne", "magm")


def save(directory, name, **arrays):
    np.savez_compressed(directory / f"{name}.npz", **arrays)


def export(workspace, destination):
    sys.path[:0] = [
        str(workspace / folder) for folder in
        ("faults_geophys", "ml_prognoz/analysis", "geo_karta/analysis", "geo_karta/core")
    ]
    import adj_io
    import anabar_faults as source
    import geo_options as options
    from integro_io import Grid, rasterize, read_pgrid, read_shp
    import weights_gold

    geo = workspace / "geo_karta" / "out"
    pine = workspace / "pine_creek" / "out"
    df = pd.read_csv(geo / "features.csv")
    gm, fields = source.fields()
    grid = read_pgrid()
    row, col = df.row.to_numpy(), df.col.to_numpy()
    fr, fc = source.sheet_index(gm, grid, df)
    dykes = np.zeros(grid.shape, dtype=bool)
    dykes[row, col] = df.d_magm == 0
    save(destination, "anabar", row=row, col=col, shape=grid.shape,
         field_row=fr, field_col=fc, dykes=dykes, magnetic=fields["mag"],
         gravity=fields["grav"], x=df.x.to_numpy(), y=df.y.to_numpy(),
         origin=[grid.x0, grid.y0], distances=df[[f"d_{k}" for k in FACTORS]].to_numpy())
    gold, catchments = weights_gold.sources(grid)
    sources = [np.asarray(catchments[i], dtype=int) for i in gold.index]
    save(destination, "anabar_reference", score=-df.prognoz_integro.to_numpy(),
         zone_nw=df.d_tect_nw.to_numpy() == 0, zone_ne=df.d_tect_ne.to_numpy() == 0,
         gold_kind=gold.kind.to_numpy(dtype=str), gold_cells=np.concatenate(sources),
         gold_offsets=np.r_[0, np.cumsum([len(x) for x in sources])])

    fine = Grid(grid.x0, grid.y0, grid.nx * 5, grid.ny * 5, 100., 100.)
    topo = options.pgrid(options.SB / "РЕЛЬЕФ" / "topo5_new.pgrid")
    image = options.pgrid(options.SB / "КОСМОСНИМОК" / "landsat_fragm.pgrid")
    import integro_io
    old_shp = integro_io.SHP_DIR
    try:
        integro_io.SHP_DIR = options.SB / "ТОПО"
        rivers = rasterize(fine, read_shp("dnl"))
    finally:
        integro_io.SHP_DIR = old_shp
    save(destination, "anabar_lineaments",
         relief=options.read_any(topo, options.SB / "РЕЛЬЕФ", "topo5_new", "prop0"),
         relief_grid=[topo.x0, topo.y0, topo.dx],
         landsat=options.read_any(image, options.SB / "КОСМОСНИМОК", "landsat_fragm", "ch4"),
         landsat_grid=[image.x0, image.y0, image.dx],
         rivers=rivers, dykes=rasterize(fine, read_shp("dayki_buf")),
         geology_grid=[grid.x0, grid.y0, 100.])

    adjacent = adj_io.read_grid()
    rows, cols = np.nonzero(adj_io.read_prop(adjacent, "maska") > 0)
    xx, yy = adjacent.cell_centers()
    x, y = xx[rows, cols], yy[rows, cols]
    r = np.floor((y - gm.y0) / gm.dy).astype(int)
    c = np.floor((x - gm.x0) / gm.dx).astype(int)
    valid = (r >= 0) & (r < gm.ny) & (c >= 0) & (c < gm.nx)
    valid &= np.isfinite(fields["mag"][r.clip(0, gm.ny - 1), c.clip(0, gm.nx - 1)])
    rows, cols, r, c, x, y = [z[valid] for z in (rows, cols, r, c, x, y)]
    main = ((x >= grid.x0) & (x < grid.x0 + grid.nx * grid.dx)
            & (y >= grid.y0) & (y < grid.y0 + grid.ny * grid.dy))
    save(destination, "adjacent", row=rows, col=cols, shape=adjacent.shape, selection=~main,
         field_row=r, field_col=c, magnetic=fields["mag"], gravity=fields["grav"],
         dykes=adj_io.read_prop(adjacent, "dayki_all_dist") == 0)
    layers = ("fazii_dist", "kory_dist", "paleo_dist", "NW_razl", "NE_razl", "dayki_all_dist")
    save(destination, "adj_check",
         distances=np.column_stack([adj_io.read_prop(adjacent, k)[rows, cols] for k in layers]),
         score=-adj_io.read_prop(adjacent, "by_crt")[rows, cols])
    save(destination, "adjacent_reference",
         zone_nw=adj_io.read_prop(adjacent, "NW_razl")[rows, cols] == 0,
         zone_ne=adj_io.read_prop(adjacent, "NE_razl")[rows, cols] == 0)

    with np.load(pine / "grid.npz") as pgrid, np.load(pine / "factors.npz") as factors:
        mask = factors["mask"]
        row, col = np.nonzero(mask)
        if not (np.array_equal(row, factors["row"]) and np.array_equal(col, factors["col"])):
            raise ValueError("Pine Creek: различается порядок ячеек в маске и расстояниях")
        save(destination, "pine", row=row, col=col, shape=mask.shape, field_row=row, field_col=col,
             magnetic=pgrid["tmi"], gravity=pgrid["grav"], dykes=factors["o_dol"],
             distances=np.column_stack([factors[f"d_{k}"] for k in ("redu", "unconf", "gran", "dol")]))
        lines = {k: factors[f"o_f_{k}"].astype(bool) for k in ("nw", "ne")}
        zones = {f"zone_{k}": (distance_transform_edt(~v, sampling=500) <= 2000)[mask]
                 for k, v in lines.items()}
        all_faults = (distance_transform_edt(~(lines["nw"] | lines["ne"]), sampling=500) <= 2000)[mask]
    occurrences = pd.read_csv(pine / "occurrences.csv", encoding="utf-8-sig", keep_default_na=False)
    occurrences = occurrences[
        occurrences.u_au.astype(str).eq("True") & occurrences.row.between(0, mask.shape[0] - 1)
        & occurrences.col.between(0, mask.shape[1] - 1)
    ]
    keys = np.unique(occurrences.row.to_numpy(int) * mask.shape[1] + occurrences.col.to_numpy(int))
    uau = np.flatnonzero(np.isin(row * mask.shape[1] + col, keys))
    save(destination, "pine_reference", **zones, zone_any=all_faults, uau=uau)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("data"))
    args = parser.parse_args()
    destination = args.out.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    export(args.workspace.resolve(), destination)
    print(destination)


if __name__ == "__main__":
    main()
