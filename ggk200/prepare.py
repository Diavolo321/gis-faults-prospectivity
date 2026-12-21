"""Слои Анабара по скану листа R-48-XI,XII и расстояния до объектов на сетке 500 м.

Входы: привязанный скан листа (GeoTIFF, WGS 84) и разломы из digitize_faults.
Классы пород выделяются по цвету заливки. Знаки коры выветривания PR1-2 заданы
пиксельными координатами на скане.

Сетка UTM 48N (EPSG:32648), шаг 500 м, строка 0 на юге. Маска: ячейки, где рифей
занимает больше половины окна 500 м.
Слои: base (контакт рифея с фундаментом, у подошвы ильинской свиты залегают гравелиты),
crust (коры PR1-2), tect_nw и tect_ne (разломы по простиранию), magm (дайки).
Объект занимает ячейку сетки, расстояние считается между центрами ячеек.
"""
import geopandas as gpd
import numpy as np
import rasterio
from pyproj import Transformer
from scipy import ndimage
from scipy.spatial import cKDTree

from ggk200 import INPUTS, LAYERS, RESULTS, STEP, WORK, scan_path
from gis_report.grid import nearest_distances

CRUST_LABELS = [(4853, 909), (4823, 969), (4447, 1189), (1763, 1594), (2437, 1579), (3269, 1599)]
CRUST_R = 2000.0

with rasterio.open(scan_path()) as src:
    img = src.read().transpose(1, 2, 0).astype(float)
    T = src.transform
H, W = img.shape[:2]
med = np.stack([ndimage.median_filter(img[..., c], size=9) for c in range(3)], -1)
R, G, B = med[..., 0], med[..., 1], med[..., 2]
green = G > R + 10
cls = np.select([green & (G < 200), green, G - B > 22, (R - G > 45) & (B - G > -5)],
                [1, 2, 3, 4], 5)          # 1 кембрий, 2 интрузии, 3 четвертичные, 4 архей, 5 рифей
frac = np.stack([ndimage.uniform_filter((cls == k).astype(float), 11) for k in range(1, 6)], -1)
cls = frac.argmax(-1) + 1
# крупные тела кембрия: тёмно-зелёное связной площадью от 2 км² (мелкие зелёные пятна в рифее — силлы)
lab, n = ndimage.label(cls == 1)
size = ndimage.sum(np.ones_like(lab), lab, range(1, n + 1)) * 45 * 14.7 / 1e6
cls[(cls == 1) & ~np.isin(lab, 1 + np.flatnonzero(size >= 2))] = 2
# архей: связные участки от 1 км²
lab, n = ndimage.label(cls == 4)
size = ndimage.sum(np.ones_like(lab), lab, range(1, n + 1)) * 45 * 14.7 / 1e6
cls[(cls == 4) & ~np.isin(lab, 1 + np.flatnonzero(size >= 1))] = 5
# четвертичные и интрузии отдаются ближайшей коренной единице (кембрий, архей, рифей)
base = np.isin(cls, (1, 4, 5))
_, (ri, ci) = ndimage.distance_transform_edt(~base, sampling=(45.0, 14.7), return_indices=True)
unit = cls[ri, ci]
WORK.mkdir(exist_ok=True)
np.save(WORK / "unit_scan.npy", unit.astype(np.uint8))

# --- сетка UTM 48N
to_utm = Transformer.from_crs(4326, 32648, always_xy=True)
to_geo = Transformer.from_crs(32648, 4326, always_xy=True)
lon0, lat1 = T * (0, 0)
lon1, lat0 = T * (W, H)
cx, cy = to_utm.transform([lon0, lon1, lon0, lon1], [lat0, lat0, lat1, lat1])
x0, y0 = np.floor(min(cx) / STEP) * STEP, np.floor(min(cy) / STEP) * STEP
nx, ny = int(np.ceil((max(cx) - x0) / STEP)), int(np.ceil((max(cy) - y0) / STEP))
cc, rr = np.meshgrid(np.arange(nx), np.arange(ny))
X, Y = x0 + (cc + .5) * STEP, y0 + (rr + .5) * STEP   # строка 0 — юг
lon, lat = to_geo.transform(X, Y)
inv = ~T
px, py = inv * (lon, lat)
inside = (px >= 0) & (px < W) & (py >= 0) & (py < H)
# доля рифея в ячейке: окно 500 м ≈ 11 строк × 34 столбца скана
rif_frac = ndimage.uniform_filter((unit == 5).astype(float), (11, 34))
pxi, pyi = np.clip(px.astype(int), 0, W - 1), np.clip(py.astype(int), 0, H - 1)
mask = inside & (rif_frac[pyi, pxi] > .5)
row, col = np.nonzero(mask)
print(f"сетка {ny}×{nx}, ячеек листа {int(inside.sum())}, рифей {len(row)} "
      f"({len(row) * .25:.2f} км²)")
counts = {k: int(((unit[pyi, pxi] == k) & inside).sum()) for k in (1, 4, 5)}
print("ячейки по центру: кембрий, архей, рифей", counts)


def pix_to_utm(ys, xs):
    lo, la = T * (xs + .5, ys + .5)
    return np.column_stack(to_utm.transform(lo, la))


# --- объекты
# контакт рифея с фундаментом: пиксели рифея, граничащие с археем
ar = unit == 4
contact = (unit == 5) & ndimage.binary_dilation(ar, iterations=2)
cy_, cx_ = np.nonzero(contact)
contact_xy = pix_to_utm(cy_, cx_)
labels_xy = pix_to_utm(np.array([p[1] for p in CRUST_LABELS]), np.array([p[0] for p in CRUST_LABELS]))
d_lab = cKDTree(labels_xy).query(contact_xy)[0]
crust_xy = contact_xy[d_lab <= CRUST_R]
# дайки: тонкие зелёные линии вне кембрия и силлов
a = img
dyke = (a[..., 1] > a[..., 0] + 25) & (a[..., 1] > a[..., 2] + 25)
Gm, Rm = med[..., 1], med[..., 0]
sill = ndimage.binary_opening((Gm > Rm + 20) & (cls != 1), iterations=2)
lab, n = ndimage.label(sill)
sz = ndimage.sum(sill, lab, range(1, n + 1))
sill = np.isin(lab, 1 + np.flatnonzero(sz > 200))
camb = ndimage.binary_dilation(unit == 1, iterations=6)
dyke &= ~ndimage.binary_dilation(sill, iterations=3) & ~camb
dy_, dx_ = np.nonzero(dyke)
dyke_xy = pix_to_utm(dy_, dx_)
# разломы: своя оцифровка, деление по простиранию
f = gpd.read_file(INPUTS / "faults.gpkg").to_crs(32648)
az = f["azimuth"].astype(float).to_numpy() % 180
f_nw, f_ne = f[(az > 90) & (az < 180)], f[(az > 0) & (az < 90)]


def densify(g, step=50.):
    pts = []
    for geom in g.geometry:
        for line in getattr(geom, "geoms", [geom]):
            d = np.arange(0, line.length + step, step)
            pts += [(p.x, p.y) for p in (line.interpolate(t) for t in d)]
    return np.array(pts)


objects = {"base": contact_xy, "crust": crust_xy, "tect_nw": densify(f_nw),
           "tect_ne": densify(f_ne), "magm": dyke_xy}
cells = np.column_stack((X[row, col], Y[row, col]))
print(f"разломов СЗ {len(f_nw)} ({f_nw.length.sum()/1e3:.0f} км), СВ {len(f_ne)} ({f_ne.length.sum()/1e3:.0f} км)")
RESULTS.mkdir(exist_ok=True)
np.savez_compressed(RESULTS / "objects.npz", **objects, sheet_inside=inside, unit_cells=unit[pyi, pxi])

# --- объект занимает ячейку, расстояние по сетке
masks = []
for o in objects.values():
    m = np.zeros((ny, nx), bool)
    ci = np.floor((o[:, 0] - x0) / STEP).astype(int)
    ri = np.floor((o[:, 1] - y0) / STEP).astype(int)
    ok = (ci >= 0) & (ci < nx) & (ri >= 0) & (ri < ny)
    m[ri[ok], ci[ok]] = True
    masks.append(m)
dist_grid = nearest_distances(masks, row, col, STEP)
for k, m, d in zip(objects, masks, dist_grid.T):
    print(f"сетка {k}: занятых ячеек {int(m.sum())}, в маске с нулём {int((d == 0).sum())} ({np.mean(d == 0):.3f})")
assert tuple(objects) == LAYERS
np.savez_compressed(RESULTS / "anabar_ggk.npz", row=row, col=col, shape=np.array([ny, nx]),
                    origin=np.array([x0, y0]), distances=dist_grid, factors=np.array(LAYERS),
                    x=cells[:, 0], y=cells[:, 1], object_masks=np.array(masks))
