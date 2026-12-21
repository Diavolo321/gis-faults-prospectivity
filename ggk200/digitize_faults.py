"""Разломы со скана листа R-48-XI,XII.

На карте разломы показаны толстыми тёмными линиями, границы свит тонкими.
Скан растягивается по вертикали до квадратного пикселя (исходный около 14,7 × 45 м).
Маска тёмного (R + G + B < 330) сужается эрозией 3 × 3, чтобы остались линии толщиной
от трёх пикселей. Прямые отрезки ищутся вероятностным преобразованием Хафа
(длина от 1,2 км, разрыв до 200 м). Отрезок принимается, если не меньше 80 % его
пикселей лежит на маске. Отбрасываются отрезки вдоль рамки и километровой сетки,
отрезки по краю тёмно-зелёной заливки кембрия и штриховка гнейсов фундамента
(в архее разрыв на маске не длиннее 60 м).

Результат: inputs/faults.gpkg (WGS 84), поля azimuth (0–180°) и length_m (UTM 48N).
"""
import geopandas as gpd
import numpy as np
from PIL import Image
from scipy import ndimage
from shapely.geometry import LineString
from skimage.transform import probabilistic_hough_line

from ggk200 import INPUTS, scan_path

Image.MAX_IMAGE_PIXELS = None
DARK, MIN_LEN_M, GAP_M, MIN_ON, BASE_GAP_M = 330, 1200.0, 200.0, 0.8, 60.0

im = Image.open(scan_path())
tags = im.tag_v2
dx, dy, x0, y0 = tags[33550][0], tags[33550][1], tags[33922][3], tags[33922][4]
lat0 = y0 - im.height * dy / 2
px_x = dx * 111_320 * np.cos(np.radians(lat0))      # метров на пиксель по x
k = dy * 111_320 / px_x                               # растяжение по y
big = im.convert("RGB").resize((im.width, int(round(im.height * k))), Image.BILINEAR)
a = np.asarray(big).astype(int)
thick = ndimage.binary_erosion(a.sum(axis=2) < DARK, structure=np.ones((3, 3)))
thick = ndimage.binary_dilation(thick, structure=np.ones((3, 3)))
thick[:15, :] = thick[-15:, :] = False
thick[:, :15] = thick[:, -15:] = False
segs = probabilistic_hough_line(thick, threshold=10, line_length=int(MIN_LEN_M / px_x),
                                line_gap=int(GAP_M / px_x), rng=7)

R, G, B = a[..., 0], a[..., 1], a[..., 2]
green = ndimage.uniform_filter((G > R + 5).astype(float), 15)
base = ndimage.uniform_filter(((B > G + 25) & (R > 180)).astype(float), 25) > 0.4
keep, dropped = [], {"кембрий": 0, "штриховка фундамента": 0}
for (c0, r0), (c1, r1) in segs:
    n = int(max(abs(c1 - c0), abs(r1 - r0))) + 1
    cc = np.linspace(c0, c1, n).round().astype(int)
    rr = np.linspace(r0, r1, n).round().astype(int)
    on = thick[rr, cc]
    if on.mean() < MIN_ON or abs(r1 - r0) < 2 or abs(c1 - c0) < 2:
        continue
    if green[rr, cc].mean() > 0.3:
        dropped["кембрий"] += 1
        continue
    if base[rr, cc].mean() > 0.5:
        edges = np.diff(np.r_[0, (~on).astype(int), 0])
        runs = np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)
        if runs.size and runs.max() * px_x > BASE_GAP_M:
            dropped["штриховка фундамента"] += 1
            continue
    keep.append(((c0, r0), (c1, r1)))

dyb = dy / k
lines = [LineString([(x0 + c0 * dx, y0 - r0 * dyb), (x0 + c1 * dx, y0 - r1 * dyb)])
         for (c0, r0), (c1, r1) in keep]
f = gpd.GeoDataFrame(geometry=lines, crs=4326).to_crs(32648)
az = np.degrees(np.arctan2([g.coords[1][0] - g.coords[0][0] for g in f.geometry],
                           [g.coords[1][1] - g.coords[0][1] for g in f.geometry])) % 180
f["azimuth"] = az.round(0)
f["length_m"] = f.length.round(0)
INPUTS.mkdir(parents=True, exist_ok=True)
f.to_crs(4326).to_file(INPUTS / "faults.gpkg", driver="GPKG")
print(f"отрезков Хафа {len(segs)}, принято {len(keep)}, отброшено {dropped}, "
      f"длина {f.length.sum() / 1000:.0f} км")
