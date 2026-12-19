"""Преобразования потенциальных полей и геометрия линейных границ."""

import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt, find_objects, gaussian_filter, label
from scipy.signal import fftconvolve

AZ = {"nw": 135.0, "ne": 45.0}
HALF = 22.5
MIN_KM = 8.0
STEP_M = 500.0


def fill(a):
    """NaN -> ближайшее значение (для БПФ), плюс маска исходных данных."""
    ok = np.isfinite(a)
    if ok.all():
        return a.copy(), ok
    _, (ri, ci) = distance_transform_edt(~ok, return_indices=True)
    return a[ri, ci], ok


def upcont(a, h_m, d_m):
    """Пересчёт вверх на h метров (зеркальное расширение краёв, чтобы не было краевых всплесков)."""
    if h_m <= 0:
        return a.copy()
    ny, nx = a.shape
    b = np.pad(a - a.mean(), ((ny // 2, ny // 2), (nx // 2, nx // 2)), mode="reflect")
    ky = np.fft.fftfreq(b.shape[0], d_m) * 2 * np.pi
    kx = np.fft.fftfreq(b.shape[1], d_m) * 2 * np.pi
    k = np.hypot(*np.meshgrid(kx, ky))
    out = np.real(np.fft.ifft2(np.fft.fft2(b) * np.exp(-k * h_m)))
    return out[ny // 2:ny // 2 + ny, nx // 2:nx // 2 + nx] + a.mean()


def hgm(a, d_m):
    gy, gx = np.gradient(a, d_m)
    return np.hypot(gx, gy)


def _nbr_extreme(a, sign):
    """Число направлений (из 4), в которых клетка — строгий максимум (sign=+1) или минимум (sign=−1)."""
    b = sign * np.pad(a, 1, mode="edge")
    c = b[1:-1, 1:-1]
    n = np.zeros(a.shape, int)
    for (r1, c1), (r2, c2) in [((0, 1), (2, 1)), ((1, 0), (1, 2)), ((0, 0), (2, 2)), ((0, 2), (2, 0))]:
        n += (c > b[r1:r1 + a.shape[0], c1:c1 + a.shape[1]]) & (c > b[r2:r2 + a.shape[0], c2:c2 + a.shape[1]])
    return n


def ridges(field, d_m, kind, q=.6):
    """Точки линий: 'edge' — максимумы горизонтального градиента; 'trough' — оси линейных минимумов поля."""
    if kind == "edge":
        g = hgm(field, d_m)
        return (_nbr_extreme(g, +1) >= 2) & (g >= np.quantile(g, q))
    lap = np.gradient(np.gradient(field, axis=0), axis=0) + np.gradient(np.gradient(field, axis=1), axis=1)
    return (_nbr_extreme(field, -1) >= 2) & (lap >= np.quantile(lap, q))             # выраженные ложбины (вогнутость вверх)


def strike(mask, sigma=3):
    s = gaussian_filter(mask.astype(float), 1)
    gy, gx = np.gradient(s)
    jxx, jyy, jxy = (gaussian_filter(v, sigma) for v in (gx * gx, gy * gy, gx * gy))
    phi = .5 * np.arctan2(2 * jxy, jxx - jyy)                 # направление градиента; линия — поперёк
    return np.degrees(-phi) % 180                              # азимут простирания от севера


def objects(mask, d_m, min_km=MIN_KM):
    """Линии-объекты по классам: {класс: булева маска точек, оставшихся в цепочках ≥ min_km}."""
    az = strike(mask)
    out = {}
    for k, a in AZ.items():
        m = mask & (np.abs((az - a + 90) % 180 - 90) <= HALF)
        lab, n = label(binary_dilation(m, iterations=1), structure=np.ones((3, 3)))
        keep = np.zeros(n + 1, bool)
        for i, sl in enumerate(find_objects(lab), 1):
            if sl is None:
                continue
            h, w = (sl[0].stop - sl[0].start) * d_m, (sl[1].stop - sl[1].start) * d_m
            keep[i] = np.hypot(h, w) / 1000 >= min_km
        out[k] = m & keep[lab]
    return out


def band(a, az, along=16, across=4):
    """Плотность, собранная окном, вытянутым по простиранию az (зона разломов — полоса)."""
    n = int(3 * along)
    yy, xx = np.mgrid[-n:n + 1, -n:n + 1].astype(float)
    t = np.radians(az)
    k = np.exp(-.5 * (((xx * np.sin(t) + yy * np.cos(t)) / along) ** 2 + ((xx * np.cos(t) - yy * np.sin(t)) / across) ** 2))
    return fftconvolve(a.astype(float), k / k.sum(), mode="same")


def vdr(a, d_m):
    """Вертикальная производная (Фурье, множитель |k|)."""
    ny, nx = a.shape
    b = np.pad(a - a.mean(), ((ny // 2, ny // 2), (nx // 2, nx // 2)), mode="reflect")
    ky = np.fft.fftfreq(b.shape[0], d_m) * 2 * np.pi
    kx = np.fft.fftfreq(b.shape[1], d_m) * 2 * np.pi
    k = np.hypot(*np.meshgrid(kx, ky))
    return np.real(np.fft.ifft2(np.fft.fft2(b) * k))[ny // 2:ny // 2 + ny, nx // 2:nx // 2 + nx]


def tilt(a, d_m):
    """Угол наклона (tilt derivative, Miller & Singh 1994): ноль — над границей источника."""
    return np.arctan2(vdr(a, d_m), hgm(a, d_m) + 1e-12)


def tilt_edges(a, d_m):
    t = tilt(a, d_m)
    z = (np.sign(t) != np.sign(np.roll(t, 1, 0))) | (np.sign(t) != np.sign(np.roll(t, 1, 1)))
    g = hgm(t, d_m)
    return z & (g >= np.quantile(g, .5))
