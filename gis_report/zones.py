"""Непрерывные отклики зон СЗ и СВ, отдельно от линейных объектов."""

import numpy as np
from scipy.ndimage import gaussian_filter, uniform_filter

from . import fields as F
from .grid import ranks


D = F.STEP_M
NW = ("low_delta_t", "nw_magnetic_edges", "nw_magnetic_tilt")
NE_GRAVITY = ("low_residual_gravity", "ne_gravity_tilt")
NE = ("dyke_density", *NE_GRAVITY)
NW_VARIANTS = {
    "fixed": {}, "half_height": {"height": .5}, "high_height": {"height": 1.5},
    "q50": {"q": .5}, "q70": {"q": .7},
    "narrow": {"window": (12, 3)}, "wide": {"window": (24, 6)},
}


def density(lines, azimuth, window=(16, 4)):
    weights = lines * np.cos(np.radians(F.strike(lines) - azimuth)) ** 8
    return F.band(weights, azimuth, *window)


def magnetic_components(magnetic, row, col, height=1., q=.6, window=(16, 4)):
    mag, valid = F.fill(magnetic)
    m2 = F.upcont(mag, 2000 * height, D)
    m5 = F.upcont(mag, 5000 * height, D)
    edges = F.ridges(m2, D, "edge", q) & valid
    tilt = F.tilt_edges(m5, D) & valid
    nw = F.AZ["nw"]
    parts = dict(zip(NW, (-m5, density(edges, nw, window), density(tilt, nw, window))))
    return {name: image[row, col] for name, image in parts.items()}, edges


def combine(parts, names):
    return ranks(ranks(np.column_stack([parts[name] for name in names])).mean(axis=1))


def calculate(magnetic, gravity, dykes, field_row, field_col, row, col):
    parts, edges = magnetic_components(magnetic, field_row, field_col)
    grav, _ = F.fill(gravity)
    residual = grav - F.upcont(grav, 10000, D)
    tilt = F.tilt_edges(F.upcont(grav, 5000, D), D)
    parts.update({
        "dyke_density": gaussian_filter(dykes.astype(float), 10)[row, col],
        "low_residual_gravity": -residual[field_row, field_col],
        "ne_gravity_tilt": density(tilt, F.AZ["ne"])[field_row, field_col],
    })
    scores = {"nw": combine(parts, NW), "ne": combine(parts, NE),
              "ne_gravity": combine(parts, NE_GRAVITY)}
    return scores, parts, F.objects(edges, D)


def hypothesis_fields(magnetic, gravity, row, col):
    """Разведочные варианты критериев, описанные в § 4.2.3."""
    mag, valid = F.fill(magnetic)
    grav, _ = F.fill(gravity)
    maps = {}
    for name, field, ok in (
        ("gravity_low", grav, np.ones_like(valid)), ("delta_t_low", mag, valid)
    ):
        for height in (0, 2000, 5000, 10000):
            u = F.upcont(field, height, D)
            maps[f"{name}_{height}m"] = -u
            if height < 10000:
                lines = F.ridges(u, D, "trough") & ok
                maps[f"{name}_trough_nw_{height}m"] = density(lines, F.AZ["nw"])
        maps[f"{name}_residual"] = F.upcont(field, 10000, D) - field
    for height in (2000, 5000, 10000):
        u = F.upcont(mag, height, D)
        maps[f"magnetic_gradient_{height}m"] = F.hgm(u, D)
        maps[f"magnetic_edges_ne_{height}m"] = density(F.ridges(u, D, "edge") & valid, F.AZ["ne"])
    maps["magnetic_std_5km"] = np.sqrt(np.maximum(
        uniform_filter(mag ** 2, 11) - uniform_filter(mag, 11) ** 2, 0
    ))
    maps["magnetic_mean_gradient_5km"] = uniform_filter(F.hgm(mag, D), 11)
    edges = F.ridges(mag, D, "edge") & valid
    maps["magnetic_edge_density_5km"] = uniform_filter(edges.astype(float), 11)
    gy, gx = np.gradient(mag)
    jxx, jyy, jxy = (gaussian_filter(p, 6) for p in (gx * gx, gy * gy, gx * gy))
    maps["magnetic_texture_anisotropy"] = np.hypot(jxx - jyy, 2 * jxy) / (jxx + jyy + 1e-12)
    return {name: image[row, col] for name, image in maps.items()}


def image_lines(image, step):
    s = gaussian_filter(np.nan_to_num(image, nan=np.nanmean(image)), 1.5)
    return F.ridges(s, step, "trough", .7) | F.ridges(s, step, "edge", .7)


def lineament_density(lines, source_grid, origin, shape, az_sigma=3):
    """Считает точки линий исходного растра по клеткам 500 м."""
    x0, y0, step = source_grid
    rr, cc = np.nonzero(lines)
    r = ((y0 + (rr + .5) * step - origin[1]) // D).astype(int)
    c = ((x0 + (cc + .5) * step - origin[0]) // D).astype(int)
    inside = (r >= 0) & (r < shape[0]) & (c >= 0) & (c < shape[1])
    counts = np.zeros(shape)
    np.add.at(counts, (r[inside], c[inside]), 1)
    result = {"all_2_5km": gaussian_filter(counts, 5), "all_5km": gaussian_filter(counts, 10)}
    angles = F.strike(lines, az_sigma)[rr[inside], cc[inside]]
    for name, az in F.AZ.items():
        counts = np.zeros(shape)
        np.add.at(counts, (r[inside], c[inside]), np.cos(np.radians(angles - az)) ** 8)
        result[name] = F.band(counts, az)
    return result
