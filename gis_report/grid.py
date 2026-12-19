"""Сетка, ранги и верхний дециль."""

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.stats import rankdata


def raster(values, row, col, shape):
    a = np.full(shape, np.nan)
    a[row, col] = values
    return a


def ranks(values):
    return rankdata(values, axis=0, method="average") / len(values)


def nearest_distances(object_masks, row, col, step_m=500.):
    """Расстояния от ячеек до ближайшей занятой клетки каждого слоя."""
    columns = []
    for objects in object_masks:
        objects = np.asarray(objects, dtype=bool)
        if not objects.any():
            raise ValueError("Для расчёта расстояний каждый слой должен содержать объект")
        distance = distance_transform_edt(~objects, sampling=step_m)
        columns.append(distance[row, col])
    return np.column_stack(columns)


def closeness(distances):
    if not np.all(np.isfinite(distances) & (distances >= 0)):
        raise ValueError("Расстояния внутри маски должны быть конечными и неотрицательными")
    return 1 - ranks(distances)


def top_decile(score):
    return score >= np.quantile(score, .9, axis=0)
