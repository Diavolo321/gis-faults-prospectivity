"""Графики результатов § 4.2 (аналоги рисунков 176–182)."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np


FACTOR_LABELS = ("Фации", "Коры", "Палеодолины", "Зоны СЗ", "Зоны СВ", "Дайки")


def save(fig, path):
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def image(ax, a, title, **kwargs):
    im = ax.imshow(a, origin="lower", **kwargs)
    ax.set_title(title)
    ax.set_axis_off()
    return im


def fault_maps(path, scores, masks):
    fig, axes = plt.subplots(1, 2, layout="constrained", figsize=(10, 5))
    for ax, score, mask, title in zip(axes, scores, masks, ("Северо-запад", "Северо-восток")):
        im = image(ax, score, title, cmap="viridis", vmin=0, vmax=1)
        ax.contour(mask, levels=[.5], colors="white", linewidths=.7)
    fig.colorbar(im, ax=axes, shrink=.75, label="Ранг зонального показателя")
    fig.suptitle("Анабар. Зональные показатели и экспертные контуры")
    save(fig, path)


def shift(path, source, shifted, mask, observed, shifted_auc, shift_km, null):
    fig, axes = plt.subplots(1, 3, layout="constrained", figsize=(13, 4))
    north, east = shift_km
    titles = (f"Исходное положение\nAUC = {observed:.2f}",
              f"Сдвиг на {north} км по вертикали и {east} км по горизонтали\nAUC = {shifted_auc:.2f}")
    for ax, score, title in zip(axes[:2], (source, shifted), titles):
        image(ax, score, title, cmap="viridis", vmin=0, vmax=1)
        ax.contour(mask, levels=[.5], colors="white", linewidths=.7)
    at_least_original = int(np.count_nonzero(null >= observed))
    axes[2].hist(null, bins=20, color="#647687")
    axes[2].axvline(observed, color="#aa4a2d", label=f"Исходная AUC {observed:.3f}")
    axes[2].set(xlabel="AUC после сдвига", ylabel="Количество сдвигов",
                title=f"Не хуже исходной\n{at_least_original} из {len(null)} сдвигов")
    axes[2].legend()
    save(fig, path)


def weights(path, values):
    fig, ax = plt.subplots(figsize=(11, 4), layout="constrained")
    x = np.arange(len(FACTOR_LABELS))
    labels = ("CRITIC", "Взаимная информация", "GMM + бустинг", "Вариограмма", "Ансамбль")
    for i, (name, w) in enumerate(zip(labels, values.values())):
        ax.bar(x + (i - 2) * .15, w, width=.15, label=name)
    ax.set(xticks=x, xticklabels=FACTOR_LABELS, ylabel="Вес")
    ax.legend(ncols=3, frameon=False)
    save(fig, path)


def comparison(path, score, reference, overlap):
    fig, axes = plt.subplots(1, 3, layout="constrained", figsize=(13, 4))
    image(axes[0], reference, "Критериальная карта (ранги)", cmap="viridis", vmin=0, vmax=1)
    image(axes[1], score, "Расчётная карта (ранги)", cmap="viridis", vmin=0, vmax=1)
    im = image(axes[2], overlap, "Верхние 10 %", cmap=ListedColormap(
        ["#e7e7e7", "#bb5437", "#477c9d", "#463d66"]), vmin=-.5, vmax=3.5)
    cbar = fig.colorbar(im, ax=axes[2], ticks=range(4), shrink=.8)
    cbar.ax.set_yticklabels(("Фон", "Только расчёт", "Только ВНИГНИ", "Совпадение"))
    save(fig, path)


def contributions(path, values, score, threshold):
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    ax.barh(FACTOR_LABELS[::-1], values[::-1], color="#477c9d")
    ax.set(xlabel="Вклад в балл: вес × ранговая близость",
           title=f"Ячейка вне отбора: балл {score:.3f}, порог {threshold:.3f}")
    save(fig, path)


def stable(path, frequency):
    fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
    im = image(ax, frequency, "Устойчивость верхнего дециля", cmap="viridis", vmin=0, vmax=1)
    ax.contour(frequency, levels=[.9], colors="white", linewidths=.55)
    fig.colorbar(im, ax=ax, label="Частота отбора при изменении весов")
    save(fig, path)


def gold(path, rows):
    names = {
        "geology": "3 геологических фактора",
        "geology_expert_zones": "3 фактора + экспертные зоны",
        "geology_nw": "3 фактора + СЗ",
        "geology_nw_ne": "3 фактора + СЗ и СВ",
        "geology_nw_ne_gravity": "3 фактора + СЗ и СВ без даек",
        "six_factors": "Шесть факторов",
    }
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    labels = [names[r["variant"]] for r in rows]
    y = np.arange(len(labels))
    for i, (limit, color) in enumerate(zip((10, 20, 30), ("#2b5877", "#7fa7c4", "#c5d5e0"))):
        counts = [r[f"top{limit}"] for r in rows]
        bars = ax.barh(y + (i - 1) * .22, counts, height=.22, label=f"Верхние {limit} %", color=color)
        captions = [f"{n}   (сдвиг: {r['shift_fraction']:.3f})" if limit == 10 else str(n)
                    for n, r in zip(counts, rows)]
        ax.bar_label(bars, captions, padding=4)
    ax.invert_yaxis()
    ax.set(yticks=y, yticklabels=labels, xlim=(0, 50), xlabel="Число записей о золоте из 50")
    ax.legend(loc="lower right", frameon=False)
    save(fig, path)
