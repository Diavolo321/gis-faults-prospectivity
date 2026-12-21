"""Рисунки результатов по Анабару: 1 и 9–13 в статье."""
import json

import geopandas as gpd
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, ListedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402
from scipy.stats import rankdata  # noqa: E402

from ggk200 import INPUTS, RESULTS, figure_file  # noqa: E402

plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 8,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "xtick.labelsize": 7, "ytick.labelsize": 7})
TEAL, SLATE, RUST, GREY, INK, OCHRE = "#006b66", "#415a86", "#a93b18", "#5f6b73", "#1d1d1d", "#b8860b"
SEQ = LinearSegmentedColormap.from_list("seq", ["#f7f7f2", "#c9dedb", "#5fa39b", TEAL, "#003b38"])
RANK = LinearSegmentedColormap.from_list("rank", ["#2f3e5c", "#8da0c0", "#f2efe6", "#e0a98f", "#8c2d12"])
COMMA = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))
r = np.load(RESULTS / "result.npz"); a = np.load(RESULTS / "anabar_ggk.npz"); o = np.load(RESULTS / "objects.npz")
R = json.loads((RESULTS / "result.json").read_text(encoding="utf-8"))
row, col, shape = r["row"], r["col"], tuple(r["shape"])
x0, y0 = a["origin"]
EXT = [0, shape[1] * 0.5, 0, shape[0] * 0.5]
NAMES = ["Контакт с фундаментом", "Коры PR1-2", "Разломы СЗ", "Разломы СВ", "Дайки"]
SHORT = ["контакт", "коры", "разломы СЗ", "разломы СВ", "дайки"]


def full(v):
    g = np.full(shape, np.nan); g[row, col] = v; return g


def save(fig, name):
    fig.savefig(figure_file(name), dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def frame(ax):
    ax.set_xlim(EXT[0], EXT[1]); ax.set_ylim(EXT[2], EXT[3]); ax.set_aspect("equal")
    ax.tick_params(length=2, labelsize=6.5)
    for s in ax.spines.values(): s.set_color("#888"); s.set_linewidth(0.5)


def km(xy):
    return (xy[:, 0] - x0) / 1000, (xy[:, 1] - y0) / 1000


# ---------------------------------------------------------------- r1 объекты ГГК-200
def r1():
    fig, ax = plt.subplots(figsize=(5.2, 5.0))
    m = np.where(np.isfinite(full(np.ones(len(row)))), 1, np.nan)
    inside = o["sheet_inside"]
    bg = np.where(inside, 0.0, np.nan)
    ax.imshow(np.where(np.isfinite(m), np.nan, bg), origin="lower", extent=EXT, cmap=ListedColormap(["#d9d4cb"]))
    ax.imshow(m, origin="lower", extent=EXT, cmap=ListedColormap(["#f6f3ec"]))
    d = o["magm"][::3]; ax.plot(*km(d), ",", color="#6a8f3a", alpha=0.7, rasterized=True)
    f = gpd.read_file(INPUTS / "faults.gpkg").to_crs(32648)
    az = f["azimuth"].astype(float).to_numpy() % 180
    for sel, c in (((az > 90) & (az < 180), SLATE), ((az > 0) & (az < 90), RUST)):
        for g in f[sel].geometry:
            for ln in getattr(g, "geoms", [g]):
                xy = np.asarray(ln.coords)
                ax.plot((xy[:, 0] - x0) / 1000, (xy[:, 1] - y0) / 1000, color=c, lw=0.55)
    ax.plot(*km(o["base"][::4]), ".", ms=0.6, color=INK, rasterized=True)
    ax.plot(*km(o["crust"]), ".", ms=2.2, color=OCHRE, rasterized=True)
    frame(ax); ax.set_xlabel("км", fontsize=7); ax.set_ylabel("км", fontsize=7)
    h = [Patch(fc="#f6f3ec", ec="#999", lw=0.4, label="рифей"), Patch(fc="#d9d4cb", ec="none", label="архей, кембрий"),
         Line2D([], [], color=INK, lw=1.4, label="контакт рифея с фундаментом"),
         Line2D([], [], color=OCHRE, lw=2.2, label="коры PR1-2"),
         Line2D([], [], color=SLATE, lw=0.9, label="разломы СЗ"), Line2D([], [], color=RUST, lw=0.9, label="разломы СВ"),
         Line2D([], [], color="#6a8f3a", lw=0.9, label="дайки")]
    ax.legend(handles=h, loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False, fontsize=7)
    save(fig, "r1")


# ---------------------------------------------------------------- r2 ранги и верхние децили
def r2():
    s, e = r["score"], r["s_eq"]
    fig = plt.figure(figsize=(6.6, 2.6))
    for k, (v, t) in enumerate([(s, "средние веса"), (e, "равные веса")]):
        ax = fig.add_axes([0.0 + k * 0.30, 0.08, 0.28, 0.80])
        im = ax.imshow(full(rankdata(v) / len(v)), origin="lower", extent=EXT, cmap=RANK, vmin=0, vmax=1,
                       interpolation="nearest")
        frame(ax); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(t, fontsize=7.5, pad=3)
    cax = fig.add_axes([0.03, 0.02, 0.50, 0.025])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal"); cb.set_ticks([0, 0.5, 1]); cb.ax.xaxis.set_major_formatter(COMMA)
    cb.ax.tick_params(labelsize=6.5, length=2); cb.outline.set_linewidth(0.4)
    cb.set_label("ранг балла", fontsize=7, labelpad=1)
    t1, t2 = s >= np.quantile(s, .9), e >= np.quantile(e, .9)
    cls = np.select([t1 & t2, t1, t2], [3, 1, 2], 0).astype(float)
    ax = fig.add_axes([0.63, 0.08, 0.28, 0.80])
    ax.imshow(full(cls), origin="lower", extent=EXT, interpolation="nearest",
              cmap=ListedColormap(["#ece8df", RUST, SLATE, "#2b2b2b"]), vmin=-.5, vmax=3.5)
    frame(ax); ax.set_xticks([]); ax.set_yticks([]); ax.set_title("верхние 10 %", fontsize=7.5, pad=3)
    h = [Patch(fc="#2b2b2b", label=f"обе карты ({int((t1 & t2).sum())})"),
         Patch(fc=RUST, label=f"только средние ({int((t1 & ~t2).sum())})"),
         Patch(fc=SLATE, label=f"только равные ({int((t2 & ~t1).sum())})")]
    ax.legend(handles=h, loc="upper left", bbox_to_anchor=(-0.02, -0.02), frameon=False, fontsize=6.5, ncol=1)
    save(fig, "r2")


# ---------------------------------------------------------------- r3 вклады в ячейке
def r3():
    e = R["example"]; phi = np.array(e["contribution"]); thr = e["threshold"]
    order = np.argsort(-phi)
    fig, ax = plt.subplots(figsize=(5.6, 2.4))
    cum = 0
    cols = {2: SLATE, 3: RUST, 4: "#6a8f3a", 0: INK, 1: OCHRE}
    for n, j in enumerate(order):
        ax.barh(n, phi[j], left=cum, height=0.55, color=cols[j], alpha=0.85 if e["max_gain"][j] > 0 else 0.45,
                hatch=None if e["max_gain"][j] > 0 else "////", ec="white", lw=0.5)
        ax.text(cum + phi[j] + 0.004, n, f"{phi[j]:.3f}".replace(".", ","), va="center", fontsize=6.8)
        cum += phi[j]
        if n < len(order) - 1:
            ax.plot([cum, cum], [n + 0.28, n + 0.72], color="#999", lw=0.5)
    ax.axvline(cum, color=INK, lw=0.8, ls=(0, (3, 2)))
    ax.axvline(thr, color=RUST, lw=1.3)
    ax.text(cum - 0.004, -0.75, f"S = {cum:.4f}".replace(".", ","), ha="right", fontsize=7)
    ax.text(thr + 0.004, -0.75, f"S* = {thr:.4f}".replace(".", ","), ha="left", fontsize=7, color=RUST)
    ax.set_yticks(range(len(order))); ax.set_yticklabels([SHORT[j] for j in order], fontsize=7)
    ax.invert_yaxis(); ax.set_ylim(len(order) - 0.4, -1.1)
    ax.set_xlim(0, 0.8); ax.xaxis.set_major_formatter(COMMA)
    ax.set_xlabel("накопленный вклад $w_j c_j(x)$", fontsize=7.5)
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, "r3")


# ---------------------------------------------------------------- r4 частота отбора
def r4():
    fig, ax = plt.subplots(figsize=(4.4, 4.0))
    pi = full(r["freq"])
    im = ax.imshow(pi, origin="lower", extent=EXT, cmap=SEQ, vmin=0, vmax=1, interpolation="nearest")
    yy, xx = (np.arange(shape[0]) + .5) * .5, (np.arange(shape[1]) + .5) * .5
    ax.contour(xx, yy, np.nan_to_num(pi), levels=[0.9], colors=RUST, linewidths=0.7)
    frame(ax); ax.set_xlabel("км", fontsize=7); ax.set_ylabel("км", fontsize=7)
    cb = fig.colorbar(im, ax=ax, shrink=0.75, pad=0.02); cb.ax.yaxis.set_major_formatter(COMMA)
    cb.ax.tick_params(labelsize=6.5, length=2); cb.outline.set_linewidth(0.4)
    cb.set_label("$\\pi(x)$", fontsize=8)
    save(fig, "r4")


# ---------------------------------------------------------------- r5 устойчивость и ведущий слой
def r5():
    st = R["stability"]
    fig = plt.figure(figsize=(6.4, 2.5))
    ax = fig.add_axes([0.07, 0.17, 0.36, 0.75])
    for name, c_, mk, lab in (("ensemble", TEAL, "o", "средние веса"), ("equal", RUST, "s", "равные веса")):
        v = [st[f"{name}_{k}"]["stable"] * 0.25 for k in (10, 30, 100)]
        ax.plot([10, 30, 100], v, marker=mk, ms=4, color=c_, lw=1.0, label=lab, mfc="white")
    ax.set_xscale("log"); ax.set_xticks([10, 30, 100]); ax.set_xticklabels(["10", "30", "100"])
    ax.minorticks_off()
    ax.set_xlabel("концентрация", fontsize=7.5); ax.set_ylabel("устойчивый отбор, км²", fontsize=7.5)
    ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False, fontsize=7)
    b = fig.add_axes([0.56, 0.17, 0.42, 0.75])
    lead = r["lead"]; stable = r["freq"] >= 0.9
    mx = lead[stable].max(1); arg = lead[stable].argmax(1)
    bins = np.linspace(0, 1, 41)
    bottom = np.zeros(len(bins) - 1)
    cols = {2: SLATE, 3: RUST, 4: "#6a8f3a", 0: INK, 1: OCHRE}
    for j in (1, 2, 4, 3, 0):
        hcount, _ = np.histogram(mx[arg == j], bins)
        if hcount.sum():
            b.bar(bins[:-1], hcount, width=bins[1] - bins[0], bottom=bottom, align="edge", color=cols[j],
                  ec="white", lw=0.3, label=SHORT[j])
            bottom += hcount
    b.axvline(0.9, color=INK, lw=0.8, ls=(0, (3, 2)))
    b.set_xlim(0, 1); b.xaxis.set_major_formatter(COMMA)
    b.set_xlabel("наибольшая частота преобладания слоя", fontsize=7.5); b.set_ylabel("число ячеек", fontsize=7.5)
    b.set_ylim(0, bottom.max() * 1.08)
    b.spines[["top", "right"]].set_visible(False); b.legend(frameon=False, fontsize=6.8, loc="upper left")
    save(fig, "r5")


# ---------------------------------------------------------------- r6 резерв прироста и пара ячеек
def r6():
    e = R["example"]; p = R["pair"]
    deficit = e["threshold"] - e["score"]
    fig = plt.figure(figsize=(6.4, 2.3))
    ax = fig.add_axes([0.13, 0.2, 0.33, 0.72])
    y = np.arange(5)
    g = np.array(e["max_gain"])
    ax.barh(y, g, height=0.55, color=[TEAL if v > deficit else "#c9c9c9" for v in g])
    for yi, v in zip(y, g):
        if v == 0:
            ax.text(0.002, yi, "0", va="center", fontsize=6.8, color=GREY)
    ax.axvline(deficit, color=RUST, lw=0.9, ls=(0, (3, 2)))
    ax.set_yticks(y); ax.set_yticklabels(SHORT, fontsize=7); ax.invert_yaxis()
    ax.xaxis.set_major_formatter(COMMA); ax.set_xlabel("наибольший прирост балла", fontsize=7.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.text(0, -0.9, "а", fontsize=9.5, fontweight="bold", transform=ax.transData)
    b = fig.add_axes([0.62, 0.2, 0.36, 0.72])
    dd = np.array(p["diff"]) * 1000
    b.barh(y, dd, height=0.55, color=[TEAL if v > 0 else RUST for v in dd])
    b.axvline(0, color=INK, lw=0.6)
    b.set_yticks(y); b.set_yticklabels(SHORT, fontsize=7); b.invert_yaxis()
    b.xaxis.set_major_formatter(COMMA); b.set_xlabel("разность вкладов, 10⁻³", fontsize=7.5)
    b.spines[["top", "right"]].set_visible(False)
    b.text(b.get_xlim()[0], -0.9, "б", fontsize=9.5, fontweight="bold", transform=b.transData)
    save(fig, "r6")


for f in (r1, r2, r3, r4, r5, r6):
    f(); print("рисунок", f.__name__)
