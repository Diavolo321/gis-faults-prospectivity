"""Схемы методов: рисунки 2–8 в статье. Поле на рисунке 2 модельное."""
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, FancyArrowPatch, Ellipse, Rectangle, Circle, FancyBboxPatch
from matplotlib.transforms import Affine2D
from matplotlib.colors import LinearSegmentedColormap

from ggk200 import RESULTS, figure_file

plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 8,
                     "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "xtick.labelsize": 7, "ytick.labelsize": 7})
TEAL, SLATE, RUST, GREY, FILL, INK = "#006b66", "#415a86", "#a93b18", "#5f6b73", "#e6eeee", "#1d1d1d"
LAY = ["base", "crust", "tect_nw", "tect_ne", "magm"]
LNAME = ["контакт", "коры", "разломы СЗ", "разломы СВ", "дайки"]
_R = np.load(RESULTS / "result.npz"); _A = np.load(RESULTS / "anabar_ggk.npz")
W = np.array(_R["w"], float)
W = W / W.sum()
SEQ = LinearSegmentedColormap.from_list("seq", ["#f7f7f2", "#c9dedb", "#5fa39b", TEAL, "#003b38"])
DIV = LinearSegmentedColormap.from_list("div", [SLATE, "#b9c3d6", "#f4f4f0", "#e2b4a3", RUST])


def save(fig, name):
    fig.savefig(figure_file(name), dpi=400, facecolor="white", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def head(ax, letter, title, x=0.0, y=1.02):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=9.5, fontweight="bold", va="bottom")
    ax.text(x + 0.07, y, title, transform=ax.transAxes, fontsize=8.5, fontweight="bold", va="bottom")


def arr(ax, a, b, c=INK, lw=0.8, ms=8, ls="-", cs="arc3"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=ms, lw=lw, color=c, linestyle=ls,
                                 shrinkA=0, shrinkB=0, connectionstyle=cs, zorder=6))


def grid():
    m = np.zeros(tuple(_R["shape"]), bool); m[_R["row"], _R["col"]] = True
    z = {k: _R["c"][:, j] for j, k in enumerate(LAY)}
    z["S"] = _R["score"]
    for j, k in enumerate(LAY):
        z["d_" + k] = _A["distances"][:, j]
    def full(v):
        a = np.full(m.shape, np.nan); a[m] = v; return a
    return z, m, full


def upward(F, h_cells):
    """Пересчёт вверх на h (в шагах сетки) с зеркальным продолжением."""
    F = F - np.nanmean(F)
    ny, nx = F.shape
    G = np.pad(F, ((ny // 2, ny // 2), (nx // 2, nx // 2)), mode="symmetric")
    ky = np.fft.fftfreq(G.shape[0]) * 2 * np.pi; kx = np.fft.fftfreq(G.shape[1]) * 2 * np.pi
    K = np.hypot(*np.meshgrid(kx, ky))
    R = np.real(np.fft.ifft2(np.fft.fft2(G) * np.exp(-h_cells * K)))
    return R[ny // 2: ny // 2 + ny, nx // 2: nx // 2 + nx]


# ---------------------------------------------------------------- 1. границы источников
def fig_bound():
    # модельное поле: намагниченные полосы СЗ простирания разной ширины и глубины плюс шум
    from scipy.ndimage import gaussian_filter, rotate
    rng = np.random.default_rng(4)
    base = np.zeros((160, 160))
    for c0, wd, amp in [(40, 6, 1.0), (62, 3, -0.7), (85, 10, 0.8), (112, 4, 1.2), (128, 8, -0.5)]:
        base[:, c0:c0 + wd] += amp
    base = rotate(base, -40, reshape=False, order=1, mode="nearest")[20:140, 20:140]
    F0 = gaussian_filter(base, 2.5) + gaussian_filter(rng.normal(0, 0.35, base.shape), 1.2)
    hs = [0, 4, 10]                       # 0, 2, 5 км при шаге 0,5 км
    fields = [upward(F0, h) for h in hs]
    row = 60
    fig = plt.figure(figsize=(6.4, 3.1))
    a = fig.add_axes([0.0, 0.05, 0.33, 0.83]); b = fig.add_axes([0.42, 0.05, 0.58, 0.83])
    v = np.nanpercentile(np.abs(fields[0]), 98)
    a.imshow(fields[1], origin="lower", cmap=DIV, vmin=-v * 0.8, vmax=v * 0.8)
    a.axhline(row, color=INK, lw=0.9); a.text(2, row + 3, "A", fontsize=8, fontweight="bold")
    a.text(F0.shape[1] - 8, row + 3, "B", fontsize=8, fontweight="bold")
    a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values(): s.set_color("#888")
    head(a, "а", "Модельное поле ΔT, h = 2 км")
    x = np.arange(F0.shape[1]) * 0.5
    off = 0
    cols = [SLATE, TEAL, RUST]
    for k, (h, Fh) in enumerate(zip(hs, fields)):
        p = Fh[row]; p = (p - p.mean()) / (np.ptp(p) + 1e-9)
        y = p * 1.6 - off
        b.plot(x, y, color=cols[k], lw=1.0)
        dx = np.gradient(Fh, axis=1)[row]; dz = None
        Hh = np.abs(dx)
        thr = np.percentile(Hh, 60)
        mx = [i for i in range(1, len(Hh) - 1) if Hh[i] > Hh[i - 1] and Hh[i] > Hh[i + 1] and Hh[i] >= thr]
        b.plot(x[mx], y[mx], "o", ms=3.2, mfc="white", mec=INK, mew=0.7, zorder=5)
        # нулевые линии угла наклона: смена знака вертикальной производной (|k|·F)
        ny, nx = Fh.shape
        G = Fh - Fh.mean(); K = np.hypot(*np.meshgrid(np.fft.fftfreq(nx) * 2 * np.pi, np.fft.fftfreq(ny) * 2 * np.pi))
        Dz = np.real(np.fft.ifft2(np.fft.fft2(G) * K))[row]
        zc = np.where(np.sign(Dz[:-1]) != np.sign(Dz[1:]))[0]
        for i in zc:
            b.plot([x[i], x[i]], [y[i] - 0.18, y[i] + 0.18], color=INK, lw=0.9)
        b.text(x[-1] + 1.5, y[-1], f"h = {[0, 2, 5][k]} км", fontsize=7.5, color=cols[k], va="center")
        off += 1.9
    b.set_xlim(0, x[-1] + 12); b.set_yticks([])
    b.spines[["left", "top", "right"]].set_visible(False)
    b.set_xlabel("расстояние вдоль A–B, км", fontsize=7.5)
    b.plot([], [], "o", ms=3.2, mfc="white", mec=INK, label="максимум $H$")
    b.plot([], [], "|", color=INK, ms=6, label="$\\theta$ = 0")
    b.legend(loc="upper right", bbox_to_anchor=(1.0, 1.06), frameon=False, fontsize=7, ncol=2, handletextpad=0.3)
    head(b, "б", "Профили после пересчёта вверх", y=1.08)
    save(fig, "s1")


# ---------------------------------------------------------------- 2. ориентированная густота
def fig_orient():
    rng = np.random.default_rng(7)
    fig = plt.figure(figsize=(6.4, 2.9))
    a = fig.add_axes([0.0, 0.02, 0.52, 0.88]); b = fig.add_axes([0.60, 0.08, 0.40, 0.78], projection="polar")
    a.set_aspect("equal"); a.set_xlim(-10, 10); a.set_ylim(-7, 7); a.axis("off")
    a0 = 135.0
    # азимут от севера по часовой: направление (sin α, cos α)
    def dvec(al): return np.sin(np.radians(al)), np.cos(np.radians(al))
    ex, ey = dvec(a0)
    ang_mpl = np.degrees(np.arctan2(ey, ex))
    for s, al in [(2, 0.10), (1, 0.18)]:
        a.add_patch(Ellipse((0, 0), 2 * s * 4.0, 2 * s * 1.0, angle=ang_mpl, fc=TEAL, alpha=al, ec="none"))
    a.add_patch(Ellipse((0, 0), 2 * 2 * 4.0, 2 * 2 * 1.0, angle=ang_mpl, fc="none", ec=TEAL, lw=0.6, ls=(0, (3, 2))))
    pts = []
    for _ in range(70):
        c = rng.uniform([-9.5, -6.5], [9.5, 6.5])
        if np.hypot(*c) < 1.4 or (c[0] < -6.5 and c[1] > 3.5):
            continue
        al = (a0 + rng.choice([0, 0, 0, 90, 45, -45, 20, -20, 70]) + rng.normal(0, 6)) % 180
        pts.append((c, al))
    for c, al in pts:
        wgt = np.cos(np.radians(al - a0)) ** 8
        ux, uy = dvec(al); L = 0.75
        u = np.array([(c[0] - 0) * ex + (c[1]) * ey, -(c[0]) * ey + c[1] * ex])
        kern = math.exp(-0.5 * ((u[0] / 4.0) ** 2 + (u[1] / 1.0) ** 2))
        col = RUST if wgt > 0.5 else "#9aa3aa"
        a.plot([c[0] - ux * L, c[0] + ux * L], [c[1] - uy * L, c[1] + uy * L], color=col,
               lw=0.6 + 2.0 * wgt * (0.3 + kern), solid_capstyle="round", zorder=3)
    a.plot(0, 0, "+", color=INK, ms=8, mew=1.2, zorder=5)
    a.text(0.6, 0.35, "$x$", fontsize=9)
    a.annotate("", xy=(-4.0 * ex * 2 * -1, 4.0 * ey * 2 * -1), xytext=(0, 0))
    arr(a, (-8.8, 4.4), (-8.8, 6.6), lw=0.7, ms=6); a.text(-8.4, 5.9, "N", fontsize=7.5)
    arr(a, (0, 0), (ex * 8.0, ey * 8.0), c=TEAL, lw=0.9)
    a.text(ex * 8.0 + 0.3, ey * 8.0 - 0.6, "$\\alpha_0$", fontsize=9, color=TEAL)
    a.text(-9.8, -6.9, "8 км вдоль, 2 км поперёк", fontsize=7, color=TEAL)
    head(a, "а", "Ядро вдоль простирания и точки границы $B$", y=1.0)
    th = np.radians(np.linspace(0, 360, 721)); r = np.cos(th - np.radians(a0)) ** 8
    b.set_theta_zero_location("N"); b.set_theta_direction(-1)
    b.fill(th, r, color=TEAL, alpha=0.25); b.plot(th, r, color=TEAL, lw=1.0)
    b.set_rticks([0.5, 1]); b.set_yticklabels(["", ""])
    b.set_rlabel_position(80)
    b.set_xticks(np.radians([0, 45, 90, 135, 180, 225, 270, 315]))
    b.set_xticklabels(["0°", "45°", "90°", "135°", "", "", "", ""], fontsize=7)
    b.plot([np.radians(a0)] * 2, [0, 1], color=TEAL, lw=0.8)
    b.plot([np.radians(90)], [1 / 16], "o", ms=3, color=RUST); b.text(np.radians(90), 0.32, "1/16", fontsize=7, color=RUST, ha="center", va="bottom")
    b.grid(lw=0.4, color="#ccc")
    b.text(np.radians(200), 1.45, "$\\cos^8(\\alpha-\\alpha_0)$", fontsize=8.5, ha="center")
    b.text(-0.18, 1.12, "б", transform=b.transAxes, fontsize=9.5, fontweight="bold")
    b.text(-0.08, 1.12, "Угловой множитель", transform=b.transAxes, fontsize=8.5, fontweight="bold")
    save(fig, "s2")


# ---------------------------------------------------------------- 3. AUC и циклические сдвиги
def fig_shift():
    z, m, full = grid()
    rank = full(z["S"]); zone = full((z["d_tect_ne"] <= 2000).astype(float))
    zone = np.nan_to_num(zone)
    rng = np.random.default_rng(3)
    fig = plt.figure(figsize=(6.4, 2.75))
    dy, dx = 30, 52
    for k, (img, ttl) in enumerate([(rank, "исходное положение"), (np.roll(rank, (dy, dx), axis=(0, 1)), "после сдвига")]):
        ax = fig.add_axes([0.0 + k * 0.255, 0.06, 0.225, 0.72])
        ax.imshow(img, origin="lower", cmap=SEQ, interpolation="nearest")
        ax.contour(zone, levels=[0.5], colors=RUST, linewidths=0.7)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values(): sp.set_color("#999"); sp.set_linewidth(0.5)
        ax.set_title(ttl, fontsize=7.5, pad=3)
        ny, nx = rank.shape
        ax.set_xlim(-0.5, nx - 0.5); ax.set_ylim(-0.5, ny - 0.5)
        if k == 1:
            ax.annotate("", xy=(dx, dy), xytext=(2, 2), arrowprops=dict(arrowstyle="-|>", lw=1.0, color=INK))
            ax.text(dx * 0.55 + 3, dy * 0.55 - 9, "≥ 10 км", fontsize=7, bbox=dict(fc="white", ec="none", pad=0.5, alpha=0.85))
    fig.text(0.0, 0.93, "а", fontsize=9.5, fontweight="bold")
    fig.text(0.035, 0.93, "Ранги сдвигаются, контур неподвижен", fontsize=8.5, fontweight="bold")
    b = fig.add_axes([0.62, 0.16, 0.37, 0.62])
    sims = np.clip(rng.normal(0.56, 0.065, 300), 0.33, 0.8)
    obs = 0.70
    b.hist(sims, bins=np.linspace(0.3, 0.82, 27), color="#b9c3d6", ec="white", lw=0.4)
    b.axvline(obs, color=RUST, lw=1.2); b.axvline(0.5, color=GREY, lw=0.6, ls=(0, (2, 2)))
    top = b.get_ylim()[1]
    b.text(obs - 0.01, top * 0.96, "исходная", fontsize=7, color=RUST, ha="right", va="top")
    b.text(0.5 - 0.008, top * 0.96, "0,5", fontsize=7, color=GREY, ha="right", va="top")
    b.set_xlabel("AUC после сдвига", fontsize=7.5); b.set_ylabel("число сдвигов", fontsize=7.5)
    b.set_xticks([]); b.set_yticks([])
    b.spines[["top", "right"]].set_visible(False)
    b.text(-0.1, 1.2, "б", transform=b.transAxes, fontsize=9.5, fontweight="bold")
    b.text(0.0, 1.2, "300 допустимых сдвигов", transform=b.transAxes, fontsize=8.5, fontweight="bold")
    save(fig, "s3")


# ---------------------------------------------------------------- 4. ранговая близость и балл
def fig_score():
    z, m, full = grid()
    from scipy.stats import rankdata
    dist = z["d_magm"] / 1000
    c = 1 - rankdata(dist) / len(dist)
    fig = plt.figure(figsize=(6.4, 3.3))
    a = fig.add_axes([0.06, 0.15, 0.30, 0.66])
    o = np.argsort(dist)
    a.step(dist[o], c[o], where="post", color=TEAL, lw=1.1)
    m0 = (dist == 0).sum(); N = len(dist)
    cm = 1 - (m0 + 1) / (2 * N)
    a.plot([0], [cm], "o", ms=4, color=RUST, zorder=5)
    a.annotate("$1-(m+1)/(2N)$", xy=(0, cm), xytext=(2.2, cm + 0.05), fontsize=7.5, color=RUST,
               arrowprops=dict(arrowstyle="-", lw=0.6, color=RUST))
    a.set_xlim(-0.3, np.percentile(dist, 99)); a.set_ylim(0, 1.05)
    a.set_xlabel("$d_j(x)$, км", fontsize=7.5); a.set_ylabel("$c_j(x)$", fontsize=8)
    a.spines[["top", "right"]].set_visible(False)
    a.set_yticks([0, 0.5, 1]); a.set_yticklabels(["0", "0,5", "1"])
    head(a, "а", "Расстояние и близость", x=-0.2, y=1.1)
    # пять слоёв, взвешенная сумма
    x0, y0, s = 0.43, 0.43, 0.085
    fig.text(x0 - 0.01, 0.92, "б", fontsize=9.5, fontweight="bold")
    fig.text(x0 + 0.03, 0.92, "Пять слоёв близости и балл $S(x)$", fontsize=8.5, fontweight="bold")
    for k, (lay, nm) in enumerate(zip(LAY, LNAME)):
        col, rr = (k % 3, 0) if k < 3 else (k - 3 + 0.5, 1)
        ax = fig.add_axes([x0 + col * (s + 0.045), 0.50 - rr * 0.38, s * 1.0, 0.30])
        ax.imshow(full(z[lay]), origin="lower", cmap=SEQ, vmin=0, vmax=1, interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values(): sp.set_color("#999"); sp.set_linewidth(0.5)
        ax.set_title(nm, fontsize=7, pad=2)
        ax.text(1.02, 0.5, f"×$w_{k + 1}$", transform=ax.transAxes, fontsize=7.2, va="center", ha="left", color=GREY)
    fig.text(x0 + 3 * (s + 0.045) - 0.005, 0.47, "Σ", fontsize=16, ha="center", va="center")
    arr_ax = fig.add_axes([0, 0, 1, 1], facecolor="none"); arr_ax.axis("off"); arr_ax.set_xlim(0, 1); arr_ax.set_ylim(0, 1)
    arr(arr_ax, (x0 + 3 * (s + 0.045) + 0.018, 0.47), (x0 + 3 * (s + 0.045) + 0.05, 0.47), lw=0.9)
    ax = fig.add_axes([x0 + 3 * (s + 0.045) + 0.055, 0.17, 0.17, 0.62])
    S = full(z["S"]); thr = np.nanpercentile(z["S"], 90)
    ax.imshow(S, origin="lower", cmap=DIV, interpolation="nearest")
    ax.contour(np.nan_to_num(S, nan=0) >= thr, levels=[0.5], colors=INK, linewidths=0.6)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_color("#999"); sp.set_linewidth(0.5)
    ax.set_title("$S(x)$, контур верхнего дециля", fontsize=7, pad=2)
    save(fig, "s4")


# ---------------------------------------------------------------- 5. четыре способа оценки весов
def fig_weights():
    from sklearn.feature_selection import mutual_info_regression
    from sklearn.mixture import GaussianMixture
    from sklearn.decomposition import PCA
    z, m, full = grid()
    X = np.column_stack([z[k] for k in LAY])
    rng = np.random.default_rng(0)
    fig = plt.figure(figsize=(6.4, 4.6))
    # а CRITIC
    a = fig.add_axes([0.02, 0.56, 0.30, 0.34])
    Cr = np.corrcoef(X.T)
    a.imshow(Cr, cmap=DIV, vmin=-1, vmax=1)
    sd = X.std(0)
    a.set_xticks(range(5)); a.set_xticklabels([str(i + 1) for i in range(5)], fontsize=6.5)
    a.set_yticks(range(5)); a.set_yticklabels([f"{n}  {i + 1}" for i, n in enumerate(LNAME)], fontsize=6.5)
    a.tick_params(length=0)
    ax2 = fig.add_axes([0.33, 0.56, 0.05, 0.34])
    ax2.barh(range(5), sd, color=TEAL, height=0.6); ax2.invert_yaxis(); ax2.axis("off")
    ax2.text(0.5, 1.02, "$\\sigma_j$", transform=ax2.transAxes, ha="center", fontsize=8)
    head(a, "а", "CRITIC: $\\sigma_j\\,\\Sigma(1-r)$", x=-0.35, y=1.04)
    # б взаимная информация: граф
    b = fig.add_axes([0.53, 0.53, 0.44, 0.40]); b.set_aspect("equal"); b.axis("off")
    idx = rng.choice(len(X), 3000, replace=False); Xs = X[idx]
    MI = np.zeros((5, 5))
    for i in range(5):
        mi = mutual_info_regression(Xs, Xs[:, i], n_neighbors=3, random_state=0)
        MI[i] = mi
    MI = (MI + MI.T) / 2; Rr = np.sqrt(1 - np.exp(-2 * np.clip(MI, 0, None)))
    np.fill_diagonal(Rr, 0)
    ang = np.radians(90 - np.arange(5) * 72); P = np.c_[np.cos(ang), np.sin(ang)]
    for i in range(5):
        for j in range(i + 1, 5):
            b.plot(*zip(P[i], P[j]), color=SLATE, lw=0.3 + 5 * Rr[i, j] ** 2, alpha=0.75, solid_capstyle="round")
    uniq = 1 - Rr.sum(1) / 4
    for i in range(5):
        b.add_patch(Circle(P[i], 0.08 + 0.16 * uniq[i], fc="white", ec=SLATE, lw=1.0, zorder=4))
        b.text(*(P[i] * np.array([1.62, 1.38])), LNAME[i], ha="center", va="center", fontsize=6.8)
    b.set_xlim(-1.7, 1.7); b.set_ylim(-1.5, 1.5)
    head(b, "б", "Взаимная информация", x=0.0, y=1.02)
    # в GMM + бустинг
    c = fig.add_axes([0.06, 0.06, 0.34, 0.36])
    Xt = (Xs - Xs.mean(0)) / Xs.std(0)
    g = GaussianMixture(5, random_state=0).fit(Xt); lab = g.predict(Xt)
    pca = PCA(2).fit(Xt); Y = pca.transform(Xt)
    pal = [TEAL, SLATE, RUST, "#c9a227", GREY]
    for k in range(5):
        c.scatter(*Y[lab == k].T, s=1.2, color=pal[k], alpha=0.6, lw=0)
        mu = pca.transform(g.means_[k][None])[0]
        cov = pca.components_ @ g.covariances_[k] @ pca.components_.T
        ev, evec = np.linalg.eigh(cov); angd = np.degrees(np.arctan2(evec[1, 1], evec[0, 1]))
        c.add_patch(Ellipse(mu, 2 * 2 * np.sqrt(ev[1]), 2 * 2 * np.sqrt(ev[0]), angle=angd, fc="none", ec=pal[k], lw=0.9))
    c.set_xticks([]); c.set_yticks([]); c.spines[["top", "right"]].set_visible(False)
    head(c, "в", "Смесь GMM, бустинг и перестановки", x=-0.1, y=1.04)
    # пиктограмма перестановки
    ic = fig.add_axes([0.41, 0.12, 0.08, 0.24]); ic.axis("off"); ic.set_xlim(0, 3); ic.set_ylim(0, 5)
    for i in range(5):
        for j in range(3):
            ic.add_patch(Rectangle((j, i), 0.9, 0.9, fc=(RUST if j == 1 else "#dfe3e8"), ec="white", lw=0.3))
    arr(ic, (1.45, 5.3), (1.45, -0.3), c=RUST, lw=0.7, ms=6, cs="arc3,rad=0.0")
    # г вариограмма
    d = fig.add_axes([0.62, 0.08, 0.35, 0.33])
    for k, col in [(0, TEAL), (4, RUST)]:
        A = full(z[LAY[k]]); var = np.nanvar(A)
        hs = np.arange(1, 81); gam = []
        for h in hs:
            dif = np.concatenate([(A[:, h:] - A[:, :-h]).ravel(), (A[h:, :] - A[:-h, :]).ravel()])
            gam.append(0.5 * np.nanmean(dif ** 2))
        gam = np.array(gam) / var
        d.plot(hs * 0.5, gam, color=col, lw=1.0)
        hit = np.argmax(gam >= 0.95) if (gam >= 0.95).any() else None
        if hit:
            d.plot([hs[hit] * 0.5] * 2, [0, gam[hit]], color=col, lw=0.6, ls=(0, (2, 2)))
            d.plot(hs[hit] * 0.5, gam[hit], "o", ms=3, color=col)
        d.text(hs[hit] * 0.5 + 1.0, 0.55 if k == 0 else 0.75, LNAME[k], color=col, fontsize=7, va="center")
    d.axhline(0.95, color=GREY, lw=0.6, ls=(0, (3, 2))); d.text(1, 0.99, "95 %", fontsize=6.8, color=GREY, va="bottom")
    d.set_xlim(0, 40); d.set_ylim(0, 1.3)
    d.set_xlabel("$h$, км", fontsize=7.5); d.set_ylabel("$\\gamma_j(h)$ / дисперсия", fontsize=7.5)
    d.set_yticks([]); d.spines[["top", "right"]].set_visible(False)
    head(d, "г", "Вариограмма и практический радиус", x=-0.12, y=1.06)
    save(fig, "s5")


# ---------------------------------------------------------------- 6. вклад, дефицит и допустимое изменение
def fig_explain():
    z, m, full = grid()
    fig = plt.figure(figsize=(6.4, 3.4))
    a = fig.add_axes([0.03, 0.62, 0.94, 0.24]); a.axis("off"); a.set_xlim(-0.02, 1.0); a.set_ylim(-0.6, 1.2)
    phi = np.array([0.10, 0.12, 0.17, 0.14, 0.12])
    cols = [SLATE, "#8aa0c6", TEAL, "#5fa39b", RUST]
    x = 0
    for k, p in enumerate(phi):
        a.add_patch(Rectangle((x, 0), p, 0.5, fc=cols[k], ec="white", lw=0.8))
        a.text(x + p / 2, 0.25, f"$\\varphi_{k + 1}$", ha="center", va="center", fontsize=7.5, color="white")
        x += p
    St = 0.70
    a.plot([St, St], [-0.25, 0.9], color=RUST, lw=1.4)
    a.text(St, 0.95, "$S^{*}$", color=RUST, fontsize=9, ha="center", va="bottom")
    a.text(x, 0.95, "$S(x)$", fontsize=9, ha="center", va="bottom")
    a.plot([x, x], [0.55, 0.9], color=INK, lw=0.6)
    a.annotate("", xy=(St, -0.15), xytext=(x, -0.15), arrowprops=dict(arrowstyle="<->", lw=0.8, color=INK))
    a.text((x + St) / 2, -0.32, "$S^{*}-S(x)$", ha="center", va="top", fontsize=8)
    a.plot([0, 0.98], [0, 0], color="#999", lw=0.5)
    a.text(-0.02, 1.25, "а", fontsize=9.5, fontweight="bold", va="bottom")
    a.text(0.03, 1.25, "Сумма вкладов и дефицит балла", fontsize=8.5, fontweight="bold", va="bottom")
    # б дискретная шкала близости (условные значения)
    b = fig.add_axes([0.05, 0.10, 0.52, 0.32])
    vals = np.array([0.47, 0.50, 0.52, 0.545, 0.57, 0.59, 0.615, 0.635, 0.83, 0.86, 0.885, 0.91, 0.93])
    b.plot([0, 1], [0, 0], color="#999", lw=0.6)
    b.plot(vals, np.zeros_like(vals), "|", color=GREY, ms=9, mew=0.6)
    cur = 0.59
    req = 0.72
    first = vals[np.searchsorted(vals, req)]
    b.plot(cur, 0, "o", color=SLATE, ms=5, zorder=5)
    b.plot(req, 0, "x", color=RUST, ms=6, mew=1.4, zorder=5)
    b.plot(first, 0, "o", color=TEAL, ms=5, zorder=5)
    b.plot(vals.max(), 0, "s", color=INK, ms=4, zorder=5)
    b.annotate("$c_j(x)$", xy=(cur, 0), xytext=(cur - 0.08, 0.55), fontsize=8, color=SLATE, arrowprops=dict(arrowstyle="-", lw=0.5, color=SLATE))
    b.annotate("$c_j(x)+\\Delta c_j(x)$", xy=(req, 0), xytext=(req - 0.12, -0.85), fontsize=8, color=RUST, arrowprops=dict(arrowstyle="-", lw=0.5, color=RUST))
    b.annotate("первое\nдопустимое", xy=(first, 0), xytext=(first - 0.04, 0.45), fontsize=7.2, color=TEAL, ha="right", arrowprops=dict(arrowstyle="-", lw=0.5, color=TEAL))
    b.annotate("max $C_j$", xy=(vals.max(), 0), xytext=(vals.max() - 0.02, -0.75), fontsize=7.5, ha="right", arrowprops=dict(arrowstyle="-", lw=0.5))
    b.set_xlim(0.45, 1.02); b.set_ylim(-1.1, 1.0); b.axis("off")
    b.text(0.45, 1.18, "б", fontsize=9.5, fontweight="bold", va="bottom", transform=b.transData)
    b.text(0.475, 1.18, "Наблюдаемые значения $C_j$ одного слоя", fontsize=8.5, fontweight="bold", va="bottom")
    # в две ячейки в одной зоне
    c = fig.add_axes([0.64, 0.06, 0.34, 0.40]); c.set_aspect("equal"); c.axis("off")
    for i in range(7):
        for j in range(5):
            c.add_patch(Rectangle((i, j), 1, 1, fc="white", ec="#c8c8c8", lw=0.4))
    p0, p1 = np.array([0.1, 0.4]), np.array([7.0, 3.6])
    hit = set()
    for t_ in np.linspace(0, 1, 400):
        q = p0 + t_ * (p1 - p0); hit.add((int(q[0]), int(q[1])))
    for (i, j) in hit:
        if 0 <= i < 7 and 0 <= j < 5:
            c.add_patch(Rectangle((i, j), 1, 1, fc=RUST, alpha=0.18, ec="none"))
    c.plot(*zip(p0, p1), color=RUST, lw=1.4)
    c.add_patch(Rectangle((2, 1), 1, 1, fc="none", ec=INK, lw=1.3)); c.text(2.5, 1.5, "$x$", ha="center", va="center", fontsize=8.5)
    c.add_patch(Rectangle((3, 1), 1, 1, fc="none", ec=INK, lw=1.3)); c.text(3.5, 1.5, "$y$", ha="center", va="center", fontsize=8.5)
    c.text(3.5, -0.55, "$w_j[c_j(x)-c_j(y)]=0$", ha="center", va="top", fontsize=8)
    c.set_xlim(-0.2, 7.2); c.set_ylim(-1.4, 5.2)
    c.text(-0.2, 5.6, "в", fontsize=9.5, fontweight="bold", va="bottom")
    c.text(0.5, 5.6, "Соседи у одного разлома", fontsize=8.5, fontweight="bold", va="bottom")
    save(fig, "s6")


# ---------------------------------------------------------------- 7. распределение Дирихле и частота отбора
def fig_dirichlet():
    z, m, full = grid()
    X = np.column_stack([z[k] for k in LAY])
    rng = np.random.default_rng(11)
    fig = plt.figure(figsize=(6.4, 3.0))
    a = fig.add_axes([0.0, 0.08, 0.30, 0.78])
    a.set_aspect("equal"); a.axis("off")
    V = np.array([[0, 0], [1, 0], [0.5, math.sqrt(3) / 2]])
    w3 = np.array([0.45, 0.30, 0.25])
    for k, (conc, col) in enumerate([(10, "#b9c3d6"), (30, SLATE), (100, RUST)]):
        s = rng.dirichlet(conc * w3, 400) @ V
        a.scatter(*s.T, s=1.4 if k < 2 else 1.0, color=col, lw=0, alpha=0.85, zorder=2 + k)
    a.add_patch(Polygon(V, closed=True, fc="none", ec=INK, lw=0.8))
    for t, p, ha in [("$w_1$", V[0] + [-0.03, -0.05], "right"), ("$w_2$", V[1] + [0.03, -0.05], "left"), ("$w_3$", V[2] + [0, 0.04], "center")]:
        a.text(*p, t, fontsize=8.5, ha=ha, va="center")
    for i, (lab, col) in enumerate([("10", "#8796b5"), ("30", SLATE), ("100", RUST)]):
        a.text(0.02, -0.14 - i * 0.09, "●", color=col, fontsize=7, va="center")
        a.text(0.07, -0.14 - i * 0.09, f"концентрация {lab}", fontsize=7, va="center")
    a.set_xlim(-0.1, 1.1); a.set_ylim(-0.45, 0.95)
    a.text(-0.08, 1.0, "а", fontsize=9.5, fontweight="bold"); a.text(0.0, 1.0, "Разброс весов", fontsize=8.5, fontweight="bold")
    # б стопка отборов D_k
    b = fig.add_axes([0.32, 0.0, 0.40, 0.95]); b.axis("off"); b.set_xlim(0, 10); b.set_ylim(0, 10)
    ca, sa = math.cos(math.radians(35)), math.sin(math.radians(35))
    for k in range(4):
        wk = rng.dirichlet(30 * W)
        S = X @ wk; D = full((S >= np.percentile(S, 90)).astype(float))
        img = np.where(np.isnan(D), 0.92, np.where(D > 0, 0.0, 0.82))
        x0, y0 = 1.0 + k * 0.25, 1.0 + k * 1.75
        w_, d_ = 5.6, 3.0
        P = lambda u, v: (x0 + u * w_ + v * d_ * ca, y0 + v * d_ * sa)
        b.add_patch(Polygon([P(0, 0), P(1, 0), P(1, 1), P(0, 1)], closed=True, fc="white", ec="none", zorder=k * 3))
        tr = Affine2D(np.array([[w_, d_ * ca, x0], [0, d_ * sa, y0], [0, 0, 1]])) + b.transData
        rgb = np.dstack([np.where(img == 0, 0.0, img), np.where(img == 0, 0.42, img), np.where(img == 0, 0.40, img)])
        b.imshow(rgb, origin="lower", extent=(0, 1, 0, 1), transform=tr, interpolation="nearest", zorder=k * 3 + 1)
        b.add_patch(Polygon([P(0, 0), P(1, 0), P(1, 1), P(0, 1)], closed=True, fc="none", ec="#666", lw=0.6, zorder=k * 3 + 2))
        b.text(*P(1.02, 0.3), f"$D_{{{['1', '2', '3', 'K'][k]}}}$", fontsize=8.5, zorder=20)
    b.text(0.2, 9.75, "б", fontsize=9.5, fontweight="bold"); b.text(0.75, 9.75, "Верхний дециль при $\\mathbf{w}_k$", fontsize=8.5, fontweight="bold")
    # в частота
    c = fig.add_axes([0.75, 0.10, 0.25, 0.70])
    pi = full(_R["freq"])
    c.imshow(pi, origin="lower", cmap=SEQ, vmin=0, vmax=1, interpolation="nearest")
    c.contour(np.nan_to_num(pi), levels=[0.9], colors=RUST, linewidths=0.8)
    c.set_xticks([]); c.set_yticks([])
    for sp in c.spines.values(): sp.set_color("#999"); sp.set_linewidth(0.5)
    c.text(0.0, 1.1, "в", transform=c.transAxes, fontsize=9.5, fontweight="bold")
    c.text(0.14, 1.1, "$\\pi(x)$ и контур 0,90", transform=c.transAxes, fontsize=8.5, fontweight="bold")
    fa = fig.add_axes([0, 0, 1, 1], facecolor="none"); fa.axis("off"); fa.set_xlim(0, 1); fa.set_ylim(0, 1)
    arr(fa, (0.69, 0.45), (0.745, 0.45), lw=0.9)
    save(fig, "s7")


# ---------------------------------------------------------------- 8. проверка по записям о золоте
FIGS = {"s1": fig_bound, "s2": fig_orient, "s3": fig_shift, "s4": fig_score, "s5": fig_weights,
        "s6": fig_explain, "s7": fig_dirichlet}
for n, draw in FIGS.items():
    draw(); print("рисунок", n)
