"""Анабар по листу R-48-XI,XII Государственной геологической карты масштаба 1 : 200 000.

Оцифровка слоёв со скана листа, расчёт весов, разложение балла, проверка устойчивости
отбора и рисунки к статье. Функции оценки берутся из пакета gis_report.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
INPUTS = ROOT / "inputs"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
WORK = ROOT / "work"
SCAN_NAME = "r-48-xixiigeologicheskayakarta.tif"
STEP = 500.0
LAYERS = ("base", "crust", "tect_nw", "tect_ne", "magm")

# номера рисунков в статье
FIGURE_NUMBER = {"r1": 1, "s1": 2, "s2": 3, "s3": 4, "s4": 5, "s5": 6, "s6": 7, "s7": 8,
                 "r2": 9, "r3": 10, "r6": 11, "r4": 12, "r5": 13}


def scan_path():
    path = Path(os.environ.get("GGK200_SCAN", INPUTS / SCAN_NAME))
    if not path.exists():
        raise SystemExit(f"Нет скана листа {path}. Скачайте привязанный GeoTIFF листа R-48-XI,XII "
                         "с geokniga.org и укажите путь через --scan.")
    return path


def figure_file(name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    return FIGURES / f"fig{FIGURE_NUMBER[name]:02d}.png"
