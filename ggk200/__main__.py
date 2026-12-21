"""Запуск: py -m ggk200 [--scan путь/к/листу.tif] [--stage ...]"""
import argparse
import os
import runpy

STAGES = ("digitize_faults", "prepare", "analysis", "figures", "schemes")

parser = argparse.ArgumentParser(prog="py -m ggk200")
parser.add_argument("--scan", help="привязанный GeoTIFF листа R-48-XI,XII")
parser.add_argument("--stage", nargs="+", choices=STAGES, help="этапы по порядку, по умолчанию все")
args = parser.parse_args()
if args.scan:
    os.environ["GGK200_SCAN"] = args.scan
for stage in args.stage or STAGES:
    print(f"== {stage}", flush=True)
    runpy.run_module(f"ggk200.{stage}", run_name="__main__")
