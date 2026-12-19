"""Командный запуск § 4.2."""

import argparse
import sys
from pathlib import Path

from .experiment import run


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"), help="Подготовленные входные NPZ")
    parser.add_argument("--out", type=Path, default=Path("out"), help="Каталог таблиц и рисунков")
    parser.add_argument("--stage", choices=("all", "zones", "prospectivity"), default="all")
    args = parser.parse_args()
    run(args.data, args.out, args.stage)


if __name__ == "__main__":
    main()
