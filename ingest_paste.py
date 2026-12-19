#!/usr/bin/env python3
"""Turn pasted Flashscore pages into results history for tennis or basketball (finished games with their final score and closing prices).

    python ingest_paste.py --sport basketball --date 2026-12-19 page1.txt page2.txt

Appends to data/<sport>_results.csv (no duplicates). Every page you scan already contains the day's finished games, so this builds coverage of exactly the leagues
you use. Then train:  python twoway_report.py data/<sport>_results.csv --sport <sport> -o twoway_<sport>.json
"""
import argparse
from datetime import date as _date

from scanner.twoway_data import ingest_paste


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pages", nargs="+")
    ap.add_argument("--sport", choices=["tennis", "basketball"], required=True)
    ap.add_argument("--date", default=_date.today().isoformat(), help="the day the page shows (default: today)")
    ap.add_argument("--out")
    args = ap.parse_args()
    out = args.out or f"data/{args.sport}_results.csv"
    total = 0
    for page in args.pages:
        n = ingest_paste(out, open(page, encoding="utf-8").read(), args.sport, args.date)
        total += n
        print(f"{page}: +{n} finished games")
    print(f"{total} new games -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
