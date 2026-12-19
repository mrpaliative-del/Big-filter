#!/usr/bin/env python3
"""Refresh the open-feed data (needs internet).

    python update_data.py                      # latest results -> data/fd_2025-26_2026-27.csv, fixtures odds -> data/fixtures_cache.csv
    python update_data.py --retrain            # also refit form_model.json on the updated history

Sources: football-data.co.uk (free for personal use; credit it). Run it after each matchday, or on a schedule.
"""
import argparse
import json
import os

import pandas as pd

from scanner.feeds import FIXTURES_URL, fetch_text, update_extra, update_history


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--history", default=os.getenv("HISTORY_PATHS", "data/fd_2025-26_2026-27.csv").split(",")[0])
    ap.add_argument("--fixtures-cache", default="data/fixtures_cache.csv")
    ap.add_argument("--retrain", action="store_true")
    ap.add_argument("--extra", action="store_true", help="also download 16 more countries (football-data new leagues) and all national-team results")
    ap.add_argument("--tennis", action="store_true", help="download tennis-data.co.uk ATP/WTA files (last 3 years) into data/tennis_results.csv")
    ap.add_argument("--basketball-csv", help="convert a results CSV (Date, League, Home, Away, HomePts, AwayPts[, OddsHome, OddsAway]) into data/basketball_results.csv")
    args = ap.parse_args()
    if args.tennis or args.basketball_csv:
        from datetime import date

        from scanner.twoway_data import basketball_games_from_csv, load_games, save_games, update_tennis
        if args.tennis:
            y = date.today().year
            res = update_tennis("data/tennis_results.csv", [y - 2, y - 1, y])
            print("tennis:", ", ".join(f"{k}: {'unavailable' if v < 0 else f'+{v}'}" for k, v in res.items()), "-> data/tennis_results.csv")
        if args.basketball_csv:
            g = basketball_games_from_csv(pd.read_csv(args.basketball_csv))
            save_games(g, "data/basketball_results.csv")
            print(f"basketball: {len(g)} games -> data/basketball_results.csv")
        print("next: python twoway_report.py data/<sport>_results.csv --sport <sport> -o twoway_<sport>.json")
        return 0
    added = update_history(args.history)
    print(f"history: {added} new games -> {args.history}")
    if args.extra:
        res = update_extra(args.history)
        print("extra leagues / national teams:", ", ".join(f"{k}: {'unavailable' if v < 0 else f'+{v}'}" for k, v in res.items()))
        added += sum(v for v in res.values() if v > 0)
    text = fetch_text(FIXTURES_URL)
    open(args.fixtures_cache, "w", encoding="utf-8").write(text)
    print(f"fixtures: saved {len(text.splitlines()) - 1} rows -> {args.fixtures_cache}")
    if args.retrain and added:
        from scanner.features import build_features
        from scanner.formmodel import train
        games, F, _ = build_features(pd.read_csv(args.history, parse_dates=["Date"]))
        model = train(games, F, note=f"trained on {len(games)} games to {games.Date.max().date()}")
        model.save("form_model.json")
        print("retrained form_model.json:", model.note, "(also re-run train_form_model.py --goals-out ... and train_draw_driver.py)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
