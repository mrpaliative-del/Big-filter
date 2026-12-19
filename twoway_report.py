#!/usr/bin/env python3
"""Train the tennis / basketball model and show what the 1.28 price band and the strict filter deliver on YOUR results history.

    python twoway_report.py data/tennis_results.csv --sport tennis --split 2025-01-01 [-o twoway_tennis.json]

The history is a GAME_COLS CSV (see scanner/twoway_data.py: convert tennis-data.co.uk files with  python update_data.py --tennis  or basketball with
basketball_games_from_csv). Walk-forward: the model is trained on games before --split and judged on games after, with each game seen only through earlier results.
"""
import argparse

import numpy as np
import pandas as pd

from scanner import twoway as T
from scanner.twoway_data import load_games


def ll(p, y):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv")
    ap.add_argument("--sport", choices=list(T.SPORTS), required=True)
    ap.add_argument("--split", help="walk-forward split date; default: the last 20% of games")
    ap.add_argument("--price", type=float, default=T.TARGET_PRICE)
    ap.add_argument("--tol", type=float, default=T.PRICE_TOL)
    ap.add_argument("-o", "--out")
    args = ap.parse_args()
    games = load_games(args.csv).sort_values("Date", kind="stable").reset_index(drop=True)
    games = games[games.Sport == args.sport] if "Sport" in games else games
    eng, ds = T.build_dataset(games, args.sport)
    split = pd.Timestamp(args.split) if args.split else ds["date"].iloc[int(len(ds) * 0.8)]
    tr, te = (ds["date"] < split).values, (ds["date"] >= split).values
    use = ds["has_odds"].values & (ds["n_a"] >= 5).values & (ds["n_b"] >= 5).values
    model = T.train_model(ds, tr & use, note=f"walk-forward before {split.date()}")
    print(f"{len(games)} {args.sport} games, {int(ds.has_odds.sum())} with prices; train {int((tr & use).sum())}, test {int((te & use).sum())} from {split.date()}")
    t = ds[te & use].copy()
    t["p"] = model.predict_frame(t)
    t["mk"] = 1 / (1 + np.exp(-t["mkt_logit"]))
    y = t["y"].values
    print(f"\nlog-loss on test: flat {ll(np.full(len(y), ds.y[tr & use].mean()), y):.4f} | market (margin removed) {ll(t.mk.values, y):.4f} | model {ll(t.p.values, y):.4f}")
    # probability of the favourite side, calibration in the 65-90% band
    fav_a = (t.oa <= t.ob).values
    pf = np.where(fav_a, t.p, 1 - t.p)
    yf = np.where(fav_a, y, 1 - y)
    print("\nfavourite probability band -> actual win rate (the model's calibration):")
    for lo, hi in ((0.5, 0.65), (0.65, 0.70), (0.70, 0.75), (0.75, 0.80), (0.80, 0.85), (0.85, 0.90), (0.90, 1.0)):
        m = (pf >= lo) & (pf < hi)
        if m.sum() >= 10:
            print(f"  {lo:.0%}-{hi:.0%}: {m.sum():5d} games, predicted {pf[m].mean():.3f}, actual {yf[m].mean():.3f}")
    price = np.where(fav_a, t.oa, t.ob)
    band = np.abs(price - args.price) <= args.tol + 1e-9
    roi = lambda m: float((np.where(yf[m] == 1, price[m] - 1, -1.0)).mean())
    print(f"\nfavourites priced {args.price - args.tol:.2f}-{args.price + args.tol:.2f}: {int(band.sum())} games; win rate {yf[band].mean():.3f} vs break-even {np.mean(1 / price[band]):.3f}; ROI {roi(band):+.3f}" if band.sum() else "\nno favourites in the price band")
    sel = band & (pf >= 1 / price + T.PROB_MARGIN)
    if sel.sum():
        print(f"  ... and the model says p >= break-even + {T.PROB_MARGIN:.0%}: {int(sel.sum())} games; win rate {yf[sel].mean():.3f} (model {pf[sel].mean():.3f}); ROI {roi(sel):+.3f}")
    # strict filter, game by game with only earlier results
    e2 = T.TwoWayEngine(args.sport)
    picks, per_filter = [], {}
    for g in games.itertuples():
        odds = (g.OddsA, g.OddsB)
        if g.Date >= split and not (pd.isna(odds[0]) or pd.isna(odds[1])):
            surface = g.Surface if isinstance(g.Surface, str) and g.Surface else None
            r = T.evaluate(e2, model, g.A, g.B, g.Date, odds, surface, int(g.HomeA), None, args.price, args.tol)
            if r.get("filters"):
                for f in r["filters"]:
                    per_filter.setdefault(f["label"], [0, 0])
                    per_filter[f["label"]][0] += 1
                    per_filter[f["label"]][1] += f["passed"]
            if r["pass"]:
                fav_won = (g.A_win == 1) == (r["side"] == "home")
                picks.append((g.Date, fav_won, min(odds)))
        surface = g.Surface if isinstance(g.Surface, str) and g.Surface else None
        e2.update(g.A, g.B, g.Date, g.A_win, g.MarginA, surface, int(g.HomeA), g.RankA, g.RankB, g.Comp)
    print("\nstrict filter (price band + all filters):")
    if per_filter:
        for k, (n, p) in per_filter.items():
            print(f"  {k:62} passed by {p / n:5.1%} of price-band games")
    if picks:
        d = pd.DataFrame(picks, columns=["date", "won", "price"])
        win = d.won.mean()
        days = d.groupby("date").size()
        print(f"  picks {len(d)} | win rate {win:.3f} | break-even {np.mean(1 / d.price):.3f} | ROI {np.where(d.won, d.price - 1, -1.0).mean():+.3f} | "
              f"days with a pick {len(days)}, most in a day {days.max()}")
    else:
        print("  no pick passed every filter on the test games")
    if args.out:
        T.train_model(ds, use, note=f"trained on {int(use.sum())} {args.sport} games to {ds['date'].max().date()}").save(args.out)
        print(f"\nsaved {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
