#!/usr/bin/env python3
"""Train the technical-analysis form models from results history, and report how they perform on unseen games.

    python train_form_model.py data/fd_2025-26_2026-27.csv --split 2026-07-01
    python train_form_model.py data/fd_2025-26_2026-27.csv -o form_model.json --goals-out form_model_goals.json

Two models: the FULL model (form, goals against, standings, head-to-head, shots, corners, fouls, cards, chances created) trains only on leagues that
publish match statistics; the GOALS-ONLY model (form, streaks, goals against, head-to-head from goals alone) trains on every game and is used for
leagues and national teams with no statistics. No odds are used anywhere.
"""
import argparse

import numpy as np
import pandas as pd

from scanner.features import GOALS_COLS, build_features
from scanner.formmodel import outcomes, train

STATS_NEEDED = ["HS", "HST", "HC", "HF", "HY"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv")
    ap.add_argument("--split")
    ap.add_argument("-o", "--out")
    ap.add_argument("--goals-out")
    args = ap.parse_args()
    games, F, _ = build_features(pd.read_csv(args.csv, parse_dates=["Date"]))
    has_stats = games[STATS_NEEDED].notna().all(axis=1).values
    Y = pd.DataFrame([outcomes(int(r.FTHG), int(r.FTAG)) for r in games.itertuples()]).astype(float)
    if args.split:
        sp = pd.Timestamp(args.split)
        before, after = (games.Date < sp).values, (games.Date >= sp).values
        full = train(games, F, before & has_stats, note=f"walk-forward: trained before {args.split}")
        goals = train(games, F, before, cols=GOALS_COLS, note="goals-only walk-forward")
        ll = lambda p, y: -np.mean(y * np.log(np.clip(p, 1e-4, 1 - 1e-4)) + (1 - y) * np.log(1 - np.clip(p, 1e-4, 1 - 1e-4)))
        for label, te, models in (("leagues WITH match statistics", after & has_stats, (("full model", full), ("goals-only model", goals))),
                                  ("leagues WITHOUT statistics (goals only, e.g. Argentina)", after & ~has_stats, (("goals-only model", goals),))):
            if te.sum() < 20:
                continue
            print(f"\n=== {label}: train {before.sum()} games before {args.split}, test {te.sum()} games ===")
            print(f"{'target':8}{'actual':>8}{'flat':>9}" + "".join(f"{n:>18}" for n, _ in models))
            preds = {n: pd.DataFrame([m.predict(F.iloc[i].to_dict()) for i in np.where(te)[0]]) for n, m in models}
            for k in ("1x", "12", "o15", "all3", "home", "u25", "all3c"):
                y = Y[k].values[te]
                base = Y[k].values[before].mean()
                print(f"{k:8}{y.mean():8.3f}{ll(np.full(len(y), base), y):9.4f}" + "".join(f"{ll(preds[n][k].values, y):18.4f}" for n, _ in models))
            for n, _ in models:
                for key, lab in (("all3", "1X+12+Over 1.5"), ("all3c", "1X+Under 2.5")):
                    y = Y[key].values[te]
                    cells = []
                    for lo in (0.20, 0.30, 0.40, 0.50):
                        s_ = preds[n][key].values > lo
                        cells.append(f"{lo:.0%}: {s_.sum()} games, {y[s_].mean():.1%}" if s_.sum() >= 5 else f"{lo:.0%}: -")
                    print(f"  {n} All3 {lab} - predicted above -> actual:  " + " | ".join(cells))
    if args.out:
        m = train(games, F, has_stats, note=f"full model: {int(has_stats.sum())} games with match statistics to {games.Date.max().date()}")
        m.save(args.out)
        print(f"saved {args.out}: {m.note}")
    if args.goals_out:
        m = train(games, F, None, cols=GOALS_COLS, note=f"goals-only model: {len(games)} games to {games.Date.max().date()}")
        m.save(args.goals_out)
        print(f"saved {args.goals_out}: {m.note}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
