#!/usr/bin/env python3
"""What the strict favourite filter (and the eight rules) deliver on real results, game by game with only past data.

    python strict_check.py data/fd_2025-26_2026-27.csv
"""
import argparse
from collections import defaultdict

import numpy as np
import pandas as pd

from scanner import favorites as FV
from scanner import rules as R
from scanner.features import FeatureEngine


class _FP:
    def __init__(self, eng):
        self.engine, self.div_latest = eng, {}

    def resolve(self, n):
        return n


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv")
    args = ap.parse_args()
    g = pd.read_csv(args.csv, parse_dates=["Date"]).sort_values("Date", kind="stable").reset_index(drop=True)
    g = g[g.Div.isin(FV.LEAGUE_NAMES) & (g.Div != "INT")].reset_index(drop=True)
    nteams = g.groupby(["Season", "Div"]).apply(lambda x: len(set(x.Home) | set(x.Away))).to_dict()
    eng = FeatureEngine(nteams)
    fp = _FP(eng)
    rec = []
    for r in g.itertuples():
        fp.div_latest[r.Div] = r.Season
        sf = FV.strict_filter(fp, r.Home, r.Away)
        side = sf["side"] if sf["pass"] else None
        r8 = R.evaluate(fp, r.Home, r.Away, favorite=side) if side else None
        rec.append((side, sf["result"] == "REJECT" and any("insufficient" in f or "UNVERIFIED" in f for f in sf["failed"]), bool(r8 and r8["all_pass"]), len(sf["failed"]), sf.get("failed", [])))
        x = lambda c: getattr(r, c, np.nan)
        eng.update(r.Home, r.Away, r.FTHG, r.FTAG, r.Season, r.Div, r.Date, r.HS, r.HST, r.AS, r.AST, x("HC"), x("AC"), x("HF"), x("AF"), x("HY"), x("AY"), x("HR"), x("AR"))
    side = np.array([x[0] for x in rec], dtype=object)
    unver = np.array([x[1] for x in rec])
    both = np.array([x[2] for x in rec])
    hw, aw = (g.FTHG > g.FTAG).values, (g.FTAG > g.FTHG).values
    o25 = ((g.FTHG + g.FTAG) >= 3).values
    n = len(g)
    print(f"{n} league games ({g.Div.nunique()} divisions); rejected as insufficient/unverified data: {unver.sum()} ({unver.mean():.1%})\n")
    print(f"{'filter':44}{'games':>7}{'share':>8}{'fav wins':>10}{'fav win+O2.5':>14}{'base win':>10}")
    for lab, m, fav in (("strict filter: home favourite", side == "home", hw), ("strict filter: away favourite", side == "away", aw)):
        if m.sum():
            print(f"{lab:44}{m.sum():7d}{m.mean():8.2%}{fav[m].mean():10.3f}{(fav & o25)[m].mean():14.3f}{fav.mean():10.3f}")
    ok = np.isin(side, ["home", "away"])
    fw = np.where(side == "home", hw, aw)
    if ok.sum():
        print(f"{'strict filter: either side':44}{ok.sum():7d}{ok.mean():8.2%}{fw[ok].mean():10.3f}{(fw & o25)[ok].mean():14.3f}")
    if both.sum():
        print(f"{'strict filter + the eight rules (mirrored)':44}{both.sum():7d}{both.mean():8.2%}{fw[both].mean():10.3f}{(fw & o25)[both].mean():14.3f}")
    gd = g.assign(sel=ok).groupby(g.Date.dt.date).sel.sum()
    print(f"\nstrict-filter picks per matchday: median {gd[gd > 0].median():.0f}, max {gd.max():.0f}; days with a pick {int((gd > 0).sum())} of {len(gd)}; days above the 3-selection cap {int((gd > 3).sum())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
