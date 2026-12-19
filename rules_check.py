#!/usr/bin/env python3
"""How the eight design-command rules perform on real results (and how they sit against the price floor).

    python rules_check.py data/fd_2025-26_2026-27.csv [--any-venue]
"""
import argparse

import numpy as np
import pandas as pd

from scanner import rules as R
from scanner.features import FeatureEngine
from scanner.model import evaluate_profile, lambdas_from_1x2


class _FP:
    def __init__(self, eng):
        self.engine = eng

    def resolve(self, n):
        return n


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv")
    ap.add_argument("--any-venue", action="store_true", help="read 'last 5' as each team's last 5 matches anywhere")
    ap.add_argument("--floor", type=float, default=1.25)
    args = ap.parse_args()
    g = pd.read_csv(args.csv, parse_dates=["Date"]).sort_values("Date", kind="stable").reset_index(drop=True)
    nteams = g.groupby(["Season", "Div"]).apply(lambda x: len(set(x.Home) | set(x.Away))).to_dict()
    eng = FeatureEngine(nteams)
    fp = _FP(eng)
    out = []
    for r in g.itertuples():
        ev = R.evaluate(fp, r.Home, r.Away, venue_specific=not args.any_venue)
        out.append(None if ev is None else ev)
        x = lambda c: getattr(r, c, np.nan)
        eng.update(r.Home, r.Away, r.FTHG, r.FTAG, r.Season, r.Div, r.Date, r.HS, r.HST, r.AS, r.AST, x("HC"), x("AC"), x("HF"), x("AF"), x("HY"), x("AY"), x("HR"), x("AR"))
    ok = np.array([o is not None for o in out])
    core = np.array([bool(o and o["core_pass"]) for o in out])
    allp = np.array([bool(o and o["all_pass"]) for o in out])
    cnt = np.array([o["core_passed"] if o else -1 for o in out])
    hw = (g.FTHG > g.FTAG).values
    all3 = hw & ((g.FTHG + g.FTAG) >= 2).values
    one_x, u25 = (g.FTHG >= g.FTAG).values, ((g.FTHG + g.FTAG) <= 2).values
    print(f"{'any venue' if args.any_venue else 'venue-specific'}: {ok.sum()} games with a full 5-match window; base: home win {hw[ok].mean():.3f}, home win AND over 1.5 {all3[ok].mean():.3f}, 1X {one_x[ok].mean():.3f}")
    print(f"{'rules passed':38}{'games':>7}{'share':>8}{'home win':>10}{'HW & O1.5':>11}{'1X':>7}{'U2.5':>7}")
    for lab, m in (("all 6 core rules", core), ("all rules (shot rules where evaluable)", allp), ("5 of 6 core rules", cnt >= 5), ("4+ of 6 core rules", cnt >= 4)):
        if m.sum() >= 5:
            print(f"{lab:38}{m.sum():7d}{m.mean():8.2%}{hw[m].mean():10.3f}{all3[m].mean():11.3f}{one_x[m].mean():7.3f}{u25[m].mean():7.3f}")
    # prices of the games that pass all six core rules (needs odds)
    idx = [i for i in np.where(core)[0] if not np.isnan(g.AvgH[i])]
    rows = []
    for i in idx:
        lam = lambdas_from_1x2((g.AvgH[i], g.AvgD[i], g.AvgA[i]))
        for prof in ("regular", "classic"):
            legs = evaluate_profile(*lam, prof)["legs"]
            est = {k: max((1 / v) / 1.06, 1.01) for k, v in legs.items()}
            est["1x"] = 1 / (1 / g.AvgH[i] + 1 / g.AvgD[i])
            if "12" in est:
                est["12"] = 1 / (1 / g.AvgH[i] + 1 / g.AvgA[i])
            rows.append((prof, i, all(v >= args.floor for v in est.values()), est))
    n = len(idx)
    if n:
        print(f"\nOf the {n} core-pass games with odds, how many have EVERY leg priced >= {args.floor:.2f}:")
        for prof, name in (("regular", "Scanner 2 (1X, 12, Over 1.5)"), ("classic", "Scanner 1 (1X, Home +1.5, Under 2.5)")):
            k = sum(1 for p, _, okp, _ in rows if p == prof and okp)
            med = {key: np.median([e[key] for p, _, _, e in rows if p == prof]) for key in rows[0][3] if rows and key in [x for p, _, _, e in rows if p == prof for x in e]}
            print(f"  {name}: {k} of {n}; median leg prices " + ", ".join(f"{a} {b:.2f}" for a, b in med.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
