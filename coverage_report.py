#!/usr/bin/env python3
"""Which fixtures of a pasted Flashscore page the statistics cover, and which leagues the history holds.

    python coverage_report.py paste.txt
    python coverage_report.py --leagues            # only the table of leagues in the history

Uses form_model.json, form_model_goals.json and the history CSVs (HISTORY_PATHS, default data/fd_2025-26_2026-27.csv).
To cover more leagues run  python update_data.py --extra  (16 more countries + national teams) or add any results CSV to the history.
"""
import argparse
import json
import os
from collections import defaultdict

import pandas as pd

from scanner.feeds import NATIONAL_ALIASES
from scanner.formmodel import FormModel, FormPredictor, load_history
from scanner.leagues import LEAGUE_NAMES
from scanner.parser import parse_fixtures


def league_table(history: pd.DataFrame) -> str:
    g = history.copy()
    has = g[["HS", "HST", "HC", "HF", "HY"]].notna().all(axis=1) if "HST" in g else pd.Series(False, index=g.index)
    rows = []
    for div, d in g.groupby("Div"):
        teams = len(set(d.Home) | set(d.Away))
        rows.append((LEAGUE_NAMES.get(div, div), div, len(d), teams, d.Date.max().date(), has[d.index].mean()))
    out = [f"{'league':36}{'div':>5}{'games':>7}{'teams':>7}{'last game':>12}{'with shots/corners/cards':>26}"]
    out += [f"{n:36}{dv:>5}{ng:7d}{t:7d}{str(dt):>12}{sh:>25.0%}" for n, dv, ng, t, dt, sh in sorted(rows)]
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paste", nargs="?")
    ap.add_argument("--leagues", action="store_true")
    ap.add_argument("--history", default=os.getenv("HISTORY_PATHS", "data/fd_2025-26_2026-27.csv").split(",")[0])
    args = ap.parse_args()
    hist = pd.read_csv(args.history, parse_dates=["Date"])
    print(league_table(hist))
    if args.leagues or not args.paste:
        return 0
    aliases = dict(NATIONAL_ALIASES)
    if os.path.isfile("aliases.json"):
        aliases.update(json.load(open("aliases.json", encoding="utf-8")))
    fp = FormPredictor(FormModel.load("form_model.json"), load_history([args.history]), aliases, goals_model=FormModel.load("form_model_goals.json"))
    parsed = parse_fixtures(open(args.paste, encoding="utf-8").read())
    comp = defaultdict(lambda: {"covered": 0, "skipped": 0, "reasons": defaultdict(int)})
    for f in parsed["fixtures"]:
        reason = fp.skip_reason(f["home"], f["away"])
        c = comp[f["competition"]]
        if reason is None:
            c["covered"] += 1
        else:
            c["skipped"] += 1
            c["reasons"][reason] += 1
    tot = sum(c["covered"] + c["skipped"] for c in comp.values())
    cov = sum(c["covered"] for c in comp.values())
    print(f"\nCoverage of {args.paste}: {cov} of {tot} fixtures have statistics ({cov / tot:.0%})" if tot else "\nNo fixtures found in the paste.")
    print(f"{'competition':46}{'covered':>9}{'skipped':>9}  reason")
    for name, c in sorted(comp.items(), key=lambda kv: -kv[1]["skipped"]):
        why = max(c["reasons"], key=c["reasons"].get) if c["reasons"] else ""
        print(f"{name[:45]:46}{c['covered']:9d}{c['skipped']:9d}  {why}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
