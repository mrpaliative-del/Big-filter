#!/usr/bin/env python3
"""Build sample result pages from REAL matches of one day, using only results from before that day.

    python make_sample.py --date 2026-10-31

Writes examples/sample_strict_filter.html (compact list, strict favourite filter only), examples/sample_strict_filter_detail.html (the same with the full analysis)
and examples/sample_both_filters.html (strict filter AND the eight rules).
Models are retrained on games before the date; fixtures and prices are the day's real matches (retrospective, so the pages can be compared with the results).
"""
import argparse
import os
import tempfile

import pandas as pd

import ui
from scanner.combined import run_both
from scanner.drawmodel import DRIVER_GOALS_COLS, DrawScanner, train_driver
from scanner.features import GOALS_COLS, build_features
from scanner.formmodel import FormPredictor, load_history, train

NAMES = {"E0": "ENGLAND: Premier League", "E1": "ENGLAND: Championship", "E2": "ENGLAND: League One", "E3": "ENGLAND: League Two", "EC": "ENGLAND: National League",
         "SC0": "SCOTLAND: Premiership", "SC1": "SCOTLAND: Championship", "SC2": "SCOTLAND: League One", "SC3": "SCOTLAND: League Two", "D1": "GERMANY: Bundesliga",
         "D2": "GERMANY: 2. Bundesliga", "I1": "ITALY: Serie A", "I2": "ITALY: Serie B", "SP1": "SPAIN: LaLiga", "SP2": "SPAIN: LaLiga2", "F1": "FRANCE: Ligue 1",
         "F2": "FRANCE: Ligue 2", "N1": "NETHERLANDS: Eredivisie", "B1": "BELGIUM: Jupiler Pro League", "P1": "PORTUGAL: Liga Portugal", "T1": "TURKEY: Super Lig",
         "G1": "GREECE: Super League"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", default="2026-10-31")
    ap.add_argument("--history", default="data/fd_2025-26_2026-27.csv")
    ap.add_argument("--out", default="examples")
    args = ap.parse_args()
    full = pd.read_csv(args.history, parse_dates=["Date"])
    day = pd.Timestamp(args.date)
    hist = full[full.Date < day].copy()
    tmp = os.path.join(tempfile.mkdtemp(), "h.csv")
    hist.to_csv(tmp, index=False, date_format="%Y-%m-%d")
    g, F, _ = build_features(hist.reset_index(drop=True))
    stats = g[["HS", "HST", "HC", "HF", "HY"]].notna().all(axis=1).values
    odds = g[["AvgH", "AvgD", "AvgA"]].notna().all(axis=1).values
    fm, gm = train(g, F, stats), train(g, F, None, cols=GOALS_COLS)
    go, Fo = g[odds].reset_index(drop=True), F[odds].reset_index(drop=True)
    dm = train_driver(go, Fo, stats[odds])
    dg = train_driver(go, Fo, None, cols=DRIVER_GOALS_COLS)
    fp = FormPredictor(fm, load_history([tmp]), goals_model=gm)
    draw = DrawScanner(dm, fp, None, driver_goals=dg)
    games = full[(full.Date == day) & full.Div.isin(NAMES)].dropna(subset=["AvgH", "AvgD", "AvgA"])
    times = ["12:30", "13:00", "14:00", "15:00", "15:00", "15:30", "16:00", "17:30", "18:00", "19:45", "20:00", "20:45"]
    lines, i = [], 0
    for div, gr in games.groupby("Div"):
        lines.append(NAMES[div])
        for r in gr.itertuples():
            lines.append(f"{times[i % len(times)]}{r.Home} - {r.Away}  -  [ {r.AvgH:.2f} | {r.AvgD:.2f} | {r.AvgA:.2f} ]")
            i += 1
    paste = "\n".join(lines)
    os.makedirs(args.out, exist_ok=True)
    note = (f"SAMPLE PAGE: the real matches of {args.date} with their real average prices, analysed only with results from before that day (retrospective). "
            "Compare with the actual results before trusting anything.")
    for gate, name in (("auto", "sample_auto.html"), ("strict", "sample_strict_filter.html"), ("both", "sample_both_filters.html")):
        r = run_both(paste, form=fp, draw=draw, gate=gate)
        r["warnings"].insert(0, note)
        open(os.path.join(args.out, name), "w", encoding="utf-8").write(ui.render_results(r, 0.2, 0.2))
        if gate == "auto":
            open(os.path.join(args.out, "sample_auto_detail.html"), "w", encoding="utf-8").write(ui.render_results(r, 0.2, 0.2, display="detail"))
        res = {(x.Home, x.Away): (int(x.FTHG), int(x.FTAG)) for x in games.itertuples()}
        sel = []
        for m in r["ranked_fixtures"]:
            sc = res.get((m["home"], m["away"]))
            won = None if sc is None else ((sc[0] > sc[1]) if m["selection"]["side"] == "home" else (sc[1] > sc[0]))
            sel.append((m["match"], m["selection"]["market"], round(m["selection"]["confidence"] * 100), f"tier {m['gate']['tier']}", "WON" if won else "lost" if won is not None else "?", sc))
        print(f"{name}: {r['summary']['total_fixtures']} fixtures | strict passes {r['gate_stats']['strict_pass']} | eight-rule passes {r['gate_stats']['rules_pass']} | selected {sel} | no bet day: {r['no_bet_day']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
