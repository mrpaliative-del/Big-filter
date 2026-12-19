"""Results history for tennis and basketball in one schema (scanner.twoway.GAME_COLS).

Tennis: tennis-data.co.uk yearly files (ATP: .../{year}/{year}.xlsx, WTA: .../{year}w/{year}.xlsx) with results, rankings, surface and closing prices.
Basketball: any results CSV with Date, League, Home, Away, HomePts, AwayPts (and optionally OddsHome, OddsAway); no single free feed covers every league.
Nothing is estimated: a match missing a score or a winner is dropped.
"""
from __future__ import annotations

import io
import zlib

import numpy as np
import pandas as pd

from .tennis_format import clean_player, parse_tennis_header, valid_tennis_final
from .twoway import GAME_COLS

TENNIS_URLS = {"atp": "http://www.tennis-data.co.uk/{year}/{year}.xlsx", "wta": "http://www.tennis-data.co.uk/{year}w/{year}.xlsx"}


def _first_odds(df: pd.DataFrame, pairs):
    w = pd.Series(np.nan, index=df.index)
    l = pd.Series(np.nan, index=df.index)
    for cw, cl in pairs:
        if cw in df and cl in df:
            ww, ll = pd.to_numeric(df[cw], errors="coerce"), pd.to_numeric(df[cl], errors="coerce")
            ok = w.isna() & ww.notna() & ll.notna() & (ww > 1.0) & (ll > 1.0)
            w, l = w.where(~ok, ww), l.where(~ok, ll)
    return w, l


def tennis_games_from_tennis_data(df: pd.DataFrame) -> pd.DataFrame:
    """tennis-data.co.uk rows (Date, Tournament, Surface, Winner, Loser, WRank, LRank, Wsets, Lsets, Comment, AvgW/AvgL, PSW/PSL, B365W/B365L) -> GAME_COLS."""
    d = df.copy()
    if "Comment" in d:
        d = d[d["Comment"].astype(str).str.lower().str.startswith("completed")]
    d["Date"] = pd.to_datetime(d["Date"], errors="coerce", dayfirst=True)
    d = d.dropna(subset=["Date", "Winner", "Loser"])
    ow, ol = _first_odds(d, [("AvgW", "AvgL"), ("PSW", "PSL"), ("B365W", "B365L")])
    a_is_w = np.array([zlib.crc32(f"{t:%Y-%m-%d}|{w}|{l}".encode()) % 2 == 0 for t, w, l in zip(d["Date"], d["Winner"], d["Loser"])])
    num = lambda c: pd.to_numeric(d[c], errors="coerce") if c in d else pd.Series(np.nan, index=d.index)
    wsets, lsets = num("Wsets"), num("Lsets")
    margin_w = (wsets - lsets).fillna(1.0)                       # sets margin of the winner (1 when the score is missing)
    wr, lr = num("WRank"), num("LRank")
    out = pd.DataFrame({
        "Sport": "tennis", "Comp": d.get("Tournament", pd.Series("", index=d.index)).astype(str),
        "Date": d["Date"], "A": np.where(a_is_w, d["Winner"], d["Loser"]), "B": np.where(a_is_w, d["Loser"], d["Winner"]),
        "A_win": np.where(a_is_w, 1, 0), "MarginA": np.where(a_is_w, margin_w, -margin_w),
        "Surface": d.get("Surface", pd.Series("", index=d.index)).astype(str),
        "RankA": np.where(a_is_w, wr, lr), "RankB": np.where(a_is_w, lr, wr),
        "OddsA": np.where(a_is_w, ow, ol), "OddsB": np.where(a_is_w, ol, ow), "HomeA": 0})
    return out[GAME_COLS].reset_index(drop=True)


def basketball_games_from_csv(df: pd.DataFrame, league: str | None = None) -> pd.DataFrame:
    """Date, League, Home, Away, HomePts, AwayPts [, OddsHome, OddsAway] -> GAME_COLS (A = home team)."""
    d = df.copy()
    d["Date"] = pd.to_datetime(d["Date"], errors="coerce", dayfirst=True)
    hp, ap = pd.to_numeric(d["HomePts"], errors="coerce"), pd.to_numeric(d["AwayPts"], errors="coerce")
    d = d[d["Date"].notna() & hp.notna() & ap.notna() & (hp != ap)]
    hp, ap = hp[d.index], ap[d.index]
    odds = lambda c: pd.to_numeric(d[c], errors="coerce") if c in d else pd.Series(np.nan, index=d.index)
    out = pd.DataFrame({"Sport": "basketball", "Comp": d["League"].astype(str) if "League" in d else (league or ""), "Date": d["Date"], "A": d["Home"].astype(str).str.strip(),
                        "B": d["Away"].astype(str).str.strip(), "A_win": (hp > ap).astype(int), "MarginA": hp - ap, "Surface": "", "RankA": np.nan, "RankB": np.nan,
                        "OddsA": odds("OddsHome"), "OddsB": odds("OddsAway"), "HomeA": 1})
    return out[GAME_COLS].reset_index(drop=True)


def load_games(path) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["Date"])


def save_games(df: pd.DataFrame, path) -> None:
    df.to_csv(path, index=False, date_format="%Y-%m-%d")


def fetch_bytes(url: str, timeout: int = 60) -> bytes:
    import urllib.request
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (fixture-scanner)"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def update_tennis(path, years, tours=("atp", "wta"), fetch=fetch_bytes) -> dict:
    """Download tennis-data.co.uk yearly files, convert and merge them into ``path`` (a GAME_COLS CSV). Returns {tour-year: new games, -1 if unavailable}."""
    import os
    existing = load_games(path) if os.path.isfile(path) else pd.DataFrame(columns=GAME_COLS)
    added, frames = {}, []
    for tour in tours:
        for y in years:
            try:
                raw = pd.read_excel(io.BytesIO(fetch(TENNIS_URLS[tour].format(year=y))))
                g = tennis_games_from_tennis_data(raw)
                g["Sport"] = "tennis"
                frames.append(g.assign(_tour=tour))
                added[f"{tour}-{y}"] = len(g)
            except Exception:
                added[f"{tour}-{y}"] = -1
    if frames:
        new = pd.concat(frames, ignore_index=True).drop(columns="_tour")
        allg = pd.concat([existing, new], ignore_index=True)
        allg["Date"] = pd.to_datetime(allg["Date"])
        allg = allg.drop_duplicates(["Date", "A", "B"]).sort_values("Date", kind="stable")
        save_games(allg, path)
    return added


def games_from_paste(raw_text: str, sport: str, date) -> pd.DataFrame:
    """Finished games of a pasted Flashscore page (final score + closing prices) in the history schema. A = the first-listed side (the home team in basketball)."""
    from .parser import parse_fixtures
    rows = []
    for r in parse_fixtures(raw_text, two_way=True)["results"]:
        hs, as_ = r["home_score"], r["away_score"]
        if hs == as_:                                         # no draws in these sports: a level score is not a final result
            continue
        comp, surface, a, b = r["competition_label"], "", r["home"], r["away"]
        if sport == "tennis":                                 # singles on a tour, completed best-of-3 / best-of-5 only
            info = parse_tennis_header(comp)
            if not info["scannable"] or not valid_tennis_final(hs, as_):
                continue
            comp, surface, a, b = info["tournament"], info["surface"] or "", clean_player(a), clean_player(b)
        o = r["odds"]
        rows.append({"Sport": sport, "Comp": comp, "Date": pd.Timestamp(date), "A": a, "B": b, "A_win": int(hs > as_), "MarginA": hs - as_,
                     "Surface": surface, "RankA": np.nan, "RankB": np.nan, "OddsA": o[0] if o else np.nan, "OddsB": o[1] if o else np.nan, "HomeA": 1 if sport == "basketball" else 0})
    return pd.DataFrame(rows, columns=GAME_COLS)


def ingest_paste(path, raw_text: str, sport: str, date) -> int:
    """Append the finished games of a pasted page to the sport's history CSV (no duplicates). Returns the number of new games."""
    import os
    new = games_from_paste(raw_text, sport, date)
    if new.empty:
        return 0
    existing = load_games(path) if os.path.isfile(path) else pd.DataFrame(columns=GAME_COLS)
    allg = pd.concat([existing, new], ignore_index=True)
    allg["Date"] = pd.to_datetime(allg["Date"])
    before = len(existing)
    allg = allg.drop_duplicates(["Date", "A", "B"], keep="first").sort_values("Date", kind="stable")
    save_games(allg, path)
    return len(allg) - before
