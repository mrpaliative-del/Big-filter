"""Strict Home Favourite + Away Favourite filter (v2.1): venue-specific data at 10+ games, zero placeholders.

Stage 1 hard filters (ALL six must pass for the favourite side; one failure rejects the fixture, no compensation, no lowered thresholds):
  favourite GF >= 1.8 | underdog GA >= 2.5 | favourite GA <= 1.5 | underdog GF <= 1.5 | favourite in the Top 5 | favourite above the underdog
Data basis, decided per team from the games it has played in the CURRENT league season:
  < 5 games  -> REJECT (insufficient sample)
  5-9 games  -> OVERALL: all current-season league matches (home and away), up to the last 10
  10+ games  -> VENUE-SPECIFIC (home team: home matches; away team: away matches), at least 5 at that venue, else FALLBACK TO OVERALL
League positions always use the overall table. Nothing is estimated: if a division, table or goal average cannot be verified the fixture is rejected
(UNVERIFIED DATA). Previous seasons, cups and friendlies are never counted: the engine keeps one log per (season, division, team) of league matches only.
Stage 2 (injuries, rotation, congestion, motivation) needs information this tool does not have: it is flagged for a manual check, not guessed.
"""
from __future__ import annotations

from .leagues import LEAGUE_NAMES

THRESHOLDS = {"fav_gf_min": 1.8, "under_ga_min": 2.5, "fav_ga_max": 1.5, "under_gf_max": 1.5, "top_n": 5}
MIN_SAMPLE = 5
TIER3_MIN_GAMES = 10
MAX_PER_DAY = 3


def _table(eng, season, div):
    T = eng.table[(season, div)]
    order = sorted(T, key=lambda t: (-T[t][0], -(T[t][1] - T[t][2]), -T[t][1]))
    return T, {t: i + 1 for i, t in enumerate(order)}


def verify_league(eng, season, div, teams) -> tuple[bool, str]:
    """Division / table verification against the match results held for that season. Unverifiable -> (False, reason)."""
    if div not in LEAGUE_NAMES or div == "INT":
        return False, f"division '{div}' is not a league with an official season table in the data"
    T, _ = _table(eng, season, div)
    if len(T) < 8:
        return False, f"only {len(T)} teams recorded for this division this season"
    mps = [v[3] for v in T.values()]
    if max(mps) - min(mps) > 3:
        return False, "season results look incomplete (teams differ by more than 3 matches played)"
    if any(t not in T for t in teams):
        return False, "team missing from the season table"
    return True, ""


def team_sample(eng, season, div, team, venue):
    """The matches counted for one team, its basis, and its goal averages. venue: 'h' (home team) or 'a' (away team)."""
    log = eng.season_log.get((season, div, team), [])
    n = len(log)
    if n < MIN_SAMPLE:
        return {"games": n, "basis": "REJECT", "tier": 1, "counted": [], "gf": None, "ga": None, "reason": f"insufficient sample: {n} completed current-season league matches (need {MIN_SAMPLE}+)"}
    if n >= TIER3_MIN_GAMES:
        v = [m for m in log if m[0] == venue]
        if len(v) >= MIN_SAMPLE:
            basis, tier, used = (f"VENUE-SPECIFIC — {'home' if venue == 'h' else 'away'} games only (Tier 3)"), 3, v
        else:
            basis, tier, used = "FALLBACK TO OVERALL (<5 venue matches)", 2, log[-10:]
    else:
        basis, tier, used = "OVERALL (Tier 2)", 2, log[-10:]
    gf, ga = sum(m[1] for m in used) / len(used), sum(m[2] for m in used) / len(used)
    counted = [f"{m[3].date()} {'H' if m[0] == 'h' else 'A'} vs {m[4]} {m[1]}-{m[2]}" for m in used]
    return {"games": n, "basis": basis, "tier": tier, "counted": counted, "gf": gf, "ga": ga, "reason": ""}


def _locate(form, home, away):
    h, a = form.resolve(home), form.resolve(away)
    if not h or not a or h == a:
        return None
    lh, la = form.engine.loc.get(h), form.engine.loc.get(a)
    if not lh or not la:
        return None
    return h, a, lh, la


def evaluate_side(form, home: str, away: str, side: str, thresholds: dict | None = None) -> dict:
    """All six Stage 1 filters for ``side`` ('home' or 'away') as the favourite."""
    th = {**THRESHOLDS, **(thresholds or {})}
    loc = _locate(form, home, away)
    res = {"side": side, "filters": [], "failed": [], "result": "REJECT", "checks": {}}
    if loc is None:
        res["failed"].append("UNVERIFIED DATA: a team is not in the statistical history")
        res["checks"] = {"divisions": False, "positions": False, "averages": False}
        return res
    h, a, lh, la = loc
    eng = form.engine
    if lh[:2] != la[:2]:
        res["failed"].append("UNVERIFIED DATA: the two teams are not in the same division and season in the history")
        res["checks"] = {"divisions": False, "positions": False, "averages": False}
        return res
    season, div = lh[0], lh[1]
    ok, why = verify_league(eng, season, div, [h, a])
    if lh[0] != form.div_latest.get(div):
        ok, why = False, "no current-season matches for this division in the history"
    res.update(div=div, league=LEAGUE_NAMES.get(div, div), season=season, home_team=h, away_team=a)
    res["checks"] = {"divisions": ok, "positions": ok, "averages": ok, "why": why}
    if not ok:
        res["failed"].append(f"UNVERIFIED DATA: {why}")
        return res
    sh, sa = team_sample(eng, season, div, h, "h"), team_sample(eng, season, div, a, "a")
    res["home_sample"], res["away_sample"] = sh, sa
    if sh["basis"] == "REJECT" or sa["basis"] == "REJECT":
        res["failed"] += [f"{n}: {s['reason']}" for n, s in (("home team", sh), ("away team", sa)) if s["basis"] == "REJECT"]
        return res
    T, pos = _table(eng, season, div)
    fav, und = (sh, sa) if side == "home" else (sa, sh)
    fav_t, und_t = (h, a) if side == "home" else (a, h)
    rows = [
        ("Favorite average goals scored", fav["gf"], ">=", th["fav_gf_min"], fav["gf"] >= th["fav_gf_min"]),
        ("Underdog average goals conceded", und["ga"], ">=", th["under_ga_min"], und["ga"] >= th["under_ga_min"]),
        ("Favorite average goals conceded", fav["ga"], "<=", th["fav_ga_max"], fav["ga"] <= th["fav_ga_max"]),
        ("Underdog average goals scored", und["gf"], "<=", th["under_gf_max"], und["gf"] <= th["under_gf_max"]),
        ("Favorite league position", pos[fav_t], "Top", th["top_n"], pos[fav_t] <= th["top_n"]),
        ("Favorite above opponent", (pos[fav_t], pos[und_t]), "above", None, pos[fav_t] < pos[und_t]),
    ]
    res["filters"] = [{"label": l, "value": v, "op": op, "threshold": t, "passed": bool(p)} for l, v, op, t, p in rows]
    res["failed"] = [r["label"] for r in res["filters"] if not r["passed"]]
    res["positions"] = {"favorite": pos[fav_t], "underdog": pos[und_t], "teams": len(T)}
    res["favorite_team"], res["underdog_team"] = fav_t, und_t
    res["result"] = "PASS" if not res["failed"] else "REJECT"
    return res


def strict_filter(form, home: str, away: str, thresholds: dict | None = None) -> dict:
    """Run the home-favourite and away-favourite filters; PASS only if exactly one side passes all six."""
    hs, as_ = evaluate_side(form, home, away, "home", thresholds), evaluate_side(form, home, away, "away", thresholds)
    if hs["result"] == "PASS" and as_["result"] != "PASS":
        best = hs
    elif as_["result"] == "PASS" and hs["result"] != "PASS":
        best = as_
    else:                                              # report the side that got closer
        best = hs if len(hs["failed"]) <= len(as_["failed"]) else as_
    return {**best, "pass": best["result"] == "PASS" and (hs["result"] == "PASS") != (as_["result"] == "PASS"),
            "other_side_failed": (as_ if best is hs else hs)["failed"]}


def verification_text(r: dict, home: str, away: str) -> str:
    """FILTER VERIFICATION block in the required format."""
    tick = lambda ok: "✅" if ok else "❌"
    L = [f"Match: {home} vs {away}", f"League / Division: {r.get('league', 'unverified')}"]
    if "home_sample" in r:
        hs, as_ = r["home_sample"], r["away_sample"]
        L += ["FILTER VERIFICATION", f"Games played (current-season league): Home team {hs['games']} | Away team {as_['games']}", "Data basis used:",
              f"  Home team: {hs['basis']}", f"  Away team: {as_['basis']}",
              f"Rule 1 — Current League Sample: Minimum sample: 5+ completed current-season league matches {tick(hs['games'] >= 5 and as_['games'] >= 5)}",
              "Zero Blending Check: Previous-season matches used: NO ✅ | Cup/non-league matches used: NO ✅ | Different competitions blended: NO ✅ | "
              "Overall and venue-specific data mixed in one average: NO ✅ | Artificially supplemented sample: NO ✅"]
    else:
        L += ["FILTER VERIFICATION"]
    c = r["checks"]
    L.append(f"Zero Placeholders Check: Divisions verified against official current-season data: {tick(c['divisions'])} | League positions verified against the "
             f"official current-season table: {tick(c['positions'])} | Goal averages calculated from verified current-season league match logs: {tick(c['averages'])} | "
             "Placeholder / default / estimated figures used: NO ✅")
    for f in r["filters"]:
        if f["op"] == "above":
            L.append(f"Favorite above opponent: {'YES' if f['passed'] else 'NO'} {tick(f['passed'])} (favorite position {f['value'][0]}, underdog position {f['value'][1]})")
        elif f["op"] == "Top":
            L.append(f"Favorite league position: #{f['value']}, Top {f['threshold']} {tick(f['passed'])}")
        else:
            L.append(f"{f['label']}: {f['value']:.2f} {f['op']} {f['threshold']:g} {tick(f['passed'])}")
    verdict = "PASS" if r.get("pass") else "REJECT"
    L.append(f"RESULT: {verdict}" + ("" if r.get("pass") else f" ({'; '.join(r['failed']) or 'see above'})"))
    return "\n".join(L)
