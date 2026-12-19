"""The three scanners on one paste, side by side, listed by kickoff time.

CLASSIC  : 1X, Home +1.5, Under 2.5 (the first scanner, unchanged rules: calibrated legs, every leg at the common line).
REGULAR  : 1X, 12, Over 1.5 (regular bookmaker markets): All3 line first, then every leg priced >= 1.30.
DRAW     : the draw predictor (Dixon-Coles + calibrated booster blend) for Serie B, Ligue 2, Segunda and the Championship:
           a draw is a pick when its probability beats the market draw price by >= 4 points at odds <= 4.10 (quarter-Kelly stake).
All three share the parser, kickoff ordering, odds sources (pasted or open feed), pick log and display.
"""
from __future__ import annotations

from .calibration import Calibration
from .model import Ratings
from .parser import parse_fixtures
from . import favorites as FV
from . import rules as RULES
from .profile import fixture_profile, profile_text
from .pipeline import DEFAULT_MAX_XG, DEFAULT_MIN_THRESHOLD, DEFAULT_PRICE_FLOOR, DEFAULT_PRICE_MARGIN, REGULAR_THRESHOLD, run_pipeline


def _short(status: str) -> str:
    return "★" if status.startswith("★") else "◇ price<floor" if status.startswith("◇") else "◆"


def _classic_text(r) -> str:
    if not r:
        return "CLASSIC –"
    legs = " ".join(f"{lg['label']}:{lg['pct']}" for lg in r["legs"])
    return f"CLASSIC {legs} All3:{r['all_three']} tier {r['tier']} {_short(r['status'])}"


def _regular_text(r) -> str:
    if not r:
        return "REGULAR –"
    legs = " ".join(f"{lg['label']}:{lg['pct']}@{lg['price']:.2f}" for lg in r["legs"])
    return f"REGULAR {legs} All3:{r['all_three']} tier {r['tier']} {_short(r['status'])}"


def _draw_text(p) -> str:
    if not p:
        return "DRAW –"
    if p.get("prob") is None:
        return f"DRAW n/a ({p['reason']})"
    s = f"DRAW rating:{p['prob'] * 100:.1f}% @{p['price']:.2f} fair {p['fair_odds']:.2f} edge {p['edge'] * 100:+.1f}%"
    if p.get("blend_prob") is not None:
        s += f" (4-league DC/GB blend {p['blend_prob'] * 100:.1f}%)"
    if p["qualified"]:
        return s + (f" stake {p['stake']:.2f}" if p.get("stake") else "") + " ★"
    return s + (" ◇ watchlist" if p.get("watch") else " ◆")


def _draw_panel(item: dict, draw, odds, draw_min=None) -> dict | None:
    try:
        res = draw.predict_fixture(item["home"], item["away"], odds, draw_min=draw_min) if draw_min is not None else draw.predict_fixture(item["home"], item["away"], odds)
    except TypeError:
        res = draw.predict_fixture(item["home"], item["away"], odds)
    if res is None:
        return None                                              # fixture not scorable by the draw scanner
    has_p = res.get("prob") is not None
    watch = bool(res.get("watch"))
    status = "★ DRAW PICK" if res["qualified"] else "◇ DRAW WATCHLIST" if watch else ("◆ " if has_p else "◇ ") + res["reason"]
    panel = {"profile": "draw", "time": item["time"], "competition": item["competition"], "home": item["home"], "away": item["away"],
             "match": f"{item['home']} vs {item['away']}", "source": "odds" if odds else "none", "status": status, "league": res["league"],
             "reason": res.get("reason", ""), "qualified": res["qualified"], "watch": watch, "prob": res.get("prob"), "dc_prob": res.get("dc_prob"),
             "xgb_prob": res.get("xgb_prob"), "blend_prob": res.get("blend_prob"), "edge": res.get("edge"), "fair_odds": res.get("fair_odds"),
             "price": res.get("odds"), "stake": res.get("stake", 0.0), "drivers": res.get("drivers"),
             "odds": "/".join(f"{o:g}" for o in odds) if odds else "", "tier": "-"}
    panel["pick"] = {"key": "draw", "p": res["prob"], "price": res["odds"]} if has_p else None
    return panel


def _report_block(m, form_profile) -> str:
    """Plain-text report for one fixture in the recommended format."""
    lines = [f"⏰ {m['time']} · {m['competition']}", f"{m['match']}"]
    for key, name in (("classic", "SCANNER 1 · 1X · Home +1.5 · Under 2.5"), ("regular", "SCANNER 2 · 1X · 12 · Over 1.5")):
        r = m[key]
        if r:
            legs = " | ".join(f"{lg['label']} {lg['pct']} @{lg['price']:.2f}" for lg in r["legs"])
            lines.append(f"{name}: All3 {r['all_three']} [{r['status'][:1]}] {legs}")
    d = m["draw"]
    if d and d.get("prob") is not None:
        lines.append(f"SCANNER 3 · Draw: rating {d['prob'] * 100:.1f}% @{d['price']:.2f} [{d['status'][:1]}]")
    if m.get("rules"):
        ev = m["rules"]
        lines.append(f"DESIGN RULES: {'ALIGNED' if ev['all_pass'] else 'not aligned'} · core {ev['core_passed']}/6 · shot rules {ev['cond_evaluated']}/2 evaluated")
        for r in ev["rules"]:
            mark = "✓" if r["passed"] else "✗" if r["passed"] is False else "–"
            lines.append(f"  {mark} {r['label']}: {'n/a' if r['value'] is None else r['value']} (needs {r['op']} {r['threshold']:g})")
    if form_profile:
        lines += ["", profile_text(form_profile)]
    return "\n".join(lines)


def _gd(form, team):
    """Season goal difference of a team in its league table (None when the statistics do not cover it)."""
    if form is None or not hasattr(form, "engine"):
        return None
    t = form.resolve(team)
    loc = form.engine.loc.get(t) if t else None
    if not loc:
        return None
    row = form.engine.table[(loc[0], loc[1])].get(t)
    return None if not row or row[3] == 0 else int(row[1] - row[2])


def _card_choice(m):
    """The one market and probability shown on a compact card: the gate's pick (1 / 2), else the strongest qualified scanner."""
    sel = m.get("selection")
    if sel and sel.get("confidence") is not None:
        return {"market": "1" if sel["side"] == "home" else "2", "prob": sel["confidence"], "tier": (m.get("gate") or {}).get("tier")}
    cands = []
    for key, label in (("classic", "1X & U2.5"), ("regular", "1 & O1.5")):
        p = m.get(key)
        if p:
            cands.append((p["status"].startswith("★"), label, p["all3_prob"]))
    d = m.get("draw")
    if d and d.get("prob") is not None:
        cands.append((bool(d.get("qualified")), "X", d["prob"]))
    if not cands:
        return None
    best = max(cands, key=lambda t: (t[0], t[2]))
    return {"market": best[1], "prob": best[2]}


def _gate_fixture(form, item, gate, venue_specific, thresholds):
    """The design command for one fixture: the strict favourite filter and the eight rules (mirrored for an away favourite)."""
    sf = FV.strict_filter(form, item["home"], item["away"])
    info = {"strict": sf, "strict_pass": bool(sf["pass"]), "side": sf["side"] if sf["pass"] else None, "rules": None, "rules_pass": False, "rules_side": None}
    best = None
    for sd in ([info["side"]] if info["side"] else ["home", "away"]):
        ev = RULES.evaluate(form, item["home"], item["away"], venue_specific, thresholds, favorite=sd)
        if ev is not None and (best is None or (ev["all_pass"], ev["core_passed"]) > (best[1]["all_pass"], best[1]["core_passed"])):
            best = (sd, ev)
    if best:
        info["rules"], info["rules_side"], info["rules_pass"] = best[1], best[0], bool(best[1]["all_pass"])
    ev = info["rules"]
    # strength level: 1 both filters | 2 the strict filter or the full eight rules | 3 the six core rules | 4 five of the six core rules
    tier = (1 if info["strict_pass"] and info["rules_pass"] else 2 if info["strict_pass"] or info["rules_pass"] else
            3 if ev and ev["core_pass"] else 4 if ev and ev["core_passed"] >= 5 else None)
    info["tier"] = tier
    info["favorite_side"] = info["side"] or (info["rules_side"] if tier else None)
    info["pass"] = {"both": info["strict_pass"] and info["rules_pass"], "strict": info["strict_pass"], "rules8": info["rules_pass"], "auto": tier is not None}.get(gate, False)
    return info


def _selection(form, item, info, odds, banker_min=0.60, over25_total=3.0):
    side = info["favorite_side"]
    probs = form.predict_fixture(item["home"], item["away"])
    fav = item["home"] if side == "home" else item["away"]
    sf = info["strict"]
    fs, us = (sf.get("home_sample"), sf.get("away_sample")) if side == "home" else (sf.get("away_sample"), sf.get("home_sample"))
    exp_total = None
    if fs and us and fs.get("gf") is not None and us.get("gf") is not None:
        exp_total = (fs["gf"] + us["ga"]) / 2 + (us["gf"] + fs["ga"]) / 2
    conf = probs[side] if probs else None
    over = probs[f"{side}o25"] if probs else None
    offer_over = bool(exp_total is not None and exp_total >= over25_total and over is not None)
    price = (odds[0] if side == "home" else odds[2]) if odds else None
    return {"side": side, "team": fav, "market": f"{'Home' if side == 'home' else 'Away'} Win", "confidence": conf, "odds": price,
            "bet_type": "BANKER" if conf is not None and conf >= banker_min else "SECONDARY", "over25": over if offer_over else None, "expected_total": exp_total}


def _gate_block(m) -> str:
    sel, g = m["selection"], m["gate"]
    lines = [f"Match: {m['match']}", f"League / Division: {g['strict'].get('league', 'unverified')}",
             f"Favorite: {'Home' if sel['side'] == 'home' else 'Away'} ({sel['team']})",
             f"Market Selection: {sel['market']}" + (f" / {sel['market']} + Over 2.5 ({sel['over25'] * 100:.0f}%)" if sel["over25"] is not None else ""),
             f"Confidence: {sel['confidence'] * 100:.0f}%" if sel["confidence"] is not None else "Confidence: not available",
             f"Odds: {sel['odds']:.2f} (from the pasted page)" if sel["odds"] else "Odds: not in the pasted page", f"Bet Type: {sel['bet_type']}", ""]
    lines.append(FV.verification_text(g["strict"], m["home"], m["away"]))
    if g["rules"]:
        ev = g["rules"]
        lines.append(f"Eight design rules ({'home' if g['rules_side'] == 'home' else 'away'} favourite): {'PASS' if ev['all_pass'] else 'REJECT'} · core {ev['core_passed']}/6 · shot rules {ev['cond_evaluated']}/2 evaluated")
        for r in ev["rules"]:
            mark = "✅" if r["passed"] else "❌" if r["passed"] is False else "–"
            lines.append(f"  {mark} {r['label']}: {'not evaluated (no shot data)' if r['value'] is None else r['value']} (needs {r['op']} {r['threshold']:g})")
    lines.append("Stage 2 (injuries, rotation, congestion, motivation, tactical fit) is NOT automated: check it manually before staking.")
    return "\n".join(lines)


def run_both(
    raw_text: str,
    ratings: Ratings | None = None,
    calibration: Calibration | None = None,
    calibration_odds: Calibration | None = None,
    form=None,
    odds_lookup=None,
    min_threshold: float = DEFAULT_MIN_THRESHOLD,
    max_xg: float = DEFAULT_MAX_XG,
    include_unrated: bool = False,
    classic_threshold: float | None = None,
    all3_min: float | None = None,
    price_floor: float | None = None,
    selection_source: str = "stats",
    price_margin: float = DEFAULT_PRICE_MARGIN,
    show_only_qualified: bool = False,
    draw=None,
    draw_min: float | None = None,
    rules_mode: str = "off",
    rules_venue_specific: bool = True,
    rules_thresholds: dict | None = None,
    scanners: tuple = ("classic", "regular", "draw"),
    gate: str = "off",
    max_selections: int = FV.MAX_PER_DAY,
    banker_min: float = 0.60,
    over25_total: float = 3.0,
) -> dict:
    stats_mode = selection_source == "stats"
    parsed = parse_fixtures(raw_text)
    if all3_min is None:
        all3_min = 0.20                                                       # All3 strictly above 20% (both scanners)
    if price_floor is None:
        price_floor = DEFAULT_PRICE_FLOOR                                    # the 1.30 leg-price target applies in both modes
    min_threshold = min(min_threshold, all3_min)
    common = dict(selection_source=selection_source, min_threshold=min_threshold, max_xg=max_xg, ratings=ratings, include_unrated=include_unrated, form=form,
                  odds_lookup=odds_lookup, price_margin=price_margin)
    classic = regular = None
    if "classic" in scanners:
        classic = run_pipeline(raw_text, threshold=classic_threshold if classic_threshold is not None else all3_min, rank_by="all3",
                               calibration=calibration, calibration_odds=calibration_odds, profile="classic",
                               qualify_by="all3_floor", price_floor=price_floor, trust_form_all=stats_mode, **common)
    if "regular" in scanners:
        if stats_mode:
            regular = run_pipeline(raw_text, threshold=all3_min, profile="regular", qualify_by="all3_floor",
                                   price_floor=price_floor, trust_form_all=True, **common)
        else:
            regular = run_pipeline(raw_text, threshold=all3_min, profile="regular", qualify_by="all3_floor", price_floor=price_floor, **common)

    merged: dict[tuple, dict] = {}
    for name, res in (("classic", classic), ("regular", regular)):
        if res is None:
            continue
        for r in res["ranked_fixtures"]:
            k = (r["time"], r["competition"], r["home"], r["away"])
            m = merged.setdefault(k, {"time": r["time"], "competition": r["competition"], "home": r["home"], "away": r["away"],
                                      "match": r["match"], "classic": None, "regular": None, "draw": None, "source": r["source"], "odds": r["odds"]})
            m[name] = r
            if r["source"] == "odds":
                m["source"], m["odds"] = "odds", r["odds"]
    if draw is not None and "draw" in scanners:                       # the third scanner scores every pasted fixture it covers
        for item in parsed["fixtures"]:
            odds = item.get("odds") or (odds_lookup(item["home"], item["away"]) if odds_lookup else None)
            panel = _draw_panel(item, draw, odds, draw_min)
            if panel:
                k = (item["time"], item["competition"], item["home"], item["away"])
                m = merged.setdefault(k, {"time": item["time"], "competition": item["competition"], "home": item["home"], "away": item["away"],
                                          "match": panel["match"], "classic": None, "regular": None, "draw": None,
                                          "source": "odds" if odds else "none", "odds": panel["odds"]})
                m["draw"] = panel
    if rules_mode != "off" and form is not None:                       # the design command: eight statistical rules on every pasted fixture
        for item in parsed["fixtures"]:
            ev = RULES.evaluate(form, item["home"], item["away"], rules_venue_specific, rules_thresholds)
            k = (item["time"], item["competition"], item["home"], item["away"])
            if ev is not None and k not in merged and ev["core_passed"] >= 5:
                merged[k] = {"time": item["time"], "competition": item["competition"], "home": item["home"], "away": item["away"],
                             "match": f"{item['home']} vs {item['away']}", "classic": None, "regular": None, "draw": None, "source": "form", "odds": ""}
            if k in merged:
                merged[k]["rules"] = ev
    gate_stats = {"strict_pass": 0, "rules_pass": 0, "both": 0, "insufficient": 0, "unverified": 0, "filters_failed": 0, "evaluated": 0}
    gate_near_strict, gate_near_rules = [], []
    if gate != "off" and form is not None:
        for item in parsed["fixtures"]:
            info = _gate_fixture(form, item, gate, rules_venue_specific, rules_thresholds)
            gate_stats["evaluated"] += 1
            gate_stats["strict_pass"] += info["strict_pass"]
            gate_stats["rules_pass"] += info["rules_pass"]
            gate_stats["both"] += info["strict_pass"] and info["rules_pass"]
            sf = info["strict"]
            if not info["strict_pass"]:
                txt = " ".join(sf["failed"])
                gate_stats["insufficient" if "insufficient" in txt else "unverified" if "UNVERIFIED" in txt else "filters_failed"] += 1
            k = (item["time"], item["competition"], item["home"], item["away"])
            odds = item.get("odds") or (odds_lookup(item["home"], item["away"]) if odds_lookup else None)
            if info["pass"]:
                if k not in merged:
                    merged[k] = {"time": item["time"], "competition": item["competition"], "home": item["home"], "away": item["away"], "match": f"{item['home']} vs {item['away']}",
                                 "classic": None, "regular": None, "draw": None, "source": "form", "odds": ""}
                merged[k]["gate"], merged[k]["selection"] = info, _selection(form, item, info, odds, banker_min, over25_total)
                merged[k]["rules"] = info["rules"]
            elif info["strict_pass"] and not info["rules_pass"]:
                gate_near_strict.append({"match": f"{item['home']} vs {item['away']}", "time": item["time"], "failed": [r["label"] for r in (info["rules"] or {"rules": []})["rules"] if r["passed"] is False] or ["eight rules could not be evaluated"]})
            elif info["rules_pass"] and not info["strict_pass"]:
                gate_near_rules.append({"match": f"{item['home']} vs {item['away']}", "time": item["time"], "failed": sf["failed"]})
    for m in merged.values():
        m.setdefault("rules", None)
        m.setdefault("gate", None)
        m.setdefault("selection", None)
    rows = sorted(merged.values(), key=lambda m: (m["time"], m["competition"], m["match"]))           # kickoff order
    is_q = lambda p: bool(p) and p["status"].startswith("★")
    scored_count = len(rows)
    rules_near = []
    if rules_mode != "off":
        rules_near = sorted(({"time": m["time"], "competition": m["competition"], "match": m["match"], "core_passed": m["rules"]["core_passed"],
                              "failed": [r["label"] for r in m["rules"]["rules"] if r["passed"] is False]}
                             for m in rows if m["rules"] and not m["rules"]["all_pass"] and m["rules"]["core_passed"] >= 5), key=lambda d: (-d["core_passed"], d["time"]))[:5]
    rules_aligned = sum(bool(m["rules"] and m["rules"]["all_pass"]) for m in rows)
    rules_evaluated = sum(m["rules"] is not None for m in rows)

    def miss_reason(p, name):
        legs = [lg for lg in p["legs"] if lg["price"] < price_floor]
        if p["status"].startswith("◇") and legs:
            return f"{name}: All3 {p['all_three']} but " + ", ".join(f"{lg['label']} priced {lg['price']:.2f}" for lg in legs) + f" (floor {price_floor:.2f})"
        return f"{name}: All3 {p['all_three']} is not above {all3_min * 100:.0f}%"

    near = []
    for m in rows:
        if any(m[k] and m[k]["status"].startswith("★") for k in ("classic", "regular")) or (m["draw"] and m["draw"]["qualified"]):
            continue
        best = max(((m[k], n) for k, n in (("classic", "Scanner 1"), ("regular", "Scanner 2")) if m[k]), key=lambda t: t[0]["all3_prob"], default=None)
        if best:
            near.append({"time": m["time"], "competition": m["competition"], "match": m["match"], "all3": best[0]["all3_prob"], "reason": miss_reason(best[0], best[1])})
    near_misses = sorted(near, key=lambda d: -d["all3"])[:5]
    watchlist = [m for m in rows if m["draw"] and m["draw"].get("watch")]
    capped_out = []
    if gate != "off":
        passing = sorted((m for m in rows if m["gate"] and m["gate"]["pass"]), key=lambda m: -(m["selection"]["confidence"] or 0))
        capped_out, passing = passing[max_selections:], passing[:max_selections]
        rows = sorted(passing, key=lambda m: (m["time"], m["competition"], m["match"]))
    elif rules_mode == "require":                                     # only fixtures that satisfy the design command are shown
        rows = [m for m in rows if m["rules"] and m["rules"]["all_pass"]]
    elif show_only_qualified:
        rows = [m for m in rows if is_q(m["classic"]) or is_q(m["regular"]) or is_q(m["draw"])]
    for m in rows:
        m["status"] = " / ".join([f"{n}: {_short(m[n]['status'])}" for n in ("classic", "regular") if m[n]] + (["draw: " + m["draw"]["status"][:1]] if m["draw"] else []))
        m["legs"] = []

    labels = {(i["time"], i["competition"], i["home"], i["away"]): i.get("competition_label", i["competition"]) for i in parsed["fixtures"]}
    for m in rows:                                                      # compact card: goal difference of both teams, market badge, probability
        m["competition_label"] = labels.get((m["time"], m["competition"], m["home"], m["away"]), m["competition"])
        m["gd"] = (_gd(form, m["home"]), _gd(form, m["away"])) if form is not None else (None, None)
        m["card"] = _card_choice(m)
    for m in rows + [w for w in watchlist if w not in rows]:          # team profile in the recommended format, for the fixtures shown
        m["profile_ratings"] = fixture_profile(form, m["home"], m["away"]) if form is not None else None
        m["profile_text"] = profile_text(m["profile_ratings"]) if m["profile_ratings"] else ""

    base = regular or classic
    by_comp: dict[str, dict] = {}
    for it in (base["skipped_fixtures"] if base else []):
        c = by_comp.setdefault(it["competition"], {"competition": it["competition"], "count": 0, "reasons": {}, "matches": []})
        c["count"] += 1
        c["reasons"][it["reason"]] = c["reasons"].get(it["reason"], 0) + 1
        c["matches"].append(it["match"])
    coverage = {"total": parsed["fixtures_count"], "scored": scored_count, "skipped": sum(c["count"] for c in by_comp.values()),
                "not_covered": sorted(({**c, "reason": max(c["reasons"], key=c["reasons"].get)} for c in by_comp.values()), key=lambda c: -c["count"])}

    warnings = []
    for w in (classic["warnings"] if classic else []) + (regular["warnings"] if regular else []):
        if w not in warnings:
            warnings.append(w)
    if any(m["draw"] and m["draw"]["prob"] is not None for m in rows + watchlist):
        warnings.append(
            "Draw rating: from the draw drivers (parity, low scoring, tight defences, draw-prone teams, head-to-head draws, tempo) and the market price. "
            "Out of sample it matched the margin-free market (log-loss 0.5449 vs 0.5433). Draws rated 30-33% landed 32% (315 games); no calibrated model rates a "
            "draw above ~37% and the market's own highest draw probability was 33.5%, so a 40% line is very rarely met."
        )
    if stats_mode:
        warnings.append(
            "Measured on 2,397 unseen games (Jul-Nov 2026) with these rules: Scanner 1 qualified 14% of games and they landed All3 20% (the model said 31%); "
            "Scanner 2 qualified 8% and landed 29% (model 31%); only 4 games had All3 of 50% or more with every leg priced 1.25+; no draw rating reached 40% "
            "(ratings of 30%+ drew 31% of the time). Treat the All3 shown for Scanner 1 as optimistic."
        )
    if rules_mode != "off" and rows:
        warnings.append(
            "Design rules: fixtures that satisfy all six core rules (and the shot rules where shot data exist) are heavy home favourites. Over 9,536 games with a full "
            "5-match window, 1.2-1.5% passed; they ended in a home win 74% of the time (base 44%) and home win AND over 1.5 57% (base 33%). Their legs are usually priced 1.05-1.16, "
            "so the price floor is off unless you set it."
        )
    panels = [p for m in rows for p in (m["classic"], m["regular"], m["draw"]) if p and (p.get("profile") != "draw" or p.get("pick"))]
    ps = (regular or classic or {}).get("summary") or {"skipped_no_data": 0, "skipped_no_stats": 0}
    summary = {
        "total_leagues": parsed["leagues_count"], "total_fixtures": parsed["fixtures_count"], "ranked_count": len(rows),
        "qualified_count": sum(is_q(m["classic"]) or is_q(m["regular"]) or is_q(m["draw"]) for m in rows),
        "qualified_classic": sum(is_q(m["classic"]) for m in rows), "qualified_regular": sum(is_q(m["regular"]) for m in rows),
        "qualified_draw": sum(is_q(m["draw"]) for m in rows), "gate_selected": len(rows) if gate != "off" else 0, "watch_draw": len(watchlist), "scored_count": scored_count, "rules_aligned": rules_aligned, "rules_evaluated": rules_evaluated,
        "highly_expected": sum(any(m[k] and m[k]["all3_prob"] >= 0.50 and is_q(m[k]) for k in ("classic", "regular")) for m in rows),
        "in_band_count": sum(bool(m["regular"]) and m["regular"]["status"].startswith("◇") for m in rows),   # passed All3, filtered on price
        "from_odds": sum(m["source"] == "odds" for m in rows), "from_form": sum(m["source"] == "form" for m in rows),
        "from_ratings": sum(m["source"] == "ratings" for m in rows), "rated_fixtures": len(rows),
        "skipped_no_data": ps.get("skipped_no_data", 0), "skipped_no_stats": ps.get("skipped_no_stats", 0), "skipped_in_play": parsed["skipped_in_play"], "skipped_postponed": parsed["skipped_postponed"],
    }
    def stats_text(m):
        for k in ("regular", "classic"):
            if m[k] and m[k].get("analysis"):
                return f" | stats: {m[k]['analysis']}"
        return ""

    def line(m):
        parts = [m["time"], m["competition"], m["match"]]
        if "classic" in scanners:
            parts.append(_classic_text(m["classic"]))
        if "regular" in scanners:
            parts.append(_regular_text(m["regular"]))
        if draw is not None and "draw" in scanners:
            parts.append(_draw_text(m["draw"]))
        return " | ".join(parts) + f" | src:{m['source']}{stats_text(m)}"

    lines = [line(m) for m in rows]
    if gate != "off":
        report = ("\n\n".join(_gate_block(m) + "\n\n" + _report_block(m, m.get("profile_ratings")) for m in rows)
                  if rows else "NO BET DAY — no fixture passed every mandatory filter. Selectivity over frequency: do not force a bet.")
    else:
        report = "\n\n".join(_report_block(m, m.get("profile_ratings")) for m in rows)
    used_draw = draw is not None and "draw" in scanners
    return {
        "mode": "all" if used_draw and len(scanners) == 3 else "draw" if scanners == ("draw",) else "both", "rank_by": "time", "profile": "both",
        "threshold": all3_min, "calibrated": bool(classic and classic["calibrated"]),
        "qualify_by": "both", "price_floor": price_floor, "selection_source": selection_source, "summary": summary, "warnings": warnings,
        "cleaned_schedule": parsed["cleaned_text"], "ranked_fixtures": rows, "watchlist": watchlist, "near_misses": near_misses, "rules_near": rules_near, "rules_mode": rules_mode, "coverage": coverage,
        "gate": gate, "gate_stats": gate_stats, "gate_near_strict": gate_near_strict[:5], "gate_near_rules": gate_near_rules[:5], "capped_out": [m["match"] for m in capped_out],
        "no_bet_day": gate != "off" and not rows, "max_selections": max_selections, "panels": panels,
        "copyable_block": "\n".join(lines), "report_text": report, "draw_min": draw_min if draw_min is not None else getattr(draw, "draw_min", 0.40),
    }
