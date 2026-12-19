"""The scanner's design command: eight statistical rules on recent form, scoring, conceding and shot conversion.

Core rules 1-6 (home side strong, away side weak):
  1 home_form_pct >= 60   points % over the last 5 (win 3, draw 1, loss 0; points / 15 * 100)
  2 away_form_pct <= 40
  3 home_scored   >= 2.40 goals scored per game over the last 5
  4 away_scored   <= 1.70
  5 home_conceded <= 0.90 goals conceded per game over the last 5
  6 away_conceded >= 1.50
Conditional shot rules 7-8 (only evaluated when at least 3 of the last 5 matches have shot counts and total shots > 0):
  7 home_conv_pct >= 22   goals scored / total shots * 100
  8 away_conv_pct <= 10
"Last 5" is read as the home team's last 5 HOME matches and the away team's last 5 AWAY matches (``venue_specific=True``);
``venue_specific=False`` uses each team's last 5 matches anywhere.
"""
from __future__ import annotations

import numpy as np

DEFAULTS = {"home_form_min": 60.0, "away_form_max": 40.0, "home_scored_min": 2.40, "away_scored_max": 1.70,
            "home_conceded_max": 0.90, "away_conceded_min": 1.50, "home_conv_min": 22.0, "away_conv_max": 10.0}
RULE_TEXT = [
    ("home_form_pct", "Home form % (last 5)", ">=", "home_form_min"), ("away_form_pct", "Away form % (last 5)", "<=", "away_form_max"),
    ("home_scored", "Home goals scored per game", ">=", "home_scored_min"), ("away_scored", "Away goals scored per game", "<=", "away_scored_max"),
    ("home_conceded", "Home goals conceded per game", "<=", "home_conceded_max"), ("away_conceded", "Away goals conceded per game", ">=", "away_conceded_min"),
    ("home_conv_pct", "Home shot conversion %", ">=", "home_conv_min"), ("away_conv_pct", "Away shot conversion %", "<=", "away_conv_max"),
]
# For an AWAY favourite the same eight rules apply with the roles swapped (the favourite side takes the "strong" thresholds)
RULE_TEXT_AWAY = [
    ("away_form_pct", "Away form % (last 5)", ">=", "home_form_min"), ("home_form_pct", "Home form % (last 5)", "<=", "away_form_max"),
    ("away_scored", "Away goals scored per game", ">=", "home_scored_min"), ("home_scored", "Home goals scored per game", "<=", "away_scored_max"),
    ("away_conceded", "Away goals conceded per game", "<=", "home_conceded_max"), ("home_conceded", "Home goals conceded per game", ">=", "away_conceded_min"),
    ("away_conv_pct", "Away shot conversion %", ">=", "home_conv_min"), ("home_conv_pct", "Home shot conversion %", "<=", "away_conv_max"),
]


def _window(eng, team, side, venue_specific):
    """Last 5 matches as (goals for, goals against, shots) tuples."""
    if venue_specific:
        return list(eng.vlog[team][side])
    return [(g, c, sh) for g, c, sh, *_ in list(eng.hist[team])[-5:]]


def _metrics(win, shots_rule=True):
    n = len(win)
    if n < 5:
        return None
    pts = sum(3 if g > c else 1 if g == c else 0 for g, c, _ in win)
    out = {"form_pct": pts / 15 * 100, "scored": sum(g for g, _, _ in win) / n, "conceded": sum(c for _, c, _ in win) / n, "conv_pct": None}
    with_shots = [(g, sh) for g, _, sh in win if sh is not None and not np.isnan(sh) and sh > 0]
    if len(with_shots) >= 3:
        total = sum(sh for _, sh in with_shots)
        if total > 0:
            out["conv_pct"] = sum(g for g, _ in with_shots) / total * 100
    return out


def evaluate(form, home: str, away: str, venue_specific: bool = True, thresholds: dict | None = None, favorite: str = "home"):
    """Rule-by-rule check for a fixture; None when a team has fewer than 5 matches in the window."""
    h, a = form.resolve(home), form.resolve(away)
    if not h or not a:
        return None
    th = {**DEFAULTS, **(thresholds or {})}
    eng = form.engine
    mh, ma = _metrics(_window(eng, h, "h", venue_specific)), _metrics(_window(eng, a, "a", venue_specific))
    if mh is None or ma is None:
        return None
    vals = {"home_form_pct": mh["form_pct"], "away_form_pct": ma["form_pct"], "home_scored": mh["scored"], "away_scored": ma["scored"],
            "home_conceded": mh["conceded"], "away_conceded": ma["conceded"], "home_conv_pct": mh["conv_pct"], "away_conv_pct": ma["conv_pct"]}
    rules = []
    for key, label, op, tk in (RULE_TEXT if favorite == "home" else RULE_TEXT_AWAY):
        v, t = vals[key], th[tk]
        passed = None if v is None else (v >= t if op == ">=" else v <= t)
        rules.append({"id": key, "label": label, "op": op, "threshold": t, "value": None if v is None else round(float(v), 2), "passed": passed})
    core = rules[:6]
    cond = rules[6:]
    return {"rules": rules, "core_pass": all(r["passed"] for r in core), "core_passed": sum(bool(r["passed"]) for r in core),
            "cond_evaluated": sum(r["passed"] is not None for r in cond), "cond_failed": sum(r["passed"] is False for r in cond),
            "all_pass": all(r["passed"] for r in core) and not any(r["passed"] is False for r in cond),
            "passed_count": sum(bool(r["passed"]) for r in rules), "evaluated_count": sum(r["passed"] is not None for r in rules)}
