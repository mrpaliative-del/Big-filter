"""Two-outcome sports (tennis, basketball): engine, model and the strict favourite filter at a target price.

Engine: Elo (tennis also per surface; basketball with home advantage and margin of victory), last-10 form, margins, form in the same context
(surface / home or away), head-to-head, rest and load, last known ranking. Model: logistic regression ANCHORED ON THE MARKET (the fair probability from
the two prices is a feature), so it only has to learn what the price misses.

Strict filter (analogue of the football one), for a favourite priced at the target (default 1.28 +/- 0.03; break-even win rate 1/price = 78.1%):
  price in the band | both sides have >= 8 completed matches in the sample window | favourite last-10 win rate >= 70% | underdog <= 50% |
  favourite margin >= / underdog margin <= sport thresholds | Elo gap >= sport threshold | favourite wins >= 65% in the same context (surface / home-away) |
  favourite not fatigued (basketball: not on a back-to-back; tennis: <= 4 matches in 7 days) | head-to-head not adverse |
  model probability >= break-even + 2 points.
Everything unverifiable (a side not in the history, no model) is rejected, never estimated. Maximum 3 per day, otherwise NO BET DAY.
The thresholds are STARTING POINTS: `python twoway_report.py` shows what each does on your own results history.
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from .model import _norm
from .tennis_format import clean_player, parse_tennis_header, tennis_key

TARGET_PRICE = 1.28
PRICE_TOL = 0.03
PROB_MARGIN = 0.02
MAX_PER_DAY = 3
SPORTS = {
    "tennis": {"home_adv": 0.0, "sample_days": 365, "min_games": 8, "elo_gap": 100.0, "win10_fav": 0.70, "win10_dog": 0.50, "margin_fav": 0.40, "margin_dog": 0.0,
               "split_fav": 0.65, "max_load7": 4, "min_rest": 0.0, "h2h_min": -0.15},
    "basketball": {"home_adv": 70.0, "sample_days": 300, "min_games": 8, "elo_gap": 80.0, "win10_fav": 0.70, "win10_dog": 0.50, "margin_fav": 4.0, "margin_dog": 1.0,
                   "split_fav": 0.65, "max_load7": 5, "min_rest": 2.0, "h2h_min": -0.15},
}
FEATURES = ["mkt_logit", "elo_diff", "surf_diff", "win10_diff", "margin10_diff", "split_diff", "h2h", "rest_diff", "load_diff", "b2b_diff", "rank_gap"]
GAME_COLS = ["Sport", "Comp", "Date", "A", "B", "A_win", "MarginA", "Surface", "RankA", "RankB", "OddsA", "OddsB", "HomeA"]


def fair_prob_a(odds) -> float:
    inv = np.array([1 / odds[0], 1 / odds[1]])
    return float(inv[0] / inv.sum())


class TwoWayEngine:
    def __init__(self, sport: str):
        self.sport, self.cfg = sport, SPORTS[sport]
        self._key = tennis_key if sport == "tennis" else _norm
        self.elo = defaultdict(lambda: 1500.0)
        self.selo = defaultdict(lambda: defaultdict(lambda: 1500.0))
        self.n = defaultdict(int)
        self.log = defaultdict(list)          # entity -> [(date, win, margin, role, surface)] chronological
        self.h2h = defaultdict(list)          # frozenset -> [winner]
        self.rank, self.names, self.comp_surface = {}, {}, {}
        self.last_date = None

    def resolve(self, name):
        return self.names.get(self._key(name))

    def surface_for(self, competition: str):
        c = _norm(competition)
        best = None
        for t, sf in self.comp_surface.items():
            if t and t in c and (best is None or len(t) > len(best[0])):
                best = (t, sf)
        return best[1] if best else None

    def recent_games(self, e, date, days):
        cut = date - pd.Timedelta(days=days)
        return sum(1 for x in self.log[e] if x[0] > cut and x[0] <= date)

    # ------------------------------------------------------------------ features
    def features(self, a, b, date, surface=None, home_a=0, odds=None):
        """(model features, raw values) for A vs B before the match, from earlier matches only."""
        cfg = self.cfg
        la, lb = self.log[a], self.log[b]
        wr = lambda xs: (sum(x[1] for x in xs) + 1) / (len(xs) + 2)
        mg = lambda xs: sum(x[2] for x in xs) / (len(xs) + 3)
        l10a, l10b = la[-10:], lb[-10:]
        if self.sport == "tennis":
            ca = [x for x in la if surface and x[4] == surface][-20:]
            cb = [x for x in lb if surface and x[4] == surface][-20:]
        else:
            ca = [x for x in la if x[3] == "h"][-10:] if home_a else [x for x in la if x[3] == "a"][-10:]
            cb = [x for x in lb if x[3] == "a"][-10:] if home_a else [x for x in lb if x[3] == "h"][-10:]
        prev = self.h2h[frozenset((a, b))][-5:]
        h2h = (sum(1 for w in prev if w == a) + 1) / (len(prev) + 2) - 0.5
        rest = lambda l: min((date - l[-1][0]).days, 10) if l else 10
        load = lambda e: self.recent_games(e, date, 7)
        ra, rb = self.rank.get(a), self.rank.get(b)
        rank_gap = math.log(rb / ra) if ra and rb and ra > 0 and rb > 0 else 0.0
        adv = cfg["home_adv"] * home_a
        elo_a, elo_b = self.elo[a] + adv, self.elo[b]
        sa = self.selo[a][surface] if surface else 1500.0
        sb = self.selo[b][surface] if surface else 1500.0
        raw = {"elo_a": elo_a, "elo_b": elo_b, "win10_a": wr(l10a), "win10_b": wr(l10b), "margin10_a": mg(l10a), "margin10_b": mg(l10b),
               "split_a": wr(ca), "split_b": wr(cb), "h2h": h2h, "rest_a": rest(la), "rest_b": rest(lb), "load_a": load(a), "load_b": load(b),
               "rank_a": ra, "rank_b": rb, "n_a": len(la), "n_b": len(lb)}
        mk = 0.0
        if odds:
            p = min(max(fair_prob_a(odds), 1e-4), 1 - 1e-4)
            mk = math.log(p / (1 - p))
        f = {"mkt_logit": mk, "elo_diff": elo_a - elo_b, "surf_diff": sa - sb, "win10_diff": raw["win10_a"] - raw["win10_b"],
             "margin10_diff": raw["margin10_a"] - raw["margin10_b"], "split_diff": raw["split_a"] - raw["split_b"], "h2h": h2h,
             "rest_diff": raw["rest_a"] - raw["rest_b"], "load_diff": raw["load_a"] - raw["load_b"],
             "b2b_diff": float(raw["rest_a"] <= 1) - float(raw["rest_b"] <= 1), "rank_gap": rank_gap}
        return f, raw

    # ------------------------------------------------------------------ update
    def update(self, a, b, date, a_win, margin_a, surface=None, home_a=0, rank_a=None, rank_b=None, comp=None):
        cfg = self.cfg
        adv = cfg["home_adv"] * home_a
        ea, eb = self.elo[a], self.elo[b]
        exp_a = 1 / (1 + 10 ** (-(ea - eb + adv) / 400))
        res_a = 1.0 if a_win else 0.0
        if self.sport == "tennis":
            ka, kb = 250 / ((self.n[a] + 5) ** 0.4), 250 / ((self.n[b] + 5) ** 0.4)
            if surface:
                sa, sb = self.selo[a][surface], self.selo[b][surface]
                e2 = 1 / (1 + 10 ** (-(sa - sb) / 400))
                self.selo[a][surface] += ka * (res_a - e2)
                self.selo[b][surface] -= kb * (res_a - e2)
        else:
            mov = ((abs(margin_a) + 3) ** 0.8) / (7.5 + 0.006 * abs(ea - eb + adv))
            ka = kb = 20.0 * mov
        self.elo[a] += ka * (res_a - exp_a)
        self.elo[b] -= kb * (res_a - exp_a)
        ra, rb = ("h", "a") if (self.sport == "basketball" and home_a) else (None, None)
        self.log[a].append((date, int(a_win), margin_a, ra, surface))
        self.log[b].append((date, 1 - int(a_win), -margin_a, rb, surface))
        self.h2h[frozenset((a, b))].append(a if a_win else b)
        self.n[a] += 1
        self.n[b] += 1
        for e, r in ((a, rank_a), (b, rank_b)):
            self.names[self._key(e)] = e
            if r and not (isinstance(r, float) and math.isnan(r)):
                self.rank[e] = float(r)
        if comp and surface:
            self.comp_surface[_norm(comp)] = surface
        self.last_date = date


def build_dataset(games: pd.DataFrame, sport: str):
    """Replay games chronologically; features are computed BEFORE each game updates the engine. Returns (engine, dataset)."""
    eng = TwoWayEngine(sport)
    rows = []
    for g in games.sort_values("Date", kind="stable").itertuples():
        odds = (g.OddsA, g.OddsB) if not (pd.isna(g.OddsA) or pd.isna(g.OddsB)) else None
        surface = g.Surface if isinstance(g.Surface, str) and g.Surface else None
        home = int(g.HomeA) if not pd.isna(g.HomeA) else 0
        f, raw = eng.features(g.A, g.B, g.Date, surface, home, odds)
        rows.append({**f, "y": int(g.A_win), "date": g.Date, "A": g.A, "B": g.B, "oa": g.OddsA, "ob": g.OddsB, "has_odds": odds is not None, "n_a": raw["n_a"], "n_b": raw["n_b"]})
        eng.update(g.A, g.B, g.Date, g.A_win, g.MarginA, surface, home, g.RankA, g.RankB, g.Comp)
    return eng, pd.DataFrame(rows)


def engine_from_games(games: pd.DataFrame, sport: str) -> TwoWayEngine:
    """Replay a results history into an engine (no features computed): what the app does at start-up."""
    eng = TwoWayEngine(sport)
    for g in games.sort_values("Date", kind="stable").itertuples():
        surface = g.Surface if isinstance(g.Surface, str) and g.Surface else None
        eng.update(g.A, g.B, g.Date, g.A_win, g.MarginA, surface, int(g.HomeA) if not pd.isna(g.HomeA) else 0, g.RankA, g.RankB, g.Comp)
    return eng


class TwoWayModel:
    def __init__(self, cols, mean, scale, w, b, note=""):
        self.cols, self.mean, self.scale, self.w, self.b, self.note = list(cols), np.array(mean), np.array(scale), np.array(w), float(b), note

    def predict(self, feats: dict) -> float:
        x = (np.array([feats[c] for c in self.cols], float) - self.mean) / self.scale
        return float(1 / (1 + np.exp(-(x @ self.w + self.b))))

    def predict_frame(self, df: pd.DataFrame):
        x = (df[self.cols].values - self.mean) / self.scale
        return 1 / (1 + np.exp(-(x @ self.w + self.b)))

    def save(self, path):
        Path(path).write_text(json.dumps({"note": self.note, "cols": self.cols, "mean": self.mean.tolist(), "scale": self.scale.tolist(), "w": self.w.tolist(), "b": self.b}), encoding="utf-8")

    @classmethod
    def load(cls, path):
        p = Path(path)
        if not p.is_file():
            return None
        d = json.loads(p.read_text(encoding="utf-8"))
        return cls(d["cols"], d["mean"], d["scale"], d["w"], d["b"], d.get("note", ""))


def train_model(ds: pd.DataFrame, mask=None, C: float = 0.1, note: str = "") -> TwoWayModel:
    from sklearn.linear_model import LogisticRegression
    ok = ds["has_odds"].values & (np.ones(len(ds), bool) if mask is None else mask)
    Z = ds.loc[ok, FEATURES].values
    mean, scale = Z.mean(0), Z.std(0)
    scale[scale == 0] = 1.0
    m = LogisticRegression(C=C, max_iter=1000).fit((Z - mean) / scale, ds.loc[ok, "y"].values)
    return TwoWayModel(FEATURES, mean, scale, m.coef_[0], m.intercept_[0], note)


# ------------------------------------------------------------------------------ the strict filter
def evaluate(engine: TwoWayEngine, model, a_name, b_name, date, odds, surface=None, home_a=0, thresholds=None, price=TARGET_PRICE, tol=PRICE_TOL):
    cfg = {**engine.cfg, **(thresholds or {})}
    res = {"pass": False, "failed": [], "filters": [], "side": None}
    a, b = engine.resolve(a_name), engine.resolve(b_name)
    if not a or not b:
        res["failed"].append("UNVERIFIED DATA: a side is not in the results history")
        return res
    if model is None:
        res["failed"].append("UNVERIFIED DATA: no trained model for this sport")
        return res
    fav_is_a = odds[0] <= odds[1]
    fav_price = min(odds)
    res["side"], res["price"] = ("home" if fav_is_a else "away"), fav_price
    if abs(fav_price - price) > tol + 1e-9:
        res["failed"].append(f"price {fav_price:.2f} is outside the target band {price - tol:.2f}-{price + tol:.2f}")
        return res
    na, nb = engine.recent_games(a, date, cfg["sample_days"]), engine.recent_games(b, date, cfg["sample_days"])
    res["samples"] = (na, nb)
    if min(na, nb) < cfg["min_games"]:
        res["failed"].append(f"insufficient sample: {na} and {nb} completed matches in the last {cfg['sample_days']} days (need {cfg['min_games']}+)")
        return res
    feats, raw = engine.features(a, b, date, surface, home_a, odds)
    p_a = model.predict(feats)
    p_fav = p_a if fav_is_a else 1 - p_a
    S = (lambda k: raw[k + "_a"]) if fav_is_a else (lambda k: raw[k + "_b"])
    O = (lambda k: raw[k + "_b"]) if fav_is_a else (lambda k: raw[k + "_a"])
    elo_gap = (raw["elo_a"] - raw["elo_b"]) if fav_is_a else (raw["elo_b"] - raw["elo_a"])
    h2h_fav = raw["h2h"] if fav_is_a else -raw["h2h"]
    break_even = 1 / fav_price
    rows = [
        ("Favorite win rate, last 10", S("win10"), ">=", cfg["win10_fav"], S("win10") >= cfg["win10_fav"]),
        ("Underdog win rate, last 10", O("win10"), "<=", cfg["win10_dog"], O("win10") <= cfg["win10_dog"]),
        ("Favorite average margin, last 10", S("margin10"), ">=", cfg["margin_fav"], S("margin10") >= cfg["margin_fav"]),
        ("Underdog average margin, last 10", O("margin10"), "<=", cfg["margin_dog"], O("margin10") <= cfg["margin_dog"]),
        ("Elo gap (favorite - underdog)", elo_gap, ">=", cfg["elo_gap"], elo_gap >= cfg["elo_gap"]),
        ("Favorite win rate in this context (surface / home-away)", S("split"), ">=", cfg["split_fav"], S("split") >= cfg["split_fav"]),
        ("Favorite head-to-head (centred share)", h2h_fav, ">=", cfg["h2h_min"], h2h_fav >= cfg["h2h_min"]),
        ("Model probability (needs break-even + margin)", p_fav, ">=", break_even + PROB_MARGIN, p_fav >= break_even + PROB_MARGIN),
    ]
    if engine.sport == "basketball":
        rows.insert(6, ("Favorite rest days (no back-to-back)", S("rest"), ">=", cfg["min_rest"], S("rest") >= cfg["min_rest"]))
    else:
        rows.insert(6, ("Favorite matches in the last 7 days", S("load"), "<=", cfg["max_load7"], S("load") <= cfg["max_load7"]))
    res["filters"] = [{"label": l, "value": float(v), "op": op, "threshold": float(t), "passed": bool(p)} for l, v, op, t, p in rows]
    res["failed"] = [f["label"] for f in res["filters"] if not f["passed"]]
    res.update(p_fav=p_fav, edge=p_fav - fair_prob_a(odds if fav_is_a else (odds[1], odds[0])), favorite=a if fav_is_a else b, underdog=b if fav_is_a else a,
               raw=raw, pass_=not res["failed"])
    res["pass"] = not res["failed"]
    return res


def _meta(engine, res, a, b):
    raw = res.get("raw")
    if not raw:
        return None
    if engine.sport == "tennis" and raw["rank_a"] and raw["rank_b"]:
        return f"Rank #{int(raw['rank_a'])} vs #{int(raw['rank_b'])}"
    if engine.sport == "tennis":
        return f"Elo {raw['elo_a']:.0f} vs {raw['elo_b']:.0f}"
    return f"Net {raw['margin10_a']:+.1f} vs {raw['margin10_b']:+.1f}"


def run_twoway(raw_text: str, sport: str, engine: TwoWayEngine, model, as_of=None, price=TARGET_PRICE, tol=PRICE_TOL, max_selections=MAX_PER_DAY,
               thresholds=None, show_all=False) -> dict:
    """Scan a pasted Flashscore page for a two-outcome sport. Result dict is compatible with the compact results screen."""
    from .parser import parse_fixtures
    parsed = parse_fixtures(raw_text, two_way=True)
    date = pd.Timestamp(as_of) if as_of is not None else pd.Timestamp.today().normalize()
    rows, stats = [], {"evaluated": 0, "priced": 0, "passed": 0, "insufficient": 0, "unverified": 0, "price_outside": 0, "filters_failed": 0, "skipped_format": 0}
    for it in parsed["fixtures"]:
        surface = None
        if sport == "tennis":                              # singles on a tour only; names without the country tag; surface from the header
            info = parse_tennis_header(it["competition_label"])
            if not info["scannable"]:
                stats["skipped_format"] += 1
                continue
            it = {**it, "home": clean_player(it["home"]), "away": clean_player(it["away"])}
            surface = info["surface"] or engine.surface_for(it["competition"])
        if not it["odds"]:
            continue
        stats["evaluated"] += 1
        res = evaluate(engine, model, it["home"], it["away"], date, it["odds"], surface, 1 if sport == "basketball" else 0, thresholds, price, tol)
        txt = " ".join(res["failed"])
        if res["pass"]:
            stats["passed"] += 1
        elif "outside the target band" in txt:
            stats["price_outside"] += 1
        elif "insufficient" in txt:
            stats["insufficient"] += 1
        elif "UNVERIFIED" in txt:
            stats["unverified"] += 1
        else:
            stats["filters_failed"] += 1
        if "outside the target band" not in txt:
            stats["priced"] += 1
        if res["pass"] or (show_all and res.get("p_fav") is not None):
            a, b = engine.resolve(it["home"]), engine.resolve(it["away"])
            rows.append({"time": it["time"], "competition": it["competition"], "competition_label": it["competition_label"], "home": it["home"], "away": it["away"],
                         "match": f"{it['home']} vs {it['away']}", "odds": it["odds"], "gate": res, "meta_extra": _meta(engine, res, a, b),
                         "card": {"market": "1" if res["side"] == "home" else "2", "prob": res["p_fav"]}, "selection": {"confidence": res["p_fav"], "side": res["side"]}})
    rows.sort(key=lambda m: -m["card"]["prob"])
    capped = rows[max_selections:] if not show_all else []
    rows = rows[:max_selections] if not show_all else rows
    rows.sort(key=lambda m: m["time"])
    lines = []
    for m in rows:
        g = m["gate"]
        lines.append(f"{m['time']} {m['match']} — {m['card']['market']} {m['card']['prob'] * 100:.0f}% @ {g['price']:.2f} (break-even {100 / g['price']:.1f}%)")
        lines += [f"  {'✅' if f['passed'] else '❌'} {f['label']}: {f['value']:.2f} {f['op']} {f['threshold']:.2f}" for f in g["filters"]]
    return {"mode": "twoway", "sport": sport, "rank_by": "time", "ranked_fixtures": rows, "no_bet_day": not rows, "gate_stats": stats, "max_selections": max_selections,
            "capped_out": [m["match"] for m in capped], "price_target": price, "price_tol": tol, "warnings": [], "report_text": "\n".join(lines) or "NO BET DAY",
            "summary": {"total_fixtures": parsed["fixtures_count"], "ranked_count": len(rows), "qualified_count": len(rows), "scored_count": stats["evaluated"]},
            "threshold": 0.0, "price_floor": 1.0}
