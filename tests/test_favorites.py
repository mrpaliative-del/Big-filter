import pandas as pd
import pytest

from scanner import favorites as FV
from scanner import rules as RULES
from scanner.combined import run_both
from scanner.features import FeatureEngine

SEASON, DIV = "2026/27", "E0"
D0 = pd.Timestamp("2026-08-01")


class FP:
    def __init__(self, eng, probs=None):
        self.engine, self.div_latest, self._probs = eng, {DIV: SEASON}, probs

    def resolve(self, n):
        return n if n in self.engine.loc else None

    def predict_fixture(self, home, away, min_games=3):
        return self._probs

    def skip_reason(self, *a, **k):
        return "stub"


def league(extra_teams=6, mp=10):
    """A verifiable league: 8 teams, equal games played. F is #1, U is last."""
    eng = FeatureEngine()
    teams = ["F", "U"] + [f"T{i}" for i in range(extra_teams)]
    pts = {"F": 22, "U": 4, **{f"T{i}": 18 - 2 * i for i in range(extra_teams)}}
    for t in teams:
        eng.loc[t] = (SEASON, DIV, D0)
        eng.table[(SEASON, DIV)][t] = [pts[t], 10, 10, mp]
    return eng


def log(eng, team, entries, season=SEASON):
    """entries: (venue, goals for, goals against)."""
    eng.season_log[(season, DIV, team)] = [(v, g, c, D0 + pd.Timedelta(days=i), f"Opp{i}") for i, (v, g, c) in enumerate(entries)]


FAV_HOME = [("h", 2, 1), ("h", 2, 1), ("h", 2, 2), ("h", 2, 1), ("h", 1, 2)]          # at home: GF 9/5 = 1.80, GA 7/5 = 1.40
FAV_AWAY = [("a", 1, 1)] * 5
UND_AWAY = [("a", 1, 3), ("a", 2, 2), ("a", 1, 3), ("a", 2, 3), ("a", 1, 2)]           # away: GF 7/5 = 1.40, GA 13/5 = 2.60
UND_HOME = [("h", 1, 1)] * 5


def ready(fav_home=FAV_HOME, und_away=UND_AWAY):
    eng = league()
    log(eng, "F", FAV_AWAY + fav_home)
    log(eng, "U", UND_HOME + und_away)
    return FP(eng)


def test_data_tiers_and_the_venue_fallback():
    eng = FeatureEngine()
    log(eng, "X", [("h", 1, 0)] * 4)
    s = FV.team_sample(eng, SEASON, DIV, "X", "h")
    assert s["basis"] == "REJECT" and s["tier"] == 1 and "insufficient sample: 4" in s["reason"] and s["gf"] is None
    log(eng, "X", [("h", 2, 0), ("a", 0, 1)] * 4)                                       # 8 games: OVERALL, home and away together
    s = FV.team_sample(eng, SEASON, DIV, "X", "h")
    assert s["basis"] == "OVERALL (Tier 2)" and s["tier"] == 2 and s["gf"] == 1.0 and len(s["counted"]) == 8
    log(eng, "X", [("h", 2, 0)] * 6 + [("a", 0, 1)] * 6)                                # 12 games, 6 at home: VENUE-SPECIFIC
    s = FV.team_sample(eng, SEASON, DIV, "X", "h")
    assert s["basis"].startswith("VENUE-SPECIFIC — home games only") and s["tier"] == 3 and s["gf"] == 2.0 and len(s["counted"]) == 6
    assert FV.team_sample(eng, SEASON, DIV, "X", "a")["gf"] == 0.0                       # the away team's basis is its away games
    log(eng, "X", [("h", 2, 0)] * 3 + [("a", 0, 1)] * 9)                                # 12 games but only 3 at home: FALLBACK, last 10 overall
    s = FV.team_sample(eng, SEASON, DIV, "X", "h")
    assert s["basis"] == "FALLBACK TO OVERALL (<5 venue matches)" and len(s["counted"]) == 10 and s["gf"] == pytest.approx(0.2)
    log(eng, "X", [("h", 3, 0)] * 12)                                                   # tier 2 caps at the last 10; tier 3 uses every venue match
    assert len(FV.team_sample(eng, SEASON, DIV, "X", "a")["counted"]) == 10


def test_a_home_favourite_that_meets_every_locked_threshold_passes_and_blocks_blending():
    fp = ready()
    log(fp.engine, "F", [("h", 0, 5)] * 10, season="2025/26")                          # last season's games must never be counted
    r = FV.evaluate_side(fp, "F", "U", "home")
    assert r["result"] == "PASS" and not r["failed"] and r["home_sample"]["games"] == 10
    assert r["home_sample"]["basis"].startswith("VENUE-SPECIFIC") and r["away_sample"]["basis"].startswith("VENUE-SPECIFIC — away games only")
    v = {f["label"]: f for f in r["filters"]}
    assert v["Favorite average goals scored"]["value"] == pytest.approx(1.8) and v["Underdog average goals conceded"]["value"] == pytest.approx(2.6)
    assert v["Favorite league position"]["value"] == 1 and v["Favorite above opponent"]["value"] == (1, 8)
    assert all("2025" not in c for c in r["home_sample"]["counted"]) and len(r["home_sample"]["counted"]) == 5


@pytest.mark.parametrize("home_entries,label", [
    ([("h", 2, 1), ("h", 2, 1), ("h", 2, 2), ("h", 1, 1), ("h", 1, 2)], "Favorite average goals scored"),                # GF 8/5 = 1.6
    ([("h", 2, 2), ("h", 2, 2), ("h", 2, 2), ("h", 2, 1), ("h", 1, 1)], "Favorite average goals conceded"),             # GA 8/5 = 1.6
])
def test_each_favourite_goal_filter_rejects_without_compensation(home_entries, label):
    r = FV.evaluate_side(ready(fav_home=[("h", g, c) for _, g, c in home_entries]), "F", "U", "home")
    assert r["result"] == "REJECT" and label in r["failed"]


def test_underdog_filters_and_table_filters():
    leaky_not_enough = [("a", 1, 3), ("a", 2, 2), ("a", 1, 3), ("a", 2, 2), ("a", 1, 2)]            # GA 12/5 = 2.4 < 2.5
    assert "Underdog average goals conceded" in FV.evaluate_side(ready(und_away=leaky_not_enough), "F", "U", "home")["failed"]
    scoring = [("a", 2, 3), ("a", 2, 3), ("a", 2, 3), ("a", 1, 2), ("a", 1, 2)]                      # GF 8/5 = 1.6 > 1.5
    assert "Underdog average goals scored" in FV.evaluate_side(ready(und_away=scoring), "F", "U", "home")["failed"]
    fp = ready()
    fp.engine.table[(SEASON, DIV)]["F"] = [8, 10, 10, 10]                                              # F drops to 7th: out of the top 5
    r = FV.evaluate_side(fp, "F", "U", "home")
    assert "Favorite league position" in r["failed"] and r["result"] == "REJECT"
    fp.engine.table[(SEASON, DIV)]["U"] = [30, 10, 10, 10]                                             # the underdog sits above the favourite
    assert "Favorite above opponent" in FV.evaluate_side(fp, "F", "U", "home")["failed"]


def test_unverifiable_data_is_rejected_not_estimated():
    fp = ready()
    assert "UNVERIFIED" in FV.evaluate_side(fp, "F", "Nobody FC", "home")["failed"][0]
    small = ready()
    del small.engine.table[(SEASON, DIV)]["T5"], small.engine.table[(SEASON, DIV)]["T4"]            # only 6 teams in the table
    assert "UNVERIFIED" in FV.evaluate_side(small, "F", "U", "home")["failed"][0]
    gap = ready()
    gap.engine.table[(SEASON, DIV)]["T1"] = [10, 5, 5, 4]                                              # a team 6 matches behind the others: results incomplete
    assert "incomplete" in FV.evaluate_side(gap, "F", "U", "home")["failed"][0]
    few = ready()
    log(few.engine, "F", FAV_HOME[:3])
    r = FV.evaluate_side(few, "F", "U", "home")
    assert r["result"] == "REJECT" and "insufficient sample" in r["failed"][0]
    other = ready()
    other.engine.loc["U"] = (SEASON, "E1", D0)
    assert "different division" in FV.evaluate_side(other, "F", "U", "home")["failed"][0] or "not in the same division" in FV.evaluate_side(other, "F", "U", "home")["failed"][0]


def test_an_away_favourite_mirrors_the_filters_and_exactly_one_side_may_pass():
    eng = league()
    log(eng, "U", UND_HOME + FAV_HOME[:0] + [("a", g, c) for _, g, c in FAV_HOME])                    # the AWAY team is the strong one (U is away here)
    log(eng, "F", [("h", g, c) for _, g, c in UND_AWAY[:0]] + [("h", 1, 3), ("h", 2, 2), ("h", 1, 3), ("h", 2, 3), ("h", 1, 2)] + [("a", 1, 1)] * 5)
    eng.table[(SEASON, DIV)]["U"] = [22, 10, 10, 10]
    eng.table[(SEASON, DIV)]["F"] = [4, 10, 10, 10]
    fp = FP(eng)
    sf = FV.strict_filter(fp, "F", "U")                                                                # F at home (weak, leaky), U away (strong)
    assert sf["pass"] and sf["side"] == "away" and sf["result"] == "PASS" and sf["favorite_team"] == "U"
    assert not FV.evaluate_side(fp, "F", "U", "home")["result"] == "PASS"
    assert not FV.strict_filter(ready(), "U", "F")["pass"]                                             # the strong team away at the weak one's ground: swap roles


def test_verification_block_follows_the_required_format():
    fp = ready()
    txt = FV.verification_text(FV.strict_filter(fp, "F", "U"), "F", "U")
    for needle in ("Match: F vs U", "FILTER VERIFICATION", "Games played (current-season league): Home team 10 | Away team 10", "Data basis used:",
                   "VENUE-SPECIFIC — home games only (Tier 3)", "Rule 1 — Current League Sample", "Zero Blending Check: Previous-season matches used: NO ✅",
                   "Zero Placeholders Check", "Favorite average goals scored: 1.80 >= 1.8 ✅", "Favorite league position: #1, Top 5 ✅",
                   "Favorite above opponent: YES ✅ (favorite position 1, underdog position 8)", "RESULT: PASS"):
        assert needle in txt
    rej = FV.verification_text(FV.strict_filter(ready(fav_home=[("h", 0, 0)] * 5), "F", "U"), "F", "U")
    assert "RESULT: REJECT" in rej and "❌" in rej


FX = "ENGLAND: Premier League\n15:00 F - U  -  [ 1.45 | 4.50 | 7.00 ]"
PROBS = {"home": 0.72, "away": 0.10, "homeo25": 0.48, "awayo25": 0.04}


def test_gate_modes_selection_fields_and_no_bet_day():
    fp = FP(ready().engine, PROBS)
    s = run_both(FX, form=fp, selection_source="odds_first", min_threshold=0.0, gate="strict")
    m = s["ranked_fixtures"][0]
    sel = m["selection"]
    assert [x["match"] for x in s["ranked_fixtures"]] == ["F vs U"] and not s["no_bet_day"] and s["gate_stats"]["strict_pass"] == 1
    assert sel["market"] == "Home Win" and sel["confidence"] == 0.72 and sel["odds"] == 1.45 and sel["bet_type"] == "BANKER" and sel["team"] == "F"
    assert sel["expected_total"] == pytest.approx((1.8 + 2.6) / 2 + (1.4 + 1.4) / 2) and sel["over25"] == 0.48            # expected total 3.6 >= 3.0: the Over 2.5 combination is offered
    rep = s["report_text"]
    for needle in ("Match: F vs U", "Favorite: Home (F)", "Market Selection: Home Win", "Confidence: 72%", "Odds: 1.45", "Bet Type: BANKER", "FILTER VERIFICATION", "RESULT: PASS", "Stage 2"):
        assert needle in rep
    both = run_both(FX, form=fp, selection_source="odds_first", min_threshold=0.0, gate="both")
    assert both["no_bet_day"] and both["ranked_fixtures"] == [] and both["report_text"].startswith("NO BET DAY")
    assert both["gate_near_strict"] and both["gate_near_strict"][0]["match"] == "F vs U"                                # passed strict, failed the eight rules
    assert both["gate_stats"]["strict_pass"] == 1 and both["gate_stats"]["both"] == 0


def test_over_25_is_offered_only_when_the_goal_profile_supports_it_and_the_cap_is_three(monkeypatch):
    fp = FP(ready().engine, PROBS)
    s = run_both(FX, form=fp, selection_source="odds_first", min_threshold=0.0, gate="strict", over25_total=3.0)
    assert s["ranked_fixtures"][0]["selection"]["over25"] == 0.48 and "Home Win + Over 2.5 (48%)" in s["report_text"]
    assert run_both(FX, form=fp, selection_source="odds_first", min_threshold=0.0, gate="strict", over25_total=5.0)["ranked_fixtures"][0]["selection"]["over25"] is None
    txt = "ENGLAND: Premier League\n" + "\n".join(f"1{i}:00 F{i} - U{i}  -  [ 1.5 | 4.0 | 7.0 ]" for i in range(5))
    confs = iter([0.55, 0.9, 0.7, 0.65, 0.8])

    def fake_gate(form, item, gate, venue, th):
        sf = {"pass": True, "side": "home", "result": "PASS", "failed": [], "filters": [], "checks": {"divisions": True, "positions": True, "averages": True},
              "league": "England Premier League"}
        return {"strict": sf, "strict_pass": True, "side": "home", "rules": None, "rules_pass": True, "rules_side": "home", "favorite_side": "home", "pass": True}

    class Many(FP):
        def predict_fixture(self, home, away, min_games=3):
            return {"home": next(confs), "away": 0.1, "homeo25": 0.3, "awayo25": 0.0}

    import scanner.combined as C
    monkeypatch.setattr(C, "_gate_fixture", fake_gate)
    r = run_both(txt, form=Many(ready().engine), selection_source="odds_first", min_threshold=0.0, gate="strict")
    kept = sorted(m["selection"]["confidence"] for m in r["ranked_fixtures"])
    assert kept == [0.7, 0.8, 0.9] and len(r["capped_out"]) == 2 and r["max_selections"] == 3                        # top 3 by confidence, shown in kickoff order
    assert [m["time"] for m in r["ranked_fixtures"]] == sorted(m["time"] for m in r["ranked_fixtures"])
