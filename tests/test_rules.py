import pandas as pd
import pytest

import ui
from scanner import rules as R
from scanner.combined import run_both
from scanner.features import FeatureEngine


class FP:
    """Predictor stand-in exposing what the rules need: resolve() and an engine; it cannot score fixtures itself."""
    def __init__(self, eng):
        self.engine = eng

    def resolve(self, n):
        return n if n in self.engine.loc else None

    def predict_fixture(self, *a, **k):
        return None

    def skip_reason(self, *a, **k):
        return "stub"


def engine(home_matches, away_matches, home="H", away="A", extra_any_venue=None):
    """home_matches / away_matches: (goals for, goals against, shots) of the team at ITS venue."""
    eng, n = FeatureEngine(), [0]

    def d():
        n[0] += 1
        return pd.Timestamp("2026-08-01") + pd.Timedelta(days=n[0])

    for i, (g, c, sh) in enumerate(home_matches):
        eng.update(home, f"X{i}", g, c, "2026/27", "E0", d(), hs=sh, hst=4, as_=8, ast=3)
    for i, (g, c, sh) in enumerate(away_matches):
        eng.update(f"Y{i}", away, c, g, "2026/27", "E0", d(), hs=8, hst=3, as_=sh, ast=4)
    for g, c, sh in (extra_any_venue or []):                                           # later matches at the OTHER venue
        eng.update(f"Z{g}{c}", home, c, g, "2026/27", "E0", d(), hs=8, hst=3, as_=sh, ast=4)
    return eng


GOOD_H = [(3, 0, 12)] * 5            # form 100%, scored 3.0, conceded 0.0, conversion 25%
GOOD_A = [(0, 2, 10)] * 5            # form 0%, scored 0.0, conceded 2.0, conversion 0%


def test_an_aligned_fixture_passes_all_eight_rules_with_exact_values():
    ev = R.evaluate(FP(engine(GOOD_H, GOOD_A)), "H", "A")
    v = {r["id"]: r["value"] for r in ev["rules"]}
    assert v == {"home_form_pct": 100.0, "away_form_pct": 0.0, "home_scored": 3.0, "away_scored": 0.0, "home_conceded": 0.0, "away_conceded": 2.0,
                 "home_conv_pct": 25.0, "away_conv_pct": 0.0}
    assert ev["core_pass"] and ev["all_pass"] and ev["passed_count"] == 8 and ev["cond_evaluated"] == 2


def test_thresholds_are_inclusive_at_the_boundary():
    h = [(3, 0, 12), (3, 0, 12), (3, 0, 12), (0, 1, 12), (1, 1, 12)]                  # 7 pts = 46.7%
    th = {"home_form_min": 46.0}
    assert R.evaluate(FP(engine(h, GOOD_A)), "H", "A", thresholds=th)["rules"][0]["passed"] is True
    exact = [(2, 1, 12)] * 3 + [(0, 1, 12)] * 2                                        # 9 pts = exactly 60%, scored 1.2
    ev = R.evaluate(FP(engine(exact, GOOD_A)), "H", "A")
    assert ev["rules"][0]["value"] == 60.0 and ev["rules"][0]["passed"] is True        # >= 60 passes at exactly 60
    away40 = [(1, 0, 10), (1, 0, 10), (0, 1, 10), (0, 1, 10), (0, 1, 10)]               # the away side wins 2 of 5 = 6 pts = exactly 40%
    assert R.evaluate(FP(engine(GOOD_H, [(1, 0, 10)] * 2 + [(0, 1, 10)] * 3)), "H", "A")["rules"][1]["value"] == 40.0
    assert R.evaluate(FP(engine(GOOD_H, [(1, 0, 10)] * 2 + [(0, 1, 10)] * 3)), "H", "A")["rules"][1]["passed"] is True     # <= 40 passes at exactly 40
    # conceded: 0.8 passes (<= 0.90), 1.0 fails
    assert R.evaluate(FP(engine([(3, 1, 12)] + [(3, 0, 12)] * 4, GOOD_A)), "H", "A")["rules"][4]["passed"] is True
    assert R.evaluate(FP(engine([(3, 1, 12)] * 5, GOOD_A)), "H", "A")["rules"][4]["passed"] is False


def test_each_core_rule_can_block_alignment():
    bad_home_scoring = [(2, 0, 12)] * 5                                                # scored 2.0 < 2.40
    ev = R.evaluate(FP(engine(bad_home_scoring, GOOD_A)), "H", "A")
    assert not ev["core_pass"] and ev["core_passed"] == 5 and ev["rules"][2]["passed"] is False and not ev["all_pass"]
    strong_away = [(2, 1, 10)] * 5                                                     # away wins everything and scores 2.0
    ev = R.evaluate(FP(engine(GOOD_H, strong_away)), "H", "A")
    assert not ev["all_pass"] and ev["rules"][1]["passed"] is False and ev["rules"][3]["passed"] is False


def test_shot_rules_are_conditional():
    no_shots = [(3, 0, float("nan"))] * 5
    ev = R.evaluate(FP(engine(no_shots, GOOD_A)), "H", "A")
    assert ev["rules"][6]["passed"] is None and ev["rules"][6]["value"] is None and ev["all_pass"]          # not evaluated, does not block
    two = [(3, 0, 12), (3, 0, 12)] + [(3, 0, float("nan"))] * 3
    assert R.evaluate(FP(engine(two, GOOD_A)), "H", "A")["rules"][6]["passed"] is None                    # needs at least 3 matches with shots
    low_conv = [(3, 0, 60)] * 5                                                        # 3 goals from 60 shots = 5% < 22%
    ev = R.evaluate(FP(engine(low_conv, GOOD_A)), "H", "A")
    assert ev["core_pass"] and ev["rules"][6]["passed"] is False and not ev["all_pass"]
    high_away_conv = [(2, 4, 8)] * 5                                                   # away conversion 25% > 10% (and it scores 2.0 > 1.70)
    assert R.evaluate(FP(engine(GOOD_H, high_away_conv)), "H", "A")["rules"][7]["passed"] is False


def test_needs_five_matches_and_venue_reading():
    assert R.evaluate(FP(engine(GOOD_H[:4], GOOD_A)), "H", "A") is None
    eng = engine(GOOD_H, GOOD_A, extra_any_venue=[(0, 3, 6)] * 3)                       # the home team then loses three AWAY games
    assert R.evaluate(FP(eng), "H", "A", venue_specific=True)["all_pass"]               # last 5 HOME matches are still perfect
    assert not R.evaluate(FP(eng), "H", "A", venue_specific=False)["rules"][0]["passed"]  # last 5 anywhere include the three away defeats


FX = ("ENGLAND: Premier League\n15:00 H - A  -  [ 1.30 | 5.00 | 9.00 ]\n17:30 H - Y1  -  [ 2.00 | 3.30 | 3.80 ]")


def test_require_mode_keeps_only_aligned_fixtures_and_reports_them():
    eng = engine(GOOD_H, GOOD_A)
    r = run_both(FX, form=FP(eng), selection_source="odds_first", min_threshold=0.0, rules_mode="require", price_floor=1.0)
    assert [m["match"] for m in r["ranked_fixtures"]] == ["H vs A"] and r["summary"]["rules_aligned"] >= 1 and r["rules_mode"] == "require"
    assert r["ranked_fixtures"][0]["rules"]["all_pass"]
    assert "DESIGN RULES: ALIGNED" in r["report_text"] and "✓ Home form %" in r["report_text"]
    page = ui.render_results(r, 0.2, 0.0, display="detail")
    assert "ALL RULES PASS" in page and "Design rules ·" in page and "Design-rule aligned" in page
    shown = run_both(FX, form=FP(eng), selection_source="odds_first", min_threshold=0.0, rules_mode="show", price_floor=1.0)
    assert len(shown["ranked_fixtures"]) == 2 and run_both(FX, form=FP(eng), selection_source="odds_first", min_threshold=0.0)["ranked_fixtures"][0]["rules"] is None


def test_no_aligned_fixture_shows_the_nearly_aligned_panel():
    near = engine([(2, 0, 8)] * 5, GOOD_A)                                            # fails only the home scoring rule (5 of 6)
    r = run_both(FX.replace("H - A", "H - A"), form=FP(near), selection_source="odds_first", min_threshold=0.0, rules_mode="require", price_floor=1.0)
    assert r["ranked_fixtures"] == [] and r["rules_near"] and r["rules_near"][0]["failed"] == ["Home goals scored per game"]
    page = ui.render_results(r, 0.2, 0.0, display="detail")
    assert "No fixture satisfies all the design rules" in page and "Nearly aligned" in page
