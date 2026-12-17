import pathlib
from html.parser import HTMLParser

import pytest

import ui
from scanner import profile as PR
from scanner.combined import run_both
from scanner.drawmodel import DrawScanner
from scanner.formmodel import FormModel, FormPredictor, load_history

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "fd_2025-26_2026-27.csv"
VOID = {"meta", "br", "input", "img", "hr", "link"}


def balanced(html: str) -> bool:
    class P(HTMLParser):
        def __init__(s):
            super().__init__()
            s.stack, s.bad = [], False

        def handle_starttag(s, t, a):
            if t not in VOID:
                s.stack.append(t)

        def handle_endtag(s, t):
            if t in VOID:
                return
            if not s.stack or s.stack[-1] != t:
                s.bad = True
            if t in s.stack:
                while s.stack and s.stack.pop() != t:
                    pass
    p = P()
    p.feed(html)
    return not p.bad and not p.stack


def test_grades_follow_the_league_ranking():
    assert PR._grade(0.95) == "Excellent" and PR._grade(0.7) == "Good" and PR._grade(0.5) == "Average" and PR._grade(0.3) == "Poor" and PR._grade(0.05) == "Bad"
    assert PR._grade(0.1, invert=True) == "Lesser" and PR._grade(0.5, invert=True) == "Average" and PR._grade(0.9, invert=True) == "Plenty"
    assert PR._grade(None) == "No data" and PR._pct(3, [1, 2, 3, 4, 5]) == pytest.approx(0.5) and PR._pct(3, [1, 2]) is None


@pytest.mark.skipif(not DATA.exists(), reason="history not present")
def test_profile_has_the_nine_indicators_in_the_recommended_format():
    fp = FormPredictor(FormModel.load(ROOT / "form_model.json"), load_history([DATA]))
    pr = PR.fixture_profile(fp, "Arsenal", "Chelsea")
    assert [r[0] for r in pr["home"]["rows"]] == PR.ROWS == [r[0] for r in pr["away"]["rows"]]
    allowed = {"Excellent", "Good", "Average", "Poor", "Bad", "Lesser", "Plenty", "No data"}
    assert all(r[1] in allowed for t in ("home", "away") for r in pr[t]["rows"])
    assert all(pr[t]["rows"][i][1] in {"Lesser", "Average", "Plenty", "No data"} for t in ("home", "away") for i in (5, 6))     # fouls, cards
    txt = PR.profile_text(pr).splitlines()
    assert txt[0] == "√HOME TEAM (Arsenal)" and txt[1].startswith("- Goal record: ") and "√AWAY TEAM (Chelsea)" in txt
    assert pr["alignment"]["of"] == 9 and 0 <= pr["alignment"]["home_strong"] <= 9
    assert PR.fixture_profile(fp, "Arsenal", "Barcelona") is None


class StubDriver:
    def __init__(self, p):
        self.p = p

    def predict(self, feats, odds):
        return self.p

    def explain(self, feats, odds):
        return [{"driver": "Evenly matched (market)", "value": 0.05, "state": "yes"}]


class StubForm:
    def features_for(self, home, away, min_games=3):
        return ({}, "E1") if home != "Nobody" else None


def test_draw_scanner_line_is_strict_with_a_watchlist_below_it():
    odds = (2.5, 3.2, 3.0)
    assert DrawScanner(StubDriver(0.45), StubForm()).predict_fixture("A", "B", odds)["qualified"]
    exactly = DrawScanner(StubDriver(0.40), StubForm()).predict_fixture("A", "B", odds)
    assert not exactly["qualified"] and exactly["watch"]                      # "40% above" is strictly above
    w = DrawScanner(StubDriver(0.33), StubForm()).predict_fixture("A", "B", odds)
    assert not w["qualified"] and w["watch"] and "watchlist" in w["reason"]
    low = DrawScanner(StubDriver(0.20), StubForm()).predict_fixture("A", "B", odds)
    assert not low["qualified"] and not low["watch"]
    assert DrawScanner(StubDriver(0.33), StubForm()).predict_fixture("A", "B", odds, draw_min=0.30)["qualified"]   # adjustable line
    assert DrawScanner(StubDriver(0.45), StubForm()).predict_fixture("Nobody", "B", odds) is None
    assert "no 1X2 odds" in DrawScanner(StubDriver(0.45), StubForm()).predict_fixture("A", "B", None)["reason"]


TXT = ('ENGLAND: Championship\n17:30 Even - Match  -  [ 2.60 | 3.20 | 2.80 ]\n12:00 <img src=x onerror=alert(1)> - Evil  -  [ 1.20 | 6.00 | 12.00 ]\n'
       "09:15 Plain - Home  -  [ 3.00 | 3.30 | 2.30 ]")


class WatchDraw:
    def predict_fixture(self, home, away, odds, draw_min=None):
        if not odds:
            return None
        return {"div": "E1", "league": "English Championship", "prob": 0.33, "odds": odds[1], "implied": 1 / odds[1], "edge": 0.33 - 1 / odds[1],
                "fair_odds": round(1 / 0.33, 2), "qualified": False, "watch": True, "reason": "watchlist", "stake": 0.0,
                "drivers": [{"driver": "Evenly matched (market)", "value": 0.05, "state": "yes"}, {"driver": "Low combined scoring", "value": 3.0, "state": "against"}]}


def a_rows(res):
    return [p["legs"] for p in res["panels"] if p.get("legs")]


def test_dashboard_structure_order_escaping_and_filters():
    r = run_both(TXT, min_threshold=0.0, selection_source="odds_first", draw=WatchDraw(), show_only_qualified=False)
    html = ui.render_results(r, 0.2, 0.0, display="detail")
    assert balanced(html) and "Fixtures by kickoff time" in html and "Scanner 1" in html and "Scanner 2" in html and "Scanner 3" in html
    seg = html[html.index("Fixtures by kickoff time"):]
    assert seg.index("09:15") < seg.index("12:00") < seg.index("17:30")                          # kickoff order on screen
    assert "&lt;img src=x onerror=alert(1)&gt;" in html and "<img src=x" not in html            # user text is escaped
    assert 'class="price p-low"' in html and 'class="ring"' in html and "HIGHLY EXPECTED 50–100%" in html and "WATCHLIST" in html
    assert "✓ Evenly matched" in html and "✗ Low combined scoring" in html
    q = run_both(TXT, min_threshold=0.0, selection_source="odds_first", draw=WatchDraw(), show_only_qualified=True)
    assert [m["match"] for m in q["ranked_fixtures"]] == ["Even vs Match"] and q["summary"]["qualified_regular"] == 1       # 27.6% All3, legs 1.43 / 1.35 / 1.29
    nothing = ("ENGLAND: Championship\n12:00 Big - Small  -  [ 1.20 | 6.00 | 12.00 ]\n09:15 Plain - Home  -  [ 3.00 | 3.30 | 2.30 ]")
    filtered = run_both(nothing, min_threshold=0.0, selection_source="odds_first", draw=WatchDraw(), show_only_qualified=True)
    page = ui.render_results(filtered, 0.2, 0.0, display="detail")
    assert balanced(page) and "No fixture meets the scanner rules" in page and "Closest misses" in page
    assert "Draw watchlist" in page and filtered["summary"]["watch_draw"] == 2 and filtered["near_misses"]
    assert all(ls["price"] >= 1.01 for m in a_rows(filtered) for ls in m)


def test_report_text_and_summary_counts():
    r = run_both(TXT, min_threshold=0.0, selection_source="odds_first", draw=WatchDraw(), show_only_qualified=False)
    rep = r["report_text"]
    assert "SCANNER 1 · 1X · Home +1.5 · Under 2.5" in rep and "SCANNER 2 · 1X · 12 · Over 1.5" in rep and "SCANNER 3 · Draw: rating 33.0%" in rep
    s = r["summary"]
    assert s["scored_count"] == 3 and s["ranked_count"] == 3 and s["watch_draw"] == 3 and s["highly_expected"] == 0


def test_form_has_the_settings_the_app_reads():
    html = ui.render_form(0.20, 0.20, 6.0)
    assert balanced(html)
    for name in ("raw_text", "mode", "selection_source", "threshold", "price_floor", "draw_min", "show", "use_feed", "log_picks", "min_threshold", "max_xg", "qualify_by",
                 "gate", "max_selections", "rules_venue"):
        assert f'name="{name}"' in html
    assert 'value="1.00"' in html and 'value="0.40"' in html and 'value="qualified"' in html and 'value="both"' in html
    assert balanced(ui.render_error("<b>x</b>")) and "&lt;b&gt;x&lt;/b&gt;" in ui.render_error("<b>x</b>")


def test_gate_dashboard_selection_verification_and_no_bet_day():
    from tests.test_favorites import FP, FX, PROBS, ready
    fp = FP(ready().engine, PROBS)
    sel = run_both(FX, form=fp, selection_source="odds_first", min_threshold=0.0, gate="strict")
    page = ui.render_results(sel, 0.2, 0.0, display="detail")
    assert balanced(page) and "Home Win · F" in page and "BANKER" in page and "Filter verification · PASS" in page and "RESULT: PASS" in page
    assert "matches counted" in page and "Stage 2" in page and "Scanner probabilities (information)" in page and "Passed strict favourite filter" in page
    assert "Home Win + Over 2.5" in page and "from the pasted page" in page and "Max <b>3</b> per day" in page
    nb = run_both(FX, form=fp, selection_source="odds_first", min_threshold=0.0, gate="both")
    page = ui.render_results(nb, 0.2, 0.0, display="detail")
    assert balanced(page) and "NO BET DAY" in page and "do not force a bet" in page and "Passed the strict favourite filter, failed the eight rules" in page
    assert "F vs U" in page and "insufficient sample" in page
    form = ui.render_form(0.2, 0.2, 6.0)
    assert 'name="gate"' in form and 'name="max_selections"' in form and 'value="both"' in form and "Advanced (information settings" in form


def test_compact_results_list_matches_the_requested_format():
    from tests.test_favorites import FP, FX, PROBS, ready
    eng = ready().engine
    eng.table[("2026/27", "E0")]["F"] = [22, 30, 2, 10]          # goal difference +28
    eng.table[("2026/27", "E0")]["U"] = [4, 6, 20, 10]           # goal difference -14
    fx = "SAUDI ARABIA: Saudi Professional League\n17:00 F - U  -  [ 1.45 | 4.50 | 7.00 ]"
    r = run_both(fx, form=FP(eng, PROBS), selection_source="odds_first", min_threshold=0.0, gate="strict")
    page = ui.render_results(r, 0.2, 0.0)
    assert balanced(page) and "showing qualified matches only." in page and "1 Qualified" in page
    assert 'class="ct">F vs U<' in page and "17:00 (Upcoming) • SAUDI ARABIA: Saudi Professional League • GD +28 vs -14" in page
    assert '<span class="cb">1</span><span class="cp">72%</span>' in page
    for clutter in ("Design rules", "Filter verification", "Team profile", "Scanner probabilities", "Read before you stake", "Statistical coverage", "Stage 2", "ALL RULES"):
        assert clutter not in page
    nb = ui.render_results(run_both(fx, form=FP(eng, PROBS), selection_source="odds_first", min_threshold=0.0, gate="both"), 0.2, 0.0)
    assert "0 Qualified" in nb and "NO BET DAY" in nb and balanced(nb)
    assert "Design rules" in ui.render_results(r, 0.2, 0.0, display="detail") or "Filter verification" in ui.render_results(r, 0.2, 0.0, display="detail")


def test_compact_list_order_badges_and_scanner_markets():
    txt = ("ENGLAND: League Two\n21:00 Even - Match  -  [ 2.60 | 3.20 | 2.80 ]\n13:00 Plain - Home  -  [ 3.00 | 3.30 | 2.30 ]")
    r = run_both(txt, min_threshold=0.0, selection_source="odds_first", show_only_qualified=False, price_floor=1.0)
    by_time = ui.render_results(r, 0.2, 0.0, sort="time")
    assert by_time.index("13:00 (Upcoming)") < by_time.index("21:00 (Upcoming)")                      # kickoff order on request
    assert "ENGLAND: League Two" in by_time                                                            # the competition keeps the casing of the pasted page
    assert "GD" not in by_time.split('class="cwrap"')[1]                                              # no goal-difference text when the league is not covered
    assert any(f'<span class="cb">{lab}</span>' in by_time for lab in ("1X &amp; U2.5", "1 &amp; O1.5", "X"))
    by_prob = ui.render_results(r, 0.2, 0.0)                                                          # default order: highest probability first
    probs = [int(x) for x in __import__("re").findall(r'class="cp">(\d+)%', by_prob)]
    assert probs == sorted(probs, reverse=True) and len(probs) == 2
