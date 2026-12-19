import io

import numpy as np
import pandas as pd
import pytest

import ui
from scanner import twoway as T
from scanner.parser import parse_fixtures
from scanner.twoway_data import GAME_COLS, basketball_games_from_csv, games_from_paste, tennis_games_from_tennis_data, update_tennis

D0 = pd.Timestamp("2026-01-05")


def test_two_way_prices_are_parsed_for_tennis_and_basketball():
    txt = ("ATP - SINGLES: Australian Open\n03:30Jannik Sinner - Tomas Machac  -  [ 1.28 | 3.70 ]\nUSA: NBA\n01:00Boston Celtics - Utah Jazz  -  [ 1.28 | 3.55 ]\n"
           "02:00LA Lakers - Chicago Bulls  -  [ 1.80 | 9.00 | 2.05 ]")
    fx = parse_fixtures(txt, two_way=True)["fixtures"]
    assert [f["odds"] for f in fx] == [(1.28, 3.7), (1.28, 3.55), (1.8, 2.05)] and fx[0]["home"] == "Jannik Sinner" and fx[0]["away"] == "Tomas Machac"
    assert parse_fixtures(txt)["fixtures"][2]["odds"] == (1.8, 9.0, 2.05)                  # football parsing is unchanged


def engine_with(sport, results, surface="Hard", spacing=10):
    """results: list of (a, b, a_win, margin_a) played `spacing` days apart."""
    eng = T.TwoWayEngine(sport)
    for i, (a, b, w, m) in enumerate(results):
        eng.update(a, b, D0 + pd.Timedelta(days=spacing * i), w, m, surface if sport == "tennis" else None, 1 if sport == "basketball" else 0, None, None, "Open")
    return eng


def test_elo_form_margin_and_head_to_head_are_computed_from_earlier_matches_only():
    res = [("Ace", f"Opp{i}", 1, 2) for i in range(8)] + [("Opp9", "Ace", 1, 1)]
    eng = engine_with("tennis", res)
    assert eng.elo["Ace"] > 1500 > eng.elo["Opp0"]
    f, raw = eng.features("Ace", "Opp0", D0 + pd.Timedelta(days=200), "Hard", 0, None)
    assert raw["win10_a"] == pytest.approx((8 + 1) / (9 + 2)) and raw["margin10_a"] == pytest.approx((8 * 2 - 1) / (9 + 3))
    assert raw["h2h"] == pytest.approx((1 + 1) / (1 + 2) - 0.5) and raw["rest_a"] == 10 and raw["n_a"] == 9
    assert f["elo_diff"] == pytest.approx(eng.elo["Ace"] - eng.elo["Opp0"]) and f["surf_diff"] > 0
    before = engine_with("tennis", res).features("Ace", "Opp0", D0 + pd.Timedelta(days=200), "Hard", 0, None)[0]
    changed = engine_with("tennis", res + [("Ace", "Opp0", 0, -2)]).features("Ace", "Opp0", D0 + pd.Timedelta(days=200), "Hard", 0, None)[0]
    assert before != changed                                                          # a later result changes later features, never earlier ones
    bb = engine_with("basketball", [("Home", "Away", 1, 9)] * 3)
    assert bb.elo["Home"] - 1500 == pytest.approx(1500 - bb.elo["Away"]) and bb.features("Home", "Away", D0 + pd.Timedelta(days=100), None, 1, None)[1]["elo_a"] > bb.elo["Home"]


class Stub:
    def __init__(self, p):
        self.p = p

    def predict(self, feats):
        return self.p


def strong_favourite(sport="tennis", spacing=10, fav_extra=None, fav="Fav", dog="Dog", surface="Hard"):
    m = 2 if sport == "tennis" else 12
    results = [(fav, f"X{i}", 1, m) for i in range(10)] + [(f"Y{i}", dog, 1, m) for i in range(10)]
    eng = T.TwoWayEngine(sport)
    for i, (a, b, w, mg) in enumerate(results):
        eng.update(a, b, D0 + pd.Timedelta(days=spacing * (i // 2) + (i % 2)), w, mg, surface if sport == "tennis" else None, 1 if (sport == "basketball" and a == fav) else 0, None, None, "Open")
    return eng


def test_strict_filter_passes_a_dominant_favourite_in_the_price_band():
    eng = strong_favourite()
    date = D0 + pd.Timedelta(days=120)
    r = T.evaluate(eng, Stub(0.86), "Fav", "Dog", date, (1.28, 3.60), "Hard", 0)
    assert r["pass"] and r["side"] == "home" and r["p_fav"] == 0.86 and not r["failed"] and len(r["filters"]) == 9
    assert any(f["label"].startswith("Model probability") and f["threshold"] == pytest.approx(1 / 1.28 + 0.02) for f in r["filters"])
    flipped = T.evaluate(eng, Stub(0.14), "Dog", "Fav", date, (3.60, 1.28), "Hard", 0)                  # the favourite listed second
    assert flipped["side"] == "away" and flipped["pass"] and flipped["p_fav"] == pytest.approx(0.86)
    assert T.evaluate(eng, Stub(0.86), "Fav", "Dog", date, (1.40, 3.0), "Hard", 0)["failed"][0].startswith("price 1.40 is outside the target band")
    assert T.evaluate(eng, Stub(0.86), "Fav", "Dog", date, (1.31, 3.4), "Hard", 0)["pass"] and not T.evaluate(eng, Stub(0.86), "Fav", "Dog", date, (1.32, 3.4), "Hard", 0)["pass"]


def test_each_requirement_can_reject_and_nothing_is_estimated():
    eng, date = strong_favourite(), D0 + pd.Timedelta(days=120)
    assert "UNVERIFIED" in T.evaluate(eng, Stub(0.86), "Nobody", "Dog", date, (1.28, 3.6))["failed"][0]
    assert "no trained model" in T.evaluate(eng, None, "Fav", "Dog", date, (1.28, 3.6))["failed"][0]
    far = D0 + pd.Timedelta(days=900)
    assert "insufficient sample" in T.evaluate(eng, Stub(0.86), "Fav", "Dog", far, (1.28, 3.6), "Hard")["failed"][0]                # nothing in the last 365 days
    low = T.evaluate(eng, Stub(0.78), "Fav", "Dog", date, (1.28, 3.6), "Hard", 0)                                                   # below break-even + 2 points (0.801)
    assert not low["pass"] and low["failed"] == ["Model probability (needs break-even + margin)"]
    busy = strong_favourite(spacing=0)                                                                                              # all matches inside a few days
    assert "Favorite matches in the last 7 days" in T.evaluate(busy, Stub(0.86), "Fav", "Dog", D0 + pd.Timedelta(days=5), (1.28, 3.6), "Hard", 0)["failed"]
    bb = strong_favourite("basketball")
    r = T.evaluate(bb, Stub(0.86), "Fav", "Dog", D0 + pd.Timedelta(days=120), (1.28, 3.6), None, 1)
    assert r["pass"] and any(f["label"].startswith("Favorite rest days") for f in r["filters"])
    bb.update("Fav", "Z", D0 + pd.Timedelta(days=100), 1, 12, None, 1, None, None, "Open")                                          # the favourite played yesterday
    b2b = T.evaluate(bb, Stub(0.86), "Fav", "Dog", D0 + pd.Timedelta(days=101), (1.28, 3.6), None, 1)
    assert "Favorite rest days (no back-to-back)" in b2b["failed"]


def test_run_twoway_selects_caps_at_three_and_feeds_the_compact_screen():
    eng = strong_favourite()
    eng.rank.update({"Fav": 3.0, "Dog": 41.0})
    txt = "ATP - SINGLES: Open\n13:30Fav - Dog  -  [ 1.28 | 3.60 ]\n15:00Fav - Dog  -  [ 1.60 | 2.40 ]"
    r = T.run_twoway(txt, "tennis", eng, Stub(0.86), as_of=D0 + pd.Timedelta(days=120))
    assert [m["match"] for m in r["ranked_fixtures"]] == ["Fav vs Dog"] and r["gate_stats"]["price_outside"] == 1 and r["gate_stats"]["passed"] == 1
    m = r["ranked_fixtures"][0]
    assert m["card"] == {"market": "1", "prob": 0.86} and m["meta_extra"] == "Rank #3 vs #41" and not r["no_bet_day"]
    page = ui.render_results(r, 0.0, 0.0)
    assert 'class="ct">Fav vs Dog<' in page and "Rank #3 vs #41" in page and '<span class="cb">1</span><span class="cp">86%</span>' in page and "1 Qualified" in page
    many = "ATP - SINGLES: Open\n" + "\n".join(f"1{i}:00Fav - Dog  -  [ 1.28 | 3.60 ]" for i in range(5))
    assert len(T.run_twoway(many, "tennis", eng, Stub(0.86), as_of=D0 + pd.Timedelta(days=120))["ranked_fixtures"]) == 3
    none = T.run_twoway(txt, "tennis", eng, Stub(0.70), as_of=D0 + pd.Timedelta(days=120))
    assert none["no_bet_day"] and "NO BET DAY" in ui.render_results(none, 0.0, 0.0)


def test_history_loaders_for_tennis_data_and_basketball_results():
    raw = pd.DataFrame({"Date": ["03/02/2025", "04/02/2025", "05/02/2025"], "Tournament": ["Open"] * 3, "Surface": ["Hard"] * 3, "Winner": ["Sinner J.", "Alcaraz C.", "Zed Z."],
                        "Loser": ["Machac T.", "Rune H.", "Yan Y."], "WRank": [1, 3, 80], "LRank": [30, 9, 90], "Wsets": [2, 2, 2], "Lsets": [0, 1, 0],
                        "Comment": ["Completed", "Completed", "Retired"], "AvgW": [1.2, 1.5, np.nan], "AvgL": [4.5, 2.7, np.nan], "PSW": [np.nan, np.nan, 1.9], "PSL": [np.nan, np.nan, 1.95]})
    g = tennis_games_from_tennis_data(raw)
    assert list(g.columns) == GAME_COLS and len(g) == 2                               # the retirement is dropped
    for _, r in g.iterrows():
        fav_won = r.A_win == 1
        assert (r.OddsA, r.OddsB) in ((1.2, 4.5), (4.5, 1.2), (1.5, 2.7), (2.7, 1.5)) and abs(r.MarginA) in (1, 2) and (r.MarginA > 0) == fav_won
    assert tennis_games_from_tennis_data(raw).equals(g)                                # deterministic orientation
    bb = basketball_games_from_csv(pd.DataFrame({"Date": ["2025-01-02"] * 3, "League": ["NBA"] * 3, "Home": ["A", "C", "E"], "Away": ["B", "D", "F"],
                                                  "HomePts": [100, 90, 80], "AwayPts": [90, 100, 80], "OddsHome": [1.3, 2.0, 1.5], "OddsAway": [3.5, 1.9, 2.6]}))
    assert len(bb) == 2 and list(bb.A_win) == [1, 0] and list(bb.MarginA) == [10, -10] and set(bb.HomeA) == {1} and bb.OddsA.tolist() == [1.3, 2.0]


def test_update_tennis_merges_downloads_and_reports_unavailable_years(tmp_path):
    raw = pd.DataFrame({"Date": ["2025-02-03"], "Tournament": ["Open"], "Surface": ["Hard"], "Winner": ["A"], "Loser": ["B"], "WRank": [1], "LRank": [2], "Wsets": [2], "Lsets": [0],
                        "Comment": ["Completed"], "AvgW": [1.3], "AvgL": [3.4]})
    buf = io.BytesIO()
    raw.to_excel(buf, index=False)

    def fake(url):
        if "2025w" in url:
            raise RuntimeError("404")
        return buf.getvalue()
    p = tmp_path / "t.csv"
    res = update_tennis(p, [2025], fetch=fake)
    assert res == {"atp-2025": 1, "wta-2025": -1} and len(pd.read_csv(p)) == 1
    assert update_tennis(p, [2025], tours=("atp",), fetch=fake) == {"atp-2025": 1} and len(pd.read_csv(p)) == 1          # no duplicates on a second run


def test_model_trains_on_a_simulated_history_and_stays_calibrated():
    rng = np.random.default_rng(3)
    skill = rng.normal(0, 1, 40)
    rows = []
    for day in range(500):
        for _ in range(4):
            a, b = rng.choice(40, 2, replace=False)
            p = 1 / (1 + np.exp(-1.2 * (skill[a] - skill[b])))
            win = rng.random() < p
            pm = float(np.clip(p + rng.normal(0, .04), .03, .97))
            inv = np.array([pm, 1 - pm]) * 1.05
            rows.append(dict(Sport="tennis", Comp="Open", Date=D0 + pd.Timedelta(days=day), A=f"P{a}", B=f"P{b}", A_win=int(win), MarginA=2 if win else -2, Surface="Hard",
                             RankA=np.nan, RankB=np.nan, OddsA=round(1 / inv[0], 2), OddsB=round(1 / inv[1], 2), HomeA=0))
    games = pd.DataFrame(rows)[GAME_COLS]
    eng, ds = T.build_dataset(games, "tennis")
    cut = ds["date"] < D0 + pd.Timedelta(days=400)
    use = ds["has_odds"].values & (ds["n_a"] >= 5).values & (ds["n_b"] >= 5).values
    model = T.train_model(ds, cut.values & use)
    t = ds[~cut.values & use]
    p = model.predict_frame(t)
    assert abs(p.mean() - t["y"].mean()) < 0.04 and 0 < p.min() and p.max() < 1
    top = p > 0.8
    assert top.sum() > 20 and abs(p[top].mean() - t["y"].values[top].mean()) < 0.10
    m = tmp = None
    import tempfile, os
    path = os.path.join(tempfile.mkdtemp(), "m.json")
    model.save(path)
    again = T.TwoWayModel.load(path)
    assert again.predict(t.iloc[0][T.FEATURES].to_dict()) == pytest.approx(model.predict(t.iloc[0][T.FEATURES].to_dict())) and T.TwoWayModel.load(path + "x") is None


BB_PASTE = """Basketball » Today » Odds
SPAIN: ACB
18:00Murcia - San Pablo Burgos  -  [ 1.17 | 5.26 ]
USA: NBA
01:00Charlotte Hornets - Oklahoma City Thunder 121-109 [ 2.48 | 1.58 ]
ARGENTINA: Liga A
01:30Regatas - Independiente de Oliva 98-94ot [ 1.55 | 2.26 ]
ARGENTINA: Liga Femenina Women - Apertura - Play Offs
22:00Obras Sanitarias W - Union Florida W  -  [ 1.62 | 2.05 ]
AUSTRIA: Zweite Liga
18:00PostponedCelovec - Steiermark  -
CHINA: WCBA Women
1st QuarterHefei W - Guangdong W 7-3 [ 1.62 | 2.22 ]
CYPRUS: Division A
15:00AEK Larnaca - Achilleas K.  -  [ - | 21.00 ]
GEORGIA: Superleague
4th QuarterTSU - Telavi 56-63 [ 1.70 | 1.97 ]
13:30CIU - Rustavi  -  [ 1.28 | 3.26 ]
BOLIVIA: Libobasquet - First round
01:00Tarija Basquet - Univ. Sucre 102-95ot"""

TN_PASTE = """Tennis » Today » Odds
EXHIBITION - MEN: World Tennis League (World), hard (indoor)
12:45Suresh D. (Ind) - Bublik A. (Kaz)  -  [ 3.24 | 1.28 ]
EXHIBITION - WOMEN: World Tennis League (World), hard (indoor)
10:30Seidel E. (Ger) - Bencic B. (Sui) 0-1
CHALLENGER MEN - SINGLES: Blumenau (Brazil), clay
15:00Kicker N. (Arg) - De La Fuente S. (Arg)  -  [ 1.26 | 3.49 ]
16:30Roca Batalla O. (Esp) - Guillen Meza A. (Ecu)  -  [ 1.36 | 2.89 ]
CHALLENGER MEN - SINGLES: Nonthaburi 4 (Thailand), hard
07:10Milic O. (Srb) - Moriya H. (Jpn) 0-2 [ 1.40 | 2.73 ]
07:55Sharipov M. (Wrl) - Trotter J. K. (Jpn) 2-0 [ 1.31 | 3.15 ]
CHALLENGER MEN - DOUBLES: Blumenau (Brazil), clay
18:00Aguilar Cardozo F./Aguilar Cardozo J. - Cigarran T./De La Fuente S.  -  [ 1.28 | 2.19 ]
ITF WOMEN - SINGLES: W15 Mogi das Cruzes 2 (Brazil), clay
16:30Tona M. (Ita) - Larraya Guidi S. A. (Arg)  -  [ 1.29 | 3.17 ]
EXHIBITION - MIXED DOUBLES: World Tennis League (World), hard (indoor)
11:15Heliovaara H./Bhamidipaty S. R. - Bencic B./Bhambri Y. 4-6
TEAMS - MIX: World Tennis League (World), hard (indoor)
LiveFalcons (Wrl) - Kites (Wrl) 7-12 [ 2.34 | 1.48 ]
13:30Eagles (Wrl) - Hawks (Wrl)  -  [ 1.28 | 3.00 ]"""


def test_basketball_page_overtime_placeholders_live_postponed_and_finished_results():
    r = parse_fixtures(BB_PASTE, two_way=True)
    fx = {f["home"]: f for f in r["fixtures"]}
    assert set(fx) == {"Murcia", "Obras Sanitarias W", "AEK Larnaca", "CIU"}                     # no overtime finals, no live, no postponed
    assert fx["AEK Larnaca"]["away"] == "Achilleas K." and fx["AEK Larnaca"]["odds"] is None       # a missing price is not glued to the name
    assert fx["Obras Sanitarias W"]["competition_label"] == "ARGENTINA: Liga Femenina Women - Apertura - Play Offs" and fx["CIU"]["odds"] == (1.28, 3.26)
    done = {(x["home"], x["away"]): x for x in r["results"]}
    assert set(done) == {("Charlotte Hornets", "Oklahoma City Thunder"), ("Regatas", "Independiente de Oliva"), ("Tarija Basquet", "Univ. Sucre")}
    assert done[("Regatas", "Independiente de Oliva")]["overtime"] and done[("Regatas", "Independiente de Oliva")]["home_score"] == 98
    assert done[("Charlotte Hornets", "Oklahoma City Thunder")]["odds"] == (2.48, 1.58) and r["skipped_postponed"] == 1
    g = games_from_paste(BB_PASTE, "basketball", "2026-12-19")
    assert len(g) == 3 and set(g.HomeA) == {1} and g.loc[g.A == "Regatas", "A_win"].iloc[0] == 1 and g.loc[g.A == "Charlotte Hornets", "MarginA"].iloc[0] == 12


def test_tennis_headers_names_surfaces_and_final_scores():
    from scanner.tennis_format import clean_player, parse_tennis_header, tennis_key, valid_tennis_final
    i = parse_tennis_header("CHALLENGER MEN - SINGLES: Blumenau (Brazil), clay")
    assert (i["tour"], i["singles"], i["scannable"], i["surface"], i["tournament"]) == ("CHALLENGER", True, True, "Clay", "Blumenau")
    assert parse_tennis_header("ITF WOMEN - SINGLES: W15 Hua Hin 2 (Thailand), hard (indoor)")["surface"] == "Hard"
    assert not parse_tennis_header("CHALLENGER MEN - DOUBLES: Blumenau (Brazil), clay")["scannable"]
    assert not parse_tennis_header("EXHIBITION - MEN: World Tennis League (World), hard (indoor)")["scannable"] and not parse_tennis_header("TEAMS - MIX: X (World), hard")["scannable"]
    assert clean_player("Bublik A. (Kaz)") == "Bublik A." and tennis_key("Ficovich J. P. (Arg)") == tennis_key("Ficovich J.P.")
    assert [valid_tennis_final(a, b) for a, b in ((2, 0), (1, 2), (3, 1), (0, 1), (4, 6), (1, 0), (2, 2))] == [True, True, True, False, False, False, False]


def test_tennis_page_ingests_only_real_singles_finals_with_surface_and_clean_names(tmp_path):
    g = games_from_paste(TN_PASTE, "tennis", "2026-12-19")
    assert sorted(zip(g.A, g.B)) == [("Milic O.", "Moriya H."), ("Sharipov M.", "Trotter J. K.")]            # live 0-1, exhibition, doubles and teams are dropped
    assert set(g.Surface) == {"Hard"} and set(g.Comp) == {"Nonthaburi 4"} and g.loc[g.A == "Milic O.", "A_win"].iloc[0] == 0 and g.OddsA.tolist() == [1.4, 1.31]
    from scanner.twoway_data import ingest_paste
    p = tmp_path / "t.csv"
    assert ingest_paste(p, TN_PASTE, "tennis", "2026-12-19") == 2 and ingest_paste(p, TN_PASTE, "tennis", "2026-12-19") == 0
    assert len(pd.read_csv(p)) == 2


def test_tennis_scan_uses_header_surface_and_skips_doubles_exhibitions_and_teams():
    eng = strong_favourite(fav="Kicker N.", dog="De La Fuente S.", surface="Clay")
    eng.rank.update({"Kicker N.": 210.0, "De La Fuente S.": 480.0})
    r = T.run_twoway(TN_PASTE, "tennis", eng, Stub(0.86), as_of=D0 + pd.Timedelta(days=120))
    assert r["gate_stats"]["skipped_format"] == 3                                                    # exhibition singles, challenger doubles, team event
    assert [m["match"] for m in r["ranked_fixtures"]] == ["Kicker N. vs De La Fuente S."]            # the Clay context applies: the favourite's wins were on clay
    assert r["ranked_fixtures"][0]["meta_extra"] == "Rank #210 vs #480" and r["gate_stats"]["unverified"] >= 1       # players unknown to the history are rejected, not guessed
    hard = strong_favourite(fav="Kicker N.", dog="De La Fuente S.", surface="Hard")
    assert T.run_twoway(TN_PASTE, "tennis", hard, Stub(0.86), as_of=D0 + pd.Timedelta(days=120))["no_bet_day"]          # no clay record: the context filter fails
