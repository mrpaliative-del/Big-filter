import numpy as np
import pandas as pd
import pytest

import ui
from scanner.combined import run_both
from scanner.drawmodel import DrawScanner
from scanner.feeds import NEW_LEAGUES, parse_international_csv, parse_new_league_csv, update_extra
from scanner.features import season_for
from scanner.formmodel import FormPredictor

NEW = ("Country,League,Season,Date,Time,Home,Away,HG,AG,Res,PSCH,PSCD,PSCA,AvgCH,AvgCD,AvgCA\n"
       "Argentina,Liga Profesional,2026,02/03/2026,21:00,Boca Juniors,River Plate,2,1,H,2.4,3.2,3.1,2.41,3.19,3.12\n"
       "Argentina,Liga Profesional,2022,01/03/2022,21:00,Old,Game,0,0,D,2,3,3,2.1,3.1,3.2\n"
       "Argentina,Liga Profesional,2026,09/03/2026,18:00,Racing Club,Banfield,,,,2,3,3,2.1,3.1,3.2\n")
INTL = ("date,home_team,away_team,home_score,away_score,tournament,city,country,neutral\n"
        "2026-09-04,Germany,France,2,1,Friendly,Munich,Germany,FALSE\n2019-03-01,Spain,Italy,1,1,Friendly,Madrid,Spain,FALSE\n2026-10-10,Brazil,Chile,NA,NA,Friendly,X,Y,FALSE\n")


def test_seasons_for_calendar_leagues_national_teams_and_the_rest():
    assert season_for("ARG", pd.Timestamp("2026-03-01")) == "2026" and season_for("INT", pd.Timestamp("2026-03-01")) == "ALL"
    assert season_for("E0", pd.Timestamp("2026-03-01")) == "2025/26" and season_for("E0", pd.Timestamp("2026-09-01")) == "2026/27"
    from scanner.features import prev_season
    assert prev_season("2026") == "2025" and prev_season("2026/27") == "2025/26"


def test_new_league_and_international_parsers():
    a = parse_new_league_csv(NEW, "ARG", since="2023-01-01")
    assert len(a) == 1 and a.Div.iloc[0] == "ARG" and (a.FTHG.iloc[0], a.FTAG.iloc[0]) == (2, 1) and a.AvgH.iloc[0] == 2.41      # unplayed and old rows dropped
    i = parse_international_csv(INTL, since="2021-01-01")
    assert len(i) == 1 and i.Div.iloc[0] == "INT" and (i.Home.iloc[0], i.FTHG.iloc[0]) == ("Germany", 2)
    with pytest.raises(ValueError):
        parse_new_league_csv("a,b\n1,2\n", "ARG")
    assert "ARG" in NEW_LEAGUES and len(NEW_LEAGUES) == 16


def test_update_extra_merges_dedupes_and_reports_unavailable_feeds(tmp_path):
    p = tmp_path / "h.csv"
    def fake(url):
        if "ARG" in url:
            return NEW
        if "international" in url:
            return INTL
        raise RuntimeError("404")
    res = update_extra(p, codes=["ARG", "BRA"], fetch=fake, since="2023-01-01")
    assert res == {"ARG": 1, "BRA": -1, "INT": 1}
    again = update_extra(p, codes=["ARG"], fetch=fake, since="2023-01-01")
    assert again == {"ARG": 0, "INT": 0}
    df = pd.read_csv(p)
    assert set(df.Div) == {"ARG", "INT"} and set(df[df.Div == "INT"].Season) == {"ALL"} and set(df[df.Div == "ARG"].Season.astype(str)) == {"2026"}


class FullModel:
    def predict(self, feats):
        return {"1x": .7, "12": .7, "o15": .8, "all3": .5, "home": .5, "away": .2, "x2": .5, "h15": .8, "u25": .5, "all3c": .3, "tag": "full"}


class GoalsModel(FullModel):
    def predict(self, feats):
        return {**super().predict(feats), "all3": .22, "tag": "goals"}


def history():
    rng, rows, d0 = np.random.default_rng(1), [], pd.Timestamp("2026-08-01")
    for k in range(40):
        for div, t in (("E0", ("Arsenal", "Chelsea")), ("ARG", ("Boca Juniors", "River Plate"))):
            hg, ag = int(rng.poisson(1.5)), int(rng.poisson(1.1))
            stats = dict(HS=12, AS=9, HST=5, AST=3, HC=6, AC=4, HF=11, AF=12, HY=2, AY=2, HR=0, AR=0) if div == "E0" else {}
            rows.append(dict(Div=div, Date=d0 + pd.Timedelta(days=k), Home=t[k % 2], Away=t[(k + 1) % 2], FTHG=hg, FTAG=ag, Season="2026/27" if div == "E0" else "2026", **stats))
    return pd.DataFrame(rows)


def test_goals_only_model_is_used_where_a_league_publishes_no_statistics():
    fp = FormPredictor(FullModel(), history(), goals_model=GoalsModel())
    assert fp.has_stats("Arsenal", "Chelsea") and not fp.has_stats("Boca Juniors", "River Plate")
    assert fp.predict_fixture("Arsenal", "Chelsea")["tag"] == "full" and fp.predict_fixture("Boca Juniors", "River Plate")["tag"] == "goals"
    assert fp.skip_reason("Arsenal", "Chelsea") is None and "different leagues" in fp.skip_reason("Arsenal", "River Plate")
    assert "not in the statistical history" in fp.skip_reason("Arsenal", "Nobody FC") and "neither" in fp.skip_reason("A", "B")
    assert FormPredictor(FullModel(), history()).predict_fixture("Boca Juniors", "River Plate")["tag"] == "full"      # no goals model shipped: legacy behaviour


def test_coverage_lists_what_was_not_scored_and_why():
    fp = FormPredictor(FullModel(), history(), goals_model=GoalsModel())
    txt = ("ENGLAND: Premier League\n15:00 Arsenal - Chelsea  - \nNIGERIA: NPFL\n16:00 Enyimba - Ikorodu City  - \n16:00 Inter Lagos - Abia Warriors  - \nGHANA: Premier League\n16:00 Aduana - Bechem United  - ")
    r = run_both(txt, form=fp, min_threshold=0.0)
    cv = r["coverage"]
    assert cv["total"] == 4 and cv["scored"] == 1 and cv["skipped"] == 3
    assert [c["competition"] for c in cv["not_covered"]] == ["NIGERIA: NPFL", "GHANA: PREMIER LEAGUE"] and cv["not_covered"][0]["count"] == 2
    assert "statistical history" in cv["not_covered"][0]["reason"]
    page = ui.render_results(r, 0.2, 0.0, display="detail")
    assert "Statistical coverage" in page and "1 of 4 fixtures have statistics" in page and "NIGERIA: NPFL" in page and "update_data.py --extra" in page


class _D:
    def __init__(self, p):
        self.p = p

    def predict(self, f, o):
        return self.p

    def explain(self, f, o):
        return [{"driver": f"d{self.p}", "value": 0, "state": "yes"}]


class _F:
    def __init__(self, stats):
        self.stats = stats

    def features_for(self, h, a, min_games=3):
        return {}, "ARG"

    def has_stats(self, h, a):
        return self.stats


def test_goals_only_draw_drivers_rate_every_fixture_when_available():
    odds = (2.4, 3.2, 3.0)
    both = DrawScanner(_D(0.28), _F(True), driver_goals=_D(0.33)).predict_fixture("A", "B", odds)
    assert both["prob"] == 0.33 and both["drivers"][0]["driver"] == "d0.28" and both["goals_only"]       # goals rating, full drivers shown
    nostats = DrawScanner(_D(0.28), _F(False), driver_goals=_D(0.33)).predict_fixture("A", "B", odds)
    assert nostats["prob"] == 0.33 and nostats["drivers"][0]["driver"] == "d0.33"
    assert DrawScanner(_D(0.28), _F(True)).predict_fixture("A", "B", odds)["prob"] == 0.28 and not DrawScanner(_D(0.28), _F(True)).predict_fixture("A", "B", odds)["goals_only"]
