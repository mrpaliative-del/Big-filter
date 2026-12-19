import logging
import os

import uvicorn
from fastapi import FastAPI, Form
from fastapi.responses import HTMLResponse, JSONResponse
from typing import Literal

from pydantic import BaseModel, Field, model_validator

import picklog
import ui
from bot import send_telegram_alert
from scanner.calibration import Calibration
from scanner.formmodel import FormModel, FormPredictor, load_history
from scanner.model import Ratings
from scanner.combined import run_both
from scanner.draw import DrawPredictor
from scanner.drawmodel import DrawDriverModel, DrawScanner
from scanner.twoway import TARGET_PRICE, PRICE_TOL, TwoWayModel, engine_from_games, run_twoway
from scanner.twoway_data import ingest_paste, load_games
from scanner.feeds import FIXTURES_URL, NATIONAL_ALIASES, OddsFeed, fetch_text, parse_football_data_csv, update_extra, update_history
from scanner.selection import run_selection
from scanner.pipeline import (
    REGULAR_THRESHOLD,
    DEFAULT_MAX_XG,
    DEFAULT_PRICE_FLOOR,
    DEFAULT_MIN_THRESHOLD,
    DEFAULT_THRESHOLD,
    run_pipeline,
)

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))

MAX_INPUT_CHARS = 200_000
RATINGS = Ratings.from_json(os.getenv("RATINGS_PATH", "ratings.json"))
PICKS_PATH = os.getenv("PICKS_PATH", "picks.csv")
CALIBRATION = Calibration.load(os.getenv("CALIBRATION_PATH", "calibration.json"))
CAL_SELECT = Calibration.load(os.getenv("CALIBRATION_SELECT_PATH", "calibration_select.json"))
CALIBRATION_ODDS = Calibration.load(os.getenv("CALIBRATION_ODDS_PATH", "calibration_odds.json"))
FORM_THRESHOLD = 0.20   # statistics-only default: All3 from 20% upward, ranked by tier


def _load_form():
    """Trained technical-analysis model + results history (needs form_model.json and the history CSVs)."""
    try:
        model = FormModel.load(os.getenv("FORM_MODEL_PATH", "form_model.json"))
        paths = [p for p in os.getenv("HISTORY_PATHS", "data/fd_2025-26_2026-27.csv").split(",") if p and os.path.isfile(p)]
        if model is None or not paths:
            return None
        aliases = {}
        if os.path.isfile(os.getenv("ALIASES_PATH", "aliases.json")):
            import json
            aliases = json.load(open(os.getenv("ALIASES_PATH", "aliases.json"), encoding="utf-8"))
        return FormPredictor(model, load_history(paths), {**NATIONAL_ALIASES, **aliases}, goals_model=FormModel.load(os.getenv("FORM_GOALS_MODEL_PATH", "form_model_goals.json")))
    except Exception as exc:  # the scanner still works from odds and ratings
        logging.getLogger(__name__).warning("form model not loaded: %s", exc)
        return None


FORM = _load_form()


def _load_feed():
    """Upcoming fixtures with odds (open football-data.co.uk feed), from the cached file if present."""
    try:
        path = os.getenv("FIXTURES_CACHE", "data/fixtures_cache.csv")
        if os.path.isfile(path):
            return OddsFeed.from_frame(parse_football_data_csv(open(path, encoding="utf-8-sig").read()))
    except Exception as exc:
        logging.getLogger(__name__).warning("fixtures feed not loaded: %s", exc)
    return OddsFeed()


ODDS_FEED = _load_feed()


def _load_draw():
    """Third scanner: the draw-driver rating (draw_driver.json) on the form engine, with the original 4-league Dixon-Coles/booster blend as a second opinion."""
    try:
        driver = DrawDriverModel.load(os.getenv("DRAW_DRIVER_PATH", "draw_driver.json"))
        if driver is None or FORM is None:
            return None
        import json
        import pandas as pd
        hist = os.getenv("HISTORY_PATHS", "data/fd_2025-26_2026-27.csv").split(",")[0]
        aliases = json.load(open(os.getenv("ALIASES_PATH", "aliases.json"), encoding="utf-8")) if os.path.isfile(os.getenv("ALIASES_PATH", "aliases.json")) else {}
        models = DrawPredictor.load_models(os.getenv("DRAW_MODELS_PATH", "draw_models.pkl"))
        legacy = DrawPredictor(models, pd.read_csv(hist, parse_dates=["Date"]), aliases) if models and os.path.isfile(hist) else None
        return DrawScanner(driver, FORM, legacy, driver_goals=DrawDriverModel.load(os.getenv("DRAW_DRIVER_GOALS_PATH", "draw_driver_goals.json")))
    except Exception as exc:
        logging.getLogger(__name__).warning("draw scanner not loaded: %s", exc)
        return None


DRAW = _load_draw()
_TWOWAY: dict = {}


def _twoway(sport: str):
    """(engine, model) for tennis / basketball from data/<sport>_results.csv and twoway_<sport>.json; (None, None) when they are not set up yet."""
    if sport not in _TWOWAY:
        try:
            games = load_games(os.getenv(f"{sport.upper()}_RESULTS", f"data/{sport}_results.csv"))
            model = TwoWayModel.load(os.getenv(f"TWOWAY_{sport.upper()}_MODEL", f"twoway_{sport}.json"))
            _TWOWAY[sport] = (engine_from_games(games, sport), model) if model is not None else (None, None)
        except Exception as exc:
            logging.getLogger(__name__).warning("%s not loaded: %s", sport, exc)
            _TWOWAY[sport] = (None, None)
    return _TWOWAY[sport]


def _twoway_setup_message(sport: str) -> str:
    return (f"No {sport} history or model is loaded yet. Add data/{sport}_results.csv (python update_data.py --{'tennis' if sport == 'tennis' else 'basketball-csv FILE'}) "
            f"and train it with: python twoway_report.py data/{sport}_results.csv --sport {sport} -o twoway_{sport}.json")


def _lookup(use_feed: bool = True):
    return ODDS_FEED.lookup if (use_feed and len(ODDS_FEED)) else None

app = FastAPI(
    title="Dixon-Coles Flashscore Scanner",
    description="Parser and probability ranking pipeline trained for Flashscore mobile fixtures.",
    version="4.0.0",
)


class ScanRequest(BaseModel):
    raw_text: str = Field(max_length=MAX_INPUT_CHARS)
    threshold: float | None = Field(None, ge=0, le=1)  # default depends on profile / rank_by
    profile: Literal["regular", "classic"] = "regular"
    rank_by: Literal["min", "all3"] | None = None
    mode: Literal["all", "both", "classic", "regular", "triple", "single", "draw"] = "all"
    use_draw: bool = True
    qualify_by: Literal["all3_floor", "band", "all3"] = "all3_floor"
    all3_min: float | None = Field(None, ge=0, le=1)   # None: 20% in statistics-only mode, 50% in odds-first mode
    selection_source: Literal["stats", "odds_first"] = "stats"
    price_floor: float = Field(1.0, ge=1.0, le=10)     # 1.00 = no price floor (the eight design rules govern; see README)
    rules_mode: Literal["require", "show", "off"] = "off"        # superseded by `gate`
    gate: Literal["auto", "both", "strict", "rules8", "off"] = "auto"    # strict favourite filter + the eight rules; both must pass
    max_selections: int = Field(3, ge=1, le=10)
    rules_venue_specific: bool = True
    show_only_qualified: bool = True        # the scanner filters out fixtures that do not meet its rules
    draw_min: float = Field(0.40, ge=0, le=1)
    use_feed: bool = True
    price_min: float = Field(1.30, gt=1.0, le=10)
    price_max: float = Field(1.35, gt=1.0, le=10)
    min_threshold: float = Field(DEFAULT_MIN_THRESHOLD, ge=0, le=1)
    max_xg: float = Field(DEFAULT_MAX_XG, gt=0, le=10)
    include_unrated: bool = False
    use_calibration: bool = True
    use_form: bool = True
    log_picks: bool = False
    notify_telegram: bool = False

    @model_validator(mode="after")
    def _min_below_threshold(self):
        if self.price_min > self.price_max:
            raise ValueError("price_min must not exceed price_max")
        if self.threshold is not None and self.min_threshold > self.threshold:
            raise ValueError("min_threshold must not exceed threshold")
        return self


@app.post("/refresh-data")
def refresh_data(extra: bool = False):
    """Pull the latest results and fixtures odds from the open feed (needs internet), then reload the models' inputs."""
    global FORM, ODDS_FEED, DRAW
    history = os.getenv("HISTORY_PATHS", "data/fd_2025-26_2026-27.csv").split(",")[0]
    cache = os.getenv("FIXTURES_CACHE", "data/fixtures_cache.csv")
    try:
        added = update_history(history)
        extra_added = update_extra(history) if extra else {}
        text = fetch_text(FIXTURES_URL)
        open(cache, "w", encoding="utf-8").write(text)
    except Exception as exc:
        return JSONResponse(status_code=502, content={"ok": False, "error": str(exc)})
    FORM, ODDS_FEED, DRAW = _load_form(), _load_feed(), _load_draw()
    return {"ok": True, "new_games": added, "extra_leagues_added": extra_added, "fixtures_with_odds": len(ODDS_FEED)}


@app.get("/health")
def health_check():
    return {"status": "ok", "ratings_loaded": len(RATINGS), "calibration_loaded": bool(CALIBRATION), "calibration_odds_loaded": bool(CALIBRATION_ODDS), "form_model_loaded": FORM is not None, "fixtures_feed_rows": len(ODDS_FEED), "draw_scanner_loaded": DRAW is not None}


@app.post("/scan")
def scan_api(payload: ScanRequest):
    if payload.mode in ("all", "both", "draw"):
        scanners = {"all": ("classic", "regular", "draw"), "both": ("classic", "regular"), "draw": ("draw",)}[payload.mode]
        result = run_both(payload.raw_text, draw=DRAW if payload.use_draw else None, scanners=scanners, ratings=RATINGS, calibration=CALIBRATION if payload.use_calibration else None,
                          calibration_odds=CALIBRATION_ODDS if payload.use_calibration else None, form=FORM if payload.use_form else None,
                          odds_lookup=_lookup(payload.use_feed), min_threshold=payload.min_threshold, max_xg=payload.max_xg,
                          include_unrated=payload.include_unrated, all3_min=payload.all3_min, price_floor=payload.price_floor,
                          show_only_qualified=payload.show_only_qualified, selection_source=payload.selection_source, draw_min=payload.draw_min,
                          rules_mode=payload.rules_mode, rules_venue_specific=payload.rules_venue_specific,
                          gate=payload.gate, max_selections=payload.max_selections)
        if payload.log_picks:
            result["logged"] = picklog.append_picks(result["panels"], PICKS_PATH)
        return JSONResponse(content=result)
    if payload.mode == "single":
        result = run_selection(payload.raw_text, (payload.price_min, payload.price_max),
                               calibration=CAL_SELECT if payload.use_calibration else None, form=FORM if payload.use_form else None)
        if payload.log_picks:
            result["logged"] = picklog.append_picks(result["ranked_fixtures"], PICKS_PATH)
        return JSONResponse(content=result)
    prof = "classic" if payload.mode == "classic" else payload.profile if payload.mode == "regular" or payload.mode == "triple" else payload.profile
    if payload.mode in ("regular", "triple"):
        prof = "regular"
    result = run_pipeline(
        payload.raw_text,
        threshold=payload.threshold if prof == "classic" or payload.threshold is not None else payload.all3_min,
        min_threshold=payload.min_threshold,
        max_xg=payload.max_xg,
        ratings=RATINGS,
        include_unrated=payload.include_unrated,
        rank_by=payload.rank_by,
        profile=prof,
        qualify_by=payload.qualify_by,
        price_floor=payload.price_floor,
        odds_lookup=_lookup(payload.use_feed),
        price_band=(payload.price_min, payload.price_max),
        form=FORM if payload.use_form else None,
        calibration=CALIBRATION if payload.use_calibration else None,
        calibration_odds=CALIBRATION_ODDS if payload.use_calibration else None,
    )
    if payload.log_picks:
        result["logged"] = picklog.append_picks(result["ranked_fixtures"], PICKS_PATH)
    if payload.notify_telegram:
        result["telegram"] = send_telegram_alert(result["copyable_block"])
    return JSONResponse(content=result)


@app.get("/", response_class=HTMLResponse)
def mobile_ui():
    return ui.render_form(FORM_THRESHOLD, DEFAULT_MIN_THRESHOLD, DEFAULT_MAX_XG)


@app.post("/ui-scan", response_class=HTMLResponse)
def mobile_ui_scan(
    raw_text: str = Form(""),
    threshold: float = Form(FORM_THRESHOLD),
    min_threshold: float = Form(DEFAULT_MIN_THRESHOLD),
    max_xg: float = Form(DEFAULT_MAX_XG),
    include_unrated: bool = Form(False),
    log_picks: bool = Form(False),
    mode: str = Form("all"),
    selection_source: str = Form("stats"),
    price_floor: float = Form(1.0),
    rules: str = Form("off"),
    gate: str = Form("auto"),
    display: str = Form("compact"),
    sport: str = Form("football"),
    ingest: str = Form(""),
    target_price: float = Form(TARGET_PRICE),
    price_tol: float = Form(PRICE_TOL),
    sort: str = Form("prob"),
    max_selections: int = Form(3),
    rules_venue: str = Form("venue"),
    show: str = Form("qualified"),
    draw_min: float = Form(0.40),
    use_feed: bool = Form(True),
    qualify_by: str = Form("band"),
    price_min: float = Form(1.30),
    price_max: float = Form(1.35),
):
    if len(raw_text) > MAX_INPUT_CHARS:
        return HTMLResponse(ui.render_error(f"Input too large (max {MAX_INPUT_CHARS:,} characters)."), status_code=413)
    if not (0 <= min_threshold <= threshold <= 1) or not (0 < max_xg <= 10):
        return HTMLResponse(ui.render_error("Thresholds must satisfy 0 ≤ Show ≤ Qualify ≤ 1, and 0 < Max xG ≤ 10."), status_code=422)
    if sport in ("tennis", "basketball"):
        engine, model = _twoway(sport)
        if engine is None:
            return HTMLResponse(ui.render_error(_twoway_setup_message(sport)), status_code=503)
        res = run_twoway(raw_text, sport, engine, model, price=target_price, tol=price_tol, max_selections=max(1, min(int(max_selections), 10)))
        if ingest == "true":
            from datetime import date as _d
            if ingest_paste(os.getenv(f"{sport.upper()}_RESULTS", f"data/{sport}_results.csv"), raw_text, sport, _d.today()):
                _TWOWAY.pop(sport, None)                                   # reload the engine with the new results on the next scan
        return ui.render_results(res, threshold, min_threshold, display=display, sort=sort)
    if mode in ("all", "both", "draw"):
        scanners = {"all": ("classic", "regular", "draw"), "both": ("classic", "regular"), "draw": ("draw",)}[mode]
        res = run_both(raw_text, draw=DRAW, scanners=scanners, ratings=RATINGS, calibration=CALIBRATION, calibration_odds=CALIBRATION_ODDS, form=FORM, odds_lookup=_lookup(use_feed),
                       min_threshold=min_threshold, max_xg=max_xg, include_unrated=include_unrated, all3_min=threshold, price_floor=price_floor,
                       show_only_qualified=(show == "qualified"), draw_min=draw_min,
                       rules_mode=rules if rules in ("require", "show", "off") else "off", rules_venue_specific=(rules_venue != "any"),
                       gate=gate if gate in ("auto", "both", "strict", "rules8", "off") else "auto", max_selections=max(1, min(int(max_selections), 10)),
                       selection_source=selection_source if selection_source in ("stats", "odds_first") else "stats")
        if log_picks:
            res["logged"] = picklog.append_picks(res["panels"], PICKS_PATH)
        return ui.render_results(res, threshold, min_threshold, display=display, sort=sort)
    if mode == "single":
        res = run_selection(raw_text, (price_min, price_max), calibration=CAL_SELECT, form=FORM)
        if log_picks:
            res["logged"] = picklog.append_picks(res["ranked_fixtures"], PICKS_PATH)
        return ui.render_results(res, price_min, min_threshold)
    prof = "classic" if mode == "classic" else "regular"
    res = run_pipeline(raw_text, None if prof == "classic" else threshold, min_threshold, max_xg, ratings=RATINGS, include_unrated=include_unrated, calibration=CALIBRATION, calibration_odds=CALIBRATION_ODDS, form=FORM,
                       profile=prof, qualify_by=qualify_by if qualify_by in ("band", "all3", "all3_floor") else "all3_floor",
                       price_band=(price_min, price_max), price_floor=price_floor, odds_lookup=_lookup(use_feed))
    if log_picks:
        res["logged"] = picklog.append_picks(res["ranked_fixtures"], PICKS_PATH)
    return ui.render_results(res, threshold, min_threshold, display=display, sort=sort)


if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=int(os.environ.get("PORT", 10000)))
