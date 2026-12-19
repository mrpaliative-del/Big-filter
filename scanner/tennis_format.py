"""Flashscore tennis format: competition headers carry tour, event type and surface; player names carry a country tag.

    CHALLENGER MEN - SINGLES: Blumenau (Brazil), clay          ITF WOMEN - SINGLES: W15 Hua Hin 2 (Thailand), hard
    EXHIBITION - MEN: World Tennis League (World), hard (indoor)   TEAMS - MIX: ...
    Bublik A. (Kaz)   ->  "Bublik A."  (the tennis-data.co.uk spelling)

Only singles on a tour (ATP / WTA / Challenger / ITF) are scanned and learned from: doubles pairs, mixed events, team events and exhibitions are skipped.
A score only counts as a final result when it is a completed best-of-3 or best-of-5 (2-0, 2-1, 0-2, 1-2, 3-x): "0-1" or "4-6" is a match in progress or a different format.
"""
from __future__ import annotations

import re
import unicodedata

_COUNTRY_TAG = re.compile(r"\s*\([^)]*\)\s*$")


def clean_player(name: str) -> str:
    return _COUNTRY_TAG.sub("", name).strip()


def tennis_key(name: str) -> str:
    """Spelling-proof key: 'Ficovich J. P. (Arg)' and 'Ficovich J.P.' match."""
    s = unicodedata.normalize("NFKD", clean_player(name)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z]", "", s)


def parse_tennis_header(label: str) -> dict:
    left, _, right = label.partition(":")
    L = left.upper()
    tour = ("EXHIBITION" if "EXHIBITION" in L else "TEAMS" if "TEAMS" in L else "CHALLENGER" if "CHALLENGER" in L else "ITF" if "ITF" in L
            else "ATP" if "ATP" in L else "WTA" if "WTA" in L else "OTHER")
    doubles, mixed = "DOUBLES" in L, "MIX" in L
    surface = None
    m = re.search(r",\s*([A-Za-z ]+?)(?:\s*\([A-Za-z ]+\))?\s*$", right)
    if m:
        t = m.group(1).lower()
        surface = "Clay" if "clay" in t else "Grass" if "grass" in t else "Carpet" if "carpet" in t else "Hard" if "hard" in t else None
    name = re.sub(r"\s*\([^)]*\)\s*(?:,.*)?$", "", right).strip()
    return {"tour": tour, "gender": "WOMEN" if "WOMEN" in L else "MEN" if "MEN" in L else "", "singles": not (doubles or mixed or tour == "TEAMS"),
            "scannable": not (doubles or mixed or tour in ("TEAMS", "EXHIBITION")), "surface": surface, "tournament": name}


def valid_tennis_final(a: int, b: int) -> bool:
    w, l = max(a, b), min(a, b)
    return (w == 2 and l <= 1) or (w == 3 and l <= 2)
