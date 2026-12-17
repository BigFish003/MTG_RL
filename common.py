"""Shared helpers for the fixed deckbuilder: card data, pools and the win model."""

from __future__ import annotations

import csv
import gzip
import json
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np

COLORS = "WUBRG"
BASICS = {"W": "Plains", "U": "Island", "B": "Swamp", "R": "Mountain", "G": "Forest"}
BASIC_NAMES = set(BASICS.values())
DATA_ROOT = Path(__file__).resolve().parent / "data"


def sort_colors(colors: Iterable[str]) -> str:
    """Return colors in WUBRG order with duplicates removed."""
    present = set(colors)
    return "".join(c for c in COLORS if c in present)


def _percent(value: str | None) -> float | None:
    if value is None:
        return None
    value = value.strip().rstrip("%").replace("pp", "")
    if not value:
        return None
    try:
        return float(value)
    except ValueError:
        return None


def _int(value: str | None) -> int:
    try:
        return int(float(str(value).replace(",", "")))
    except (TypeError, ValueError):
        return 0


def load_ratings(path: str | Path) -> dict[str, dict[str, Any]]:
    """Read a 17Lands card ratings export (the card_ratings page as CSV)."""
    cards: dict[str, dict[str, Any]] = {}
    with open(path, encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            name = row["Name"].strip()
            cards[name] = {
                "color": sort_colors(row.get("Color") or ""),
                "rarity": (row.get("Rarity") or "").strip(),
                "alsa": _percent(row.get("ALSA")),
                "ata": _percent(row.get("ATA")),
                "n_gp": _int(row.get("# GP")),
                "gp_wr": _percent(row.get("GP WR")),
                "n_gih": _int(row.get("# GIH")),
                "gih_wr": _percent(row.get("GIH WR")),
                "iih": _percent(row.get("IIH")),
            }
    return cards


def _front_name(name: str) -> str:
    return name.split(" // ")[0].strip()


def load_card_meta(path: str | Path) -> dict[str, dict[str, Any]]:
    """Read optional card metadata with mana values.

    Accepts a Scryfall dump (a JSON list of card objects, a search page with a
    ``data`` list, or JSON lines) or a 17Lands ``cards.csv`` export. Returns
    ``name -> {cmc, types, mana_cost}``; double-faced cards are keyed by both
    the full name and the front face.
    """
    path = Path(path)
    meta: dict[str, dict[str, Any]] = {}
    if path.suffix.lower() == ".csv" or path.name.endswith(".csv.gz"):
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                name = row.get("name") or row.get("Name")
                if not name:
                    continue
                cmc = row.get("mana_value") or row.get("cmc")
                entry = {
                    "cmc": float(cmc) if cmc not in (None, "") else None,
                    "types": [row.get("types") or row.get("type_line") or ""],
                    "mana_cost": (row.get("mana_cost") or "").split(" // ")[0],
                }
                meta[name] = entry
                meta.setdefault(_front_name(name), entry)
        return meta

    text = path.read_text(encoding="utf-8")
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        data = [json.loads(line) for line in text.splitlines() if line.strip()]
    if isinstance(data, dict):
        data = data.get("data") or data.get("cards") or list(data.values())
    for card in data:
        if not isinstance(card, dict) or "name" not in card:
            continue
        faces = card.get("card_faces") or []
        mana_cost = (card.get("mana_cost") or (faces[0].get("mana_cost", "") if faces else "")).split(" // ")[0]
        type_line = card.get("type_line") or (faces[0].get("type_line", "") if faces else "")
        entry = {"cmc": card.get("cmc"), "types": [type_line], "mana_cost": mana_cost}
        meta[card["name"]] = entry
        meta.setdefault(_front_name(card["name"]), entry)
    return meta


def pips(mana_cost: str) -> dict[str, float]:
    """Count colored pips in a Scryfall-style mana cost such as ``{1}{U}{U/R}``."""
    counts = {c: 0.0 for c in COLORS}
    for symbol in mana_cost.replace("}", "").split("{")[1:]:
        colors = [c for c in symbol.split("/") if c in COLORS]
        for c in colors:
            counts[c] += 1.0 / len(colors)
    return counts


def read_pool(path: str | Path) -> dict[str, int]:
    """Read a pool file: JSON (list of names or {name: count}) or one card per line.

    Text lines may be ``Card Name`` or ``2 Card Name``; lines starting with ``#``,
    section headers such as ``Deck``/``Sideboard`` and blank lines are ignored.
    """
    text = Path(path).read_text(encoding="utf-8-sig")
    stripped = text.strip()
    pool: dict[str, int] = {}
    if stripped.startswith("[") or stripped.startswith("{"):
        data = json.loads(stripped)
        if isinstance(data, dict):
            data = data.get("pool", data)
        items = data.items() if isinstance(data, dict) else ((n, 1) for n in data)
        for name, count in items:
            pool[str(name)] = pool.get(str(name), 0) + int(count)
        return pool
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith("["):
            continue
        if line.lower() in {"deck", "sideboard", "main", "commander", "companion"}:
            continue
        first, _, rest = line.partition(" ")
        if first.rstrip("x").isdigit() and rest:
            count, name = int(first.rstrip("x")), rest.strip()
        else:
            count, name = 1, line
        # Strip Arena set/collector suffixes like "(SOS) 123".
        if " (" in name:
            name = name.split(" (")[0]
        pool[name] = pool.get(name, 0) + count
    return pool


class WinModel:
    """Logistic deck -> game-win model fitted on 17Lands game data.

    logit P(win) = intercept + skill_coef * (skill - skill_mean)
                   + sum(card_coef[c] * copies[c]) + color_coef[n_colors]
    """

    def __init__(self, data: dict[str, Any]):
        self.cards: list[str] = data["cards"]
        self.index = {name: i for i, name in enumerate(self.cards)}
        self.card_coef = np.asarray(data["card_coef"], dtype=np.float64)
        self.intercept = float(data["intercept"])
        self.skill_coef = float(data["skill_coef"])
        self.skill_mean = float(data["skill_mean"])
        self.color_coef = {int(k): float(v) for k, v in data["color_coef"].items()}
        self.info = data.get("info", {})

    @classmethod
    def load(cls, path: str | Path) -> "WinModel":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def logit(self, deck: dict[str, int], n_colors: int, skill: float | None = None) -> float:
        z = self.intercept + self.color_coef.get(min(max(n_colors, 1), 4), 0.0)
        if skill is not None:
            z += self.skill_coef * (skill - self.skill_mean)
        for name, count in deck.items():
            i = self.index.get(name)
            if i is not None:
                z += self.card_coef[i] * count
        return z

    def win_prob(self, deck: dict[str, int], n_colors: int, skill: float | None = None) -> float:
        return 1.0 / (1.0 + math.exp(-self.logit(deck, n_colors, skill)))
