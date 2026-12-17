"""Download public Scryfall names and conservatively resolve OCR to model cards."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import difflib
import json
from pathlib import Path
import re
import time
import unicodedata
from urllib.error import HTTPError
from urllib.parse import urlencode, urlparse
from urllib.request import Request, urlopen


HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
HEADERS = {"User-Agent": "MTGDraftAgent2/1.0 (local OCR draft assistant)", "Accept": "application/json"}


def normalize(name: str) -> str:
    text = unicodedata.normalize("NFKD", name.casefold())
    return "".join(character for character in text if character.isalnum() and not unicodedata.combining(character))


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def request_json(url: str, body=None):
    if urlparse(url).scheme != "https" or urlparse(url).hostname != "api.scryfall.com":
        raise ValueError("Scryfall pagination returned an unexpected URL")
    headers = dict(HEADERS)
    if body is not None:
        headers["Content-Type"] = "application/json"
    payload = json.dumps(body).encode("utf-8") if body is not None else None
    for attempt in range(3):
        time.sleep(0.12)
        try:
            with urlopen(Request(url, data=payload, headers=headers), timeout=30) as response:
                return json.load(response)
        except HTTPError as error:
            if error.code == 429 and attempt < 2:
                time.sleep(min(float(error.headers.get("Retry-After", 2)), 30))
                continue
            detail = error.read().decode("utf-8", errors="replace")[:600]
            raise RuntimeError(f"Scryfall HTTP {error.code}: {detail}") from error


def aliases(card: dict) -> set[str]:
    return {name for name in [card.get("name"), *[face.get("name") for face in card.get("card_faces", [])]] if name}


def compact_card(card: dict) -> dict:
    return {"id": card["id"], "name": card["name"], "set": card["set"],
            "scryfall_uri": card.get("scryfall_uri"), "aliases": sorted(aliases(card))}


def fetch_catalog(set_code: str = "FRA", model_names=(), directory: Path = DATA) -> dict:
    if not re.fullmatch(r"[A-Za-z0-9]{2,8}", set_code):
        raise ValueError("Use a Scryfall set code such as FRA")
    set_code = set_code.upper()
    url = "https://api.scryfall.com/cards/search?" + urlencode({"q": f"e:{set_code.lower()}", "unique": "cards", "order": "name"})
    query = url
    cards = {}
    while url:
        page = request_json(url)
        for card in page["data"]:
            cards[card["id"]] = compact_card(card)
        url = page.get("next_page") if page.get("has_more") else None
    set_ids = set(cards)
    known = {normalize(name) for card in cards.values() for name in card["aliases"]}
    missing = sorted(name for name in set(model_names) if normalize(name) not in known)
    unresolved = []
    # Bonus-sheet cards and front-face names may be outside e:FRA. Verify them
    # against Scryfall too, while keeping the FRA-only text list separate.
    for start in range(0, len(missing), 75):
        page = request_json("https://api.scryfall.com/cards/collection",
                            {"identifiers": [{"name": name} for name in missing[start:start + 75]]})
        for card in page["data"]:
            cards[card["id"]] = compact_card(card)
        unresolved.extend(item.get("name", str(item)) for item in page.get("not_found", []))
    verified = {normalize(name) for card in cards.values() for name in card["aliases"]}
    unresolved = sorted(set(unresolved) | {name for name in model_names if normalize(name) not in verified})
    payload = dict(format="mtg-ocr-scryfall-names", schema_version=1, set_code=set_code,
                   fetched_at_utc=datetime.now(timezone.utc).isoformat(), source=query,
                   set_card_ids=sorted(set_ids), cards=sorted(cards.values(), key=lambda card: card["name"]),
                   unverified_model_names=unresolved)
    directory = Path(directory)
    atomic_json(directory / f"{set_code}_catalog.json", payload)
    names = sorted({card["name"] for key, card in cards.items() if key in set_ids})
    (directory / f"{set_code}_card_names.txt").write_text("\n".join(names) + "\n", encoding="utf-8")
    return payload


@dataclass
class Match:
    raw: str
    name: str | None
    score: float
    status: str
    alternatives: list[str]


class CardCatalog:
    def __init__(self, payload: dict, model_names: list[str], threshold: float = 91, margin: float = 7):
        if payload.get("format") != "mtg-ocr-scryfall-names" or payload.get("schema_version") != 1:
            raise ValueError("Unsupported Scryfall catalog")
        self.payload, self.model_names = payload, list(model_names)
        self.threshold, self.margin = threshold, margin
        self.model_by_key = {normalize(name): name for name in model_names}
        self.targets: dict[str, set[str]] = {}
        self.display: dict[str, str] = {}
        self.owners: dict[str, set[str]] = {}
        self.verified_models: set[str] = set()
        for card in payload["cards"]:
            names = card["aliases"]
            linked = {self.model_by_key[normalize(name)] for name in names if normalize(name) in self.model_by_key}
            self.verified_models.update(linked)
            for name in names:
                key = normalize(name)
                exact = self.model_by_key.get(key)
                self.targets.setdefault(key, set()).update({exact} if exact else linked)
                self.display.setdefault(key, name)
                self.owners.setdefault(key, set()).add(card.get("id", card.get("name", name)))
        self.keys = list(self.targets)

    @classmethod
    def load(cls, path: Path, model_names: list[str], **kwargs) -> "CardCatalog":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")), model_names, **kwargs)

    def resolve(self, raw: str) -> Match:
        key = normalize(raw)
        if not key:
            return Match(raw, None, 0, "empty", [])
        if key not in self.targets and " " in raw:
            prefix, suffix = raw.rsplit(" ", 1)
            if len(suffix) <= 4 and (suffix.isupper() or any(character.isdigit() for character in suffix)) and normalize(prefix) in self.targets:
                key = normalize(prefix)
        ranked = sorted(((100 * difflib.SequenceMatcher(None, key, candidate).ratio(), candidate)
                         for candidate in self.keys), reverse=True)
        if not ranked:
            return Match(raw, None, 0, "unrecognized", [])
        score, candidate = ranked[0]
        alternatives = list(dict.fromkeys(self.display[value] for _, value in ranked[:3]))
        def same_identity(value):
            if self.targets[candidate] or self.targets[value]:
                return self.targets[value] == self.targets[candidate]
            return bool(self.owners[value] & self.owners[candidate])
        competing = next((other for other, value in ranked[1:] if not same_identity(value)), 0)
        accepted = key == candidate or (len(key) >= 5 and score >= self.threshold and score - competing >= self.margin)
        targets = self.targets[candidate]
        if accepted and len(targets) == 1:
            return Match(raw, next(iter(targets)), score, "exact" if key == candidate else "matched", alternatives)
        if accepted and not targets:
            return Match(raw, self.display[candidate], score, "outside model", alternatives)
        return Match(raw, None, score, "review", alternatives)

    def validate_name(self, name: str) -> str:
        key = normalize(name)
        model_name = self.model_by_key.get(key)
        if model_name not in self.verified_models:
            raise ValueError(f"Not a Scryfall-verified card in this model: {name}")
        return model_name


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--set", default="FRA", dest="set_code")
    parser.add_argument("--models", type=Path, default=HERE.parent / "models")
    args = parser.parse_args()
    import torch
    names = set()
    for path in args.models.rglob("*_best.pt"):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if args.set_code.upper() in checkpoint.get("set_codes", []):
            names.update(checkpoint["card_names"])
    payload = fetch_catalog(args.set_code, names)
    print(f"Saved {len(payload['set_card_ids'])} set cards and {len(payload['cards'])} total verified records to {DATA}")
    print("Unverified model names:", payload["unverified_model_names"])


if __name__ == "__main__":
    main()
