#!/usr/bin/env python3
"""Fetch mana values and type lines from Scryfall for every card in a set's card table.

Uses Scryfall's /cards/collection endpoint (75 names per request), so bonus-sheet
cards printed in another set are found too. Then rerun prepareDeckData.py with
--card-meta to add mana values (curve stats, curve rules, pip-based land split).

  python deckbuilder/fetchCardMeta.py --set SOS
  python deckbuilder/prepareDeckData.py --game-data ... --ratings ... --card-meta deckbuilder/data/SOS/scryfall_cards.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import BASIC_NAMES, DATA_ROOT  # noqa: E402

URL = "https://api.scryfall.com/cards/collection"
HEADERS = {"User-Agent": "MTG_RL-deckbuilder/0.1", "Accept": "application/json", "Content-Type": "application/json"}
KEEP = ["name", "mana_cost", "cmc", "type_line", "colors", "color_identity", "produced_mana", "rarity", "set",
        "card_faces", "layout"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", default="SOS")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    data_dir = DATA_ROOT / args.set
    names = sorted(json.loads((data_dir / "cards.json").read_text(encoding="utf-8"))["cards"])
    names = [n for n in names if n not in BASIC_NAMES]
    found, missing = [], []
    for start in range(0, len(names), 75):
        body = json.dumps({"identifiers": [{"name": n} for n in names[start:start + 75]]}).encode()
        with urlopen(Request(URL, data=body, headers=HEADERS), timeout=30) as response:
            page = json.loads(response.read().decode("utf-8"))
        found += [{k: card[k] for k in KEEP if k in card} for card in page.get("data", [])]
        missing += [i.get("name") for i in page.get("not_found", [])]
        time.sleep(0.15)
    output = args.output or data_dir / "scryfall_cards.json"
    output.write_text(json.dumps(found, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {len(found)} cards to {output}")
    if missing:
        print(f"Not found on Scryfall ({len(missing)}): {', '.join(missing)}")


if __name__ == "__main__":
    main()
