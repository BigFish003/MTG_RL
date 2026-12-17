#!/usr/bin/env python3
"""Compare the fixed deckbuilder with the decks real 17Lands players built.

For held-out drafts (not used to fit the win model), the pool is the player's
deck plus sideboard. The builder builds from that pool and we measure:
  * color match: the colored spells span the same colors as the player's;
  * spell overlap: share of the player's 23 spells the builder also played;
  * expected win rate (win model) of the builder's deck vs the player's deck.
The win-model comparison favors the builder somewhat when model_weight > 0,
because the builder optimizes partly the same model; overlap does not.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from buildDeck import BuildParams, DeckBuilder  # noqa: E402
from common import BASIC_NAMES, DATA_ROOT  # noqa: E402


def select_decks(data, min_skill: float, min_games: float, limit: int, seed: int, part: str) -> np.ndarray:
    mask = data["test"] & (np.nan_to_num(data["skill"]) >= min_skill)
    mask &= np.nan_to_num(data["n_games_bucket"]) >= min_games
    idx = np.nonzero(mask)[0]
    rng = np.random.default_rng(seed)
    rng.shuffle(idx)
    half = len(idx) // 2
    idx = idx[:half] if part == "tune" else idx[half:] if part == "eval" else idx
    return idx[:limit]


def spell_colors(builder: DeckBuilder, spells: dict[str, int]) -> set[str]:
    """Colors of the colored spells in a deck (17Lands' own color labels count more than this)."""
    return {c for name in spells for c in builder.info(name).get("color", "")}


def evaluate(builder: DeckBuilder, data, idx: np.ndarray, show: int = 0) -> dict:
    cards = [str(c) for c in data["cards"]]
    color_match, overlap, land_overlap, wr_bot, wr_human, lands_diff = [], [], [], [], [], []
    for n, i in enumerate(idx):
        deck_row, side_row = data["deck"][i], data["sideboard"][i]
        pool = {cards[j]: int(deck_row[j] + side_row[j]) for j in np.nonzero(deck_row + side_row)[0]
                if cards[j] not in BASIC_NAMES}
        human = {cards[j]: int(deck_row[j]) for j in np.nonzero(deck_row)[0]}
        human_spells = {c: k for c, k in human.items() if not builder.info(c).get("is_land")}
        human_nonbasic_lands = {c: k for c, k in human.items() if builder.info(c).get("is_land") and c not in BASIC_NAMES}
        deck = builder.build(pool)
        colors = spell_colors(builder, deck.spells)
        human_colors = spell_colors(builder, human_spells)
        color_match.append(colors == human_colors)
        shared = sum(min(k, deck.spells.get(c, 0)) for c, k in human_spells.items())
        overlap.append(shared / max(sum(human_spells.values()), 1))
        bot_nb = {c: k for c, k in deck.lands.items() if c not in BASIC_NAMES}
        if human_nonbasic_lands or bot_nb:
            inter = sum(min(k, bot_nb.get(c, 0)) for c, k in human_nonbasic_lands.items())
            land_overlap.append(inter / max(sum(human_nonbasic_lands.values()), sum(bot_nb.values())))
        lands_diff.append(sum(deck.lands.values()) - sum(k for c, k in human.items() if builder.info(c).get("is_land")))
        if builder.model is not None:
            wr_bot.append(deck.stats["expected_win_rate"])
            human_nb = {c: k for c, k in human.items() if c not in BASIC_NAMES}
            wr_human.append(100 * builder.model.win_prob(human_nb, len(str(data["colors"][i]))))
        if n < show:
            print(f"--- deck {data['draft_id'][i]} build {data['build_index'][i]}: player {''.join(sorted(human_colors))}, "
                  f"builder {''.join(sorted(colors))}, overlap {overlap[-1]:.0%}")
            print("  player only:", sorted(c for c in human_spells if human_spells[c] > deck.spells.get(c, 0)))
            print("  builder only:", sorted(c for c in deck.spells if deck.spells[c] > human_spells.get(c, 0)))
    result = {
        "decks": len(idx),
        "color_match": float(np.mean(color_match)),
        "spell_overlap": float(np.mean(overlap)),
        "nonbasic_land_overlap": float(np.mean(land_overlap)) if land_overlap else None,
        "same_land_count": float(np.mean(np.array(lands_diff) == 0)),
    }
    if wr_bot:
        result["expected_wr_builder"] = float(np.mean(wr_bot))
        result["expected_wr_player"] = float(np.mean(wr_human))
        result["builder_beats_player"] = float(np.mean(np.array(wr_bot) > np.array(wr_human) + 1e-9))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", default="SOS")
    parser.add_argument("--min-skill", type=float, default=0.60, help="Player lifetime game win rate bucket")
    parser.add_argument("--min-games", type=float, default=50, help="Player games-played bucket")
    parser.add_argument("--limit", type=int, default=3000)
    parser.add_argument("--part", choices=["tune", "eval", "all"], default="eval",
                        help="Held-out decks are split in half: tune parameters on one, report on the other")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--show", type=int, default=3, help="Print differences for the first N decks")
    for f, default in asdict(BuildParams()).items():
        parser.add_argument("--" + f.replace("_", "-"), type=type(default), default=default)
    args = parser.parse_args()
    params = BuildParams(**{f: getattr(args, f) for f in asdict(BuildParams())})
    builder = DeckBuilder(args.set, params)
    with np.load(DATA_ROOT / args.set / "decks.npz", allow_pickle=False) as npz:
        data = {k: npz[k] for k in npz.files}
    idx = select_decks(data, args.min_skill, args.min_games, args.limit, args.seed, args.part)
    print(json.dumps(evaluate(builder, data, idx, args.show), indent=2))


if __name__ == "__main__":
    main()
