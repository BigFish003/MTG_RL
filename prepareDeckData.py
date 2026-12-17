#!/usr/bin/env python3
"""Build the deckbuilder's card table and deck -> win model from 17Lands data.

Inputs:
  * a 17Lands game data export (game_data_public.SET.PremierDraft.csv.gz), which
    lists every game's 40-card deck, the sideboard (rest of the pool) and the result;
  * a 17Lands card ratings CSV (GIH WR etc.);
  * the set's card_info.json (types, which colors each land makes), already in
    deckbuilder/data/SET/;
  * optionally a Scryfall dump or 17Lands cards.csv with mana values (--card-meta).

Outputs in deckbuilder/data/SET/:
  * cards.json      one entry per card: color, type, GIH WR, play rate, model coefficient
  * win_model.json  logistic deck -> P(game win) model, used for "expected win rate"
  * decks.npz       every (draft, build) deck and sideboard, for evaluateBuilder.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import BASIC_NAMES, COLORS, DATA_ROOT, load_card_meta, load_ratings, sort_colors  # noqa: E402

META_COLUMNS = [
    "draft_id", "build_index", "rank", "main_colors", "splash_colors", "won",
    "user_n_games_bucket", "user_game_win_rate_bucket",
]


def is_test_draft(draft_id: str, percent: float, seed: int) -> bool:
    digest = hashlib.md5(f"{seed}:{draft_id}".encode()).hexdigest()
    return int(digest[:8], 16) / 0xFFFFFFFF < percent / 100.0


def load_decks(path: Path, chunk_rows: int) -> tuple[pd.DataFrame, list[str]]:
    header = pd.read_csv(path, nrows=0).columns
    cards = [c[5:] for c in header if c.startswith("deck_")]
    count_cols = [f"deck_{c}" for c in cards] + [f"sideboard_{c}" for c in cards]
    use = [c for c in META_COLUMNS if c in header] + count_cols
    dtypes = {c: "int16" for c in count_cols}
    parts = []
    for i, chunk in enumerate(pd.read_csv(path, usecols=use, dtype=dtypes, chunksize=chunk_rows)):
        won = chunk["won"].astype(str).str.lower().isin(["true", "1"]).astype(np.int32)
        chunk = chunk.assign(won=won, games=1)
        keys = ["draft_id", "build_index"]
        agg = chunk.groupby(keys, sort=False).agg(wins=("won", "sum"), games=("games", "sum"))
        first = chunk.drop_duplicates(keys).set_index(keys).drop(columns=["won", "games"])
        parts.append(first.join(agg))
        print(f"  read {(i + 1) * chunk_rows:,} rows", end="\r", flush=True)
    print()
    frame = pd.concat(parts)
    totals = frame.groupby(level=[0, 1])[["wins", "games"]].sum()
    frame = frame[~frame.index.duplicated()].copy()
    frame[["wins", "games"]] = totals.loc[frame.index].to_numpy()
    return frame.reset_index(), cards


def fit_logistic(X: np.ndarray, wins: np.ndarray, games: np.ndarray, penalty: np.ndarray,
                 iters: int = 25) -> np.ndarray:
    """Binomial logistic regression with an L2 penalty per coefficient (Newton's method)."""
    beta = np.zeros(X.shape[1])
    for _ in range(iters):
        z = X @ beta
        p = 1.0 / (1.0 + np.exp(-z))
        grad = X.T @ (wins - games * p) - penalty * beta
        w = games * p * (1 - p)
        hess = (X * w[:, None]).T @ X + np.diag(penalty)
        step = np.linalg.solve(hess, grad)
        beta += step
        if np.max(np.abs(step)) < 1e-6:
            break
    return beta


def log_loss(X: np.ndarray, wins: np.ndarray, games: np.ndarray, beta: np.ndarray) -> float:
    p = np.clip(1.0 / (1.0 + np.exp(-(X @ beta))), 1e-9, 1 - 1e-9)
    return float(-(wins * np.log(p) + (games - wins) * np.log(1 - p)).sum() / games.sum())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--game-data", required=True, type=Path, help="17Lands game_data_public CSV(.gz)")
    parser.add_argument("--ratings", required=True, type=Path, help="17Lands card ratings CSV")
    parser.add_argument("--set", default="SOS", help="Set code; data goes to deckbuilder/data/SET")
    parser.add_argument("--card-meta", type=Path, help="Optional Scryfall JSON or 17Lands cards.csv (mana values)")
    parser.add_argument("--test-percent", type=float, default=10.0, help="Drafts held out of the win model")
    parser.add_argument("--test-seed", type=int, default=0)
    parser.add_argument("--l2", type=float, nargs="+", default=[3.0, 30.0, 300.0],
                        help="Card-coefficient L2 strengths to try; the best on held-out drafts is kept")
    parser.add_argument("--chunk-rows", type=int, default=100_000)
    args = parser.parse_args()

    out_dir = DATA_ROOT / args.set
    out_dir.mkdir(parents=True, exist_ok=True)
    info_path = out_dir / "card_info.json"
    card_info = json.loads(info_path.read_text(encoding="utf-8"))["cards"] if info_path.exists() else {}
    ratings = load_ratings(args.ratings)
    meta = load_card_meta(args.card_meta) if args.card_meta else {}

    t0 = time.time()
    print(f"Reading {args.game_data} ...")
    decks, cards = load_decks(args.game_data, args.chunk_rows)
    print(f"  {len(decks):,} decks from {decks['draft_id'].nunique():,} drafts in {time.time() - t0:.0f}s")

    deck = decks[[f"deck_{c}" for c in cards]].to_numpy(np.int16)
    side = decks[[f"sideboard_{c}" for c in cards]].to_numpy(np.int16)
    deck_colors = (decks["main_colors"].fillna("").astype(str) + decks["splash_colors"].fillna("").astype(str))
    deck_colors = deck_colors.map(sort_colors).to_numpy()
    skill = pd.to_numeric(decks["user_game_win_rate_bucket"], errors="coerce").to_numpy(np.float64)
    n_games_bucket = pd.to_numeric(decks.get("user_n_games_bucket"), errors="coerce").to_numpy(np.float64)
    wins = decks["wins"].to_numpy(np.float64)
    games = decks["games"].to_numpy(np.float64)
    test = np.array([is_test_draft(d, args.test_percent, args.test_seed) for d in decks["draft_id"]])

    np.savez_compressed(
        out_dir / "decks.npz", cards=np.array(cards), deck=deck.astype(np.int8), sideboard=side.astype(np.int8),
        draft_id=decks["draft_id"].to_numpy(str), build_index=decks["build_index"].to_numpy(np.int16),
        rank=decks["rank"].fillna("").to_numpy(str), colors=deck_colors.astype(str),
        skill=skill, n_games_bucket=n_games_bucket, wins=wins, games=games, test=test,
    )

    # ---- card statistics from real decks --------------------------------------------------
    pool = deck + side
    in_pool = pool > 0
    in_deck = deck > 0
    color_masks = {c: np.array([c in s for s in deck_colors]) for c in COLORS}
    card_colors = {name: ratings.get(name, {}).get("color", "") for name in cards}
    stats = {}
    for j, name in enumerate(cards):
        on_color = in_pool[:, j].copy()
        for c in card_colors[name]:
            on_color &= color_masks[c]
        n_on = int(on_color.sum())
        played = in_deck[:, j]
        stats[name] = {
            "n_pool": int(in_pool[:, j].sum()),
            "n_pool_on_color": n_on,
            "play_rate_on_color": float((played & on_color).sum() / n_on) if n_on else None,
            "deck_games": int(games[played].sum()),
            "deck_wr": float(wins[played].sum() / games[played].sum() * 100) if played.any() else None,
        }

    # ---- deck -> win model ----------------------------------------------------------------
    model_cards = [c for c in cards if c not in BASIC_NAMES]
    idx = [cards.index(c) for c in model_cards]
    skill_mean = float(np.nanmean(skill))
    skill_c = np.nan_to_num(skill - skill_mean)
    n_colors = np.array([min(max(len(s), 1), 4) for s in deck_colors])
    color_levels = [1, 3, 4]  # two-color decks are the baseline
    X = np.column_stack([
        np.ones(len(decks)), skill_c, *[(n_colors == k).astype(float) for k in color_levels],
        deck[:, idx].astype(np.float64),
    ])
    n_fixed = 2 + len(color_levels)
    train = ~test
    best = None
    for lam in args.l2:
        penalty = np.r_[np.zeros(1), np.full(n_fixed - 1, 1e-3), np.full(len(model_cards), lam)]
        beta = fit_logistic(X[train], wins[train], games[train], penalty)
        loss = log_loss(X[test], wins[test], games[test], beta)
        print(f"  L2={lam:g}: held-out log loss {loss:.5f}")
        if best is None or loss < best[0]:
            best = (loss, lam, beta)
    loss, lam, beta = best
    base_penalty = np.r_[0.0, 1e-3]
    base = fit_logistic(X[train][:, :2], wins[train], games[train], base_penalty)
    base_loss = log_loss(X[test][:, :2], wins[test], games[test], base)
    const = float(wins[train].sum() / games[train].sum())
    const_loss = float(-(wins[test] * np.log(const) + (games[test] - wins[test]) * np.log(1 - const)).sum()
                       / games[test].sum())
    print(f"  held-out log loss: constant {const_loss:.5f}, skill only {base_loss:.5f}, "
          f"skill+deck {loss:.5f} (L2={lam:g})")

    model = {
        "set": args.set,
        "cards": model_cards,
        "card_coef": beta[n_fixed:].round(6).tolist(),
        "intercept": float(beta[0]),
        "skill_coef": float(beta[1]),
        "skill_mean": skill_mean,
        "color_coef": {"2": 0.0, **{str(k): float(beta[2 + i]) for i, k in enumerate(color_levels)}},
        "info": {
            "l2": lam, "train_decks": int(train.sum()), "test_decks": int(test.sum()),
            "test_log_loss": loss, "test_log_loss_skill_only": base_loss, "test_log_loss_constant": const_loss,
            "test_percent": args.test_percent, "test_seed": args.test_seed,
            "source": args.game_data.name,
        },
    }
    (out_dir / "win_model.json").write_text(json.dumps(model), encoding="utf-8")
    coef = dict(zip(model_cards, beta[n_fixed:]))

    # ---- card table -----------------------------------------------------------------------
    total_gih = sum(r["n_gih"] for r in ratings.values() if r["gih_wr"] is not None)
    avg_gih = sum(r["gih_wr"] * r["n_gih"] for r in ratings.values() if r["gih_wr"] is not None) / total_gih
    table = {}
    for name in sorted(set(cards) | set(ratings)):
        r = ratings.get(name, {})
        info = card_info.get(name, {})
        m = meta.get(name, {})
        types = m.get("types") or info.get("types") or []
        type_text = " ".join(types)
        table[name] = {
            "color": r.get("color", ""),
            "rarity": r.get("rarity", ""),
            "types": types,
            "is_land": "Land" in type_text,
            "is_creature": "Creature" in type_text,
            "produces": info.get("produces", ""),
            "cmc": m.get("cmc"),
            "mana_cost": m.get("mana_cost"),
            "gih_wr": r.get("gih_wr"),
            "n_gih": r.get("n_gih", 0),
            "gp_wr": r.get("gp_wr"),
            "ata": r.get("ata"),
            "model_coef": float(coef[name]) if name in coef else None,
            **stats.get(name, {}),
        }
    (out_dir / "cards.json").write_text(json.dumps({
        "set": args.set, "avg_gih_wr": avg_gih, "has_cmc": bool(meta), "cards": table,
    }, indent=1), encoding="utf-8")
    print(f"Wrote {out_dir / 'cards.json'}, {out_dir / 'win_model.json'}, {out_dir / 'decks.npz'} "
          f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
