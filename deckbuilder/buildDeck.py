#!/usr/bin/env python3
"""Build a 40-card Limited deck (23 spells + 17 lands) from a drafted pool.

This is a fixed, non-learned deckbuilder: the RL agent only learns to draft, and
this builder turns its pool into a deck the same way every time.

How it works
  1. Every card gets a value in win-rate percentage points (pp) above an average
     card: a blend of its 17Lands GIH WR (shrunk toward average when the sample
     is small) and its coefficient in a deck -> win model fitted on 17Lands game
     data. Cards that real players rarely put in their deck lose a little value.
  2. For every two-color pair, with or without one extra (splash) color, it takes
     the best 23 castable spells, enforcing a minimum creature count (and a sane
     curve when mana values are known). Extra-color cards pay a penalty, reduced
     when the pool has lands that make that color.
  3. The highest-scoring configuration wins. On-color dual lands are played,
     basics fill the rest of the 17 lands, split by each color's share of the
     spells (pips when mana costs are known).
  4. Stats: colors, curve, creature count, mana sources, average GIH WR and the
     win model's expected game win rate for an average 17Lands player.

Usage
  python deckbuilder/buildDeck.py pool.txt
  python deckbuilder/buildDeck.py pool.txt --format arena > deck.txt
  python deckbuilder/buildDeck.py pool.json --format json

A pool file is one card per line ("Card Name" or "2 Card Name"), an Arena
export, or JSON (a list of names or {name: count}). Basic lands are ignored.
In Python:  DeckBuilder("SOS").build({"Card Name": 1, ...}).
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass, field
from itertools import combinations
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import BASIC_NAMES, BASICS, COLORS, DATA_ROOT, WinModel, pips, read_pool, sort_colors  # noqa: E402

LOGIT_TO_PP = 100 * 0.55 * 0.45  # d(win%)/d(logit) near a 55% win rate


@dataclass
class BuildParams:
    deck_size: int = 40
    lands: int = 17
    model_weight: float = 0.5        # 0 = GIH WR only, 1 = win-model coefficient only
    gih_prior_games: int = 500       # GIH WR shrinkage toward average
    play_rate_weight: float = 2.0    # pp added per unit of on-color play rate above 0.5
    min_creatures: int = 9           # floor, only enforced when card types are known (skilled players: median 12)
    max_swap_loss: float = 4.0       # most value (pp) given up per swap to meet a constraint
    splash_penalty: float = 8.0      # fixed cost (pp) of playing any extra-color card
    splash_card_penalty: float = 2.0 # extra cost per extra-color card
    fixing_credit: float = 1.0       # splash_penalty reduction per land making the extra color
    max_nonbasic_utility: int = 1    # colorless utility lands allowed
    missing_slot_penalty: float = 8.0
    # Curve limits (only when mana values are known)
    max_five_plus: int = 5
    min_two_drops: int = 4


@dataclass
class Deck:
    colors: str
    splash: str
    main: dict[str, int]
    spells: dict[str, int]
    lands: dict[str, int]
    sideboard: dict[str, int]
    stats: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


class DeckBuilder:
    def __init__(self, set_code: str = "SOS", params: BuildParams | None = None, data_dir: Path | None = None):
        self.params = params or BuildParams()
        data_dir = Path(data_dir or DATA_ROOT / set_code)
        table = json.loads((data_dir / "cards.json").read_text(encoding="utf-8"))
        self.cards: dict[str, dict[str, Any]] = table["cards"]
        self.avg_gih: float = table["avg_gih_wr"]
        self.has_cmc: bool = any(c.get("cmc") is not None for c in self.cards.values())
        self.has_types = any(c.get("types") for c in self.cards.values())
        model_path = data_dir / "win_model.json"
        self.model = WinModel.load(model_path) if model_path.exists() else None
        self.coef_scale = self._coef_scale()
        self.value = {name: self._card_value(name) for name in self.cards}

    def _coef_scale(self) -> float:
        """Scale model coefficients (logits) to the spread of GIH WR in pp, so the two blend evenly."""
        pairs = [(self.gih_pp(n), c["model_coef"]) for n, c in self.cards.items()
                 if c.get("model_coef") is not None and c.get("n_gih", 0) >= 2000 and not c.get("is_land")]
        if len(pairs) < 10:
            return LOGIT_TO_PP
        g = [a for a, _ in pairs]
        m = [b for _, b in pairs]
        sd = lambda xs: (sum((x - sum(xs) / len(xs)) ** 2 for x in xs) / len(xs)) ** 0.5  # noqa: E731
        return sd(g) / sd(m)

    # ------------------------------------------------------------------ card values
    def gih_pp(self, name: str) -> float | None:
        c = self.cards.get(name, {})
        if c.get("gih_wr") is None or not c.get("n_gih"):
            return None
        k = self.params.gih_prior_games
        shrunk = (c["gih_wr"] * c["n_gih"] + self.avg_gih * k) / (c["n_gih"] + k)
        return shrunk - self.avg_gih

    def _card_value(self, name: str) -> float:
        c = self.cards[name]
        gih = self.gih_pp(name)
        coef = c.get("model_coef")
        coef_pp = coef * self.coef_scale if coef is not None else None
        w = self.params.model_weight
        if gih is not None and coef_pp is not None:
            value = (1 - w) * gih + w * coef_pp
        elif gih is not None:
            value = gih
        elif coef_pp is not None:
            value = coef_pp
        else:
            value = -5.0
        rate = c.get("play_rate_on_color")
        if rate is not None:
            value += self.params.play_rate_weight * (rate - 0.5)
        return value

    def info(self, name: str) -> dict[str, Any]:
        return self.cards.get(name, {"color": "", "types": [], "is_land": False, "is_creature": False})

    # ------------------------------------------------------------------ building
    def build(self, pool: dict[str, int]) -> Deck:
        pool = {n: int(k) for n, k in pool.items() if n not in BASIC_NAMES and int(k) > 0}
        unknown = sorted(n for n in pool if n not in self.cards)
        best = None
        for pair in combinations(COLORS, 2):
            base = "".join(pair)
            for extra in [""] + [c for c in COLORS if c not in base]:
                candidate = self._build_config(pool, base, extra)
                if best is None or candidate["score"] > best["score"]:
                    best = candidate
        deck = self._finish(pool, best)
        if unknown:
            deck.stats["unknown_cards"] = unknown
        return deck

    def _castable(self, name: str, allowed: str) -> bool:
        return set(self.info(name).get("color", "")) <= set(allowed)

    def _build_config(self, pool: dict[str, int], base: str, extra: str) -> dict[str, Any]:
        p = self.params
        allowed = base + extra
        lands = self._choose_lands(pool, base, extra)
        fixers = sum(k for n, k in lands.items() if extra and extra in self.info(n).get("produces", ""))

        def adjusted(name: str) -> float:
            v = self.value[name]
            if extra and extra in self.info(name).get("color", ""):
                v -= p.splash_card_penalty
            return v

        candidates: list[str] = []
        for name, count in pool.items():
            info = self.info(name)
            if info.get("is_land") or not self._castable(name, allowed):
                continue
            candidates += [name] * count
        candidates.sort(key=adjusted, reverse=True)
        n_spells = p.deck_size - p.lands
        chosen, rest = candidates[:n_spells], candidates[n_spells:]
        if self.has_types:
            self._enforce(chosen, rest, adjusted, lambda c: self.info(c).get("is_creature"),
                          lambda sel: sum(self.info(c).get("is_creature", False) for c in sel) >= p.min_creatures)
        if self.has_cmc:
            self._enforce_curve(chosen, rest, adjusted)

        score = sum(adjusted(n) for n in chosen) - p.missing_slot_penalty * (n_spells - len(chosen))
        n_extra = sum(1 for n in chosen if extra and extra in self.info(n).get("color", ""))
        if extra and n_extra == 0:
            score -= 0.01  # identical to the no-splash build; prefer that one
        elif n_extra:
            score -= max(0.0, p.splash_penalty - p.fixing_credit * fixers)
        score += sum(self.value[n] * k for n, k in lands.items() if not self.info(n).get("produces"))
        return {"base": base, "extra": extra if n_extra else "", "spells": chosen, "lands": lands, "score": score}

    def _enforce(self, chosen, rest, value, wanted, satisfied) -> None:
        """Swap the weakest unwanted card for the best wanted one until satisfied."""
        while not satisfied(chosen):
            add = next((c for c in rest if wanted(c)), None)
            drop = next((c for c in reversed(chosen) if not wanted(c)), None)
            if add is None or drop is None or value(drop) - value(add) > self.params.max_swap_loss:
                return
            chosen.remove(drop)
            rest.remove(add)
            chosen.append(add)
            rest.append(drop)
            chosen.sort(key=value, reverse=True)
            rest.sort(key=value, reverse=True)

    def _enforce_curve(self, chosen, rest, value) -> None:
        p = self.params
        def cmc(c: str) -> float:  # unknown mana value: neutral (counts as neither cheap nor expensive)
            v = self.info(c).get("cmc")
            return -1 if v is None else v
        # Too many expensive cards: swap the weakest 5+ drop for the best cheaper card.
        while sum(cmc(c) >= 5 for c in chosen) > p.max_five_plus:
            add = next((c for c in rest if 0 <= cmc(c) < 5), None)
            drop = next((c for c in reversed(chosen) if cmc(c) >= 5), None)
            if add is None or drop is None or value(drop) - value(add) > p.max_swap_loss:
                break
            chosen.remove(drop); rest.remove(add); chosen.append(add); rest.append(drop)  # noqa: E702
            rest.sort(key=value, reverse=True)
        self._enforce(chosen, rest, value, lambda c: cmc(c) == 2,
                      lambda sel: sum(cmc(c) == 2 for c in sel) >= p.min_two_drops)

    def _choose_lands(self, pool: dict[str, int], base: str, extra: str) -> dict[str, int]:
        colors = set(base + extra)
        lands: dict[str, int] = {}
        utility = []
        for name, count in pool.items():
            info = self.info(name)
            if not info.get("is_land"):
                continue
            produces = set(info.get("produces", ""))
            if produces == set(COLORS):  # fetches any basic: worth it only with an extra color
                if extra:
                    lands[name] = count
            elif len(produces) >= 2 and produces <= colors and len(produces & set(base)) >= 1:
                lands[name] = count
            elif not produces and self.value[name] > 0:
                utility.append(name)
        utility.sort(key=lambda n: self.value[n], reverse=True)
        for name in utility[: self.params.max_nonbasic_utility]:
            lands[name] = 1
        return lands

    def _finish(self, pool: dict[str, int], config: dict[str, Any]) -> Deck:
        p = self.params
        spells: dict[str, int] = {}
        for name in config["spells"]:
            spells[name] = spells.get(name, 0) + 1
        nonbasic = dict(config["lands"])
        n_lands = p.deck_size - sum(spells.values())
        n_basics = max(0, n_lands - sum(nonbasic.values()))
        base, extra = config["base"], config["extra"]

        # Color weights: pips if mana costs are known, else one per color per card.
        weight = {c: 0.0 for c in COLORS}
        for name, count in spells.items():
            info = self.info(name)
            cost = info.get("mana_cost")
            card_pips = pips(cost) if cost else {c: 1.0 for c in info.get("color", "")}
            for c, v in card_pips.items():
                weight[c] += v * count
        used = sort_colors(c for c in COLORS if weight[c] > 0)
        sources_nb = {c: sum(k for n, k in nonbasic.items() if c in self.info(n).get("produces", "")) for c in COLORS}
        basics = {c: 0 for c in COLORS}
        remaining = n_basics
        if extra and weight[extra] > 0:
            n_extra_cards = sum(k for n, k in spells.items() if extra in self.info(n).get("color", ""))
            target = 3 if n_extra_cards <= 3 else max(4, round(n_lands * weight[extra] / sum(weight.values())))
            basics[extra] = min(remaining, max(1, target - sources_nb[extra]))
            remaining -= basics[extra]
        mains = [c for c in base if weight[c] > 0] or list(base)
        total = sum(weight[c] for c in mains) or 1.0
        shares = {c: remaining * weight[c] / total for c in mains}
        for c in mains:
            basics[c] = int(shares[c])
        leftover = remaining - sum(basics[c] for c in mains)
        for c in sorted(mains, key=lambda c: shares[c] - int(shares[c]), reverse=True)[:leftover]:
            basics[c] += 1

        lands = dict(nonbasic)
        for c in COLORS:
            if basics[c]:
                lands[BASICS[c]] = basics[c]
        main = {**spells, **lands}
        sideboard = dict(pool)
        for name, count in {**spells, **nonbasic}.items():
            sideboard[name] -= count
            if sideboard[name] <= 0:
                del sideboard[name]
        sideboard = dict(sorted(sideboard.items(), key=lambda kv: self.value.get(kv[0], -99), reverse=True))

        n_extra_cards = sum(k for n, k in spells.items() if extra and extra in self.info(n).get("color", ""))
        splash = extra if extra and n_extra_cards <= 3 else ""
        main_colors = sort_colors(c for c in used if c != splash)
        deck = Deck(colors=main_colors, splash=splash, main=main, spells=spells, lands=lands, sideboard=sideboard)
        deck.stats = self.stats(deck, config["score"])
        return deck

    # ------------------------------------------------------------------ statistics
    def stats(self, deck: Deck, score: float | None = None) -> dict[str, Any]:
        spells = deck.spells
        n_spells = sum(spells.values())
        out: dict[str, Any] = {
            "colors": deck.colors,
            "splash": deck.splash,
            "n_spells": n_spells,
            "n_lands": sum(deck.lands.values()),
        }
        if self.has_types:
            creatures = sum(k for n, k in spells.items() if self.info(n).get("is_creature"))
            out["creatures"] = creatures
            out["noncreature_spells"] = n_spells - creatures
        cards_per_color = {c: sum(k for n, k in spells.items() if c in self.info(n).get("color", "")) for c in COLORS}
        out["cards_per_color"] = {c: v for c, v in cards_per_color.items() if v}
        out["colorless_spells"] = sum(k for n, k in spells.items() if not self.info(n).get("color"))
        sources = {c: sum(k for n, k in deck.lands.items() if c in self.info(n).get("produces", "")) for c in COLORS}
        out["mana_sources"] = {c: v for c, v in sources.items() if v}
        rarity: dict[str, int] = {}
        for n, k in spells.items():
            r = self.info(n).get("rarity") or "?"
            rarity[r] = rarity.get(r, 0) + k
        out["rarity"] = rarity
        if self.has_cmc:
            curve: dict[str, int] = {}
            total, known = 0.0, 0
            for n, k in spells.items():
                value = self.info(n).get("cmc")
                if value is None:
                    curve["?"] = curve.get("?", 0) + k
                    continue
                cmc = int(value)
                key = "6+" if cmc >= 6 else str(cmc)
                curve[key] = curve.get(key, 0) + k
                total += cmc * k
                known += k
            out["cmc_curve"] = dict(sorted(curve.items(), key=lambda kv: (kv[0] == "?", kv[0])))
            out["avg_cmc"] = round(total / known, 2) if known else None
            if "?" in curve:
                out["cmc_note"] = f"{curve['?']} spells have no mana value in the card data (shown as ?)."
        else:
            out["cmc_curve"] = None
            out["cmc_note"] = "Mana values unknown: rerun prepareDeckData.py with --card-meta (Scryfall dump)."
        gih = [(self.cards[n]["gih_wr"], k) for n, k in spells.items()
               if self.cards.get(n, {}).get("gih_wr") is not None]
        if gih:
            out["avg_gih_wr"] = round(sum(g * k for g, k in gih) / sum(k for _, k in gih), 2)
            out["set_avg_gih_wr"] = round(self.avg_gih, 2)
        if self.model is not None:
            nonbasic = {n: k for n, k in deck.main.items() if n not in BASIC_NAMES}
            n_colors = len(deck.colors + deck.splash)
            out["expected_win_rate"] = round(100 * self.model.win_prob(nonbasic, n_colors), 2)
            out["expected_win_rate_note"] = (
                "Win model's game win % for this deck piloted by an average 17Lands player "
                f"({100 * self.model.skill_mean:.1f}% lifetime game win rate).")
        if score is not None:
            out["builder_score_pp"] = round(score, 2)
        return out


# ---------------------------------------------------------------------- output
def card_line(builder: DeckBuilder, name: str, count: int) -> str:
    c = builder.info(name)
    gih = c.get("gih_wr")
    kind = "Land" if c.get("is_land") else ("Creature" if c.get("is_creature") else "Spell") if c.get("types") else ""
    cmc = f"{int(c['cmc'])}" if c.get("cmc") is not None else "-"
    gih_s = f"{gih:4.1f}%" if gih is not None else "  n/a"
    return f"  {count} {name:<38} {c.get('color') or 'C':<4} {kind:<8} cmc {cmc:<2} GIH {gih_s}  value {builder.value.get(name, 0):+5.1f}"


def format_text(builder: DeckBuilder, deck: Deck) -> str:
    s = deck.stats
    color_text = deck.colors + (f" splash {deck.splash}" if deck.splash else "")
    lines = [f"Deck: {color_text}   ({s['n_spells']} spells, {s['n_lands']} lands)", ""]
    order = lambda kv: (-builder.value.get(kv[0], 0))  # noqa: E731
    lines.append("Spells")
    lines += [card_line(builder, n, k) for n, k in sorted(deck.spells.items(), key=order)]
    lines += ["", "Lands"]
    lines += [card_line(builder, n, k) if n not in BASIC_NAMES else f"  {k} {n}" for n, k in deck.lands.items()]
    lines += ["", f"Sideboard ({sum(deck.sideboard.values())})"]
    lines += [card_line(builder, n, k) for n, k in deck.sideboard.items()]
    lines += ["", "Stats"]
    if "creatures" in s:
        lines.append(f"  Creatures / other spells: {s['creatures']} / {s['noncreature_spells']}")
    lines.append("  Cards per color: " + ", ".join(f"{c} {v}" for c, v in s["cards_per_color"].items())
                 + f", colorless {s['colorless_spells']}")
    lines.append("  Mana sources: " + ", ".join(f"{c} {v}" for c, v in s["mana_sources"].items()))
    if s.get("cmc_curve"):
        lines.append("  Curve: " + "  ".join(f"{k}:{v}" for k, v in s["cmc_curve"].items())
                     + f"  (avg {s['avg_cmc']} over known)" + (f"  {s['cmc_note']}" if s.get("cmc_note") else ""))
    else:
        lines.append("  Curve: " + s["cmc_note"])
    lines.append("  Rarity: " + ", ".join(f"{k} {v}" for k, v in sorted(s["rarity"].items())))
    if "avg_gih_wr" in s:
        lines.append(f"  Average GIH WR of spells: {s['avg_gih_wr']}% (set average {s['set_avg_gih_wr']}%)")
    if "expected_win_rate" in s:
        lines.append(f"  Expected game win rate: {s['expected_win_rate']}%  ({s['expected_win_rate_note']})")
    if s.get("unknown_cards"):
        lines.append("  Cards not in the card data (treated as weak): " + ", ".join(s["unknown_cards"]))
    return "\n".join(lines)


def format_arena(deck: Deck) -> str:
    lines = ["Deck"] + [f"{k} {n}" for n, k in deck.main.items()]
    lines += ["", "Sideboard"] + [f"{k} {n}" for n, k in deck.sideboard.items()]
    return "\n".join(lines)


def format_dck(deck: Deck, name: str) -> str:
    lines = ["[metadata]", f"Name={name}", "[Main]"] + [f"{k} {n}" for n, k in deck.main.items()]
    lines += ["[Sideboard]"] + [f"{k} {n}" for n, k in deck.sideboard.items()]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pool", type=Path, help="Pool file (text, Arena export or JSON)")
    parser.add_argument("--set", default="SOS")
    parser.add_argument("--format", choices=["text", "json", "arena", "dck"], default="text")
    parser.add_argument("--output", type=Path, help="Write here instead of stdout")
    for f, default in asdict(BuildParams()).items():
        parser.add_argument("--" + f.replace("_", "-"), type=type(default), default=default)
    args = parser.parse_args()
    params = BuildParams(**{f: getattr(args, f) for f in asdict(BuildParams())})
    builder = DeckBuilder(args.set, params)
    deck = builder.build(read_pool(args.pool))
    if args.format == "json":
        text = json.dumps(deck.to_json(), indent=2)
    elif args.format == "arena":
        text = format_arena(deck)
    elif args.format == "dck":
        text = format_dck(deck, args.pool.stem)
    else:
        text = format_text(builder, deck)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)


if __name__ == "__main__":
    main()
