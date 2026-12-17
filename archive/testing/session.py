"""Persistent draft memory. A choice is staged now and applied on the next stage."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from .cards import atomic_json


@dataclass(frozen=True, order=True)
class Stage:
    pack: int
    pick: int

    def __post_init__(self):
        if not 1 <= self.pack <= 100 or not 1 <= self.pick <= 100:
            raise ValueError("Pack and pick must be between 1 and 100")

    @property
    def key(self) -> str:
        return f"{self.pack}:{self.pick}"


@dataclass
class DraftSession:
    seed_pool: dict[str, int] = field(default_factory=dict)
    events: list[dict] = field(default_factory=list)
    current_stage: Stage | None = None
    current_cards: dict[int, str] = field(default_factory=dict)
    planned: list[int] = field(default_factory=list)

    @property
    def pool(self) -> Counter:
        counts = Counter(self.seed_pool)
        for event in self.events:
            counts.update(event["names"])
        return +counts

    def advance(self, stage: Stage, cards: dict[int, str]) -> bool:
        if not cards or any(number < 1 or not name for number, name in cards.items()):
            raise ValueError("Scan and verify the current pack first")
        if self.current_stage and stage < self.current_stage:
            raise ValueError("The draft moved backwards. Start a New draft to reset remembered picks.")
        changed = self.current_stage != stage
        if self.current_stage and changed:
            if not self.planned:
                raise ValueError("No card number was entered for the last scanned pack. Enter it in the choice box before scanning the next pack.")
            names = [self.current_cards[number] for number in self.planned]
            self.events.append(dict(stage=[self.current_stage.pack, self.current_stage.pick],
                                    slots=list(self.planned), names=names))
        if changed:
            self.planned = []
        elif any(cards.get(number) != self.current_cards.get(number) for number in self.planned):
            self.planned = []
        self.current_stage, self.current_cards = stage, dict(cards)
        return changed

    def choose(self, numbers: list[int]) -> None:
        if not numbers or len(numbers) != len(set(numbers)):
            raise ValueError("Enter one card number, or distinct numbers separated by commas")
        if any(number not in self.current_cards for number in numbers):
            raise ValueError("Choose numbers that are present in the scanned pack")
        self.planned = list(numbers)

    def undo(self) -> dict:
        if not self.events:
            raise ValueError("There are no remembered picks to undo")
        return self.events.pop()

    def finish(self) -> None:
        if not self.current_stage or not self.planned:
            raise ValueError("Scan a pack and set its choice before finishing")
        self.events.append(dict(stage=[self.current_stage.pack, self.current_stage.pick], slots=list(self.planned),
                                names=[self.current_cards[number] for number in self.planned]))
        self.current_stage, self.current_cards, self.planned = None, {}, []

    def set_pool(self, desired: dict[str, int]) -> None:
        if any(not isinstance(value, int) or value < 0 for value in desired.values()):
            raise ValueError("Pool counts must be nonnegative integers")
        # Manual import replaces the current pool, while the current pack and
        # its not-yet-committed choice remain usable.
        self.seed_pool = {name: value for name, value in desired.items() if value}
        self.events = []

    def save(self, path: Path) -> None:
        atomic_json(path, dict(format="mtg-ocr-draft-session", schema_version=1, seed_pool=self.seed_pool,
                               events=self.events, current_stage=[self.current_stage.pack, self.current_stage.pick] if self.current_stage else None,
                               current_cards={str(key): value for key, value in self.current_cards.items()}, planned=self.planned))

    @classmethod
    def load(cls, path: Path) -> "DraftSession":
        import json
        if not path.exists():
            return cls()
        value = json.loads(path.read_text(encoding="utf-8"))
        if value.get("format") != "mtg-ocr-draft-session" or value.get("schema_version") != 1:
            raise ValueError("Unsupported saved draft session")
        stage = Stage(*value["current_stage"]) if value["current_stage"] else None
        session = cls(value["seed_pool"], value["events"], stage,
                      {int(key): name for key, name in value["current_cards"].items()}, value["planned"])
        if any(not isinstance(count, int) or count < 0 for count in session.seed_pool.values()):
            raise ValueError("Invalid saved pool counts")
        if any(number not in session.current_cards for number in session.planned):
            raise ValueError("Saved choice does not belong to the saved pack")
        return session
