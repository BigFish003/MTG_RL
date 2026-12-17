"""Run one of the saved baseline models on verified screen observations."""

from collections import Counter
from pathlib import Path

import torch

from nn import load_model
from .session import Stage


class Advisor:
    def __init__(self, path: Path):
        self.model, self.checkpoint = load_model(path, device="cpu")
        self.names = self.checkpoint["card_names"]
        self.index = {name: index for index, name in enumerate(self.names)}

    @torch.inference_mode()
    def suggest(self, pool: Counter, slots: dict[int, str], stage: Stage) -> list[dict]:
        if not slots:
            raise ValueError("The pack is empty")
        if stage.pack > self.model.max_packs or stage.pick > self.model.max_picks:
            raise ValueError("The pack/pick number exceeds this model's training range. Check the OCR stage or select another model.")
        unknown = (set(pool) | set(slots.values())) - set(self.index)
        if unknown:
            raise ValueError("Cards outside the selected model: " + ", ".join(sorted(unknown)))
        pool_tensor = torch.zeros(1, len(self.names))
        pack_tensor = torch.zeros_like(pool_tensor)
        for name, count in pool.items():
            pool_tensor[0, self.index[name]] = count
        for name, count in Counter(slots.values()).items():
            pack_tensor[0, self.index[name]] = count
        logits = self.model(pool_tensor, pack_tensor, torch.tensor([stage.pack - 1]), torch.tensor([stage.pick - 1]))
        probabilities = logits.softmax(1)[0]
        ordered = sorted(set(slots.values()), key=lambda name: float(probabilities[self.index[name]]), reverse=True)
        return [dict(name=name, probability=float(probabilities[self.index[name]]),
                     slots=[number for number, value in slots.items() if value == name]) for name in ordered]


def assumed_slots(suggestions: list[dict], count: int) -> list[int]:
    chosen = []
    for suggestion in suggestions:
        chosen.extend(suggestion["slots"][:count - len(chosen)])
        if len(chosen) == count:
            return chosen
    raise ValueError("Not enough cards in the current pack")
