"""A DraftScorer-style feed-forward model and standalone checkpoint loader."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn


CHECKPOINT_FORMAT = "mtg-draft-scorer"
CHECKPOINT_VERSION = 1


class DraftScorer(nn.Module):
    """Score cards from pack/pool counts and four normalized stage features.

    All sizes and normalization scales are supplied by the training dataset.
    forward returns logits, with negative infinity for cards outside the pack.
    """

    def __init__(
        self,
        num_cards: int,
        hidden_dim: int = 256,
        hidden_layers: int = 2,
        dropout: float = 0.15,
        max_packs: int = 1,
        max_picks: int = 1,
        max_pool_cards: int = 1,
        max_pack_cards: int = 1,
    ):
        super().__init__()
        sizes = (num_cards, hidden_dim, hidden_layers, max_packs, max_picks, max_pool_cards, max_pack_cards)
        if any(not isinstance(value, int) or value < 1 for value in sizes):
            raise ValueError("Model sizes and normalization scales must be positive integers")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        self.num_cards = num_cards
        self.max_packs = max_packs
        self.max_picks = max_picks
        self.max_pool_cards = max_pool_cards
        self.max_pack_cards = max_pack_cards
        self.model_kwargs = dict(num_cards=num_cards, hidden_dim=hidden_dim, hidden_layers=hidden_layers,
                                 dropout=dropout, max_packs=max_packs, max_picks=max_picks,
                                 max_pool_cards=max_pool_cards, max_pack_cards=max_pack_cards)
        width = num_cards * 2 + 4
        layers: list[nn.Module] = [nn.LayerNorm(width)]
        for _ in range(hidden_layers):
            layers.extend((nn.Linear(width, hidden_dim), nn.GELU(), nn.Dropout(dropout)))
            width = hidden_dim
        layers.append(nn.Linear(width, num_cards))
        self.net = nn.Sequential(*layers)

    def forward(
        self,
        pool_counts: torch.Tensor,
        pack_counts: torch.Tensor,
        pack_numbers: torch.Tensor | None = None,
        pick_numbers: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if pool_counts.ndim != 2 or pool_counts.shape != pack_counts.shape or pool_counts.shape[1] != self.num_cards:
            raise ValueError(f"pool_counts and pack_counts must both have shape (batch, {self.num_cards})")
        pool_counts, pack_counts = pool_counts.float(), pack_counts.float()
        batch_size = len(pack_counts)
        if pack_numbers is None:
            pack_numbers = pack_counts.new_zeros(batch_size)
        if pick_numbers is None:
            pick_numbers = pack_counts.new_zeros(batch_size)
        if pack_numbers.shape != (batch_size,) or pick_numbers.shape != (batch_size,):
            raise ValueError("pack_numbers and pick_numbers must have shape (batch,)")
        stage = torch.stack((
            pack_numbers.float() / max(self.max_packs - 1, 1),
            pick_numbers.float() / max(self.max_picks - 1, 1),
            pool_counts.sum(1) / self.max_pool_cards,
            pack_counts.sum(1) / self.max_pack_cards,
        ), dim=1)
        logits = self.net(torch.cat((pool_counts, pack_counts, stage), dim=1))
        # Cast before masking so autocast's float16 range cannot overflow.
        return logits.float().masked_fill(pack_counts <= 0, -torch.inf)

    @torch.inference_mode()
    def recommend(
        self, pool_counts: torch.Tensor, pack_counts: torch.Tensor,
        pack_numbers: torch.Tensor | None = None, pick_numbers: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return the best legal card index per state. Call model.eval() first."""
        if not bool((pack_counts > 0).any(dim=1).all()):
            raise ValueError("Cannot recommend a card from an empty pack")
        return self(pool_counts, pack_counts, pack_numbers, pick_numbers).argmax(dim=1)


def load_model(path: Path | str, device: str | torch.device = "cpu") -> tuple[DraftScorer, dict[str, Any]]:
    """Restore an inference-ready model, vocabulary, and training information."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("format") != CHECKPOINT_FORMAT or checkpoint.get("schema_version") != CHECKPOINT_VERSION:
        raise ValueError("Unsupported DraftScorer checkpoint format")
    model = DraftScorer(**checkpoint["model_kwargs"])
    if len(checkpoint["card_names"]) != model.num_cards or len(set(checkpoint["card_names"])) != model.num_cards:
        raise ValueError("Checkpoint vocabulary does not match the model")
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.to(device).eval()
    return model, checkpoint
