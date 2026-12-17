"""Compare saved DraftScorer checkpoints against the picks in mythicGames."""

from __future__ import annotations

import argparse
from pathlib import Path
from pickle import UnpicklingError
import sys

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from nn import load_model
from train import Metrics, TrainConfig, TrainingData, choose_device, load_chunk, loss_terms


@torch.inference_mode()
def evaluate(path: Path, data: TrainingData, batch_size: int, device: torch.device) -> dict:
    model, checkpoint = load_model(path, device)
    card_index = {name: index for index, name in enumerate(checkpoint["card_names"])}
    missing = set(data.card_names) - card_index.keys()
    if missing:
        examples = ", ".join(sorted(missing)[:5])
        raise ValueError(f"checkpoint vocabulary lacks {len(missing)} dataset cards (e.g. {examples})")
    mappings = {
        source.path: np.array([card_index[name] for name in source.cards])
        for source in data.sources
    }

    metrics = Metrics()
    for chunk in data.chunks:
        features, first, second, _, _ = load_chunk(chunk)
        mapping = mappings[chunk.source.path]
        count = len(mapping)
        columns = torch.as_tensor(mapping, device=device)
        first = mapping[first]
        second = np.where(second >= 0, mapping[second.clip(min=0)], -1)
        for start in range(0, chunk.rows, batch_size):
            batch = slice(start, start + batch_size)
            x = torch.as_tensor(features[batch], dtype=torch.float32, device=device)
            pack = x.new_zeros((len(x), model.num_cards))
            pool = torch.zeros_like(pack)
            pack[:, columns] = x[:, 2:2 + count]
            pool[:, columns] = x[:, 2 + count:]
            y = torch.as_tensor(first[batch], device=device)
            y2 = torch.as_tensor(second[batch], device=device)
            logits = model(pool, pack, x[:, 0], x[:, 1])
            legal = pack > 0
            _, nll = loss_terms(logits, y, y2, legal)
            if not bool(torch.isfinite(nll).all()):
                raise ValueError("evaluation produced non-finite loss")
            metrics.update(logits, y, y2, legal, nll)
    return metrics.result()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", type=Path, default=ROOT / "models")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "testing" / "mythicGames")
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    paths = sorted(args.models_dir.rglob("*.pt"))
    if not paths:
        parser.error(f"no .pt checkpoints found under {args.models_dir}")
    try:
        device = choose_device(args.device)
        if device.type == "cpu":
            torch.set_num_threads(min(4, torch.get_num_threads()))
        data = TrainingData.inspect(TrainConfig(data_dir=args.data_dir, val_fraction=0), include_test=True)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))

    print(f"Evaluating {len(paths)} checkpoints on {data.split_summary['train_rows']:,} picks "
          f"from {data.split_summary['train_drafts']:,} drafts using {device}.", flush=True)
    print("Scores measure agreement with recorded picks. The full dataset may overlap "
          "with checkpoint training drafts.", flush=True)
    print("Choice top-1 counts only packs with multiple distinct cards.", flush=True)
    failed = False
    for path in paths:
        name = path.relative_to(args.models_dir)
        try:
            result = evaluate(path, data, args.batch_size, device)
        except (OSError, ValueError, RuntimeError, KeyError, UnpicklingError, EOFError) as exc:
            print(f"{name} | ERROR: {exc}", file=sys.stderr, flush=True)
            failed = True
            continue
        choice = result["nontrivial_top1"]
        choice_text = "n/a" if choice is None else f"{choice:.2%}"
        print(f"{name} | Top-1 {result['top1']:.2%} | Top-3 {result['top3']:.2%} | "
              f"Choice top-1 {choice_text} | MRR {result['mrr']:.4f} | "
              f"NLL {result['loss']:.4f}", flush=True)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
