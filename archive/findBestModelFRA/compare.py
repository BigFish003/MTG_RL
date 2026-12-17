"""Compare baseline and search checkpoints on the fixed Mythic benchmark."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nn import load_model
from testing.evaluate_mythic import evaluate
from train import Metrics, TrainConfig, TrainingData, load_chunk, loss_terms, validation_mask


@dataclass
class Rows:
    features: np.ndarray
    first: np.ndarray
    second: np.ndarray
    draft_ids: np.ndarray
    card_names: list[str]


def collect_rows(data: TrainingData, validation_only: bool = False) -> Rows:
    features, first, second, draft_ids = [], [], [], []
    count = len(data.card_names)
    for spec in data.chunks:
        x, y, y2, ids, _ = load_chunk(spec)
        keep = validation_mask(ids, 0.1, 42) if validation_only else np.ones(len(y), dtype=bool)
        x, y, y2, ids = x[keep], y[keep], y2[keep], ids[keep]
        mapping = spec.source.to_global
        aligned = np.zeros((len(x), 2 + 2 * count), dtype=x.dtype)
        aligned[:, :2] = x[:, :2]
        aligned[:, 2 + mapping] = x[:, 2:2 + len(mapping)]
        aligned[:, 2 + count + mapping] = x[:, 2 + len(mapping):]
        features.append(aligned)
        first.append(mapping[y])
        second.append(np.where(y2 >= 0, mapping[y2.clip(min=0)], -1))
        draft_ids.append(ids)
    result = Rows(np.concatenate(features), np.concatenate(first), np.concatenate(second),
                  np.concatenate(draft_ids), data.card_names)
    if not len(result.first):
        raise ValueError("Evaluation split is empty")
    return result


@torch.inference_mode()
def probabilities(model, checkpoint: dict, rows: Rows, batch_size: int) -> np.ndarray:
    index = {name: i for i, name in enumerate(checkpoint["card_names"])}
    missing = set(rows.card_names) - index.keys()
    if missing:
        raise ValueError(f"Checkpoint lacks {len(missing)} evaluation cards")
    columns = torch.tensor([index[name] for name in rows.card_names])
    count = len(rows.card_names)
    output = []
    for start in range(0, len(rows.first), batch_size):
        x = torch.as_tensor(rows.features[start:start + batch_size], dtype=torch.float32)
        pack = x.new_zeros((len(x), model.num_cards))
        pool = torch.zeros_like(pack)
        pack[:, columns] = x[:, 2:2 + count]
        pool[:, columns] = x[:, 2 + count:]
        logits = model(pool, pack, x[:, 0], x[:, 1])
        output.append(logits.double().softmax(1)[:, columns].numpy())
    return np.concatenate(output)


def probability_metrics(values: np.ndarray, rows: Rows) -> dict:
    count = len(rows.card_names)
    legal = torch.from_numpy(rows.features[:, 2:2 + count] > 0)
    logits = torch.from_numpy(values).clamp_min(np.finfo(np.float64).tiny).log()
    logits.masked_fill_(~legal, -torch.inf)
    y, y2 = torch.from_numpy(rows.first), torch.from_numpy(rows.second)
    _, nll = loss_terms(logits, y, y2, legal)
    metrics = Metrics()
    metrics.update(logits, y, y2, legal, nll)
    return metrics.result()


def correct_picks(values: np.ndarray, rows: Rows) -> np.ndarray:
    choice = values.argmax(1)
    return (choice == rows.first) | ((rows.second >= 0) & (choice == rows.second))


def paired_bootstrap(candidate: np.ndarray, baseline: np.ndarray, draft_ids: np.ndarray,
                     draws: int, seed: int) -> dict:
    unique, inverse = np.unique(draft_ids, return_inverse=True)
    sizes = np.bincount(inverse)
    changes = np.bincount(inverse, weights=candidate.astype(float) - baseline.astype(float))
    rng = np.random.default_rng(seed)
    estimates = []
    for start in range(0, draws, 500):
        selected = rng.integers(0, len(unique), size=(min(500, draws - start), len(unique)))
        estimates.extend((changes[selected].sum(1) / sizes[selected].sum(1)).tolist())
    lower, upper = np.quantile(estimates, [0.025, 0.975])
    return {"difference": float(changes.sum() / sizes.sum()), "lower": float(lower),
            "upper": float(upper), "draws": draws, "seed": seed, "drafts": len(unique)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", type=Path, default=ROOT / "models")
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "findBestModel" / "runs")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "findBestModel")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "testing" / "mythicGames")
    parser.add_argument("--validation-dir", type=Path, default=ROOT / "trainingData" / ".holdout10" / "Mythic")
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--draws", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-ensemble", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1 or args.draws < 1:
        parser.error("batch-size and draws must be positive")
    torch.set_num_threads(2)
    benchmark = TrainingData.inspect(TrainConfig(data_dir=args.data_dir, val_fraction=0), include_test=True)
    validation = TrainingData.inspect(TrainConfig(data_dir=args.validation_dir))
    test_rows = collect_rows(benchmark)
    validation_rows = collect_rows(validation, validation_only=True)
    if set(test_rows.draft_ids) & set(validation_rows.draft_ids):
        raise ValueError("Mythic validation overlaps the benchmark")

    paths = [("baseline", path) for path in sorted(args.models_dir.rglob("*_best.pt"))]
    paths += [("search", path) for path in sorted(args.runs_dir.rglob("*_best.pt"))]
    if not paths:
        parser.error("No best checkpoints found")
    records, test_predictions, validation_predictions = [], {}, {}
    all_name = None
    for kind, path in paths:
        if kind == "search" and not path.with_name("results.json").exists():
            raise ValueError(f"Search run has not completed: {path.parent}")
        name = path.relative_to(args.models_dir).parts[0] if kind == "baseline" else path.parent.name
        label = f"{kind}/{name}"
        print(f"Scoring {label}", flush=True)
        model, checkpoint = load_model(path)
        test_values = probabilities(model, checkpoint, test_rows, args.batch_size)
        val_values = probabilities(model, checkpoint, validation_rows, args.batch_size)
        test_predictions[label], validation_predictions[label] = test_values, val_values
        metrics = evaluate(path, benchmark, args.batch_size, torch.device("cpu"))
        assert np.isclose(metrics["top1"], correct_picks(test_values, test_rows).mean())
        last_path = path.with_name(path.name.replace("_best.pt", "_last.pt"))
        if not last_path.is_file():
            raise ValueError(f"Missing last checkpoint: {last_path}")
        if kind == "search":
            completed = json.loads(path.with_name("results.json").read_text(encoding="utf-8"))
            request = json.loads(path.with_name("request.json").read_text(encoding="utf-8"))
            current_hash = hashlib.sha256(last_path.read_bytes()).hexdigest()
            if current_hash != completed["checkpoint_sha256"]["last"]:
                raise ValueError(f"Last checkpoint changed after evaluation: {last_path}")
            if request["benchmark_fingerprint"] == benchmark.fingerprint:
                last_metrics = completed["last"]
            else:
                last_metrics = evaluate(last_path, benchmark, args.batch_size, torch.device("cpu"))
        else:
            last_metrics = evaluate(last_path, benchmark, args.batch_size, torch.device("cpu"))
        common_val = float(correct_picks(val_values, validation_rows).mean())
        train_rows = checkpoint.get("split", {}).get("train_rows")
        record = {"model": label, "kind": kind, "epoch": checkpoint.get("epoch"),
                  "train_rows": train_rows, "common_validation_top1": common_val,
                  "top1": metrics["top1"], "top3": metrics["top3"],
                  "choice_top1": metrics["nontrivial_top1"], "mrr": metrics["mrr"],
                  "nll": metrics["loss"], "last_top1": last_metrics["top1"],
                  "last_top3": last_metrics["top3"], "checkpoint": str(path.resolve()),
                  "last_checkpoint": str(last_path.resolve())}
        records.append(record)
        if kind == "baseline" and name == "All":
            if all_name is not None:
                raise ValueError("More than one All baseline found")
            all_name = label
    if all_name is None:
        raise ValueError("The All baseline is required for the paired comparison")

    ensemble_members = []
    ensemble_manifest = None
    if not args.no_ensemble and len(records) >= 2:
        ranked = sorted(records, key=lambda row: (-row["common_validation_top1"], row["model"]))
        candidates = []
        for size in range(2, min(3, len(ranked)) + 1):
            members = [row["model"] for row in ranked[:size]]
            values = np.mean([validation_predictions[name] for name in members], axis=0)
            candidates.append((probability_metrics(values, validation_rows), members))
        val_metrics, ensemble_members = max(candidates, key=lambda item: (item[0]["top1"], -item[0]["loss"]))
        label = f"ensemble/top{len(ensemble_members)}_by_validation"
        test_values = np.mean([test_predictions[name] for name in ensemble_members], axis=0)
        metrics = probability_metrics(test_values, test_rows)
        test_predictions[label] = test_values
        checkpoint_paths = {record["model"]: record["checkpoint"] for record in records}
        ensemble_manifest = {
            "name": label, "combination": "mean_of_legal_card_probabilities",
            "members": [
                {"model": name, "checkpoint": checkpoint_paths[name],
                 "sha256": hashlib.sha256(Path(checkpoint_paths[name]).read_bytes()).hexdigest(),
                 "weight": 1 / len(ensemble_members)}
                for name in ensemble_members
            ],
            "selection": "top_members_by_common_mythic_validation_top1_then_size_by_top1_and_nll",
            "validation_data": str(args.validation_dir.resolve()),
            "validation_seed": 42, "validation_fraction": 0.1,
            "validation_picks": len(validation_rows.first),
            "validation_drafts": len(set(validation_rows.draft_ids)),
            "candidates": [{"members": members, "validation": scores} for scores, members in candidates],
            "selected_validation": val_metrics, "test": metrics,
        }
        records.append({"model": label, "kind": "ensemble", "epoch": "", "train_rows": "",
                        "common_validation_top1": val_metrics["top1"], "top1": metrics["top1"],
                        "top3": metrics["top3"], "choice_top1": metrics["nontrivial_top1"],
                        "mrr": metrics["mrr"], "nll": metrics["loss"], "last_top1": "",
                        "last_top3": "", "checkpoint": " | ".join(ensemble_members),
                        "last_checkpoint": ""})

    records.sort(key=lambda row: (-row["top1"], row["model"]))
    checkpoint_candidates = [
        (record, label, record["top1" if label == "best" else "last_top1"])
        for record in records if record["kind"] != "ensemble"
        for label in ("best", "last")
    ]
    winner, winner_label, winner_accuracy = max(checkpoint_candidates, key=lambda candidate: candidate[2])
    winner_path = winner["checkpoint" if winner_label == "best" else "last_checkpoint"]
    if winner_label == "last":
        winner_model, winner_checkpoint = load_model(winner_path)
        winner_values = probabilities(winner_model, winner_checkpoint, test_rows, args.batch_size)
    else:
        winner_values = test_predictions[winner["model"]]
    if not np.isclose(correct_picks(winner_values, test_rows).mean(), winner_accuracy):
        raise ValueError("Stored winner score differs from its current checkpoint predictions")
    baseline_correct = correct_picks(test_predictions[all_name], test_rows)
    comparison = paired_bootstrap(correct_picks(winner_values, test_rows),
                                  baseline_correct, test_rows.draft_ids, args.draws, args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if ensemble_manifest is not None:
        (args.output_dir / "ensemble.json").write_text(
            json.dumps(ensemble_manifest, indent=2) + "\n", encoding="utf-8")
    with (args.output_dir / "results.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    lines = [
        f"Evaluation covers {len(test_rows.first):,} picks from {len(set(test_rows.draft_ids)):,} Mythic drafts.",
        f"Common validation covers {len(validation_rows.first):,} picks from {len(set(validation_rows.draft_ids)):,} separate Mythic drafts.",
        "",
        "| Model | Selected epoch | Train picks | Mythic validation top-1 | Selected test top-1 | Selected test top-3 | Last test top-1 | Last test top-3 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for record in records:
        train_count = f"{record['train_rows']:,}" if isinstance(record["train_rows"], int) else ""
        last_top1 = f"{record['last_top1']:.2%}" if record["last_top1"] != "" else ""
        last_top3 = f"{record['last_top3']:.2%}" if record["last_top3"] != "" else ""
        lines.append(f"| {record['model']} | {record['epoch']} | {train_count} | "
                     f"{record['common_validation_top1']:.2%} | {record['top1']:.2%} | "
                     f"{record['top3']:.2%} | {last_top1} | {last_top3} |")
    lines += [
        "",
        f"The highest observed single-checkpoint test accuracy across selected and last checkpoints "
        f"belongs to {winner['model']} ({winner_label}), scoring {winner_accuracy:.2%}. "
        f"Its difference from the All best checkpoint is {100 * comparison['difference']:+.2f} percentage points. "
        f"The paired draft bootstrap 95% percentile interval is "
        f"[{100 * comparison['lower']:+.2f}, {100 * comparison['upper']:+.2f}] points "
        f"using {args.draws:,} resamples and seed {args.seed}.",
        f"The highest observed checkpoint is saved at {winner_path}.",
        "",
        "The bootstrap resamples whole drafts and weights the resulting accuracy by picks. "
        "It describes uncertainty for fixed checkpoints on this benchmark. Selecting the winner "
        "after comparing many test scores can inflate its apparent advantage.",
        "",
        "Each baseline uses its original validation-NLL checkpoint selection. Search checkpoint "
        "selection is recorded in its run.json. The common validation column evaluates every "
        "checkpoint on the same Mythic validation drafts.",
    ]
    if ensemble_members:
        lines += [
            "",
            "The ensemble averages probabilities with equal weights. Its members are "
            + ", ".join(ensemble_members)
            + ". Members were ranked by common Mythic validation accuracy, and ensemble size "
              "was selected between two and three using that validation set. "
              "Checkpoint paths, hashes, equal weights, and selection statistics are saved in ensemble.json.",
        ]
    lines += ["", "Checkpoint paths and machine-readable metrics are in results.csv.", ""]
    (args.output_dir / "results.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
