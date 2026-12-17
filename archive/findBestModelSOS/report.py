"""Summarize completed SOS experiments and export the highest-scoring checkpoint."""

import csv
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nn import load_model
from train import TrainConfig, TrainingData, atomic_json
from testing.evaluate_mythic import evaluate
from findBestModelFRA.compare import collect_rows, probabilities, correct_picks, paired_bootstrap
from findBestModelSOS.search import digest_file, audit_initialization

WORK = Path(__file__).resolve().parent


def main():
    torch.set_num_threads(2)
    rows = []
    for directory in sorted((WORK / "runs").iterdir()):
        result_path = directory / "results.json"
        if not result_path.exists():
            raise ValueError(f"Incomplete experiment: {directory.name}")
        result = json.loads(result_path.read_bytes())
        run = json.loads((directory / "run.json").read_bytes())
        history = json.loads((directory / "history.json").read_bytes())
        selected = load_model(directory / "SOS_draftscorer_best.pt")[1]
        for label in ("best", "last"):
            path = directory / f"SOS_draftscorer_{label}.pt"
            if digest_file(path) != result["checkpoint_sha256"][label]:
                raise ValueError(f"Checkpoint changed: {path}")
        rows.append(dict(
            experiment=directory.name, width=run["model_kwargs"]["hidden_dim"],
            layers=run["model_kwargs"]["hidden_layers"], train_rows=result["split"]["train_rows"],
            epochs=result["epochs_completed"], selected_epoch=result["best_epoch"],
            validation_top1=selected["best_top1"],
            best_top1=result["best"]["top1"], best_top3=result["best"]["top3"],
            last_top1=result["last"]["top1"], last_top3=result["last"]["top3"],
        ))
    if len(rows) < 15:
        raise ValueError("Expected at least 15 completed experiments")
    candidates = [(row[f"{label}_top1"], row, label) for row in rows for label in ("best", "last")]
    _, winner, label = max(candidates, key=lambda item: item[0])
    source = WORK / "runs" / winner["experiment"] / f"SOS_draftscorer_{label}.pt"
    benchmark = TrainingData.inspect(TrainConfig(data_dir=WORK / "mythicGames", val_fraction=0), include_test=True)
    validation = TrainingData.inspect(TrainConfig(data_dir=WORK / "data" / "Mythic"))
    test_rows = collect_rows(benchmark)
    validation_ids = {draft for draft, is_val in validation.assignments.items() if is_val}
    audit = audit_initialization(source, set(test_rows.draft_ids), validation_ids)
    model, checkpoint = load_model(source)
    predictions = probabilities(model, checkpoint, test_rows, 2048)
    checked = evaluate(source, benchmark, 2048, torch.device("cpu"))
    if not np.isclose(checked["top1"], winner[f"{label}_top1"]):
        raise ValueError("Winner score did not reproduce")
    baseline_path = WORK / "runs" / "02_All256" / "SOS_draftscorer_best.pt"
    baseline, saved = load_model(baseline_path)
    base_predictions = probabilities(baseline, saved, test_rows, 2048)
    interval = paired_bootstrap(correct_picks(predictions, test_rows),
                                correct_picks(base_predictions, test_rows), test_rows.draft_ids, 5000, 42)
    target_dir = ROOT / "models" / "SOS"
    target_dir.mkdir(parents=True, exist_ok=True)
    destination = target_dir / "SOS_draftscorer_best.pt"
    if destination.exists() and digest_file(destination) != digest_file(source):
        raise ValueError("A different deployed SOS checkpoint already exists")
    shutil.copy2(source, destination)
    if digest_file(destination) != digest_file(source):
        raise ValueError("Export checksum mismatch")
    selection = dict(source=str(source), destination=str(destination), experiment=winner["experiment"],
                     checkpoint=label, selection="highest observed benchmark top1 across selected and final checkpoints",
                     benchmark_fingerprint=benchmark.fingerprint, benchmark_picks=len(test_rows.first),
                     benchmark_drafts=len(set(test_rows.draft_ids)), metrics=checked,
                     parameters=sum(p.numel() for p in model.parameters()), checkpoint_sha256=digest_file(destination),
                     initialization_audit=audit, comparison_to_all256=interval)
    atomic_json(WORK / "selection.json", selection)
    atomic_json(target_dir / "selection.json", selection)
    with (WORK / "results.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        f"Completed {len(rows)} SOS experiments.",
        f"Benchmark contains {len(test_rows.first):,} picks from {len(set(test_rows.draft_ids)):,} Mythic drafts.",
        f"Winner is {winner['experiment']} ({label}) at {checked['top1']:.2%} top-1 and {checked['top3']:.2%} top-3.",
        f"Exported to {destination}.",
        "",
        "| Experiment | Width | Layers | Selected epoch | Selected top-1 | Selected top-3 | Final top-1 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(f"| {row['experiment']} | {row['width']} | {row['layers']} | {row['selected_epoch']} | "
                     f"{row['best_top1']:.2%} | {row['best_top3']:.2%} | {row['last_top1']:.2%} |")
    lines.extend([
        "",
        f"Winner versus All256 has a paired draft bootstrap difference of {100*interval['difference']:+.2f} points, "
        f"with a 95% percentile interval [{100*interval['lower']:+.2f}, {100*interval['upper']:+.2f}].",
        "The winner was selected after comparing benchmark scores. The interval does not adjust for that selection.",
        "The 10% holdout is assigned by whole draft with seed 42. Actual training and initialization ancestors "
        "exclude both the Mythic benchmark and the separate Mythic development validation drafts.",
        "Transfer run row counts describe additional fine-tuning data after broad pretraining.",
        "Plans, histories, dataset manifests and provenance audits accompany the checkpoints.",
    ])
    (WORK / "results.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
