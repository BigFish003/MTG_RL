"""Run reproducible DraftScorer experiments from a JSON plan.

Paths in plans are relative to the repository. Each experiment needs a name and
data_dir, and may provide train overrides, init_seed, and init_checkpoint.
"""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout, redirect_stderr
import hashlib
import json
from pathlib import Path
import re
import sys
import time
import traceback

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nn import CHECKPOINT_FORMAT, CHECKPOINT_VERSION, DraftScorer, load_model
from train import (TrainConfig, TrainingData, atomic_json, choose_device,
                   run_epoch, save_checkpoint)
from testing.evaluate_mythic import evaluate


def resolve(path: str | Path) -> Path:
    value = Path(path)
    return (value if value.is_absolute() else ROOT / value).resolve()


def digest_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit_drafts(data: TrainingData, benchmark_ids: set[str]) -> dict:
    ids: set[str] = set()
    for chunk in data.chunks:
        with np.load(chunk.path, allow_pickle=False) as arrays:
            ids.update(arrays["draft_id"].tolist())
    overlap = ids & benchmark_ids
    if overlap:
        raise ValueError(f"Training/validation source contains {len(overlap)} benchmark drafts")
    return {
        "drafts": len(ids), "benchmark_drafts": len(benchmark_ids), "overlap": 0,
        "draft_ids_sha256": hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest(),
        "data_fingerprint": data.fingerprint,
    }


def audit_initialization(path: Path, benchmark_ids: set[str], validation_ids: set[str],
                         ancestors: set[Path] | None = None) -> list[dict]:
    """Verify every training source contributing weights to an initializer."""
    ancestors = set() if ancestors is None else ancestors
    if path in ancestors:
        raise ValueError("Initialization provenance contains a cycle")
    ancestors.add(path)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    settings = checkpoint.get("train_config", {})
    if not settings.get("data_dir"):
        raise ValueError(f"Initialization checkpoint lacks training-data provenance: {path}")
    if settings.get("seed") != 42 or settings.get("val_fraction") != 0.1:
        raise ValueError(f"Initialization used a different validation split: {path}")
    source_data = TrainingData.inspect(TrainConfig(
        data_dir=resolve(settings["data_dir"]), seed=settings["seed"],
        val_fraction=settings["val_fraction"], limit_chunks=settings.get("limit_chunks")))
    source_audit = audit_drafts(source_data, benchmark_ids)
    if source_data.fingerprint != checkpoint.get("data_fingerprint"):
        raise ValueError(f"Initialization training-data fingerprint has changed: {path}")
    training_ids = {draft for draft, is_validation in source_data.assignments.items() if not is_validation}
    if training_ids & validation_ids:
        raise ValueError(f"Initialization training drafts overlap selected validation drafts: {path}")
    lineage = [{"checkpoint": str(path), "checkpoint_sha256": digest_file(path),
                "audit": source_audit, "training_validation_overlap": 0}]
    if checkpoint.get("initial_checkpoint"):
        lineage.extend(audit_initialization(resolve(checkpoint["initial_checkpoint"]),
                                            benchmark_ids, validation_ids, ancestors))
    return lineage


def execute(experiment: dict, defaults: dict, benchmark: TrainingData,
            benchmark_ids: set[str]) -> dict:
    name = experiment["name"]
    if not re.fullmatch(r"[A-Za-z0-9_+.-]+", name) or name in (".", ".."):
        raise ValueError("Experiment name must be a plain directory name")
    run_dir = Path(__file__).resolve().parent / "runs" / name
    run_dir.mkdir(parents=True, exist_ok=True)
    settings = {"epochs": 10, "patience": 4, "num_threads": 2, "log_every": 0,
                **defaults, **experiment.get("train", {})}
    settings.update(data_dir=resolve(experiment["data_dir"]), output_dir=run_dir)
    config = TrainConfig(**settings)
    config.validate()
    if config.seed != 42 or config.val_fraction != 0.1:
        raise ValueError("Experiments must preserve the original seed-42 10% validation split")
    if config.resume is not None:
        raise ValueError("Use init_checkpoint for fine-tuning experiments")
    init_seed = experiment.get("init_seed", config.seed)
    initial_path = resolve(experiment["init_checkpoint"]) if experiment.get("init_checkpoint") else None
    validation_dir = resolve(experiment["validation_data_dir"]) if experiment.get("validation_data_dir") else None
    spec = {"name": name, "train": config.serializable(), "init_seed": init_seed,
            "init_checkpoint": str(initial_path) if initial_path else None,
            "init_checkpoint_sha256": digest_file(initial_path) if initial_path else None,
            "validation_data_dir": str(validation_dir) if validation_dir else None,
            "benchmark_fingerprint": benchmark.fingerprint,
            "selection": "validation_top1_then_validation_nll"}
    request_path = run_dir / "request.json"
    if request_path.exists() and json.loads(request_path.read_text(encoding="utf-8")) != spec:
        raise ValueError(f"{name} already exists with different settings")
    atomic_json(request_path, spec)
    device = choose_device(config.device)
    torch.set_num_threads(config.num_threads or 2)
    torch.manual_seed(init_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(init_seed)
    started = time.perf_counter()
    console = sys.stdout
    with (run_dir / "training.log").open("a", encoding="utf-8") as log, redirect_stdout(log), redirect_stderr(log):
        data = TrainingData.inspect(config)
        audit = audit_drafts(data, benchmark_ids)
        validation_data = data
        validation_audit = None
        if validation_dir:
            validation_data = TrainingData.inspect(TrainConfig(data_dir=validation_dir))
            validation_audit = audit_drafts(validation_data, benchmark_ids)
            if validation_data.card_names != data.card_names:
                raise ValueError("Validation vocabulary differs from training vocabulary")
        training_ids = {draft for draft, is_validation in data.assignments.items() if not is_validation}
        validation_ids = {draft for draft, is_validation in validation_data.assignments.items() if is_validation}
        if training_ids & validation_ids:
            raise ValueError("Training and selected validation drafts overlap")
        lineage = audit_initialization(initial_path, benchmark_ids, validation_ids) if initial_path else []
        source_audit = lineage[0]["audit"] if lineage else None
        if (run_dir / "results.json").exists():
            result = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
            if result["audit"] != audit:
                raise ValueError("Completed experiment data has changed")
            if result.get("validation_audit") != validation_audit:
                raise ValueError("Completed experiment validation data has changed")
            for label in ("best", "last"):
                checkpoint_path = run_dir / f"SOS_draftscorer_{label}.pt"
                if digest_file(checkpoint_path) != result["checkpoint_sha256"][label]:
                    raise ValueError("Completed experiment checkpoint has changed")
            return result
        if initial_path:
            source_model, initial = load_model(initial_path, device)
            if initial["card_names"] != data.card_names:
                raise ValueError("Fine-tuning vocabulary differs from the source checkpoint")
            kwargs = dict(source_model.model_kwargs)
            for key in ("hidden_dim", "hidden_layers"):
                if key in experiment.get("train", {}) and kwargs[key] != getattr(config, key):
                    raise ValueError(f"Fine-tuning cannot change {key}")
                setattr(config, key, kwargs[key])
            kwargs["dropout"] = config.dropout
            model = DraftScorer(**kwargs).to(device)
            model.load_state_dict(source_model.state_dict())
            del source_model
        else:
            kwargs = dict(num_cards=len(data.card_names), hidden_dim=config.hidden_dim,
                          hidden_layers=config.hidden_layers, dropout=config.dropout, **data.model_scales)
            model = DraftScorer(**kwargs).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, factor=0.5, patience=config.lr_patience, min_lr=config.min_lr)
        scaler = torch.amp.GradScaler("cuda") if config.amp and device.type == "cuda" else None
        history = []
        best_key = (-float("inf"), -float("inf"))
        best_epoch = 0
        stale = 0
        run_info = {**spec, "train_config": config.serializable(), "model_kwargs": kwargs,
                    "parameters": sum(parameter.numel() for parameter in model.parameters()),
                    "split": data.split_summary, "audit": audit, "initial_source_audit": source_audit,
                    "initialization_lineage": lineage,
                    "validation_audit": validation_audit,
                    "selection_split": validation_data.split_summary}
        atomic_json(run_dir / "run.json", run_info)
        if initial_path:
            baseline = run_epoch(model, validation_data, config, device, 0)
            best_key = (baseline["top1"], -baseline["loss"])
            initial_payload = dict(format=CHECKPOINT_FORMAT, schema_version=CHECKPOINT_VERSION,
                                   model_name="draftscorer", model_kwargs=kwargs, model_state=model.state_dict(),
                                   card_names=data.card_names, set_codes=data.set_codes, epoch=0,
                                   train_config=config.serializable(), data_fingerprint=data.fingerprint,
                                   split=data.split_summary, history=[], audit=audit,
                                   initial_checkpoint=str(initial_path), initial_source_audit=source_audit,
                                   initialization_lineage=lineage,
                                   validation_audit=validation_audit, initial_validation=baseline,
                                   best_metric="validation_top1", best_top1=best_key[0])
            save_checkpoint(run_dir / "SOS_draftscorer_best.pt", initial_payload)
            print(f"{name} epoch 0 validation {baseline['top1']:.3%}", file=console, flush=True)
        for epoch in range(1, config.epochs + 1):
            training = run_epoch(model, data, config, device, epoch, optimizer, scaler)
            validation = run_epoch(model, validation_data, config, device, epoch)
            scheduler.step(validation["loss"])
            key = (validation["top1"], -validation["loss"])
            improved = key > best_key
            if improved:
                best_key, best_epoch, stale = key, epoch, 0
            else:
                stale += 1
            history.append({"epoch": epoch, "train": training, "val": validation,
                            "lr": optimizer.param_groups[0]["lr"]})
            print(f"Epoch {epoch}/{config.epochs} train {training['top1']:.3%} "
                  f"validation {validation['top1']:.3%} NLL {validation['loss']:.4f}", flush=True)
            print(f"{name} epoch {epoch}/{config.epochs} validation {validation['top1']:.3%}",
                  file=console, flush=True)
            payload = dict(format=CHECKPOINT_FORMAT, schema_version=CHECKPOINT_VERSION,
                           model_name="draftscorer", model_kwargs=kwargs, model_state=model.state_dict(),
                           card_names=data.card_names, set_codes=data.set_codes, epoch=epoch,
                           best_metric="validation_top1", best_top1=best_key[0],
                           train_config=config.serializable(), data_fingerprint=data.fingerprint,
                           split=data.split_summary, history=history, audit=audit,
                           initial_checkpoint=str(initial_path) if initial_path else None,
                           initial_source_audit=source_audit, validation_audit=validation_audit,
                           initialization_lineage=lineage,
                           torch_version=str(torch.__version__))
            if improved:
                save_checkpoint(run_dir / "SOS_draftscorer_best.pt", payload)
            save_checkpoint(run_dir / "SOS_draftscorer_last.pt", payload)
            atomic_json(run_dir / "history.json", history)
            if config.patience and stale >= config.patience:
                break
        scores = {label: evaluate(run_dir / f"SOS_draftscorer_{label}.pt", benchmark,
                                  config.batch_size, device) for label in ("best", "last")}
        result = {"name": name, "best_epoch": best_epoch, "epochs_completed": len(history),
                  "parameters": run_info["parameters"], "split": data.split_summary,
                  "audit": audit, "initial_source_audit": source_audit,
                  "initialization_lineage": lineage,
                  "validation_audit": validation_audit,
                  "best": scores["best"], "last": scores["last"],
                  "checkpoint_sha256": {label: digest_file(run_dir / f"SOS_draftscorer_{label}.pt")
                                        for label in ("best", "last")},
                  "seconds": time.perf_counter() - started}
        atomic_json(run_dir / "results.json", result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--names", nargs="+")
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    experiments = plan["experiments"]
    names = [entry["name"] for entry in experiments]
    if len(set(names)) != len(names):
        parser.error("Experiment names must be unique")
    if args.names and set(args.names) - set(names):
        parser.error("Requested experiment name is absent from plan")
    benchmark_dir = resolve(plan.get("benchmark", "findBestModelSOS/mythicGames"))
    benchmark = TrainingData.inspect(TrainConfig(data_dir=benchmark_dir, val_fraction=0), include_test=True)
    benchmark_ids = set()
    for chunk in benchmark.chunks:
        with np.load(chunk.path, allow_pickle=False) as arrays:
            benchmark_ids.update(arrays["draft_id"].tolist())
    failed = False
    for experiment in experiments:
        if args.names and experiment["name"] not in args.names:
            continue
        name = experiment["name"]
        print(f"Starting {name}", flush=True)
        try:
            result = execute(experiment, plan.get("defaults", {}), benchmark, benchmark_ids)
            print(f"Completed {name}: best {result['best']['top1']:.3%}, "
                  f"last {result['last']['top1']:.3%}, selected epoch {result['best_epoch']}", flush=True)
        except Exception:
            traceback.print_exc()
            failed = True
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
