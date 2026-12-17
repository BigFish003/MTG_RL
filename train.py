#!/usr/bin/env python3
"""Train a simple DraftScorer on any datasets produced by cleanDraftData.py."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import time
from typing import Any, Iterator, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from nn import CHECKPOINT_FORMAT, CHECKPOINT_VERSION, DraftScorer


ROOT = Path(__file__).resolve().parent


@dataclass
class TrainConfig:
    data_dir: Path = ROOT / "trainingData"
    output_dir: Path = ROOT / "models"
    epochs: int = 20
    batch_size: int = 2048
    hidden_dim: int = 256
    hidden_layers: int = 2
    dropout: float = 0.15
    lr: float = 0.002
    weight_decay: float = 0.0001
    label_smoothing: float = 0.02
    choice_weighting: bool = True
    val_fraction: float = 0.10
    seed: int = 42
    device: str = "auto"
    amp: bool = False
    num_threads: int = 0
    grad_clip: float = 1.0
    lr_patience: int = 3
    min_lr: float = 0.000001
    patience: int = 0
    log_every: int = 50
    save_every: int = 0
    limit_chunks: int | None = None
    max_train_batches: int | None = None
    max_val_batches: int | None = None
    resume: Path | None = None

    def validate(self) -> None:
        for name in ("epochs", "batch_size", "hidden_dim", "hidden_layers", "limit_chunks", "max_train_batches", "max_val_batches"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, int) or value <= 0):
                raise ValueError(f"{name} must be a positive integer")
        for name in ("num_threads", "lr_patience", "patience", "log_every", "save_every"):
            value = getattr(self, name)
            if not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        for name in ("dropout", "lr", "weight_decay", "label_smoothing", "val_fraction", "grad_clip", "min_lr"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.lr <= 0 or not 0 < self.min_lr <= self.lr:
            raise ValueError("Require 0 < min_lr <= lr")
        if self.dropout >= 1 or self.label_smoothing >= 1 or self.val_fraction >= 1:
            raise ValueError("dropout, label_smoothing, and val_fraction must be less than 1")
        if not isinstance(self.seed, int) or not 0 <= self.seed < 2**63:
            raise ValueError("seed must be an integer in [0, 2**63)")
        self.data_dir = Path(self.data_dir).resolve()
        self.output_dir = Path(self.output_dir).resolve()
        self.resume = Path(self.resume).resolve() if self.resume else None

    def serializable(self) -> dict[str, Any]:
        return {key: str(value) if isinstance(value, Path) else value for key, value in asdict(self).items()}


@dataclass
class DatasetSource:
    path: Path
    metadata: dict[str, Any]
    cards: list[str]
    to_global: np.ndarray | None = None


@dataclass
class ChunkSpec:
    path: Path
    source: DatasetSource
    rows: int
    train_rows: int = 0
    val_rows: int = 0
    signature: tuple[int, int] = (0, 0)


def validation_mask(draft_ids: np.ndarray, fraction: float, seed: int,
                    assignments: dict[str, bool] | None = None) -> np.ndarray:
    """Stable grouping by draft identity, independent of chunks and input sets."""
    if fraction == 0:
        return np.zeros(len(draft_ids), dtype=bool)
    assignments = assignments if assignments is not None else {}
    unique, inverse = np.unique(draft_ids, return_inverse=True)
    threshold = int(fraction * 2**64)
    values = []
    for value in unique:
        draft_id = str(value)
        if draft_id not in assignments:
            digest = hashlib.blake2b(f"{seed}\0{draft_id}".encode("utf-8"), digest_size=8).digest()
            assignments[draft_id] = int.from_bytes(digest, "big") < threshold
        values.append(assignments[draft_id])
    return np.asarray(values, dtype=bool)[inverse]


def load_chunk(spec: ChunkSpec) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, set[str]]:
    stat = spec.path.stat()
    if spec.signature != (0, 0) and spec.signature != (stat.st_size, stat.st_mtime_ns):
        raise ValueError(f"Training data changed during this run: {spec.path}")
    with np.load(spec.path, allow_pickle=False) as data:
        if not {"X", "y", "draft_id"}.issubset(data.files):
            raise ValueError(f"{spec.path}: missing X, y, or draft_id; regenerate with cleanDraftData.py")
        x, y, draft_ids = data["X"], data["y"], data["draft_id"]
        y2 = data["y2"] if "y2" in data.files else np.full(len(y), -1, dtype=np.int32)
        expansions = set(data["expansion"].tolist()) if "expansion" in data.files else set()
    cards = len(spec.source.cards)
    if x.shape != (spec.rows, 2 + 2 * cards) or any(a.shape != (spec.rows,) for a in (y, y2, draft_ids)):
        raise ValueError(f"{spec.path}: array dimensions do not match metadata")
    if x.dtype.kind not in "ui" or (x < 0).any() or (x > 65535).any():
        raise ValueError(f"{spec.path}: X must contain nonnegative integer counts/positions within uint16 range")
    if y.dtype.kind not in "ui" or y2.dtype.kind not in "ui":
        raise ValueError(f"{spec.path}: labels must be integer arrays")
    if ((y < 0) | (y >= cards)).any() or ((y2 < -1) | (y2 >= cards)).any():
        raise ValueError(f"{spec.path}: picked card index is outside the vocabulary")
    if draft_ids.dtype.kind not in "US" or np.any(np.char.strip(draft_ids.astype(str)) == ""):
        raise ValueError(f"{spec.path}: draft_id must contain nonempty strings for draft-level splitting")
    if spec.rows:
        row = np.arange(spec.rows)
        if (x[row, 2 + y] == 0).any():
            raise ValueError(f"{spec.path}: a picked card is absent from its pack")
        two = np.flatnonzero(y2 >= 0)
        if (x[two, 2 + y2[two]] < np.where(y[two] == y2[two], 2, 1)).any():
            raise ValueError(f"{spec.path}: a second pick is absent from its pack or lacks enough copies")
    return x, y.astype(np.int64), y2.astype(np.int64), draft_ids.astype(str), expansions


@dataclass
class TrainingData:
    sources: list[DatasetSource]
    chunks: list[ChunkSpec]
    card_names: list[str]
    set_codes: list[str]
    model_scales: dict[str, int]
    fingerprint: str
    assignments: dict[str, bool]
    split_summary: dict[str, int]
    seed: int
    val_fraction: float

    @classmethod
    def inspect(cls, config: TrainConfig, *, include_test: bool = False) -> "TrainingData":
        paths = sorted(path for path in config.data_dir.rglob("metadata.json")
                       if not any(part.startswith(".") for part in path.relative_to(config.data_dir).parts))
        if not paths:
            raise ValueError(f"No metadata.json found under {config.data_dir}; run cleanDraftData.py first")
        sources: list[DatasetSource] = []
        chunks: list[ChunkSpec] = []
        fingerprint = hashlib.sha256()
        for path in paths:
            raw = path.read_bytes()
            metadata = json.loads(raw)
            manifest = metadata.get("chunk_files", [])
            if metadata.get("chunks") != len(manifest) or metadata.get("rows") != sum(item["rows"] for item in manifest):
                raise ValueError(f"{path}: inconsistent chunk manifest totals")
            test_chunks = [item for item in manifest if "test" in item["file"].casefold()]
            if include_test:
                manifest = test_chunks or manifest
            else:
                manifest = [item for item in manifest if "test" not in item["file"].casefold()]
            if not manifest:
                continue
            if metadata.get("format") != "mtg-draft-picks" or metadata.get("schema_version") != 1:
                raise ValueError(f"Unsupported cleaned-data schema: {path}")
            cards = metadata.get("card_names", [])
            if not cards or not all(isinstance(card, str) and card for card in cards) or len(set(cards)) != len(cards):
                raise ValueError(f"{path}: missing, empty, or duplicate card names")
            expected = ["pack_number", "pick_number", *["pack_card_" + c for c in cards], *["pool_" + c for c in cards]]
            if metadata.get("x_columns") != expected or metadata.get("num_cards") != len(cards):
                raise ValueError(f"{path}: feature layout does not match its card vocabulary")
            source = DatasetSource(path, metadata, cards)
            sources.append(source)
            fingerprint.update(raw)
            seen = set()
            for item in manifest:
                name = item["file"]
                if not isinstance(name, str) or Path(name).name != name or not name.endswith(".npz") or name in seen:
                    raise ValueError(f"{path}: unsafe or duplicate chunk filename")
                seen.add(name)
                chunk_path = (path.parent / name).resolve()
                if not chunk_path.is_relative_to(path.parent.resolve()) or not chunk_path.is_file():
                    raise ValueError(f"Missing or invalid chunk: {chunk_path}")
                if not isinstance(item["rows"], int) or item["rows"] < 1:
                    raise ValueError(f"{path}: chunk row counts must be positive integers")
                chunks.append(ChunkSpec(chunk_path, source, item["rows"]))
        if config.limit_chunks is not None:
            chunks = chunks[:config.limit_chunks]
        if not chunks:
            raise ValueError("No eligible cleaned-data chunks found")
        card_names = sorted({card for source in sources for card in source.cards})
        global_index = {card: index for index, card in enumerate(card_names)}
        for source in sources:
            source.to_global = np.asarray([global_index[card] for card in source.cards], dtype=np.int64)
        assignments: dict[str, bool] = {}
        all_drafts: set[str] = set()
        codes: set[str] = set()
        totals = Counter(train_rows=0, val_rows=0, rows_with_second_pick=0)
        max_pack = max_pick = max_pool_cards = max_pack_cards = 0
        for index, spec in enumerate(chunks, 1):
            x, _, y2, ids, expansions = load_chunk(spec)
            mask = validation_mask(ids, config.val_fraction, config.seed, assignments)
            all_drafts.update(ids.tolist())
            spec.val_rows = int(mask.sum())
            spec.train_rows = spec.rows - spec.val_rows
            totals.update(train_rows=spec.train_rows, val_rows=spec.val_rows, rows_with_second_pick=int((y2 >= 0).sum()))
            codes.update(str(code).strip() for code in expansions if str(code).strip())
            codes.update(str(code).strip() for code in spec.source.metadata.get("expansions", []) if str(code).strip())
            count = len(spec.source.cards)
            max_pack = max(max_pack, int(x[:, 0].max()))
            max_pick = max(max_pick, int(x[:, 1].max()))
            max_pack_cards = max(max_pack_cards, int(x[:, 2:2 + count].sum(1).max()))
            max_pool_cards = max(max_pool_cards, int(x[:, 2 + count:].sum(1).max()))
            stat = spec.path.stat()
            spec.signature = (stat.st_size, stat.st_mtime_ns)
            fingerprint.update(spec.path.name.encode("utf-8"))
            with spec.path.open("rb") as stream:
                while block := stream.read(1024 * 1024):
                    fingerprint.update(block)
            print(f"Checked chunk {index}/{len(chunks)}: {spec.train_rows:,} train, {spec.val_rows:,} validation rows", flush=True)
        val_drafts = sum(assignments.values())
        totals.update(train_drafts=len(all_drafts) - val_drafts, val_drafts=val_drafts)
        if not totals["train_rows"]:
            raise ValueError("No training drafts selected; use a different --seed or a smaller --val-fraction")
        if config.val_fraction > 0 and not totals["val_rows"]:
            raise ValueError("No validation drafts selected; increase --val-fraction, change --seed, or use --val-fraction 0")
        scales = dict(max_packs=max_pack + 1, max_picks=max_pick + 1,
                      max_pool_cards=max(max_pool_cards, 1), max_pack_cards=max(max_pack_cards, 1))
        return cls(sources, chunks, card_names, sorted(codes) or ["unknown_set"], scales,
                   fingerprint.hexdigest(), assignments, dict(totals), config.seed, config.val_fraction)

    def batches(self, batch_size: int, epoch: int, training: bool,
                max_batches: int | None = None) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        rng = np.random.default_rng(self.seed + epoch * 1_000_003)
        order = np.arange(len(self.chunks))
        if training:
            rng.shuffle(order)
        batches = 0
        for index in order:
            spec = self.chunks[index]
            if not (spec.train_rows if training else spec.val_rows):
                continue
            x, y, y2, ids, _ = load_chunk(spec)
            mask = validation_mask(ids, self.val_fraction, self.seed, self.assignments)
            rows = np.flatnonzero(~mask if training else mask)
            if training:
                rng.shuffle(rows)
            mapping = spec.source.to_global
            local_count, count = len(mapping), len(self.card_names)
            identity = local_count == count and np.array_equal(mapping, np.arange(count))
            for start in range(0, len(rows), batch_size):
                if max_batches is not None and batches >= max_batches:
                    return
                selected = rows[start:start + batch_size]
                local = x[selected]
                if identity:
                    features = local
                else:
                    features = np.zeros((len(selected), 2 + 2 * count), dtype=np.uint16)
                    features[:, :2] = local[:, :2]
                    features[:, 2 + mapping] = local[:, 2:2 + local_count]
                    features[:, 2 + count + mapping] = local[:, 2 + local_count:]
                second = y2[selected]
                second = np.where(second >= 0, mapping[second.clip(min=0)], -1)
                yield features, mapping[y[selected]], second
                batches += 1


def loss_terms(logits: torch.Tensor, y: torch.Tensor, y2: torch.Tensor, legal: torch.Tensor,
               smoothing: float = 0.0, choice_weighting: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """Average supervision over recorded picks, with smoothing over legal cards."""
    log_probs = F.log_softmax(logits.float(), dim=1)
    first = -log_probs.gather(1, y[:, None]).squeeze(1)
    second = -log_probs.gather(1, torch.where(y2 >= 0, y2, y)[:, None]).squeeze(1)
    nll = torch.where(y2 >= 0, (first + second) / 2, first)
    smoothed = -log_probs.masked_fill(~legal, 0).sum(1) / legal.sum(1)
    per_row = (1 - smoothing) * nll + smoothing * smoothed
    weights = torch.log2(legal.sum(1).float().clamp_min(2)) if choice_weighting else torch.ones_like(nll)
    return (per_row * weights).sum() / weights.sum(), nll


@dataclass
class Metrics:
    samples: int = 0
    batches: int = 0
    nll_sum: float = 0.0
    top1: int = 0
    top3: int = 0
    mrr_sum: float = 0.0
    nontrivial: int = 0
    nontrivial_top1: int = 0

    def update(self, logits: torch.Tensor, y: torch.Tensor, y2: torch.Tensor,
               legal: torch.Tensor, nll: torch.Tensor) -> None:
        logits = logits.detach()
        prediction = logits.argmax(1)
        correct = (prediction == y) | ((y2 >= 0) & (prediction == y2))
        top = logits.topk(min(3, logits.shape[1]), dim=1).indices
        top3 = (top == y[:, None]).any(1) | ((y2 >= 0) & (top == y2[:, None]).any(1))
        first_rank = 1 + (logits > logits.gather(1, y[:, None])).sum(1)
        second_rank = 1 + (logits > logits.gather(1, torch.where(y2 >= 0, y2, y)[:, None])).sum(1)
        reciprocal = torch.where(y2 >= 0, (first_rank.float().reciprocal() + second_rank.float().reciprocal()) / 2,
                                 first_rank.float().reciprocal())
        hard = legal.sum(1) > 1
        self.samples += len(y)
        self.batches += 1
        self.nll_sum += float(nll.detach().sum())
        self.top1 += int(correct.sum())
        self.top3 += int(top3.sum())
        self.mrr_sum += float(reciprocal.sum())
        self.nontrivial += int(hard.sum())
        self.nontrivial_top1 += int((correct & hard).sum())

    def result(self, seconds: float = 0.0) -> dict[str, Any]:
        if not self.samples:
            raise ValueError("No batches were available for this split")
        return dict(loss=self.nll_sum / self.samples, top1=self.top1 / self.samples,
                    top3=self.top3 / self.samples, mrr=self.mrr_sum / self.samples,
                    nontrivial_top1=self.nontrivial_top1 / self.nontrivial if self.nontrivial else None,
                    nontrivial_rows=self.nontrivial, rows=self.samples, batches=self.batches, seconds=seconds)


def run_epoch(model: DraftScorer, data: TrainingData, config: TrainConfig, device: torch.device,
              epoch: int, optimizer: torch.optim.Optimizer | None = None,
              scaler: torch.amp.GradScaler | None = None) -> dict[str, Any]:
    training = optimizer is not None
    model.train(training)
    metrics, start = Metrics(), time.perf_counter()
    limit = config.max_train_batches if training else config.max_val_batches
    for features, first, second in data.batches(config.batch_size, epoch, training, limit):
        x = torch.as_tensor(features, dtype=torch.float32, device=device)
        y = torch.as_tensor(first, dtype=torch.long, device=device)
        y2 = torch.as_tensor(second, dtype=torch.long, device=device)
        count = model.num_cards
        pack, pool = x[:, 2:2 + count], x[:, 2 + count:]
        legal = pack > 0
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training), torch.autocast(device_type=device.type, enabled=config.amp and device.type == "cuda"):
            logits = model(pool, pack, x[:, 0], x[:, 1])
            loss, nll = loss_terms(logits, y, y2, legal,
                                   config.label_smoothing if training else 0,
                                   config.choice_weighting if training else False)
        if not bool(torch.isfinite(loss)):
            raise ValueError("Training produced a non-finite loss; no checkpoint was written for this epoch")
        if training:
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                if config.grad_clip:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if config.grad_clip:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip, error_if_nonfinite=True)
                optimizer.step()
        metrics.update(logits, y, y2, legal, nll)
        if training and config.log_every and metrics.batches % config.log_every == 0:
            result = metrics.result(time.perf_counter() - start)
            print(f"  batch {metrics.batches}: loss {result['loss']:.4f}, top1 {result['top1']:.3%}, "
                  f"{result['rows'] / max(result['seconds'], 1e-6):,.0f} rows/s", flush=True)
    return metrics.result(time.perf_counter() - start)


def choose_device(requested: str) -> torch.device:
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable in this Python/PyTorch environment; use --device cpu or auto")
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Supported devices are cpu, cuda, cuda:N, and auto")
    if device.type == "cuda" and device.index is not None and device.index >= torch.cuda.device_count():
        raise ValueError(f"CUDA device {device.index} does not exist")
    return device


def set_label(codes: list[str]) -> str:
    label = "+".join(re.sub(r"[^a-zA-Z0-9_-]+", "_", code).strip("_") or "unknown_set" for code in codes)
    if len(label) > 48:
        label = label[:35] + "_" + hashlib.sha256(label.encode()).hexdigest()[:10]
    return label


def atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_name(path.name + ".tmp")
    try:
        temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def save_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    try:
        torch.save(payload, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def read_checkpoint(path: Path | str) -> dict[str, Any]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("format") != CHECKPOINT_FORMAT or checkpoint.get("schema_version") != CHECKPOINT_VERSION:
        raise ValueError("Unsupported training checkpoint format")
    return checkpoint


def train(config: TrainConfig) -> Path:
    config.validate()
    device = choose_device(config.device)
    if config.num_threads:
        torch.set_num_threads(config.num_threads)
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)
    data = TrainingData.inspect(config)
    kwargs = dict(num_cards=len(data.card_names), hidden_dim=config.hidden_dim, hidden_layers=config.hidden_layers,
                  dropout=config.dropout, **data.model_scales)
    model = DraftScorer(**kwargs).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=config.lr_patience, min_lr=config.min_lr)
    use_amp = config.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None
    history: list[dict[str, Any]] = []
    start_epoch, best, stale = 1, math.inf, 0
    label = set_label(data.set_codes)
    if config.resume:
        saved = read_checkpoint(config.resume)
        if saved["data_fingerprint"] != data.fingerprint or saved["card_names"] != data.card_names:
            raise ValueError("Resume dataset differs from the checkpoint; train a new model for changed data or vocabulary")
        if saved["model_kwargs"] != kwargs:
            raise ValueError("Resume model architecture or normalization differs from the checkpoint")
        for key in ("batch_size", "seed", "val_fraction", "lr", "weight_decay", "label_smoothing", "choice_weighting", "grad_clip", "lr_patience", "min_lr", "amp"):
            if saved["train_config"][key] != getattr(config, key):
                raise ValueError(f"Resume requires the original {key}; omit that override to restore the saved setting")
        model.load_state_dict(saved["model_state"])
        optimizer.load_state_dict(saved["optimizer_state"])
        scheduler.load_state_dict(saved["scheduler_state"])
        if scaler is not None and saved["scaler_state"] is not None:
            scaler.load_state_dict(saved["scaler_state"])
        history = saved["history"]
        start_epoch = saved["epoch"] + 1
        best, stale = saved["best_loss"], saved["epochs_without_improvement"]
        torch.set_rng_state(saved["rng_state"])
        if device.type == "cuda" and saved.get("cuda_rng_states"):
            if len(saved["cuda_rng_states"]) == torch.cuda.device_count():
                torch.cuda.set_rng_state_all(saved["cuda_rng_states"])
        run_dir = config.resume.parent
        label = saved["set_label"]
        if config.epochs < start_epoch:
            raise ValueError(f"Checkpoint already completed epoch {start_epoch - 1}; --epochs is the total target and must be larger")
        history_path = run_dir / "history.json"
        if history_path.exists():
            on_disk = json.loads(history_path.read_text(encoding="utf-8"))
            if any(entry["epoch"] >= start_epoch for entry in on_disk):
                raise ValueError("This run contains later epochs; resume its latest checkpoint or start a new run")
    else:
        config.output_dir.mkdir(parents=True, exist_ok=True)
        run_dir = config.output_dir / f"{label}_draftscorer_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
        run_dir.mkdir()
    print(f"Device: {device}; AMP: {use_amp}; model: DraftScorer ({sum(p.numel() for p in model.parameters()):,} parameters)", flush=True)
    print(f"Sets: {', '.join(data.set_codes)}; cards: {len(data.card_names)}; split: {data.split_summary}", flush=True)
    print(f"Checkpoints: {run_dir}", flush=True)
    atomic_json(run_dir / "run.json", dict(model_name="draftscorer", model_kwargs=kwargs, set_codes=data.set_codes,
                data_fingerprint=data.fingerprint, split=data.split_summary, split_algorithm="blake2b-64(seed + NUL + draft_id)",
                train_config=config.serializable(), device=str(device), torch_version=str(torch.__version__),
                sources=[dict(metadata_path=str(source.path), metadata=source.metadata) for source in data.sources]))
    for epoch in range(start_epoch, config.epochs + 1):
        print(f"\nEpoch {epoch}/{config.epochs}", flush=True)
        train_metrics = run_epoch(model, data, config, device, epoch, optimizer, scaler)
        val_metrics = run_epoch(model, data, config, device, epoch) if config.val_fraction else None
        monitored = val_metrics["loss"] if val_metrics else train_metrics["loss"]
        scheduler.step(monitored)
        improved = monitored < best
        best, stale = (monitored, 0) if improved else (best, stale + 1)
        history.append(dict(epoch=epoch, train=train_metrics, val=val_metrics, lr=optimizer.param_groups[0]["lr"]))
        for split, result in (("train", train_metrics), ("validation", val_metrics)):
            if result:
                hard = f"{result['nontrivial_top1']:.3%}" if result["nontrivial_top1"] is not None else "n/a"
                print(f"  {split}: loss {result['loss']:.4f}, top1 {result['top1']:.3%}, top3 {result['top3']:.3%}, "
                      f"nontrivial top1 {hard}, {result['rows']:,} rows, {result['seconds']:.1f}s", flush=True)
        payload = dict(format=CHECKPOINT_FORMAT, schema_version=CHECKPOINT_VERSION, model_name="draftscorer",
                       model_kwargs=kwargs, model_state=model.state_dict(), card_names=data.card_names,
                       set_codes=data.set_codes, set_label=label, epoch=epoch, best_loss=best,
                       best_metric="validation_nll" if val_metrics else "training_nll",
                       epochs_without_improvement=stale, optimizer_state=optimizer.state_dict(),
                       scheduler_state=scheduler.state_dict(), scaler_state=scaler.state_dict() if scaler else None,
                       train_config=config.serializable(), data_fingerprint=data.fingerprint, split=data.split_summary,
                       history=history, rng_state=torch.get_rng_state(),
                       cuda_rng_states=torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
                       torch_version=str(torch.__version__))
        if improved:
            save_checkpoint(run_dir / f"{label}_draftscorer_best.pt", payload)
        save_checkpoint(run_dir / f"{label}_draftscorer_last.pt", payload)
        if config.save_every and epoch % config.save_every == 0:
            save_checkpoint(run_dir / f"{label}_draftscorer_epoch_{epoch:03d}.pt", payload)
        atomic_json(run_dir / "history.json", history)
        if config.patience and stale >= config.patience:
            print(f"Early stopping after {stale} epochs without improvement", flush=True)
            break
    print(f"Finished. Best checkpoint: {run_dir / (label + '_draftscorer_best.pt')}", flush=True)
    return run_dir


def parse_args(argv: Sequence[str] | None = None) -> TrainConfig:
    # Suppressed defaults let --resume inherit saved settings unless explicitly overridden.
    parser = argparse.ArgumentParser(description=__doc__, argument_default=argparse.SUPPRESS)
    parser.add_argument("--data-dir", type=Path, help="Cleaned data root; metadata files are discovered recursively. Default: trainingData.")
    parser.add_argument("--output-dir", type=Path, help="Root for new run folders. Default: models. Resume continues in the checkpoint's folder.")
    parser.add_argument("--resume", type=Path, help="Continue a last checkpoint with its saved settings; --epochs is the total target.")
    defaults = TrainConfig()
    for name in ("epochs", "batch_size", "hidden_dim", "hidden_layers", "seed", "num_threads", "lr_patience", "patience", "log_every", "save_every", "limit_chunks", "max_train_batches", "max_val_batches"):
        parser.add_argument("--" + name.replace("_", "-"), type=int, help=f"{name.replace('_', ' ')} (default: {getattr(defaults, name)}).")
    for name in ("dropout", "lr", "weight_decay", "label_smoothing", "val_fraction", "grad_clip", "min_lr"):
        parser.add_argument("--" + name.replace("_", "-"), type=float, help=f"{name.replace('_', ' ')} (default: {getattr(defaults, name)}).")
    parser.add_argument("--device", help="auto, cpu, cuda, or cuda:N. Default: auto.")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, help="Enable CUDA mixed precision. Default: disabled.")
    parser.add_argument("--choice-weighting", action=argparse.BooleanOptionalAction, help="Weight training loss by log2 of legal card types. Default: enabled.")
    values = vars(parser.parse_args(argv))
    if values.get("resume"):
        inherited = read_checkpoint(values["resume"])["train_config"]
        inherited.update(values)
        values = inherited
    return TrainConfig(**values)


def main(argv: Sequence[str] | None = None) -> int:
    try:
        train(parse_args(argv))
    except (ValueError, OSError, KeyError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
