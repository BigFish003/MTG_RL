#!/usr/bin/env python3
"""Stream 17Lands draft CSVs into set-independent, pickle-free NPZ chunks."""

from __future__ import annotations

import argparse
import bz2
from collections import Counter
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import csv
import glob
import gzip
import hashlib
import json
import lzma
from pathlib import Path
import re
import sys
import tempfile
from typing import Any, Sequence

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT = ROOT / "rawData"
DEFAULT_OUTPUT = ROOT / "trainingData"
PACK_PREFIX = "pack_card_"
POOL_PREFIX = "pool_"
RANKS = ("bronze", "silver", "gold", "platinum", "diamond", "mythic")
RANK_PATTERN = r"^(bronze|silver|gold|platinum|diamond|mythic)(?:$|[\s_#\d-])"
CSV_SUFFIXES = (".csv", ".csv.gz", ".csv.bz2", ".csv.xz")
METRIC_ALIASES = {
    "rank": ("rank", "user_rank"),
    "win_rate": ("user_game_win_rate_bucket", "user_game_win_rate", "user_win_rate"),
    "games": ("user_n_games_bucket", "user_n_games", "user_games_played"),
    "wins": ("event_match_wins",),
    "losses": ("event_match_losses",),
}
METRIC_HELP = {
    "win_rate": "Player's historical game win-rate bucket (0 to 1).",
    "games": "Player's historical games-played bucket, not this event's match count.",
    "wins": "Match wins in this draft event (game wins in best-of-one).",
    "losses": "Match losses in this draft event.",
    "event_matches": "Event match wins + losses; not a best-of-three game count.",
    "event_win_rate": "Event match wins / (wins + losses), from 0 to 1.",
}
RATE_METRICS = {"win_rate", "event_win_rate"}
CHUNK_PATTERN = re.compile(r"draft_(?:xy|test)_chunk_\d+\.npz$")
ARRAY_DTYPES = {
    "X": "uint16",
    "y": "int32",
    "y2": "int32",
    "draft_id": "unicode",
    "draft_time": "unicode",
    "expansion": "unicode",
    "event_type": "unicode",
    "source_index": "uint32",
    "source_row": "uint64",
}


@dataclass
class FilterConfig:
    """All bounds are inclusive; multiple filters are combined with AND.

    Example: FilterConfig(min_rank="diamond", bounds={"win_rate": (0.6, None)}).
    numeric_bounds can filter any additional numeric column in the raw CSV.
    """

    min_rank: str | None = None
    ranks: tuple[str, ...] = ()
    bounds: dict[str, tuple[float | None, float | None]] = field(default_factory=dict)
    numeric_bounds: dict[str, tuple[float | None, float | None]] = field(default_factory=dict)
    columns: dict[str, str] = field(default_factory=dict)

    def validate(self) -> None:
        if self.min_rank is not None:
            self.min_rank = self.min_rank.strip().lower()
            if self.min_rank not in RANKS:
                raise ValueError(f"Unknown minimum rank: {self.min_rank}")
        self.ranks = tuple(sorted({rank.strip().lower() for rank in self.ranks}))
        if set(self.ranks) - set(RANKS):
            raise ValueError(f"Ranks must be chosen from: {', '.join(RANKS)}")
        for name in self.bounds:
            if name not in METRIC_HELP:
                raise ValueError(f"Unknown skill metric: {name}")
        for name in self.columns:
            if name not in METRIC_ALIASES:
                raise ValueError(f"Unknown metric column override: {name}")
        for bounds, named in ((self.bounds, True), (self.numeric_bounds, False)):
            for name, pair in bounds.items():
                if not name or len(pair) != 2:
                    raise ValueError(f"Expected a minimum/maximum pair for {name!r}")
                low, high = pair
                for value in pair:
                    if value is None:
                        continue
                    if not np.isfinite(value):
                        raise ValueError(f"Non-finite filter bound for {name}")
                    if named and (value < 0 or (name in RATE_METRICS and value > 1)):
                        raise ValueError(f"{name} bounds must be nonnegative and rates must be in [0, 1]")
                    if named and name not in RATE_METRICS and value != int(value):
                        raise ValueError(f"{name} bounds must be whole counts")
                if low is not None and high is not None and low > high:
                    raise ValueError(f"Minimum exceeds maximum for {name}")


@dataclass
class Source:
    path: Path
    columns: list[str]
    cards: list[str]
    features: list[str]
    metrics: dict[str, str | None]
    expansion: str
    event_type: str
    stats: Counter = field(default_factory=lambda: Counter({
        "rows_read": 0, "rows_filtered": 0, "rows_invalid": 0,
        "rows_written": 0, "rows_omitted_by_limit": 0,
    }))
    filter_rejections: Counter = field(default_factory=Counter)
    invalid_rejections: Counter = field(default_factory=Counter)


def discover_inputs(inputs: Path | str | Sequence[Path | str] | None) -> list[Path]:
    if inputs is None:
        values = [DEFAULT_INPUT]
    elif isinstance(inputs, (str, Path)):
        values = [inputs]
    else:
        values = list(inputs)
    paths: set[Path] = set()
    for value in values:
        matches = [Path(value)] if not glob.has_magic(str(value)) else [Path(p) for p in glob.glob(str(value), recursive=True)]
        if not matches:
            raise ValueError(f"No input files match: {value}")
        for path in matches:
            if path.is_dir():
                paths.update(p.resolve() for p in path.rglob("*") if p.is_file() and p.name.lower().endswith(CSV_SUFFIXES))
            elif path.is_file() and path.name.lower().endswith(CSV_SUFFIXES):
                paths.add(path.resolve())
            else:
                raise ValueError(f"Input is not a CSV, compressed CSV, or directory: {path}")
    if not paths:
        raise ValueError(f"No draft CSVs found. Put data in {DEFAULT_INPUT} or pass --input.")
    return sorted(paths)


def read_header(path: Path) -> list[str]:
    opener = {".gz": gzip.open, ".bz2": bz2.open, ".xz": lzma.open}.get(path.suffix.lower(), open)
    with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
        columns = next(csv.reader(stream), None)
    if not columns or any(not column for column in columns):
        raise ValueError(f"Empty CSV or unnamed header column: {path}")
    duplicates = [name for name, count in Counter(columns).items() if count > 1]
    if duplicates:
        raise ValueError(f"Duplicate CSV columns in {path.name}: {duplicates[:5]}")
    return columns


def inspect_source(path: Path, filters: FilterConfig, set_code: str | None) -> Source:
    columns = read_header(path)
    missing = {"draft_id", "pack_number", "pick_number", "pick"} - set(columns)
    if missing:
        raise ValueError(f"{path.name}: missing required columns: {', '.join(sorted(missing))}")
    cards = [c[len(PACK_PREFIX):] for c in columns if c.startswith(PACK_PREFIX)]
    pool_cards = [c[len(POOL_PREFIX):] for c in columns if c.startswith(POOL_PREFIX)]
    if not cards or any(not card for card in cards):
        raise ValueError(f"{path.name}: no valid pack_card_* columns")
    if set(cards) != set(pool_cards):
        raise ValueError(f"{path.name}: pack_card_* and pool_* must describe the same cards (column order may differ)")
    metrics = {
        name: filters.columns.get(name) or next((alias for alias in aliases if alias in columns), None)
        for name, aliases in METRIC_ALIASES.items()
    }
    required = set(filters.bounds) & set(METRIC_ALIASES)
    if filters.min_rank or filters.ranks:
        required.add("rank")
    if set(filters.bounds) & {"event_matches", "event_win_rate"}:
        required.update(("wins", "losses"))
    required.update(filters.columns)
    for name in sorted(required):
        if metrics[name] not in columns:
            raise ValueError(f"{path.name}: requested {name} filter requires a column such as {METRIC_ALIASES[name][0]}; use --{name.replace('_', '-')}-column for a different name")
    for column in filters.numeric_bounds:
        if column not in columns:
            raise ValueError(f"{path.name}: requested numeric filter column is missing: {column}")
    match = re.match(r"draft_data_public\.([^.]+)\.([^.]+)\.csv", path.name, re.IGNORECASE)
    return Source(
        path=path, columns=columns, cards=cards,
        features=["pack_number", "pick_number", *[PACK_PREFIX + c for c in cards], *[POOL_PREFIX + c for c in cards]],
        metrics=metrics, expansion=set_code or (match[1] if match else ""),
        event_type=match[2] if match else "",
    )


def numeric_values(series: pd.Series) -> np.ndarray:
    return pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)


def filter_rows(frame: pd.DataFrame, source: Source, filters: FilterConfig) -> np.ndarray:
    keep = np.ones(len(frame), dtype=bool)

    def apply(name: str, valid: np.ndarray) -> None:
        source.filter_rejections[name] += int(np.count_nonzero(keep & ~valid))
        keep[:] &= valid

    if filters.min_rank or filters.ranks:
        ranks = frame[source.metrics["rank"]].str.strip().str.lower().str.extract(RANK_PATTERN, expand=False).fillna("")
        valid = ranks.isin(RANKS).to_numpy(copy=True)
        if filters.min_rank:
            valid &= ranks.isin(RANKS[RANKS.index(filters.min_rank):]).to_numpy()
        if filters.ranks:
            valid &= ranks.isin(filters.ranks).to_numpy()
        apply("rank", valid)

    cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def metric(name: str) -> tuple[np.ndarray, np.ndarray]:
        if name not in cache:
            if name in ("event_matches", "event_win_rate"):
                wins, wins_ok = metric("wins")
                losses, losses_ok = metric("losses")
                total = wins + losses
                values = total if name == "event_matches" else np.divide(wins, total, out=np.full(len(frame), np.nan), where=total > 0)
                valid = wins_ok & losses_ok & np.isfinite(values)
            else:
                values = numeric_values(frame[source.metrics[name]])
                valid = np.isfinite(values) & (values >= 0)
                valid &= (values <= 1) if name in RATE_METRICS else (values == np.floor(values))
            cache[name] = values, valid
        return cache[name]

    for name, (low, high) in filters.bounds.items():
        values, valid = metric(name)
        valid = valid.copy()
        if low is not None:
            valid &= values >= low
        if high is not None:
            valid &= values <= high
        apply(name, valid)
    for column, (low, high) in filters.numeric_bounds.items():
        values = numeric_values(frame[column])
        valid = np.isfinite(values)
        if low is not None:
            valid &= values >= low
        if high is not None:
            valid &= values <= high
        apply(f"column:{column}", valid)
    return keep


def text_values(frame: pd.DataFrame, column: str, fallback: str = "") -> np.ndarray:
    if column not in frame:
        return np.repeat(np.asarray([fallback], dtype=str), len(frame))
    values = frame[column].fillna("").astype(str).to_numpy(dtype=str)
    return np.where(values == "", fallback, values)


def encode_rows(
    frame: pd.DataFrame, row_numbers: np.ndarray, source: Source, source_index: int,
    card_to_index: dict[str, int], invalid_rows: str,
) -> dict[str, np.ndarray]:
    values = frame[source.features].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
    keep = np.ones(len(frame), dtype=bool)

    def reject(reason: str, valid: np.ndarray) -> None:
        rejected = keep & ~valid
        if rejected.any() and invalid_rows == "error":
            row = int(row_numbers[np.flatnonzero(rejected)[0]])
            raise ValueError(f"{source.path.name}: data row {row}: {reason}")
        source.invalid_rejections[reason] += int(rejected.sum())
        keep[:] &= valid

    draft_ids = np.char.strip(text_values(frame, "draft_id"))
    reject("missing_draft_id", draft_ids != "")
    numeric_ok = np.isfinite(values).all(axis=1) & (values >= 0).all(axis=1)
    numeric_ok &= (values <= np.iinfo(np.uint16).max).all(axis=1)
    numeric_ok &= (values == np.floor(values)).all(axis=1)
    reject("invalid_feature_count_or_position", numeric_ok)

    local_index = {card: index for index, card in enumerate(source.cards)}
    picks = text_values(frame, "pick")
    second_picks = text_values(frame, "pick_2")
    first = pd.Series(picks).map(local_index).fillna(-1).to_numpy(dtype=np.int32)
    second = pd.Series(second_picks).map(local_index).fillna(-1).to_numpy(dtype=np.int32)
    reject("unknown_pick", first >= 0)
    reject("unknown_second_pick", (second_picks == "") | (second >= 0))

    legal = np.zeros(len(frame), dtype=bool)
    rows = np.flatnonzero(keep)
    if len(rows):
        legal[rows] = values[rows, 2 + first[rows]] >= 1
        two = rows[second[rows] >= 0]
        # Two copies of one card require two copies in the original pack.
        legal[two] &= values[two, 2 + second[two]] >= np.where(first[two] == second[two], 2, 1)
    reject("picked_card_not_in_pack", legal)

    rows = np.flatnonzero(keep)
    count = len(card_to_index)
    global_indices = np.asarray([card_to_index[card] for card in source.cards], dtype=np.int32)
    x = np.zeros((len(rows), 2 + 2 * count), dtype=np.uint16)
    destinations = np.concatenate(([0, 1], 2 + global_indices, 2 + count + global_indices))
    x[:, destinations] = values[rows].astype(np.uint16)
    y2 = np.full(len(rows), -1, dtype=np.int32)
    has_second = second[rows] >= 0
    y2[has_second] = global_indices[second[rows][has_second]]
    source.stats["rows_invalid"] += int((~keep).sum())
    return {
        "X": x,
        "y": global_indices[first[rows]],
        "y2": y2,
        "draft_id": draft_ids[rows],
        "draft_time": text_values(frame, "draft_time")[rows],
        "expansion": text_values(frame, "expansion", source.expansion)[rows],
        "event_type": text_values(frame, "event_type", source.event_type)[rows],
        "source_index": np.full(len(rows), source_index, dtype=np.uint32),
        "source_row": row_numbers[rows].astype(np.uint64),
    }


class ChunkWriter:
    def __init__(self, directory: Path, chunk_size: int | None, compressed: bool):
        self.directory = directory
        self.chunk_size = chunk_size
        self.compressed = compressed
        self.buffers: dict[str, list[np.ndarray]] = {key: [] for key in ARRAY_DTYPES}
        self.buffered = 0
        self.rows = 0
        self.chunks: list[dict[str, Any]] = []

    def add(self, batch: dict[str, np.ndarray]) -> None:
        offset = 0
        while offset < len(batch["y"]):
            take = len(batch["y"]) - offset
            if self.chunk_size is not None:
                take = min(self.chunk_size - self.buffered, take)
            for key in self.buffers:
                self.buffers[key].append(batch[key][offset:offset + take])
            self.buffered += take
            offset += take
            if self.buffered == self.chunk_size:
                self.flush()

    def flush(self) -> None:
        if not self.buffered:
            return
        arrays = {key: np.concatenate(parts, axis=0) for key, parts in self.buffers.items()}
        kind = "test" if self.chunk_size is None else "xy"
        name = f"draft_{kind}_chunk_{len(self.chunks):04d}.npz"
        save = np.savez_compressed if self.compressed else np.savez
        save(self.directory / name, **arrays)
        self.chunks.append({"file": name, "rows": self.buffered})
        self.rows += self.buffered
        print(f"Wrote {name}: {self.buffered:,} rows ({self.rows:,} total)", flush=True)
        self.buffers = {key: [] for key in self.buffers}
        self.buffered = 0


def publish_dataset(staging: Path, destination: Path, metadata: dict[str, Any]) -> None:
    manifest = staging / "metadata.json"
    manifest.write_text(json.dumps(metadata, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    names = {chunk["file"] for chunk in metadata["chunk_files"]}
    for name in names:
        (staging / name).replace(destination / name)
    for old in destination.iterdir():
        if old.is_file() and CHUNK_PATTERN.fullmatch(old.name) and old.name not in names:
            old.unlink()
    manifest.replace(destination / manifest.name)


def clean_draft_data(
    inputs: Path | str | Sequence[Path | str] | None = None,
    output_dir: Path | str = DEFAULT_OUTPUT,
    *,
    filters: FilterConfig | None = None,
    chunk_size: int = 100_000,
    read_chunk_size: int = 10_000,
    limit_rows: int | None = None,
    invalid_rows: str = "drop",
    overwrite: bool = False,
    compressed: bool = True,
    set_code: str | None = None,
    test_percent: float = 0,
    test_seed: int = 42,
    test_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Write a coherent dataset; return the same metadata saved to metadata.json.

    No rank/outcome filtering is enabled unless requested. Invalid selected rows
    are counted and dropped, or abort the run with invalid_rows="error". Source
    files are only read. Existing datasets require explicit overwrite=True.
    """
    for name, value in (("chunk_size", chunk_size), ("read_chunk_size", read_chunk_size), ("limit_rows", limit_rows)):
        if value is not None and (not isinstance(value, int) or value <= 0):
            raise ValueError(f"{name} must be a positive integer")
    if invalid_rows not in ("drop", "error"):
        raise ValueError("invalid_rows must be 'drop' or 'error'")
    if not 0 <= test_percent < 100:
        raise ValueError("test_percent must be in [0, 100)")
    if test_dir is not None and not test_percent:
        raise ValueError("test_dir requires a positive test_percent")
    if test_percent and limit_rows is not None:
        raise ValueError("limit_rows cannot be combined with a draft-level test split")
    filters = filters or FilterConfig()
    filters.validate()
    sources = [inspect_source(path, filters, set_code) for path in discover_inputs(inputs)]
    cards = sorted({card for source in sources for card in source.cards})
    if len(cards) > np.iinfo(np.int32).max:
        raise ValueError("Card vocabulary exceeds the int32 label range")
    card_to_index = {card: index for index, card in enumerate(cards)}
    x_columns = ["pack_number", "pick_number", *[PACK_PREFIX + c for c in cards], *[POOL_PREFIX + c for c in cards]]
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = output_dir / "metadata.json"
    test_output = None
    if test_dir is not None:
        test_output = Path(test_dir).resolve()
        if (test_output.is_relative_to(DEFAULT_OUTPUT.resolve()) or test_output.is_relative_to(output_dir)
                or output_dir.is_relative_to(test_output)):
            raise ValueError("test_dir must be outside trainingData and separate from the training output")
        test_output.mkdir(parents=True, exist_ok=True)
    for directory in (output_dir, test_output):
        if directory is not None and not overwrite and any(
            p.is_file() and (p.name == "metadata.json" or CHUNK_PATTERN.fullmatch(p.name))
            for p in directory.iterdir()
        ):
            raise ValueError(f"Dataset already exists in {directory}; choose another output directory or pass --overwrite")

    written = 0
    stage_min: np.ndarray | None = None
    stage_max: np.ndarray | None = None
    max_pack_cards = max_pool_cards = two_pick_rows = 0
    expansions: set[str] = set()
    events: set[str] = set()
    # Keep the previous dataset intact if parsing or validation fails mid-run.
    threshold = int(test_percent / 100 * 2**64)
    assignments: dict[str, bool] = {}
    test_staging = (tempfile.TemporaryDirectory(prefix=".draft-test-", dir=test_output)
                    if test_output is not None else nullcontext())
    with tempfile.TemporaryDirectory(prefix=".draft-clean-", dir=output_dir) as temporary, test_staging as test_temporary:
        staging = Path(temporary)
        writer = ChunkWriter(staging, chunk_size, compressed)
        test_writer = ChunkWriter(Path(test_temporary) if test_temporary else staging, None, compressed)
        for source_index, source in enumerate(sources):
            print(f"Reading {source.path.name} ({len(source.cards):,} cards)", flush=True)
            usecols = set(source.features) | {"pick", "draft_id"}
            usecols.update(c for c in ("pick_2", "draft_time", "expansion", "event_type") if c in source.columns)
            usecols.update(c for c in source.metrics.values() if c in source.columns)
            usecols.update(filters.numeric_bounds)
            text_dtypes = {c: str for c in usecols if c not in source.features}
            compression = {".gz": "gzip", ".bz2": "bz2", ".xz": "xz"}.get(source.path.suffix.lower())
            with pd.read_csv(source.path, usecols=list(usecols), dtype=text_dtypes, keep_default_na=False,
                             encoding="utf-8-sig", compression=compression, chunksize=read_chunk_size) as reader:
                for frame in reader:
                    offset = source.stats["rows_read"]
                    source.stats["rows_read"] += len(frame)
                    selected = filter_rows(frame, source, filters)
                    source.stats["rows_filtered"] += int((~selected).sum())
                    if not selected.any():
                        continue
                    row_numbers = np.flatnonzero(selected).astype(np.uint64) + offset + 1
                    batch = encode_rows(frame.loc[selected], row_numbers, source, source_index, card_to_index, invalid_rows)
                    if test_percent:
                        unique, inverse = np.unique(batch["draft_id"], return_inverse=True)
                        for value in unique:
                            draft_id = str(value)
                            if draft_id not in assignments:
                                digest = hashlib.blake2b(f"test\0{test_seed}\0{draft_id}".encode("utf-8"), digest_size=8).digest()
                                assignments[draft_id] = int.from_bytes(digest, "big") < threshold
                        holdout = np.array([assignments[value] for value in unique], dtype=bool)[inverse]
                        test_writer.add({key: value[holdout] for key, value in batch.items()})
                        source.stats["rows_held_out"] += int(holdout.sum())
                        batch = {key: value[~holdout] for key, value in batch.items()}
                    if limit_rows is not None:
                        take = min(len(batch["y"]), limit_rows - written)
                        source.stats["rows_omitted_by_limit"] += len(batch["y"]) - take
                        batch = {key: value[:take] for key, value in batch.items()}
                    size = len(batch["y"])
                    if size:
                        stage = batch["X"][:, :2]
                        stage_min = stage.min(0) if stage_min is None else np.minimum(stage_min, stage.min(0))
                        stage_max = stage.max(0) if stage_max is None else np.maximum(stage_max, stage.max(0))
                        max_pack_cards = max(max_pack_cards, int(batch["X"][:, 2:2 + len(cards)].sum(1).max()))
                        max_pool_cards = max(max_pool_cards, int(batch["X"][:, 2 + len(cards):].sum(1).max()))
                        two_pick_rows += int((batch["y2"] >= 0).sum())
                        expansions.update(batch["expansion"].tolist())
                        events.update(batch["event_type"].tolist())
                        writer.add(batch)
                        source.stats["rows_written"] += size
                        written += size
                    if limit_rows is not None and written >= limit_rows:
                        break
            if limit_rows is not None and written >= limit_rows:
                break
        writer.flush()
        test_writer.flush()
        stats = Counter()
        filter_rejections = Counter()
        invalid_rejections = Counter()
        for source in sources:
            stats.update(source.stats)
            filter_rejections.update(source.filter_rejections)
            invalid_rejections.update(source.invalid_rejections)
        metadata = {
            "format": "mtg-draft-picks", "schema_version": 1,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "rows": written, "chunks": len(writer.chunks), "chunk_files": writer.chunks,
            "num_cards": len(cards), "num_features": len(x_columns),
            "x_dtype": "uint16", "y_dtype": "int32", "x_columns": x_columns,
            "x_layout": {"pack_number": 0, "pick_number": 1, "pack_counts": [2, 2 + len(cards)],
                         "pool_counts": [2 + len(cards), 2 + 2 * len(cards)], "slice_bounds": "[start, stop)"},
            "y_column": "pick", "y_encoding": "zero-based card_index",
            "y2_column": "pick_2", "y2_missing_value": -1, "rows_with_second_pick": two_pick_rows,
            "second_pick_semantics": "y and y2 select from the same pre-pick pack; no synthetic intermediate state is added.",
            "card_index_source": "Lexically sorted union of pack_card_* names across all input headers, including bonus cards.",
            "card_names": cards, "card_to_index": card_to_index,
            "array_dtypes": ARRAY_DTYPES,
            "source_row_semantics": "One-based CSV data record number, excluding the header.",
            "draft_split_guidance": "Keep every row with the same draft_id in the same training/validation/test split.",
            "position_encoding": "Original nonnegative integer pack_number/pick_number; no fixed pack count or pack size.",
            "observed_positions": {"minimum": stage_min.tolist() if stage_min is not None else None,
                                   "maximum": stage_max.tolist() if stage_max is not None else None,
                                   "embedding_sizes": (stage_max.astype(np.int64) + 1).tolist() if stage_max is not None else None},
            "max_observed_pack_cards": max_pack_cards, "max_observed_pool_cards": max_pool_cards,
            "expansions": sorted(expansions - {""}), "event_types": sorted(events - {""}),
            "filters": json.loads(json.dumps(asdict(filters), allow_nan=False)), "metric_definitions": METRIC_HELP,
            "missing_filter_value_policy": "Reject rows with missing, non-finite, or invalid values for an active filter.",
            "invalid_rows_policy": invalid_rows, "statistics": dict(stats),
            "filter_rejections": dict(filter_rejections), "invalid_rejections": dict(invalid_rejections),
            "rejection_count_semantics": "First failing filter or validation reason per row; filtered rows are not feature-validated.",
            "settings": {"chunk_size": chunk_size, "read_chunk_size": read_chunk_size, "compressed": compressed,
                         "limit_rows": limit_rows, "row_limit_reached": limit_rows is not None and written >= limit_rows},
            "sources": [{"path": str(source.path), "bytes": source.path.stat().st_size,
                         "num_cards": len(source.cards), "metric_columns": source.metrics,
                         "available_metadata_columns": [c for c in source.columns if not c.startswith((PACK_PREFIX, POOL_PREFIX))],
                         "statistics": dict(source.stats), "filter_rejections": dict(source.filter_rejections),
                         "invalid_rejections": dict(source.invalid_rejections)} for source in sources],
        }
        if test_percent:
            if not written or not test_writer.rows:
                raise ValueError("The draft split produced an empty training or test dataset")
            metadata["test_split"] = {"percent": test_percent, "seed": test_seed,
                                      "algorithm": "blake2b-64(test + NUL + seed + NUL + draft_id)"}
        if test_percent and test_output is None:
            metadata.update(rows=written + test_writer.rows, chunks=len(writer.chunks) + len(test_writer.chunks),
                            chunk_files=writer.chunks + test_writer.chunks,
                            training_rows=written, test_rows=test_writer.rows)
        if test_output is not None:
            test_metadata = {
                **metadata, "partition": "test", "rows": test_writer.rows,
                "chunks": len(test_writer.chunks), "chunk_files": test_writer.chunks,
            }
            with np.load(test_writer.directory / test_writer.chunks[0]["file"], allow_pickle=False) as arrays:
                x = arrays["X"]
                stage = x[:, :2]
                test_metadata.update(
                    rows_with_second_pick=int((arrays["y2"] >= 0).sum()),
                    observed_positions={"minimum": stage.min(0).tolist(), "maximum": stage.max(0).tolist(),
                                        "embedding_sizes": (stage.max(0).astype(np.int64) + 1).tolist()},
                    max_observed_pack_cards=int(x[:, 2:2 + len(cards)].sum(1).max()),
                    max_observed_pool_cards=int(x[:, 2 + len(cards):].sum(1).max()),
                    expansions=sorted(set(arrays["expansion"]) - {""}),
                    event_types=sorted(set(arrays["event_type"]) - {""}),
                )
            test_metadata["statistics"] = {**stats, "rows_written": test_writer.rows}
            test_metadata["sources"] = [
                {**source, "statistics": {**source["statistics"],
                                         "rows_written": source["statistics"].get("rows_held_out", 0)}}
                for source in metadata["sources"]
            ]
            publish_dataset(test_writer.directory, test_output, test_metadata)
        publish_dataset(staging, output_dir, metadata)
    print(f"Finished: {written:,} rows, {len(writer.chunks):,} chunks; metadata: {metadata_path}", flush=True)
    return metadata


def positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--input", nargs="+", type=Path, default=[DEFAULT_INPUT], help="CSV files, directories (recursive), or quoted globs; compressed CSVs are supported.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT, help="Destination for every NPZ and metadata.json.")
    parser.add_argument("--test-percent", type=float, default=0, help="Percentage of whole drafts to hold out (approximately).")
    parser.add_argument("--test-seed", type=int, default=42, help="Use the same seed and percentage across filters to share the holdout.")
    parser.add_argument("--test-dir", type=Path, help="Optional external destination for the test chunk and its metadata. By default the test chunk shares the training manifest.")
    parser.add_argument("--chunk-size", "--chunksize", type=positive_int, default=100_000, help="Retained rows per output chunk; only the final chunk may be smaller.")
    parser.add_argument("--read-chunk-size", type=positive_int, default=10_000, help="Raw CSV records read at a time; controls parsing memory.")
    parser.add_argument("--limit-rows", type=positive_int, help="Stop after writing this many retained rows (for smoke tests).")
    parser.add_argument("--invalid-rows", choices=("drop", "error"), default="drop", help="Count and drop invalid training rows, or abort without replacing the existing dataset.")
    parser.add_argument("--overwrite", action="store_true", help="Replace this directory's generated chunks and metadata after a successful run.")
    parser.add_argument("--no-compress", action="store_true", help="Write uncompressed NPZ files for faster output and larger files.")
    parser.add_argument("--set-code", help="Fallback expansion label for CSVs without expansion values; otherwise inferred from the filename.")
    parser.add_argument("--min-rank", type=str.lower, choices=RANKS, help="Minimum rank tier, inclusive; subtiers are ignored.")
    parser.add_argument("--ranks", nargs="+", help="Allowed rank tiers, separated by spaces or commas; case insensitive.")
    for name, description in METRIC_HELP.items():
        for bound in ("min", "max"):
            parser.add_argument(f"--{bound}-{name.replace('_', '-')}", type=float, help=f"Inclusive {bound}imum. {description}")
    for name in METRIC_ALIASES:
        parser.add_argument(f"--{name.replace('_', '-')}-column", help=f"Override the detected raw column for {name}.")
    parser.add_argument("--min-column", nargs=2, action="append", default=[], metavar=("COLUMN", "VALUE"), help="Inclusive minimum on any numeric CSV column; repeatable.")
    parser.add_argument("--max-column", nargs=2, action="append", default=[], metavar=("COLUMN", "VALUE"), help="Inclusive maximum on any numeric CSV column; repeatable.")
    return parser.parse_args(argv)


def filters_from_args(args: argparse.Namespace) -> FilterConfig:
    bounds = {}
    for name in METRIC_HELP:
        pair = (getattr(args, f"min_{name}"), getattr(args, f"max_{name}"))
        if pair != (None, None):
            bounds[name] = pair
    numeric: dict[str, list[float | None]] = {}
    for index, pairs in enumerate((args.min_column, args.max_column)):
        for column, raw_value in pairs:
            value = float(raw_value)
            if not np.isfinite(value):
                raise ValueError(f"Non-finite filter bound for {column}")
            pair = numeric.setdefault(column, [None, None])
            previous = pair[index]
            pair[index] = value if previous is None else (max(previous, value) if index == 0 else min(previous, value))
    return FilterConfig(
        min_rank=args.min_rank,
        ranks=tuple(rank for value in (args.ranks or []) for rank in value.split(",") if rank),
        bounds=bounds, numeric_bounds={column: tuple(pair) for column, pair in numeric.items()},
        columns={name: value for name in METRIC_ALIASES if (value := getattr(args, f"{name}_column")) is not None},
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        clean_draft_data(args.input, args.output_dir, filters=filters_from_args(args), chunk_size=args.chunk_size,
                         read_chunk_size=args.read_chunk_size, limit_rows=args.limit_rows, invalid_rows=args.invalid_rows,
                         overwrite=args.overwrite, compressed=not args.no_compress, set_code=args.set_code,
                         test_percent=args.test_percent, test_seed=args.test_seed, test_dir=args.test_dir)
    except (ValueError, OSError, EOFError, pd.errors.ParserError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
