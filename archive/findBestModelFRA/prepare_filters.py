"""Derive additional whole-draft filters from the existing audited holdout split."""

from collections import Counter
from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cleanDraftData import ChunkWriter, publish_dataset, RANK_PATTERN


def main():
    source = ROOT / "trainingData/.holdout10/All"
    source_metadata = json.loads((source / "metadata.json").read_bytes())
    if len(source_metadata["sources"]) != 1:
        raise ValueError("This derivation requires one raw source")
    raw_path = Path(source_metadata["sources"][0]["path"])
    raw_masks = {"Platinum": [], "HighWinRate": []}
    columns = ["rank", "user_game_win_rate_bucket"]
    for frame in pd.read_csv(raw_path, usecols=columns, dtype=str, keep_default_na=False, chunksize=100000):
        ranks = frame["rank"].str.strip().str.lower().str.extract(RANK_PATTERN, expand=False).fillna("")
        rates = pd.to_numeric(frame["user_game_win_rate_bucket"], errors="coerce")
        raw_masks["Platinum"].append(ranks.isin(["platinum", "diamond", "mythic"]).to_numpy())
        raw_masks["HighWinRate"].append((rates.ge(0.60) & rates.le(1)).to_numpy())
    raw_masks = {name: np.concatenate(parts) for name, parts in raw_masks.items()}
    benchmark = ROOT / "testing/mythicGames"
    benchmark_metadata = json.loads((benchmark / "metadata.json").read_bytes())
    test_ids = set()
    for item in benchmark_metadata["chunk_files"]:
        with np.load(benchmark / item["file"], allow_pickle=False) as arrays:
            test_ids.update(arrays["draft_id"].tolist())
    all_counts = Counter()
    selected_counts = {name: Counter() for name in raw_masks}
    filters = {"Platinum": {"min_rank": "platinum", "ranks": [], "bounds": {}, "numeric_bounds": {}, "columns": {}},
               "HighWinRate": {"min_rank": None, "ranks": [], "bounds": {"win_rate": [0.60, None]}, "numeric_bounds": {}, "columns": {}}}
    with ExitStack() as stack:
        writers = {}
        destinations = {}
        for name in raw_masks:
            destination = ROOT / "findBestModel/data" / name
            destination.mkdir(parents=True, exist_ok=True)
            if (destination / "metadata.json").exists():
                raise ValueError(f"Dataset already exists: {destination}")
            staging = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix=".prepare-", dir=destination)))
            writers[name] = ChunkWriter(staging, 100000, True)
            destinations[name] = destination
        for item in source_metadata["chunk_files"]:
            if "test" in item["file"].casefold():
                continue
            with np.load(source / item["file"], allow_pickle=False) as arrays:
                batch = {key: arrays[key] for key in arrays.files}
            if np.any(batch["source_index"] != 0):
                raise ValueError("Unexpected source index")
            all_counts.update(batch["draft_id"].tolist())
            if set(batch["draft_id"]) & test_ids:
                raise ValueError("Source data overlaps benchmark")
            indices = batch["source_row"].astype(np.int64) - 1
            for name, mask in raw_masks.items():
                keep = mask[indices]
                selected_counts[name].update(batch["draft_id"][keep].tolist())
                writers[name].add({key: values[keep] for key, values in batch.items()})
        for name, writer in writers.items():
            writer.flush()
            selected = selected_counts[name]
            partial = [draft for draft, count in selected.items() if all_counts[draft] != count]
            if partial:
                raise ValueError(f"{name}: {len(partial)} partially retained drafts")
            metadata = dict(source_metadata)
            metadata.update(created_at_utc=datetime.now(timezone.utc).isoformat(),
                            rows=writer.rows, chunks=len(writer.chunks), chunk_files=writer.chunks,
                            filters=filters[name], statistics={"rows_written": writer.rows},
                            derivation={"source": str(source), "raw_filter_source": str(raw_path),
                                        "source_row_join": "one-based CSV data record", "whole_drafts": True,
                                        "drafts": len(selected), "benchmark_overlap_drafts": 0,
                                        "source_metadata_sha256": hashlib.sha256((source / "metadata.json").read_bytes()).hexdigest()})
            for key in ("training_rows", "test_rows"):
                metadata.pop(key, None)
            stages_min = stages_max = None
            max_pack = max_pool = second = 0
            expansions, events = set(), set()
            card_count = metadata["num_cards"]
            for item in writer.chunks:
                with np.load(writer.directory / item["file"], allow_pickle=False) as arrays:
                    x = arrays["X"]
                    stage = x[:, :2]
                    stages_min = stage.min(0) if stages_min is None else np.minimum(stages_min, stage.min(0))
                    stages_max = stage.max(0) if stages_max is None else np.maximum(stages_max, stage.max(0))
                    max_pack = max(max_pack, int(x[:, 2:2 + card_count].sum(1).max()))
                    max_pool = max(max_pool, int(x[:, 2 + card_count:].sum(1).max()))
                    second += int((arrays["y2"] >= 0).sum())
                    expansions.update(arrays["expansion"].tolist())
                    events.update(arrays["event_type"].tolist())
            metadata.update(rows_with_second_pick=second,
                            observed_positions={"minimum": stages_min.tolist(), "maximum": stages_max.tolist(),
                                                "embedding_sizes": (stages_max.astype(int) + 1).tolist()},
                            max_observed_pack_cards=max_pack, max_observed_pool_cards=max_pool,
                            expansions=sorted(expansions), event_types=sorted(events))
            publish_dataset(writer.directory, destinations[name], metadata)
            print(f"{name}: {writer.rows:,} picks, {len(selected):,} whole drafts, zero benchmark overlap", flush=True)


if __name__ == "__main__":
    main()
