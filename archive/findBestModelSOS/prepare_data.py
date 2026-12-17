"""Derive SOS filters and a Mythic benchmark from the shared draft holdout."""

from collections import Counter
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cleanDraftData import ChunkWriter, RANK_PATTERN, publish_dataset

WORK = Path(__file__).resolve().parent


def main():
    source = WORK / "data" / "All"
    metadata = json.loads((source / "metadata.json").read_bytes())
    raw = Path(metadata["sources"][0]["path"])
    masks = {name: [] for name in ("Mythic", "Diamond", "Platinum", "Wins3", "HighWinRate")}
    for frame in pd.read_csv(raw, usecols=["rank", "event_match_wins", "user_game_win_rate_bucket"],
                             dtype=str, keep_default_na=False, chunksize=100000):
        rank = frame["rank"].str.strip().str.lower().str.extract(RANK_PATTERN, expand=False)
        masks["Mythic"].append(rank.eq("mythic").to_numpy())
        masks["Diamond"].append(rank.isin(["diamond", "mythic"]).to_numpy())
        masks["Platinum"].append(rank.isin(["platinum", "diamond", "mythic"]).to_numpy())
        masks["Wins3"].append(pd.to_numeric(frame["event_match_wins"], errors="coerce").ge(3).to_numpy())
        rate = pd.to_numeric(frame["user_game_win_rate_bucket"], errors="coerce")
        masks["HighWinRate"].append((rate.ge(.60) & rate.le(1)).to_numpy())
    masks = {name: np.concatenate(parts) for name, parts in masks.items()}
    counts = {name: Counter() for name in [*masks, "mythicGames"]}
    all_counts = Counter()
    heldout = set()
    destinations = {name: WORK / "data" / name for name in masks}
    destinations["mythicGames"] = WORK / "mythicGames"
    with ExitStack() as stack:
        writers = {}
        for name, destination in destinations.items():
            destination.mkdir(parents=True, exist_ok=True)
            if (destination / "metadata.json").exists():
                raise ValueError(f"Destination already exists: {destination}")
            stage = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix=".prepare-", dir=destination)))
            writers[name] = ChunkWriter(stage, None if name == "mythicGames" else 100000, True)
        for item in metadata["chunk_files"]:
            with np.load(source / item["file"], allow_pickle=False) as arrays:
                batch = {key: arrays[key] for key in arrays.files}
            if np.any(batch["source_index"] != 0):
                raise ValueError("Expected one SOS raw file")
            indices = batch["source_row"].astype(np.int64) - 1
            is_test = "test" in item["file"].casefold()
            if is_test:
                heldout.update(batch["draft_id"].tolist())
                names = ["mythicGames"]
            else:
                all_counts.update(batch["draft_id"].tolist())
                names = list(masks)
            for name in names:
                mask_name = "Mythic" if name == "mythicGames" else name
                selected = {key: values[masks[mask_name][indices]] for key, values in batch.items()}
                writers[name].add(selected)
                counts[name].update(selected["draft_id"].tolist())
        if set(all_counts) & heldout:
            raise ValueError("Training data overlaps the held-out drafts")
        for name, writer in writers.items():
            writer.flush()
            if not writer.rows:
                raise ValueError(f"Empty dataset: {name}")
            if name != "mythicGames":
                if any(number != all_counts[draft] for draft, number in counts[name].items()):
                    raise ValueError(f"Filter partially retains drafts: {name}")
                if set(counts[name]) & heldout:
                    raise ValueError(f"Holdout overlap: {name}")
            output = dict(metadata)
            output.update(rows=writer.rows, chunks=len(writer.chunks), chunk_files=writer.chunks,
                          statistics={"rows_written": writer.rows},
                          filters={"profile": name},
                          derivation={"source": str(source), "raw_source": str(raw), "drafts": len(counts[name]),
                                      "source_metadata_sha256": hashlib.sha256((source / "metadata.json").read_bytes()).hexdigest()})
            for key in ("training_rows", "test_rows"):
                output.pop(key, None)
            if name == "mythicGames":
                output["partition"] = "test"
            low = high = None
            max_pack = max_pool = second = 0
            for item in writer.chunks:
                with np.load(writer.directory / item["file"], allow_pickle=False) as arrays:
                    x = arrays["X"]
                    stage = x[:, :2]
                    low = stage.min(0) if low is None else np.minimum(low, stage.min(0))
                    high = stage.max(0) if high is None else np.maximum(high, stage.max(0))
                    n = output["num_cards"]
                    max_pack = max(max_pack, int(x[:, 2:2+n].sum(1).max()))
                    max_pool = max(max_pool, int(x[:, 2+n:].sum(1).max()))
                    second += int((arrays["y2"] >= 0).sum())
            output.update(observed_positions={"minimum": low.tolist(), "maximum": high.tolist(),
                                              "embedding_sizes": (high.astype(int)+1).tolist()},
                          max_observed_pack_cards=max_pack, max_observed_pool_cards=max_pool,
                          rows_with_second_pick=second)
            publish_dataset(writer.directory, destinations[name], output)
            print(f"{name}: {writer.rows:,} picks, {len(counts[name]):,} drafts", flush=True)
        audit = {"all_training_drafts": len(all_counts), "all_heldout_drafts": len(heldout),
                 "mythic_training_drafts": len(counts["Mythic"]),
                 "mythic_heldout_drafts": len(counts["mythicGames"]), "overlap": 0}
        (WORK / "split_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
