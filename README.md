# MTG Draft Agent 2

The first SL stage converts [17Lands draft CSV exports](https://www.17lands.com/public_datasets)
into training chunks. It adapts the `X`/`y` layout from the original project's
`SL/util/cleanDraftData.py`, with card indices discovered from the input headers.
No set, card list, number of packs, or picks per pack is hardcoded. Bonus-sheet
cards are included when they appear in the raw headers.

Install the dependencies and process the files in `rawData`:

```powershell
python -m pip install -r requirements.txt
python cleanDraftData.py
```

Defaults are relative to this script, so it can also be launched from another
working directory. Every generated chunk and `metadata.json` goes in
`trainingData`. Input files are read without modification. No skill filter is
enabled by default. Invalid selected rows are counted and dropped.

## Skill filters

All bounds are inclusive. Active filters are combined with AND. For example:

```powershell
python cleanDraftData.py --min-rank diamond --min-win-rate 0.60 --min-games 100 --min-wins 6 --max-losses 2
```

| Options | Raw data / meaning |
| --- | --- |
| `--min-rank diamond` | Rank tier or above: bronze, silver, gold, platinum, diamond, mythic. Subtiers are ignored. |
| `--ranks diamond mythic` | Explicit list of allowed tiers, case insensitive. Commas also work. |
| `--min-win-rate`, `--max-win-rate` | `user_game_win_rate_bucket`; historical player game win rate. Use fractions such as `0.60`, not `60`. |
| `--min-games`, `--max-games` | `user_n_games_bucket`; historical player experience as supplied by the export. |
| `--min-wins`, `--max-wins` | `event_match_wins`; results for this particular draft. |
| `--min-losses`, `--max-losses` | `event_match_losses`. |
| `--min-event-win-rate`, `--max-event-win-rate` | Wins / (wins + losses) for this event. Zero-match events have an undefined rate and fail this filter. |
| `--min-event-matches`, `--max-event-matches` | Event wins + losses. |
| `--min-column COLUMN VALUE`, `--max-column COLUMN VALUE` | Additional numeric columns; repeat for multiple metrics. |

The player win-rate and games-played fields are **buckets**, not exact lifetime
statistics. Event wins and losses count **matches**: in best-of-three formats
they cannot be used to infer individual game counts. Missing, invalid, or
unknown values fail an active filter. If a requested filter's column is absent
from any input, the run fails before writing chunks.

The supplied FRA export also contains `pick_maindeck_rate` and
`pick_sideboard_in_rate`, plus their `pick_2` equivalents. These describe what
happened to a card after the draft, rather than directly measuring player
skill. They can be filtered explicitly when useful:

```powershell
python cleanDraftData.py --min-column pick_maindeck_rate 0.5
```

Alternative player field names are detected for rank, win rate, and games.
Use `--rank-column`, `--win-rate-column`, `--games-column`, `--wins-column`, or
`--losses-column` to select another column explicitly. Outcomes, ranks, and play
rates are used only for filtering; they are excluded from model inputs.

## Other sets and larger files

Use another export directly, including gzip, bzip2, or xz compressed CSVs:

```powershell
python cleanDraftData.py --input rawData/draft_data_public.SET.PremierDraft.csv.gz
```

Multiple files, recursive directories, and quoted globs are supported. One run
builds a shared, sorted card vocabulary across all input sets and formats;
cards absent from a source set receive zero counts. Pack and pool columns are
aligned by card name, so their header order may differ. Every source must have
matching pack/pool card names and the columns `draft_id`, `pack_number`,
`pick_number`, and `pick`.

```powershell
python cleanDraftData.py --input "rawData/**/*.csv*" --output-dir trainingData/combined
```

`--chunk-size` (alias `--chunksize`) defaults to 100,000 **retained** rows.
`--read-chunk-size` defaults to 10,000 raw rows and controls parsing memory.
Processing streams through the CSV; it never loads the full input into memory.
Output chunks span input read batches and source files, so only the final
chunk is smaller than the requested size. `--no-compress` trades disk space for
faster writes. `--limit-rows 10000` produces a small smoke-test dataset.

To regenerate an existing dataset with different filters:

```powershell
python cleanDraftData.py --overwrite --min-win-rate 0.60 --min-games 100
```

Without `--overwrite`, existing generated data is protected. The cleaner stages
the new dataset before replacing generated chunks and metadata, and removes
stale generated chunks after a successful run. Parsing/validation errors leave
the previous dataset intact. Unrelated output files are preserved. Use
`--invalid-rows error` to abort at the first invalid selected training row.

Use `--test-percent 10` to reserve approximately 10% of whole drafts. The
cleaner writes one `draft_test_chunk_0000.npz` alongside the training chunks
and lists all chunks in the same `metadata.json`. Pass `--test-dir` to write
the test chunk and a standalone manifest to a destination outside
`trainingData`, such as `testing/mythicGames`.

Reuse the same `--test-percent` and `--test-seed` for every training filter
that shares an evaluation set. A draft's assignment depends on its ID and the
split settings, so it stays in the same partition across filters. Point
`train.py --data-dir` at the filtered training output. The trainer skips each
chunk whose filename contains `test`, regardless of case, and splits the
remaining picks into training and validation.

## Training format

Each `draft_xy_chunk_0000.npz` contains these arrays; no pickle is needed:

| Array | Shape / dtype | Meaning |
| --- | --- | --- |
| `X` | `(rows, 2 + 2 * num_cards)`, `uint16` | Pack number, pick number, pack counts, pool counts. |
| `y` | `(rows,)`, `int32` | First picked card's zero-based index. |
| `y2` | `(rows,)`, `int32` | Second picked card's index, or `-1` when absent. |
| `draft_id` | `(rows,)`, Unicode | Grouping key for draft-level train/validation/test splits. |
| `draft_time` | `(rows,)`, Unicode | Source timestamp, or an empty string when unavailable. |
| `expansion`, `event_type` | `(rows,)`, Unicode | Per-row source set and format. |
| `source_index` | `(rows,)`, `uint32` | Index into metadata's `sources`. |
| `source_row` | `(rows,)`, `uint64` | One-based CSV record number, excluding the header. |

`uint16` preserves counts above 255. Non-integer, negative, missing, non-finite,
or out-of-range counts/positions are rejected instead of silently wrapping.
Unknown picked cards, blank draft IDs, and picks absent from their recorded
pack are also rejected. For a two-pick record, choosing the same card twice
requires two copies in the pack. `y` and `y2` both refer to the **original**
state. The trainer below averages supervision over both recorded targets,
including repeated picks of the same card.

`metadata.json` records the exact vocabulary, feature order and slices, array
dtypes, observed position ranges and embedding sizes, chunk names/row counts,
source schemas, filters, and rejection counts. A rejection is counted under its
first failing reason. A row excluded by a skill filter is not feature-validated.
`--limit-rows` can read ahead within a batch; those accepted but unwritten rows
are recorded as `rows_omitted_by_limit`.

```python
import json
from pathlib import Path
import numpy as np

root = Path("trainingData")
metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
cards = metadata["num_cards"]
for chunk in metadata["chunk_files"]:
    with np.load(root / chunk["file"], allow_pickle=False) as data:
        X, y = data["X"], data["y"]
        pack = X[:, 2:2 + cards]
        pool = X[:, 2 + cards:]
        draft_ids = data["draft_id"]
```

Keep every pick with the same `draft_id` in the same data split to prevent
leakage between picks of one draft. Use metadata's vocabulary and observed
position sizes when constructing the model. Regenerate all chunks together
when adding input files; independently generated vocabularies must not be
mixed. Overlapping exports are not deduplicated automatically; `source_index`
and `source_row` preserve provenance for auditing.

## Train a draft model

`nn.py` defines a simple `DraftScorer` like the original baseline: LayerNorm,
two Linear/GELU/Dropout hidden layers, and one output per card. It reads the
drafted pool, current pack, and four normalized stage/count features. It masks
cards outside the pack. Vocabulary, pack/pick ranges, and count normalization
are derived from the cleaned data.

Start training with:

```powershell
python train.py
```

The default run uses 20 epochs, batch size 2,048, hidden size 256, AdamW with
learning rate 0.002, dropout 0.15, and 10% validation drafts. `--device auto`
uses CUDA when available and otherwise CPU. CUDA mixed precision is available
with `--amp`. Install a CUDA-enabled PyTorch build in the Python environment
you use for training if you want to use your GPU.

```powershell
python train.py --epochs 40 --batch-size 4096 --hidden-dim 512 --lr 0.001 --device auto
```

The trainer reads `trainingData/metadata.json` and also discovers independently
cleaned datasets in subfolders. Every input has to have its own cleaner-created
metadata and chunk manifest. Chunks are read one at a time, with batches
shuffled for training. Independently cleaned vocabularies are automatically
aligned to a shared, sorted vocabulary; missing cards get zero counts. A model
trained on several sets has all set codes in its name.

```powershell
python train.py --data-dir trainingData/combined --output-dir models
```

Validation holds out **entire draft IDs**, using a stable seeded hash. A draft
stays in the same split across chunks and source files. For very small data
that has no validation drafts, change `--seed`/`--val-fraction`, or explicitly
use `--val-fraction 0` to train without validation. Empty datasets, incompatible
metadata, and illegal labels fail before creating a model run.

Output goes into a new folder for each run, for example:

```text
models/FRA_draftscorer_<timestamp>/
    FRA_draftscorer_best.pt
    FRA_draftscorer_last.pt
    history.json
    run.json
```

`best.pt` minimizes validation negative log likelihood, or training negative
log likelihood when validation is disabled. `last.pt` includes optimizer,
learning-rate scheduler, random states, and history for resuming. Both include
the architecture, count normalization, and exact card vocabulary needed to
load the model without the raw CSV or cleaned files. Existing runs are kept.
`--save-every 5` also saves checkpoints every five epochs.

Resume with the saved settings and a larger **total** epoch count:

```powershell
python train.py --resume models/FRA_draftscorer_<timestamp>/FRA_draftscorer_last.pt --epochs 40
```

Resume continues in the same run folder and restores its settings unless
overridden. Architecture, vocabulary, data fingerprint, split, and optimization
settings are checked for compatibility. If you regenerate the dataset with
different filters or add cards, start a new run. Use the latest checkpoint when
resuming; an earlier checkpoint cannot replace later epochs in the same folder.

Training uses label smoothing only over legal pack cards. By default it weights
examples by `log2(max(legal card types, 2))`, like the original trainer; disable
this with `--no-choice-weighting`. For two-pick records, the loss averages the
two recorded card log probabilities from the original state, without inventing
an order or an intermediate pool. This trains card scores rather than a joint
probability for a pair of cards.

Console output and `history.json` report loss, top-1/top-3 agreement, mean
reciprocal rank, and top-1 agreement excluding packs with only one legal card
type. For two-pick rows, top-1/top-3 count a match to either picked card; mean
reciprocal rank averages over both targets. These metrics measure agreement
with recorded picks. They are not game win rates.

The learning rate is reduced when loss stops improving. `--lr-patience` controls
that delay; `--patience 5` enables early stopping. All controls are listed by
`python train.py --help`. For a short test run:

```powershell
python train.py --epochs 1 --max-train-batches 3 --max-val-batches 2
```

Load a model for inference:

```python
from nn import load_model

model, checkpoint = load_model("models/<run>/FRA_draftscorer_best.pt", device="cpu")
card_names = checkpoint["card_names"]
# Supply tensors in card_names order, with shape (batch, len(card_names)).
# Positions have shape (batch,) and keep the cleaner's original numbering.
indices = model.recommend(pool_counts, pack_counts, pack_numbers, pick_numbers)
picked_names = [card_names[index] for index in indices.tolist()]
```

`model(...)` returns a score for every card with unavailable cards masked out.
`model.recommend(...)` returns one legal card index per state and rejects empty
packs. `load_model` puts the restored model in evaluation mode.

Run training regression checks (including cross-set alignment and exact CPU
resume with dropout):

```powershell
python -m unittest -v test_training
```
