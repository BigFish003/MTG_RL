# Analysis before the model search

The fixed Mythic benchmark contains 6,468 picks from 154 whole drafts.
Every candidate must exclude these draft IDs from both training and validation.
The existing common seed-42 validation split contains 143 other Mythic drafts.
The experiments will use those validation drafts to select checkpoints by pick
accuracy, with negative log-likelihood as a tie breaker.

| Existing model | Training picks | Best test top-1 | Final test top-1 |
|---|---:|---:|---:|
| All | 1,928,008 | 67.27% | 67.19% |
| 3+ Wins | 940,862 | 66.98% | 66.06% |
| Diamond+ | 219,402 | 65.60% | 62.97% |
| 6+ Wins | 293,908 | 64.69% | 62.93% |
| Mythic128 | 57,581 | 64.38% | 62.57% |
| RandomMatched128 | 57,582 | 63.91% | 62.15% |
| RandomMatched256 | 57,582 | 63.88% | 60.16% |
| Mythic256 | 57,581 | 63.45% | 60.92% |

## What the evidence suggests

Data volume is a major constraint. The matched random sample performs close to
Mythic at the same size, while the full dataset adds 3.39 percentage points.
However, these are single training seeds and one random sample. Dataset volume,
player quality, deck strength and diversity are partly confounded.

The small datasets overfit rapidly. Mythic256 reaches 91.46% training accuracy
by epoch 20 and 61.44% validation accuracy. Its best validation loss occurs at
epoch 4. All reaches 69.23% training accuracy and 65.10% validation accuracy at
epoch 20. Training metrics include dropout and changing weights during an epoch,
so these gaps provide qualitative evidence. Mythic128 improves peak test accuracy
by 0.93 points. The smaller random model improves peak accuracy by only 0.03
points but improves late accuracy by 1.99 points.

Stricter outcome filtering loses useful examples. The 3+ Wins model comes close
to All, while 6+ Wins falls behind Diamond despite having more training rows.
Moderate rank and historical player win-rate filters are worth testing.

Broad pretraining followed by low-rate Mythic or Diamond fine-tuning is the
strongest adaptation hypothesis. The shared draft hash split makes it possible
to reuse the All checkpoint while keeping Mythic validation drafts excluded.
Every transfer run will check that separation, preserve the pretrained feature
normalization and include the initializer as an epoch-zero candidate.

The current loss weights picks by the log of the number of choices. Equal pick
weighting matches the requested top-1 metric more directly. Dropout, smoothing,
learning rate and width provide additional controlled experimental axes.

Existing checkpoints were selected by validation loss. Highest validation
accuracy occurs at a different epoch in five of the eight runs. The new harness
will select by accuracy on the common Mythic validation set, then evaluate the
saved checkpoints on the fixed test benchmark.

## Staged experiment design

Start with contrasting widths on All and Mythic, strong regularization on the
small dataset, transfer to Mythic and Diamond at different learning rates, and
a historical win-rate filter. Use those observations to choose at least seven
additional configurations, testing intermediate capacity, broader rank filters,
loss weighting and adaptation strength. Count independently trained candidates
toward the minimum of 15. Any ensembles are additional results.

Record configurations, data audits, training histories, checkpoints and scores
under findBestModel. Report all attempted configurations, including unsuccessful
ones, and compare the winner against the previous All baseline.

The draft holdout prevents direct training overlap. Repeatedly inspecting the
same test benchmark introduces model-selection optimism. The maximum observed
score is an optimized benchmark score. A fresh set of drafts would be needed
for an independent estimate after this search.
