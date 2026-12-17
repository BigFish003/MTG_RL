# Model search findings

Completed 17 new training experiments in three stages. All scores use the same
6,468 recorded picks from 154 Mythic drafts. Checkpoint selection for each new
experiment uses accuracy on 6,006 picks from 143 separate Mythic validation
drafts, with negative log-likelihood as a tie breaker. The original baselines
retain their original validation-loss checkpoint selection.

## Winners

The highest observed single-checkpoint test score is 68.37% from the last
checkpoint of 07_AllToDiamond. It starts from the original All256 model and
fine-tunes on 219,402 Diamond+ training picks at learning rate 0.0001.
The checkpoint is runs/07_AllToDiamond/FRA_draftscorer_last.pt.
This checkpoint won by test accuracy after the experiments. The validation
criterion had selected epoch 3, whose test accuracy is 67.90%.

Among the checkpoints individually selected by validation, 13_AllToPlatinum
scores highest on the test set at 68.35%, with 93.91% top-3 accuracy. It
fine-tunes the same All256 initializer on 914,321 Platinum+ picks at learning
rate 0.0001. Its selected checkpoint is from epoch 6.

The validation-selected three-member ensemble reaches 68.43% top-1 and 94.25%
top-3. It averages probabilities from the selected checkpoints of
16_All64ToMythic, 07_AllToDiamond and 17_All64ToDiamond. Its member paths,
checksums and weights are in ensemble.json. These are three models evaluated
together. The single-checkpoint winner is directly loadable through nn.load_model.

The original All checkpoint scores 67.27%. The single-checkpoint winner adds
1.10 percentage points. A paired bootstrap over whole drafts, with 5,000 draws,
gives a 95% percentile interval of +0.53 to +1.67 points for that difference.
The ensemble adds 1.16 points over the original All checkpoint.

## What changed the results

Broad pretraining plus adaptation was the most consistent improvement.
Fine-tuning on Mythic, Diamond+ and Platinum+ all surpassed the original All
checkpoint. Training from scratch on smaller, higher-quality datasets continued
to lose useful coverage.

Smaller models were competitive on broad data. All64 reached 67.86%, while
All512 reached 66.39%. Those runs also differed in the validation-selected
training duration, so the result applies to the tested training recipes.
All128 with equal pick weighting reached 67.67%. Increasing Mythic capacity
to 512 units peaked at 63.84% and deteriorated afterward.

Gentle adaptation was easier to sustain. Mythic fine-tuning at 0.0001 improved
through epoch 11, while the 0.001 experiment peaked at epoch 2. At 0.0003,
equal and choice-weighted losses both reached 68.23% at their selected
checkpoints. A second dropout seed reached 68.27%. These small differences
provide little basis for a strong preference among those variants.

The 64-unit full-data model's good result motivated stage three. Its Mythic
and Diamond adaptations reached about 68.0% individually and contributed to
the validation-selected ensemble.

## Scope and reproducibility

Training and all pretrained ancestors exclude the benchmark draft IDs.
The shared Mythic validation IDs are also excluded from actual training.
The independent checks and benchmark hashes are in audit.json.

The benchmark guided this search and the highest test score was selected from
many candidates. Its score includes model-selection optimism. The bootstrap
interval does not correct for that selection or variation across training
seeds. These are recorded-pick agreement measurements.

analysis.md contains the analysis written before training. stage1.json,
stage2.json and stage3.json record exact configurations. Each experiment has
its own directory under runs with logs, history, audits, best and last
checkpoints, and results.json. Fine-tuning row counts in the results table
describe the adaptation dataset, in addition to broad pretraining.

Recreate or validate a stage with python findBestModel/search.py
findBestModel/stage1.json, substituting stage2.json or stage3.json as needed.
Completed matching runs are checked and reused. Regenerate the full comparison
with python findBestModel/compare.py.

results.md and results.csv contain all 17 experiments and the eight original
models, with selected and final checkpoint scores.
