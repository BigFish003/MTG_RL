# SOS experiment plan

The new source is draft_data_public.SOS.PremierDraft.csv with 346 card names.
All work products live under findBestModelSOS, with the chosen checkpoint
eventually copied to models/SOS.

Use the cleaner's deterministic 10% whole-draft holdout with seed 42. Extract
the Mythic portion of that holdout as the common final benchmark. Hold out
another seed-42 validation subset from the remaining training data. Select
experimental checkpoints by accuracy on those separate Mythic validation
drafts, breaking ties by negative log-likelihood. Every source and initializer
must pass checks against both sets of excluded draft IDs.

In FRA, broad pretraining was stronger than training from scratch on Mythic
alone. Fine-tuning the broad model on Platinum+ and Diamond+ improved pick
agreement. Width 64 performed well, while width 512 underperformed. Those
results motivate the search but SOS will be evaluated independently.

First compare broad data with Mythic, Platinum+ and 3+ Wins filters, and
contrast small and large networks. Then select promising broad initializers
using Mythic development accuracy and test gentle adaptation to Mythic,
Diamond+, Platinum+, 3+ Wins and historical player win rate >=60%. Vary learning
rate, dropout and equal-versus-choice-weighted loss around the promising
settings. Each experiment keeps whole drafts together and scores both its
validation-selected and final checkpoints on the common benchmark.

The 10% figure is a deterministic sampling target. The realized percentage can
differ because whole drafts are assigned together. Repeated model comparisons
make the best observed benchmark score optimistic as an estimate for new
drafts, even with zero direct draft overlap.
