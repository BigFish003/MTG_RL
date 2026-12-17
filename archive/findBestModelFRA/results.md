Evaluation covers 6,468 picks from 154 Mythic drafts.
Common validation covers 6,006 picks from 143 separate Mythic drafts.

| Model | Selected epoch | Train picks | Mythic validation top-1 | Selected test top-1 | Selected test top-3 | Last test top-1 | Last test top-3 |
|---|---:|---:|---:|---:|---:|---:|---:|
| ensemble/top3_by_validation |  |  | 68.05% | 68.43% | 94.25% |  |  |
| search/13_AllToPlatinum | 6 | 914,321 | 67.85% | 68.35% | 93.91% | 68.14% | 93.94% |
| search/12_MythicMediumSeed7 | 4 | 57,581 | 67.68% | 68.27% | 93.91% | 68.10% | 93.92% |
| search/09_MythicMediumEqual | 4 | 57,581 | 67.67% | 68.23% | 93.86% | 68.10% | 93.91% |
| search/10_MythicMediumWeighted | 5 | 57,581 | 67.67% | 68.23% | 93.89% | 68.31% | 93.95% |
| search/11_MythicSlowRegularized | 20 | 57,581 | 67.67% | 68.21% | 93.89% | 68.23% | 93.92% |
| search/05_AllToMythicSlow | 11 | 57,581 | 67.73% | 68.17% | 93.94% | 68.26% | 93.91% |
| search/06_AllToMythicFast | 2 | 57,581 | 67.52% | 68.04% | 93.95% | 67.33% | 93.71% |
| search/17_All64ToDiamond | 4 | 219,402 | 67.87% | 68.03% | 94.23% | 68.12% | 94.25% |
| search/16_All64ToMythic | 7 | 57,581 | 68.07% | 68.01% | 94.26% | 68.07% | 94.17% |
| search/14_AllToHighWinRate | 1 | 460,143 | 67.38% | 67.93% | 93.89% | 68.12% | 93.94% |
| search/07_AllToDiamond | 3 | 219,402 | 67.90% | 67.90% | 94.12% | 68.37% | 93.97% |
| search/01_All64 | 12 | 1,928,008 | 67.42% | 67.86% | 94.19% | 67.86% | 94.19% |
| search/15_All128Equal | 7 | 1,928,008 | 67.52% | 67.67% | 93.99% | 67.32% | 93.91% |
| baseline/All | 5 | 1,928,008 | 66.50% | 67.27% | 93.75% | 67.19% | 93.54% |
| baseline/3+Wins | 1 | 940,862 | 66.23% | 66.98% | 93.23% | 66.06% | 93.04% |
| search/08_HighWinRate128 | 4 | 460,143 | 66.08% | 66.68% | 93.78% | 66.06% | 93.27% |
| search/02_All512 | 5 | 1,928,008 | 66.53% | 66.39% | 93.77% | 65.96% | 93.14% |
| baseline/Diamond | 3 | 219,402 | 65.00% | 65.60% | 92.90% | 62.97% | 91.42% |
| baseline/6+Wins | 2 | 293,908 | 64.37% | 64.69% | 92.86% | 62.93% | 92.04% |
| baseline/Mythic128 | 6 | 57,581 | 64.20% | 64.38% | 91.99% | 62.57% | 90.75% |
| search/03_Mythic64Strong | 12 | 57,581 | 64.37% | 64.38% | 91.48% | 64.73% | 91.54% |
| baseline/RandomMatched128 | 4 | 57,582 | 62.99% | 63.91% | 92.08% | 62.15% | 90.86% |
| baseline/RandomMatched | 3 | 57,582 | 63.55% | 63.88% | 91.96% | 60.16% | 90.41% |
| search/04_Mythic512 | 2 | 57,581 | 64.27% | 63.84% | 91.68% | 61.50% | 90.45% |
| baseline/Mythic | 4 | 57,581 | 64.39% | 63.45% | 91.73% | 60.92% | 89.94% |

The highest observed single-checkpoint test accuracy across selected and last checkpoints belongs to search/07_AllToDiamond (last), scoring 68.37%. Its difference from the All best checkpoint is +1.10 percentage points. The paired draft bootstrap 95% percentile interval is [+0.53, +1.67] points using 5,000 resamples and seed 42.
The highest observed checkpoint is saved at C:\Users\samth\source\repos\MTG_Draft_Agent_2\findBestModel\runs\07_AllToDiamond\FRA_draftscorer_last.pt.

The bootstrap resamples whole drafts and weights the resulting accuracy by picks. It describes uncertainty for fixed checkpoints on this benchmark. Selecting the winner after comparing many test scores can inflate its apparent advantage.

Each baseline uses its original validation-NLL checkpoint selection. Search checkpoint selection is recorded in its run.json. The common validation column evaluates every checkpoint on the same Mythic validation drafts.

The ensemble averages probabilities with equal weights. Its members are search/16_All64ToMythic, search/07_AllToDiamond, search/17_All64ToDiamond. Members were ranked by common Mythic validation accuracy, and ensemble size was selected between two and three using that validation set. Checkpoint paths, hashes, equal weights, and selection statistics are saved in ensemble.json.

Checkpoint paths and machine-readable metrics are in results.csv.
