"""Build the second stage from completed broad-data experiments."""

import json
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
WORK = Path(__file__).resolve().parent


def main():
    candidates = []
    for name in ("01_All64", "02_All256", "07_All512Shallow"):
        directory = WORK / "runs" / name
        if (directory / "results.json").exists():
            path = directory / "SOS_draftscorer_best.pt"
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            candidates.append((checkpoint["best_top1"], name, path))
    if len(candidates) < 2:
        raise ValueError("Wait for at least two broad-data runs to complete")
    score, name, initializer = max(candidates)
    specs = [
        ("08_BroadToMythicSlow", "Mythic", dict(lr=.0001, epochs=20)),
        ("09_BroadToMythicFast", "Mythic", dict(lr=.001, epochs=12)),
        ("10_BroadToDiamond", "Diamond", dict(lr=.0001, epochs=15)),
        ("11_BroadToPlatinum", "Platinum", dict(lr=.0001, epochs=10)),
        ("12_BroadToWins3", "Wins3", dict(lr=.0001, epochs=10)),
        ("13_BroadToHighWinRate", "HighWinRate", dict(lr=.0001, epochs=10)),
        ("14_MythicRegularized", "Mythic", dict(lr=.0001, dropout=.35, weight_decay=.01, epochs=25)),
        ("15_MythicEqual", "Mythic", dict(lr=.0003, choice_weighting=False, epochs=20)),
    ]
    plan = dict(benchmark="findBestModelSOS/mythicGames",
                initializer_selection={"experiment": name, "validation_top1": score,
                                       "available_candidates": [item[1] for item in candidates]},
                defaults=dict(num_threads=2, patience=4, log_every=0),
                experiments=[dict(name=experiment, data_dir=f"findBestModelSOS/data/{data}",
                                  validation_data_dir="findBestModelSOS/data/Mythic",
                                  init_checkpoint=initializer.relative_to(ROOT).as_posix(), train=settings)
                             for experiment, data, settings in specs])
    alternative = sorted(candidates, reverse=True)[1][2]
    for experiment, data in (("16_AlternativeToMythic", "Mythic"), ("17_AlternativeToDiamond", "Diamond")):
        plan["experiments"].append(dict(
            name=experiment, data_dir=f"findBestModelSOS/data/{data}",
            validation_data_dir="findBestModelSOS/data/Mythic",
            init_checkpoint=alternative.relative_to(ROOT).as_posix(),
            train=dict(lr=.0001, epochs=15, choice_weighting=False)))
    target = WORK / "stage2.json"
    if target.exists():
        raise ValueError("Stage two already exists")
    target.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    print(f"Selected {name} initializer using validation accuracy {score:.3%}", flush=True)


if __name__ == "__main__":
    main()
