"""Edit POOL and PACK below, then run python testing/predict_pick.py."""

from collections import Counter
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from testing.advisor import Advisor
from testing.session import Stage


MODEL_PATH = ROOT / "models" / "AllToPlatinum" / "FRA_draftscorer_best.pt"

# Use exact card names. Repeat a name for each copy you already drafted.
POOL = [
    "Sphinx of False Conclusions",
]

# Cards currently available to pick. Repeat names for duplicate copies.
PACK = [
    "Haunted Ridge",
    "Tetsuko Umezawa, Fugitive",
    "Teyo, Diamondblade Mage",
    "Tetsuko Umezawa, Pursuer",
    "Grim Repriser",
    "Vigorbloom Charm",
    "Graft Surgeon",
    "Unflinching Hortimancer",
    "Solve for Disappointment",
    "Hallway Heckler",
    "Tethermage's Advantage",
    "Theorix Metamage",
    "Vigorbloom Annex"
]

# One-based numbers, as displayed in Arena.
PACK_NUMBER = 1
PICK_NUMBER = 2


def main() -> None:
    advisor = Advisor(MODEL_PATH)
    suggestions = advisor.suggest(
        Counter(POOL),
        dict(enumerate(PACK, start=1)),
        Stage(PACK_NUMBER, PICK_NUMBER),
    )
    print(f"Predicted pick: {suggestions[0]['name']}")
    print("\nPack card weights (softmax percentages)")
    for rank, suggestion in enumerate(suggestions, start=1):
        print(f"{rank:2}. {suggestion['probability']:7.2%}  {suggestion['name']}")


if __name__ == "__main__":
    main()
