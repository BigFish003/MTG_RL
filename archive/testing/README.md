# MTGA OCR draft assistant

Run from the project root:

```powershell
python testing/app.py
```

Focus MTGA and press **F5** to scan its pack and stage. Select a saved model in
the app. In **Assume recommendation** mode, the next new-stage scan remembers
the suggested card. In **Enter card number** mode, enter the current card's
screen number and press Enter before advancing. Repeated scans of one stage
do not add the same choice twice. Start **New draft** at Pack 1 / Pick 1, or
import a pool when joining a draft midway.

## Three-row packs

One-, two-, and three-row grids are supported. Restart the app after updating
the code, then configure the actual screenshot layout:

1. Make an F5 scan or use **Load image** to load a screenshot.
2. Open **Calibrate boxes**, set **Card rows** to **3**, and check the number of
   columns visible in that screenshot. Use a screenshot with at least two columns.
3. Draw a tight rectangle around the first card name and then the adjacent card
   name in row 1. Exclude the card frame and mana symbols.
4. Draw the first card name in row 2, then the first card name in row 3.
5. Draw the Pack / Pick label, save the calibration, and press F5 again.

The app previews every numbered scan box in green before saving. Check that the
last column lines up with its card titles. Saving calibration locks scanning to
the column count you entered; the pick number will not silently change five
columns into four. Changing the row selector preserves your column entry.

The app saves the row positions and horizontal offsets. A lower row can start
farther left or right than the upper rows. Card numbers proceed left to right,
then top to bottom, including the third row. Empty slots in a partially filled
final row are ignored by OCR verification and model scoring.

**Settings → Card rows** also changes the row count using estimated row spacing;
use calibration to align the boxes precisely. Existing two-row settings still
load. If Arena changes the grid, recalibrate with the new visible column count,
especially when card size or spacing also changes. **Settings → Columns = 0**
explicitly enables estimates from the stage, pack size, and configured row count;
use it only when those estimates match Arena's layout. Saved calibrations use
the visible column count instead of that estimate.

No coordinate editing in Python is required. OCR names are checked against the
cached Scryfall catalog and the selected model's vocabulary. Correct uncertain
names by double-clicking their rows. The assistant only suggests picks; it does
not click cards in MTGA.

Run checks with:

```powershell
python -m unittest -v testing.test_assistant
```
