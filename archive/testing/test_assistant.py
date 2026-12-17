"""Checks for conservative name matching, F5 draft memory, and real model input."""

from collections import Counter
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import torch
from PIL import Image, ImageDraw, ImageFont

from nn import CHECKPOINT_FORMAT, CHECKPOINT_VERSION, DraftScorer
from testing.advisor import Advisor, assumed_slots
from testing.cards import CardCatalog, normalize
from testing.ocr import Layout, find_tesseract, parse_stage, scan
from testing.session import DraftSession, Stage


def catalog(names):
    return {"format": "mtg-ocr-scryfall-names", "schema_version": 1,
            "cards": [{"id": str(index), "name": name, "aliases": [name]} for index, name in enumerate(names)]}


class AssistantTests(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parent
        temporary = tempfile.TemporaryDirectory(prefix=".test-", dir=root)
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.assertTrue(self.root.is_relative_to(root))

    def test_name_matching_is_case_punctuation_and_mana_tolerant(self):
        names = ["Bramble Wurm", "Run Ashore", "Malcator's Watcher"]
        cards = CardCatalog(catalog(names), names)
        self.assertEqual(cards.resolve("BrambleWurm").name, names[0])
        self.assertEqual(cards.resolve("RunAshore SC").name, names[1])
        self.assertEqual(cards.resolve("MALCATOR’S WATCHER").name, names[2])
        self.assertEqual(normalize("Æther’s Déjà Vu"), normalize("Æthers Deja Vu"))

    def test_unknown_and_ambiguous_names_are_not_silently_accepted(self):
        cards = CardCatalog(catalog(["Bolt", "Volt", "Ancient Dragons", "Ancient Dragon"]), ["Bolt", "Volt", "Ancient Dragons", "Ancient Dragon"])
        self.assertEqual(cards.resolve("Zolt").status, "review")
        self.assertEqual(cards.resolve("Ancient Dragom").status, "review")
        self.assertEqual(cards.resolve("Entirely made up nonsense").status, "review")
        self.assertEqual(cards.resolve("").status, "empty")
        with self.assertRaises(ValueError):
            cards.validate_name("Imaginary Card")

    def test_real_card_outside_the_model_stays_outside(self):
        cards = CardCatalog(catalog(["Run Ashore", "Consider"]), ["Consider"])
        result = cards.resolve("Run Ashore")
        self.assertEqual(result.name, "Run Ashore")
        self.assertEqual(result.status, "outside model")
        with self.assertRaises(ValueError):
            cards.validate_name("Run Ashore")

    def test_front_face_alias_maps_to_the_model_full_name(self):
        data = catalog(["Front // Back"])
        data["cards"][0]["aliases"] += ["Front", "Back"]
        cards = CardCatalog(data, ["Front // Back"])
        self.assertEqual(cards.resolve("Front").name, "Front // Back")
        self.assertEqual(cards.resolve("Back").name, "Front // Back")

    def test_repeated_f5_same_stage_does_not_duplicate_pool(self):
        session = DraftSession()
        self.assertTrue(session.advance(Stage(1, 1), {1: "Alpha", 2: "Beta"}))
        session.choose([2])
        for _ in range(3):
            self.assertFalse(session.advance(Stage(1, 1), {1: "Alpha", 2: "Beta"}))
        self.assertEqual(session.pool, {})
        self.assertTrue(session.advance(Stage(1, 2), {1: "Alpha"}))
        self.assertEqual(session.pool, {"Beta": 1})
        self.assertEqual(len(session.events), 1)

    def test_current_choice_is_excluded_until_next_scan_and_finish_is_once(self):
        session = DraftSession()
        session.advance(Stage(1, 1), {1: "Alpha"})
        session.choose([1])
        self.assertEqual(session.pool, {})
        session.finish()
        self.assertEqual(session.pool, {"Alpha": 1})
        with self.assertRaises(ValueError):
            session.finish()
        self.assertEqual(session.pool, {"Alpha": 1})

    def test_missing_manual_number_and_backwards_stage_preserve_state(self):
        session = DraftSession()
        session.advance(Stage(1, 2), {1: "Alpha", 2: "Beta"})
        with self.assertRaises(ValueError):
            session.advance(Stage(1, 3), {1: "Beta"})
        self.assertEqual(session.current_stage, Stage(1, 2))
        self.assertEqual(session.pool, {})
        session.choose([2])
        with self.assertRaises(ValueError):
            session.advance(Stage(1, 1), {1: "Beta"})
        self.assertEqual(session.planned, [2])

    def test_session_survives_restart_with_pending_choice_and_duplicate_cards(self):
        session = DraftSession(seed_pool={"Gamma": 2})
        session.advance(Stage(1, 1), {1: "Alpha", 2: "Alpha", 3: "Beta"})
        session.choose([1, 2])
        path = self.root / "session.json"
        session.save(path)
        restored = DraftSession.load(path)
        restored.advance(Stage(1, 2), {1: "Beta"})
        self.assertEqual(restored.pool, {"Gamma": 2, "Alpha": 2})
        restored.undo()
        self.assertEqual(restored.pool, {"Gamma": 2})
        restored.set_pool({"Beta": 4})
        self.assertEqual(restored.pool, {"Beta": 4})

    def test_manual_choice_checks_slot_numbers_and_rescan_clears_changed_choice(self):
        session = DraftSession()
        session.advance(Stage(1, 1), {1: "Alpha", 2: "Beta"})
        for numbers in ([], [0], [3], [1, 1]):
            with self.assertRaises(ValueError):
                session.choose(numbers)
        session.choose([2])
        session.advance(Stage(1, 1), {1: "Alpha", 2: "Gamma"})
        self.assertEqual(session.planned, [])

    def test_normalized_layout_reflows_with_columns_and_resolution(self):
        layout = Layout()
        self.assertEqual(layout.columns(Stage(1, 1)), 7)
        self.assertEqual(layout.columns(Stage(2, 6)), 5)
        self.assertEqual(layout.columns(Stage(3, 14)), 1)
        a = layout.boxes((1536, 856), Stage(2, 6))
        b = layout.boxes((3072, 1712), Stage(2, 6))
        self.assertEqual(len(a), 10)
        for small, large in zip(a, b):
            self.assertTrue(all(abs(x * 2 - y) <= 1 for x, y in zip(small, large)))
        layout.fixed_columns = 6
        self.assertEqual(len(layout.boxes((1536, 856), Stage(2, 6))), 12)
        with self.assertRaises(ValueError):
            Layout(center_x=8).validate()

    def test_stage_ocr_is_one_based_and_requires_real_labels(self):
        self.assertEqual(parse_stage("| Pack 2 | Pick 6 |"), Stage(2, 6))
        self.assertEqual(parse_stage("Pack 1 / Pick 14"), Stage(1, 14))
        self.assertIsNone(parse_stage("Cheesewiz 2 6"))

    def test_three_rows_reflow_without_changing_existing_two_row_layout(self):
        original = Layout()
        two_row_boxes = original.boxes((1536, 856), Stage(1, 1))
        expanded = original.with_rows(3)
        self.assertEqual(len(original.row_y), 2)
        self.assertEqual(len(expanded.row_y), 3)
        self.assertEqual(expanded.columns(Stage(1, 1)), 5)
        boxes = expanded.boxes((1536, 856), Stage(1, 1))
        self.assertEqual(len(boxes), 15)
        self.assertEqual(len({box[1] for box in boxes}), 3)
        self.assertGreater(boxes[10][1], boxes[5][1])
        self.assertEqual(expanded.with_rows(2).boxes((1536, 856), Stage(1, 1)), two_row_boxes)
        restored = Layout(**json.loads(json.dumps(expanded.dictionary())))
        self.assertEqual(restored.boxes((1536, 856), Stage(1, 1)), boxes)

    def test_three_row_calibration_positions_each_row_and_round_trips(self):
        rectangles = [[.16, .18, .235, .194], [.26, .18, .335, .194],
                      [.16, .42, .235, .434], [.21, .66, .285, .674], [.3, .1, .5, .13]]
        layout = Layout().calibrated(rectangles, rows=3, columns=5)
        boxes = layout.boxes((2000, 1000), Stage(1, 1))
        self.assertEqual(layout.row_y, [.18, .42, .66])
        self.assertAlmostEqual(layout.row_offsets[2], .05)
        self.assertEqual(boxes[0], (320, 180, 470, 194))
        self.assertEqual(boxes[5], (320, 420, 470, 434))
        self.assertEqual(boxes[10], (420, 660, 570, 674))
        restored = Layout(**json.loads(json.dumps(layout.dictionary())))
        self.assertEqual(restored.boxes((2000, 1000), Stage(1, 1)), boxes)
        fixed = Layout(fixed_columns=7).calibrated(rectangles, rows=3, columns=5)
        self.assertEqual(fixed.fixed_columns, 5)

    def test_calibrated_four_and_five_columns_are_not_replaced_by_stage_estimates(self):
        rectangles = [[.12, .18, .195, .194], [.22, .18, .295, .194],
                      [.12, .42, .195, .434], [.12, .66, .195, .674], [.3, .1, .5, .13]]
        for columns in (4, 5):
            with self.subTest(columns=columns):
                layout = Layout().calibrated(rectangles, rows=3, columns=columns)
                reference = layout.boxes((1536, 856), None)
                for stage in (Stage(1, 1), Stage(1, 3), Stage(2, 6), Stage(3, 14)):
                    self.assertEqual(layout.columns(stage), columns)
                    self.assertEqual(layout.boxes((1536, 856), stage), reference)
                self.assertEqual(len(reference), columns * 3)
                self.assertEqual(reference[columns - 1][0], round((.12 + (columns - 1) * .1) * 1536))
                restored = Layout(**json.loads(json.dumps(layout.dictionary())))
                self.assertEqual(restored.columns(Stage(1, 3)), columns)
                self.assertEqual(restored.boxes((1536, 856), Stage(1, 3)), reference)
        # Estimating from the stage remains an explicit Settings option.
        layout.fixed_columns = 0
        self.assertEqual(layout.columns(Stage(1, 3)), 4)

    def test_changing_row_count_keeps_the_users_five_column_entry(self):
        from testing.app import Calibration
        value = {"columns": 5}
        dialog = SimpleNamespace(rows=SimpleNamespace(get=lambda: 3),
                                 columns=SimpleNamespace(get=lambda: value["columns"],
                                                         set=lambda number: value.update(columns=number)),
                                 stage=Stage(1, 3), layout=Layout(), restart=Mock())
        dialog.row_steps = lambda: Calibration.row_steps(dialog)
        Calibration.change_rows(dialog)
        self.assertEqual(value["columns"], 5)
        self.assertEqual(len(dialog.steps), 5)
        dialog.restart.assert_called_once()

    def test_calibration_checks_the_fifth_column_before_saving(self):
        from testing.app import Calibration
        dialog = SimpleNamespace(layout=Layout(), original=Image.new("RGB", (1536, 856)),
                                 rows=SimpleNamespace(get=lambda: 3), columns=SimpleNamespace(get=lambda: 4),
                                 rectangles=[[.6, .18, .675, .194], [.7, .18, .775, .194],
                                             [.6, .42, .675, .434], [.6, .66, .675, .674], [.3, .1, .5, .13]])
        self.assertEqual(Calibration.calibrated_layout(dialog).fixed_columns, 4)
        dialog.columns = SimpleNamespace(get=lambda: 5)
        with self.assertRaisesRegex(ValueError, "outside the screenshot"):
            Calibration.calibrated_layout(dialog)

    def test_ocr_reads_fifth_column_when_the_stage_formula_would_choose_four(self):
        try:
            executable = find_tesseract()
        except FileNotFoundError:
            self.skipTest("Tesseract is not installed")
        path = Path(__file__).parent / "data" / "FRA_catalog.json"
        if not path.exists():
            self.skipTest("Local Scryfall catalog unavailable")
        payload = json.loads(path.read_text(encoding="utf-8"))
        names = [card["name"] for card in payload["cards"] if len(card["name"]) <= 18][:12]
        cards = CardCatalog(payload, names)
        try:
            font = ImageFont.truetype(r"C:\Windows\Fonts\cambriab.ttf", 14)
        except OSError:
            font = ImageFont.load_default()
        rectangles = [[.14, .18, .235, .208], [.25, .18, .345, .208],
                      [.14, .44, .235, .468], [.195, .70, .29, .728], [.3, .06, .6, .12]]
        # At Pick 3, fourteen-card packs have twelve remaining cards. Arena
        # can display these as either 4x3 or 5x3 with a partial last row.
        for columns in (4, 5):
            with self.subTest(columns=columns):
                image = Image.new("RGB", (1536, 900), "#171b24")
                drawing = ImageDraw.Draw(image)
                for index, name in enumerate(names):
                    row, column = divmod(index, columns)
                    left = .14 + column * .11 + (0.055 if row == 2 else 0)
                    top = [.18, .44, .70][row]
                    box = (round(left * 1536), round(top * 900), round((left + .095) * 1536), round((top + .028) * 900))
                    drawing.rectangle(box, fill="#e3dfc8")
                    drawing.text((box[0] + 2, box[1] + 2), name, font=font, fill="black")
                drawing.text((470, 70), "Pack 1 / Pick 3", font=font, fill="white")
                layout = Layout().calibrated(rectangles, rows=3, columns=columns)
                result = scan(image, layout, cards, executable)
                self.assertEqual(result.stage, Stage(1, 3))
                self.assertEqual(len(result.slots), columns * 3)
                self.assertEqual([slot.match.name for slot in result.slots[:12]], names)
                self.assertTrue(all(slot.match.status == "empty" for slot in result.slots[12:]))
                if columns == 5:
                    self.assertEqual(result.slots[4].match.name, names[4])
                    self.assertEqual(result.slots[9].match.name, names[9])

    def test_old_settings_and_one_row_calibration_remain_supported(self):
        old_settings = Layout().dictionary()
        old_settings.pop("row_offsets")
        self.assertEqual(Layout(**old_settings).boxes((1536, 856), Stage(2, 6)),
                         Layout().boxes((1536, 856), Stage(2, 6)))
        single = Layout().calibrated([[.2, .2, .27, .22], [.3, .2, .37, .22], [.4, .1, .6, .13]], rows=1, columns=2)
        self.assertEqual(len(single.boxes((1536, 856), None)), 2)

    def test_invalid_row_calibrations_fail_before_scanning(self):
        for rows in (0, 4, True):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                Layout().with_rows(rows)
        with self.assertRaisesRegex(ValueError, "5 rectangles"):
            Layout().calibrated([[.1, .1, .2, .2]] * 4, rows=3, columns=5)
        with self.assertRaises(ValueError):
            Layout(row_y=[.2, .6, .5]).validate()
        with self.assertRaises(ValueError):
            Layout(row_y=[.2, .6, .8], row_offsets=[0, .1]).validate()
        with self.assertRaisesRegex(ValueError, "Calibrate boxes"):
            Layout(row_y=[.2, .7]).with_rows(3)

    def test_three_row_ocr_scores_cards_on_the_last_row(self):
        try:
            executable = find_tesseract()
        except FileNotFoundError:
            self.skipTest("Tesseract is not installed")
        path = Path(__file__).parent / "data" / "FRA_catalog.json"
        if not path.exists():
            self.skipTest("Local Scryfall catalog unavailable")
        payload = json.loads(path.read_text(encoding="utf-8"))
        names = [card["name"] for card in payload["cards"] if len(card["name"]) <= 18][:14]
        self.assertEqual(len(names), 14)
        layout = Layout(center_x=.42, pitch_x=.1, title_width=.09, title_height=.028,
                        row_y=[.18, .44, .70], row_offsets=[0, 0, .05],
                        stage_rect=[.3, .06, .6, .12], reference_columns=5)
        image = Image.new("RGB", (1536, 900), "#171b24")
        drawing = ImageDraw.Draw(image)
        try:
            font = ImageFont.truetype(r"C:\Windows\Fonts\cambriab.ttf", 14)
        except OSError:
            font = ImageFont.load_default()
        for name, box in zip(names, layout.boxes(image.size, Stage(1, 1))):
            drawing.rectangle(box, fill="#e3dfc8")
            drawing.text((box[0] + 2, box[1] + 2), name, font=font, fill="black")
        drawing.text((470, 70), "Pack 1 / Pick 1", font=font, fill="white")
        result = scan(image, layout, CardCatalog(payload, names), executable)
        self.assertEqual(result.stage, Stage(1, 1))
        self.assertEqual([slot.match.name for slot in result.slots[:14]], names)
        self.assertEqual(result.slots[14].match.status, "empty")
        cards = {slot.number: slot.match.name for slot in result.slots if slot.match.name}
        model = DraftScorer(14, hidden_dim=8, dropout=0, max_packs=3, max_picks=14)
        with torch.no_grad():
            model.net[-1].weight.zero_()
            model.net[-1].bias.zero_()
            model.net[-1].bias[-1] = 100
        checkpoint = self.root / "three_rows.pt"
        torch.save(dict(format=CHECKPOINT_FORMAT, schema_version=CHECKPOINT_VERSION,
                        model_kwargs=model.model_kwargs, model_state=model.state_dict(), card_names=names), checkpoint)
        suggestions = Advisor(checkpoint).suggest(Counter(), cards, result.stage)
        self.assertEqual(suggestions[0]["slots"], [14])
        session = DraftSession()
        session.advance(result.stage, cards)
        session.choose([14])
        session.advance(Stage(1, 2), {1: names[0]})
        self.assertEqual(session.pool, {names[13]: 1})

    def test_real_nn_adapter_uses_only_current_pack_and_remembered_counts(self):
        model = DraftScorer(3, hidden_dim=8, dropout=0, max_packs=3, max_picks=14, max_pack_cards=14, max_pool_cards=42)
        with torch.no_grad():
            model.net[-1].weight.zero_()
            model.net[-1].bias.copy_(torch.tensor([1., 2., 100.]))
        path = self.root / "model.pt"
        torch.save(dict(format=CHECKPOINT_FORMAT, schema_version=CHECKPOINT_VERSION, model_kwargs=model.model_kwargs,
                        model_state=model.state_dict(), card_names=["Alpha", "Beta", "Gamma"]), path)
        advisor = Advisor(path)
        suggestions = advisor.suggest(Counter(Alpha=2), {1: "Alpha", 2: "Beta", 3: "Beta"}, Stage(1, 3))
        self.assertEqual([row["name"] for row in suggestions], ["Beta", "Alpha"])
        self.assertAlmostEqual(sum(row["probability"] for row in suggestions), 1, places=6)
        self.assertEqual(assumed_slots(suggestions, 1), [2])
        self.assertEqual(assumed_slots(suggestions, 2), [2, 3])
        with self.assertRaises(ValueError):
            advisor.suggest(Counter(), {1: "Unknown"}, Stage(1, 1))

    def test_downloaded_fra_catalog_verifies_every_existing_fra_model_name(self):
        catalog_path = Path(__file__).parent / "data" / "FRA_catalog.json"
        models = list(Path(__file__).resolve().parents[1].glob("models/**/*_best.pt"))
        if not catalog_path.exists() or not models:
            self.skipTest("Local FRA catalog or checkpoints unavailable")
        payload = json.loads(catalog_path.read_text(encoding="utf-8"))
        for path in models:
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            if "FRA" in checkpoint.get("set_codes", []):
                cards = CardCatalog(payload, checkpoint["card_names"])
                self.assertEqual(cards.verified_models, set(checkpoint["card_names"]))


if __name__ == "__main__":
    unittest.main()
