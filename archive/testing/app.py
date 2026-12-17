#!/usr/bin/env python3
"""F5 MTGA OCR assistant. Run python testing/app.py from any working directory."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import queue
import re
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image, ImageDraw, ImageTk
from testing.advisor import Advisor, assumed_slots
from testing.cards import CardCatalog, Match, atomic_json, fetch_catalog
from testing.desktop import F5Hotkey, capture_mtga, dpi_aware
from testing.ocr import Layout, ScanResult, find_tesseract, scan
from testing.session import DraftSession, Stage


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STATE = HERE / "state"
SETTINGS = STATE / "settings.json"
SESSION = STATE / "session.json"
AUTO = "Assume recommendation"
NUMBER = "Enter card number"


class Calibration(tk.Toplevel):
    def __init__(self, parent, image: Image.Image, layout: Layout, columns: int, saved, stage: Stage | None = None):
        super().__init__(parent)
        self.title("Calibrate MTGA title boxes")
        self.original, self.layout, self.saved = image, layout, saved
        self.stage = stage
        self.rectangles, self.start, self.drag_id = [], None, None
        self.rows = tk.IntVar(value=len(layout.row_y))
        self.steps = self.row_steps()
        self.instruction = tk.StringVar(value=self.steps[0])
        ttk.Label(self, textvariable=self.instruction, wraplength=1100).pack(fill="x", padx=12, pady=8)
        tools = ttk.Frame(self)
        tools.pack(fill="x", padx=12)
        ttk.Label(tools, text="Columns visible in this screenshot:").pack(side="left")
        self.columns = tk.IntVar(value=columns)
        ttk.Spinbox(tools, from_=2, to=20, width=4, textvariable=self.columns).pack(side="left", padx=8)
        ttk.Label(tools, text="Card rows:").pack(side="left", padx=(12, 4))
        row_picker = ttk.Combobox(tools, textvariable=self.rows, values=(1, 2, 3), state="readonly", width=3)
        row_picker.pack(side="left")
        row_picker.bind("<<ComboboxSelected>>", self.change_rows)
        ttk.Button(tools, text="Restart", command=self.restart).pack(side="right")
        ttk.Label(self, text="Saving keeps this column count. The green preview shows every scan box, including the last column.",
                  wraplength=1100).pack(fill="x", padx=12, pady=(6, 0))
        self.scale = min(1120 / image.width, 650 / image.height, 1)
        size = (round(image.width * self.scale), round(image.height * self.scale))
        self.photo = ImageTk.PhotoImage(image.resize(size, Image.Resampling.LANCZOS))
        self.canvas = tk.Canvas(self, width=size[0], height=size[1], highlightthickness=0, cursor="crosshair")
        self.canvas.pack(padx=12, pady=8)
        self.canvas.create_image(0, 0, anchor="nw", image=self.photo)
        self.canvas.bind("<ButtonPress-1>", self.begin)
        self.canvas.bind("<B1-Motion>", self.drag)
        self.canvas.bind("<ButtonRelease-1>", self.end)
        self.save_button = ttk.Button(self, text="Save calibration", command=self.commit, state="disabled")
        self.save_button.pack(pady=(0, 12))
        self.columns.trace_add("write", lambda *_: self.refresh_preview())
        self.transient(parent)

    def row_steps(self):
        return ["Drag tightly around the FIRST card NAME (exclude borders and mana symbols).",
                "Drag around the NEXT card name on the same row.",
                *[f"Drag around the FIRST card name on row {row}." for row in range(2, self.rows.get() + 1)],
                "Drag around the Pack / Pick label at the top."]

    def change_rows(self, _=None):
        self.steps = self.row_steps()
        # Changing rows must not replace a column count the user entered.
        self.restart()

    def restart(self):
        self.rectangles = []
        self.canvas.delete("box")
        self.canvas.delete("grid")
        self.save_button.configure(state="disabled")
        self.instruction.set(self.steps[0])

    def begin(self, event):
        if len(self.rectangles) >= len(self.steps):
            return
        self.start = (event.x, event.y)
        self.drag_id = self.canvas.create_rectangle(event.x, event.y, event.x, event.y, outline="#22d3ee", width=2, tags="box")

    def drag(self, event):
        if self.start:
            self.canvas.coords(self.drag_id, *self.start, event.x, event.y)

    def end(self, event):
        if not self.start:
            return
        x0, y0 = self.start
        self.start = None
        x0, x1 = sorted((x0, event.x))
        y0, y1 = sorted((y0, event.y))
        if x1 - x0 < 5 or y1 - y0 < 3:
            self.canvas.delete(self.drag_id)
            return
        width, height = self.original.size
        rect = [x0 / self.scale / width, y0 / self.scale / height, x1 / self.scale / width, y1 / self.scale / height]
        self.rectangles.append(rect)
        self.instruction.set(self.steps[len(self.rectangles)] if len(self.rectangles) < len(self.steps) else "Review the rectangles, then save.")
        if len(self.rectangles) == len(self.steps):
            self.refresh_preview()

    def calibrated_layout(self):
        layout = self.layout.calibrated(self.rectangles, self.rows.get(), self.columns.get())
        # Validate every column now, while the screenshot is available.
        layout.boxes(self.original.size, None)
        return layout

    def refresh_preview(self):
        self.canvas.delete("grid")
        self.save_button.configure(state="disabled")
        if len(self.rectangles) != len(self.steps):
            return
        try:
            layout = self.calibrated_layout()
            boxes = layout.boxes(self.original.size, None)
            for number, box in enumerate(boxes, 1):
                left, top, right, bottom = [value * self.scale for value in box]
                self.canvas.create_rectangle(left, top, right, bottom, outline="#86efac", width=2, tags="grid")
                self.canvas.create_text(left, max(0, top - 2), text=str(number), anchor="sw", fill="#86efac",
                                        font=("Segoe UI", 9, "bold"), tags="grid")
            self.instruction.set(f"Preview: {self.columns.get()} columns × {self.rows.get()} rows. Check the last column, then save.")
            self.save_button.configure(state="normal")
        except (ValueError, tk.TclError) as error:
            self.instruction.set(str(error))

    def commit(self):
        try:
            layout = self.calibrated_layout()
            self.saved(layout)
            self.destroy()
        except Exception as error:
            messagebox.showerror("Calibration", str(error), parent=self)


class DraftApp(tk.Tk):
    def __init__(self, image_path: Path | None = None):
        super().__init__()
        self.title("MTG Draft Assistant — F5 OCR")
        self.geometry("1260x840")
        self.minsize(1050, 700)
        self.configure(background="#111827")
        self.messages = queue.Queue()
        self.busy, self.closed = False, False
        self.last_result: ScanResult | None = None
        self.image_path = image_path
        self.advisor = self.catalog = None
        self.suggestions = []
        self.models = sorted(ROOT.glob("models/**/*_best.pt"), key=lambda path: path.stat().st_mtime, reverse=True)
        self.options = {"mode": AUTO, "set_code": "FRA", "tesseract": "", "title_hint": "MTGA", "strict_count": True, "topmost": False}
        warning = ""
        if SETTINGS.exists():
            try:
                self.options.update(json.loads(SETTINGS.read_text(encoding="utf-8")))
            except (OSError, ValueError) as error:
                warning = f"Could not load settings: {error}"
        self.layout = Layout(**self.options.get("layout", {}))
        try:
            self.session = DraftSession.load(SESSION)
        except (OSError, ValueError, KeyError) as error:
            self.session = DraftSession()
            warning = f"Saved draft could not be restored: {error}"
        self.style_ui()
        self.build()
        self.attributes("-topmost", self.options["topmost"])
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.hotkey = F5Hotkey(self.messages)
        self.hotkey.start()
        self.after(100, self.poll)
        self.load_selected_model()
        self.refresh_memory()
        if warning:
            self.status(warning, True)
        if image_path:
            self.after(250, self.start_scan)

    def style_ui(self):
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure(".", background="#111827", foreground="#e5e7eb", font=("Segoe UI", 10))
        style.configure("TFrame", background="#111827")
        style.configure("TLabel", background="#111827", foreground="#e5e7eb")
        style.configure("TButton", padding=(9, 6), background="#263449")
        style.map("TButton", background=[("active", "#374b68")])
        style.configure("TEntry", fieldbackground="#1f2937", foreground="white", insertcolor="white")
        style.configure("TCombobox", fieldbackground="#1f2937", foreground="white", arrowcolor="white")
        style.map("TCombobox", fieldbackground=[("readonly", "#1f2937")], foreground=[("readonly", "white")])
        style.configure("Treeview", background="#172033", fieldbackground="#172033", foreground="#e5e7eb", rowheight=25, borderwidth=0)
        style.configure("Treeview.Heading", background="#263449", foreground="white", padding=6)
        style.map("Treeview", background=[("selected", "#245b78")])
        style.configure("TNotebook", background="#111827", borderwidth=0)
        style.configure("TNotebook.Tab", padding=(15, 8), background="#263449", foreground="#e5e7eb")
        style.map("TNotebook.Tab", background=[("selected", "#166577"), ("active", "#374b68")])
        style.configure("TSpinbox", fieldbackground="#1f2937", foreground="white", arrowcolor="white")
        style.configure("Title.TLabel", font=("Segoe UI", 19, "bold"))
        style.configure("Accent.TButton", background="#166577", font=("Segoe UI", 10, "bold"))

    def build(self):
        header = ttk.Frame(self, padding=(16, 12))
        header.pack(fill="x")
        ttk.Label(header, text="MTG Draft Assistant", style="Title.TLabel").pack(side="left")
        self.hotkey_text = tk.StringVar(value="Starting F5…")
        ttk.Label(header, textvariable=self.hotkey_text).pack(side="right")
        bar = ttk.Frame(self, padding=(16, 0))
        bar.pack(fill="x")
        ttk.Label(bar, text="Model").pack(side="left")
        labels = [str(path.relative_to(ROOT / "models")) for path in self.models]
        saved = self.options.get("model", "")
        self.model_var = tk.StringVar(value=saved if saved in labels else (labels[0] if labels else ""))
        self.model_combo = ttk.Combobox(bar, textvariable=self.model_var, values=labels, state="readonly", width=44)
        self.model_combo.pack(side="left", padx=8)
        self.model_combo.bind("<<ComboboxSelected>>", lambda _: self.load_selected_model())
        self.mode = tk.StringVar(value=self.options["mode"])
        mode = ttk.Combobox(bar, textvariable=self.mode, values=[AUTO, NUMBER], width=24, state="readonly")
        mode.pack(side="left", padx=4)
        mode.bind("<<ComboboxSelected>>", lambda _: self.change_mode())
        ttk.Button(bar, text="Scan · F5", style="Accent.TButton", command=self.start_scan).pack(side="left", padx=6)
        ttk.Button(bar, text="Settings", command=self.settings_dialog).pack(side="right")
        tools = ttk.Frame(self, padding=(16, 10))
        tools.pack(fill="x")
        ttk.Button(tools, text="Load image…", command=self.load_image).pack(side="left")
        ttk.Button(tools, text="Live MTGA", command=self.use_live).pack(side="left", padx=6)
        ttk.Button(tools, text="Calibrate boxes…", command=self.calibrate).pack(side="left")
        ttk.Button(tools, text="Refresh Scryfall", command=self.refresh_catalog).pack(side="left", padx=6)
        self.manual_stage = tk.BooleanVar(value=False)
        ttk.Checkbutton(tools, text="Manual stage", variable=self.manual_stage).pack(side="left", padx=10)
        self.pack_var, self.pick_var = tk.IntVar(value=1), tk.IntVar(value=1)
        for text, variable in (("Pack", self.pack_var), ("Pick", self.pick_var)):
            ttk.Label(tools, text=text).pack(side="left", padx=(6, 3))
            ttk.Spinbox(tools, from_=1, to=100, width=3, textvariable=variable).pack(side="left")
        ttk.Button(tools, text="New draft", command=self.new_draft).pack(side="right")
        body = ttk.Panedwindow(self, orient="horizontal")
        body.pack(fill="both", expand=True, padx=16)
        left, right = ttk.Frame(body), ttk.Frame(body)
        body.add(left, weight=5)
        body.add(right, weight=4)
        ttk.Label(left, text="CURRENT PACK  ·  Numbers follow the screen grid, left to right", font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(3, 7))
        self.pack_table = self.tree(left, [("number", "#", 35), ("name", "Card", 200), ("raw", "OCR text", 150), ("status", "Check", 95)], 12)
        self.pack_table.bind("<Double-1>", lambda _: self.correct_slot())
        actions = ttk.Frame(left)
        actions.pack(fill="x", pady=6)
        ttk.Button(actions, text="Correct selected name…", command=self.correct_slot).pack(side="left")
        ttk.Button(actions, text="Mark empty", command=self.ignore_slot).pack(side="left", padx=5)
        ttk.Button(actions, text="Score corrected pack", command=self.score_current).pack(side="left")
        self.preview = ttk.Label(left, text="F5 captures the game client. Load image also works offline.", anchor="center")
        self.preview.pack(fill="both", expand=True, pady=6)
        tabs = ttk.Notebook(right)
        tabs.pack(fill="both", expand=True, padx=(12, 0))
        advice, pool, history = ttk.Frame(tabs, padding=12), ttk.Frame(tabs, padding=12), ttk.Frame(tabs, padding=12)
        tabs.add(advice, text="Suggestions")
        tabs.add(pool, text="Remembered pool")
        tabs.add(history, text="Pick history")
        self.memory_text = tk.StringVar()
        ttk.Label(advice, textvariable=self.memory_text, wraplength=480).pack(anchor="w", pady=(0, 10))
        self.best_text = tk.StringVar(value="Scan a verified pack to get a suggestion")
        ttk.Label(advice, textvariable=self.best_text, font=("Segoe UI", 16, "bold"), wraplength=480).pack(anchor="w", pady=8)
        self.rank_table = self.tree(advice, [("rank", "Rank", 45), ("slots", "Card #", 55), ("name", "Card", 230), ("share", "Model share", 95)], 10)
        choice = ttk.Frame(advice)
        choice.pack(fill="x", pady=14)
        ttk.Label(choice, text="Your current choice #").pack(side="left")
        self.number = tk.StringVar()
        self.number_entry = ttk.Entry(choice, textvariable=self.number, width=9)
        self.number_entry.pack(side="left", padx=7)
        self.number_entry.bind("<Return>", lambda _: self.set_choice())
        ttk.Button(choice, text="Set choice", command=self.set_choice).pack(side="left")
        self.planned_text = tk.StringVar(value="No choice staged")
        ttk.Label(advice, textvariable=self.planned_text, wraplength=480).pack(anchor="w")
        ttk.Label(advice, text="F5 reads the next pack and remembers the staged choice once.\nModel shares rank the choices; they are not game win rates.", wraplength=480).pack(anchor="w", pady=14)
        ttk.Button(advice, text="Finish draft / remember final choice", command=self.finish_draft).pack(anchor="w", pady=8)
        self.pool_table = self.tree(pool, [("count", "Count", 55), ("name", "Card", 350)], 18)
        ttk.Button(pool, text="Import / edit pool…", command=self.edit_pool).pack(anchor="w", pady=10)
        ttk.Label(pool, text="Start at Pack 1 / Pick 1 for a complete pool. If joining midway, import your drafted cards here.", wraplength=440).pack(anchor="w")
        self.history_table = self.tree(history, [("stage", "Stage", 80), ("names", "Remembered pick", 300)], 18)
        history_actions = ttk.Frame(history)
        history_actions.pack(fill="x", pady=10)
        ttk.Button(history_actions, text="Undo last", command=self.undo).pack(side="left")
        ttk.Button(history_actions, text="Edit record…", command=self.edit_event).pack(side="left", padx=6)
        ttk.Button(history_actions, text="Load session…", command=self.load_session).pack(side="left")
        footer = ttk.Frame(self, padding=(16, 9))
        footer.pack(side="bottom", fill="x", before=body)
        self.progress = ttk.Progressbar(footer, mode="indeterminate", length=90)
        self.progress.pack(side="right", padx=8)
        self.status_text = tk.StringVar(value="Ready")
        self.status_label = ttk.Label(footer, textvariable=self.status_text, wraplength=1080)
        self.status_label.pack(side="left", fill="x", expand=True)

    def tree(self, parent, columns, height):
        frame = ttk.Frame(parent)
        frame.pack(fill="both", expand=True)
        tree = ttk.Treeview(frame, columns=[name for name, _, _ in columns], show="headings", height=height)
        for name, title, width in columns:
            tree.heading(name, text=title)
            tree.column(name, width=width, minwidth=min(width, 55), stretch=name in ("name", "names", "raw"))
        scroll = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=scroll.set)
        tree.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")
        tree.tag_configure("bad", foreground="#fca5a5")
        tree.tag_configure("good", foreground="#86efac")
        return tree

    def status(self, text, error=False):
        self.status_text.set(text)
        self.status_label.configure(foreground="#fca5a5" if error else "#a5e5e9")

    def save_options(self):
        self.options.update(mode=self.mode.get(), model=self.model_var.get(), layout=self.layout.dictionary())
        atomic_json(SETTINGS, self.options)

    def save_session(self):
        self.session.save(SESSION)
        self.refresh_memory()

    def load_selected_model(self):
        self.suggestions = []
        self.rank_table.delete(*self.rank_table.get_children())
        self.best_text.set("Press F5 to score a pack with this model")
        try:
            if not self.model_var.get():
                raise ValueError("No *_best.pt model found under models. Train a model first.")
            self.advisor = Advisor(ROOT / "models" / self.model_var.get())
            path = HERE / "data" / f"{self.options['set_code'].upper()}_catalog.json"
            if not path.exists():
                raise ValueError("No cached Scryfall names. Click Refresh Scryfall, or run python -m testing.cards --set FRA.")
            payload = json.loads(path.read_text(encoding="utf-8"))
            reference = HERE / "data" / "reference_cards.json"
            if reference.exists():
                payload["cards"].extend(json.loads(reference.read_text(encoding="utf-8"))["cards"])
            self.catalog = CardCatalog(payload, self.advisor.names)
            self.save_options()
            self.status(f"Loaded {self.model_var.get()} · {len(self.catalog.verified_models)}/{len(self.advisor.names)} model card names verified by Scryfall")
        except Exception as error:
            self.catalog = None
            self.status(str(error), True)

    def change_mode(self):
        self.save_options()
        if self.mode.get() == NUMBER:
            self.session.planned = []
            self.number.set("")
            self.save_session()
            self.number_entry.focus_set()
            self.status("Enter the current pack's card number and press Enter. No previous-pick confirmation is used.")
        elif self.suggestions and self.session.current_stage:
            self.apply_assumption()

    def apply_assumption(self):
        self.session.choose(assumed_slots(self.suggestions, min(self.layout.picks_per_action, len(self.session.current_cards))))
        self.number.set(",".join(map(str, self.session.planned)))
        self.save_session()

    def set_choice(self, quiet=False):
        try:
            numbers = [int(value) for value in re.split(r"[\s,]+", self.number.get().strip()) if value]
            self.session.choose(numbers)
            self.save_session()
            if not quiet:
                self.status("Choice staged. The next new-stage F5 scan will remember it automatically.")
            return True
        except Exception as error:
            if not quiet:
                self.status(str(error), True)
            return False

    def start_scan(self):
        if self.busy:
            return
        if not self.advisor or not self.catalog:
            self.status("Select a model and load its Scryfall catalog first.", True)
            return
        if self.mode.get() == NUMBER and self.session.current_stage and self.number.get().strip():
            if not self.set_choice():
                return
        try:
            executable = find_tesseract(self.options["tesseract"])
            manual = Stage(self.pack_var.get(), self.pick_var.get()) if self.manual_stage.get() else None
            layout = Layout(**self.layout.dictionary())
        except Exception as error:
            self.status(str(error), True)
            return
        self.busy = True
        self.progress.start(12)
        self.status("Scanning card names…")
        image_path, catalog = self.image_path, self.catalog
        if not image_path:
            self.withdraw()

        def worker():
            try:
                if image_path:
                    with Image.open(image_path) as source:
                        image = source.convert("RGB")
                else:
                    image, _ = capture_mtga(self.options["title_hint"])
                self.messages.put(("result", scan(image, layout, catalog, executable, manual)))
            except Exception as error:
                self.messages.put(("error", str(error)))
        self.after(180, lambda: threading.Thread(target=worker, daemon=True).start())

    def poll(self):
        if self.closed:
            return
        try:
            while True:
                kind, payload = self.messages.get_nowait()
                if kind == "hotkey":
                    self.hotkey_text.set(payload)
                elif kind == "scan":
                    self.start_scan()
                elif kind in ("result", "error", "catalog"):
                    self.busy = False
                    self.progress.stop()
                    self.deiconify()
                    if kind == "error":
                        self.status(payload, True)
                    elif kind == "catalog":
                        self.load_selected_model()
                    else:
                        self.show_result(payload)
        except queue.Empty:
            pass
        self.after(90, self.poll)

    def show_result(self, result):
        self.last_result = result
        if result.stage:
            self.pack_var.set(result.stage.pack)
            self.pick_var.set(result.stage.pick)
        self.pack_table.delete(*self.pack_table.get_children())
        for slot in result.slots:
            valid = slot.match.status in ("exact", "matched", "manual")
            status = slot.match.status
            self.pack_table.insert("", "end", iid=str(slot.number), values=(slot.number, slot.match.name or "", slot.raw, status),
                                   tags=("good" if valid else "bad",) if status != "empty" else ())
        preview = result.image.copy()
        drawing = ImageDraw.Draw(preview)
        for slot in result.slots:
            drawing.rectangle(slot.box, outline="#22d3ee", width=2)
            drawing.text((slot.box[0], max(slot.box[1] - 15, 0)), str(slot.number), fill="#22d3ee", stroke_width=1, stroke_fill="black")
        preview.thumbnail((590, 160), Image.Resampling.LANCZOS)
        self.preview_photo = ImageTk.PhotoImage(preview)
        self.preview.configure(image=self.preview_photo, text="")
        self.score_current()

    def score_current(self):
        self.rank_table.delete(*self.rank_table.get_children())
        self.best_text.set("No recommendation until the pack is verified")
        self.suggestions = []
        try:
            if not self.last_result:
                raise ValueError("Scan a pack first")
            if not self.last_result.stage and not self.manual_stage.get():
                raise ValueError("Pack/Pick label was not readable. Enable Manual stage and set the values, then scan again.")
            stage = Stage(self.pack_var.get(), self.pick_var.get())
            outside = [slot for slot in self.last_result.slots if slot.match.status == "outside model"]
            if outside:
                raise ValueError(f"{len(outside)} scanned cards are real Scryfall cards but outside this model's vocabulary. Choose a matching model or check the card corrections.")
            uncertain = [slot for slot in self.last_result.slots if slot.match.status not in ("exact", "matched", "manual", "empty", "ignored")]
            if uncertain:
                raise ValueError("Review OCR card # " + ", ".join(str(slot.number) for slot in uncertain) + ". Double-click a row to correct it.")
            cards = {slot.number: self.catalog.validate_name(slot.match.name) for slot in self.last_result.slots if slot.match.status in ("exact", "matched", "manual")}
            expected = self.layout.pack_size - (stage.pick - 1) * self.layout.picks_per_action
            if self.options["strict_count"] and len(cards) != expected:
                raise ValueError(f"Read {len(cards)} cards; expected {expected}. Check boxes, stage, or Pack size in Settings. Card-count checking can be disabled there.")
            for name in self.session.pool:
                self.catalog.validate_name(name)
            # Check the stage before any pending choice is committed.
            if stage.pack > self.advisor.model.max_packs or stage.pick > self.advisor.model.max_picks:
                raise ValueError("Pack/Pick is outside this model's training range. Check the stage values.")
            changed = self.session.advance(stage, cards)
            self.suggestions = self.advisor.suggest(self.session.pool, cards, stage)
            for rank, suggestion in enumerate(self.suggestions, 1):
                self.rank_table.insert("", "end", values=(rank, ",".join(map(str, suggestion["slots"])), suggestion["name"], f"{suggestion['probability']:.1%}"))
            best = self.suggestions[0]
            self.best_text.set(f"#{best['slots'][0]}  {best['name']}")
            if self.mode.get() == AUTO:
                self.apply_assumption()
            elif changed:
                self.number.set("")
                self.number_entry.focus_set()
            self.save_session()
            expected_pool = (stage.pack - 1) * self.layout.pack_size + (stage.pick - 1) * self.layout.picks_per_action
            actual = sum(self.session.pool.values())
            if actual != expected_pool:
                self.status(f"PARTIAL POOL: remembered {actual}, expected about {expected_pool}. Import missing cards in Remembered pool, or start at Pack 1 / Pick 1.", True)
            else:
                self.status(f"Pack {stage.pack} / Pick {stage.pick} · {len(cards)} verified cards · {actual} remembered pool cards · {self.mode.get()}")
        except Exception as error:
            self.status(str(error), True)

    def refresh_memory(self):
        self.pool_table.delete(*self.pool_table.get_children())
        for name, count in sorted(self.session.pool.items()):
            self.pool_table.insert("", "end", values=(count, name))
        self.history_table.delete(*self.history_table.get_children())
        for index, event in enumerate(self.session.events):
            pack, pick = event["stage"]
            self.history_table.insert("", "end", iid=str(index), values=(f"P{pack} / {pick}", " + ".join(event["names"])))
        self.memory_text.set(f"Remembered pool: {sum(self.session.pool.values())} cards · {len(self.session.events)} recorded actions")
        names = [self.session.current_cards.get(number, "?") for number in self.session.planned]
        self.planned_text.set("Staged: " + " + ".join(names) if names else "No choice staged. Enter the current card number before your next F5 scan.")

    def correct_slot(self):
        selected = self.pack_table.selection()
        if not selected or not self.last_result:
            return
        slot = next(slot for slot in self.last_result.slots if str(slot.number) == selected[0])
        value = simpledialog.askstring("Correct card name", "Enter the exact model card name (Scryfall verified):", initialvalue=slot.match.name or slot.raw, parent=self)
        if value is not None:
            try:
                name = self.catalog.validate_name(value.strip())
                slot.match = Match(slot.raw, name, 100, "manual", [])
                self.show_result(self.last_result)
            except ValueError as error:
                self.status(str(error), True)

    def ignore_slot(self):
        if self.last_result:
            for value in self.pack_table.selection():
                slot = next(slot for slot in self.last_result.slots if str(slot.number) == value)
                slot.match = Match("", None, 0, "ignored", [])
            self.show_result(self.last_result)

    def archive(self):
        if self.session.current_stage or self.session.pool:
            name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ.json")
            self.session.save(STATE / "archive" / name)

    def new_draft(self):
        self.archive()
        self.session = DraftSession()
        self.last_result = None
        self.suggestions = []
        self.pack_table.delete(*self.pack_table.get_children())
        self.rank_table.delete(*self.rank_table.get_children())
        self.number.set("")
        self.pack_var.set(1)
        self.pick_var.set(1)
        self.best_text.set("Ready for Pack 1 / Pick 1")
        self.save_session()
        self.status("New draft started. The previous session was archived.")

    def undo(self):
        try:
            self.session.undo()
            self.save_session()
            if self.last_result:
                self.score_current()
        except ValueError as error:
            self.status(str(error), True)

    def finish_draft(self):
        try:
            if self.mode.get() == NUMBER and not self.set_choice():
                return
            self.session.finish()
            self.save_session()
            self.archive()
            self.last_result = None
            self.suggestions = []
            self.status("Final choice remembered. Start New draft before your next draft.")
        except ValueError as error:
            self.status(str(error), True)

    def text_editor(self, title, description, initial, save):
        dialog = tk.Toplevel(self)
        dialog.title(title)
        ttk.Label(dialog, text=description, wraplength=600).pack(padx=15, pady=12)
        text = tk.Text(dialog, width=65, height=19, font=("Segoe UI", 11))
        text.pack(padx=15, pady=5)
        text.insert("1.0", initial)
        def commit():
            try:
                save(text.get("1.0", "end"))
                dialog.destroy()
                self.save_session()
                if self.last_result:
                    self.score_current()
            except Exception as error:
                messagebox.showerror(title, str(error), parent=dialog)
        ttk.Button(dialog, text="Save", command=commit).pack(pady=12)
        dialog.transient(self)

    def edit_pool(self):
        initial = "\n".join(f"{count} {name}" for name, count in sorted(self.session.pool.items()))
        def save(text):
            pool = Counter()
            for line in text.splitlines():
                if not line.strip():
                    continue
                match = re.fullmatch(r"\s*(?:(\d+)\s*x?\s+)?(.+?)\s*", line)
                name = self.catalog.validate_name(match[2])
                pool[name] += int(match[1] or 1)
            self.archive()
            self.session.set_pool(dict(pool))
        self.text_editor("Import / edit remembered pool", "One card per line, optionally prefixed by a count: 2 Card Name. Replaces the remembered pool; the previous session is archived.", initial, save)

    def edit_event(self):
        selected = self.history_table.selection()
        if not selected:
            return
        index = int(selected[0])
        def save(text):
            names = [self.catalog.validate_name(line.strip()) for line in text.splitlines() if line.strip()]
            if not names:
                raise ValueError("Enter at least one card")
            self.session.events[index]["names"] = names
            self.session.events[index]["slots"] = []
        self.text_editor("Edit remembered pick", "Enter the actual picked card name, one card per line for a two-pick action.", "\n".join(self.session.events[index]["names"]), save)

    def load_session(self):
        path = filedialog.askopenfilename(parent=self, initialdir=STATE, filetypes=[("Draft sessions", "*.json")])
        if path:
            try:
                session = DraftSession.load(Path(path))
                for name in session.pool:
                    self.catalog.validate_name(name)
                self.archive()
                self.session = session
                self.save_session()
                self.number.set(",".join(map(str, session.planned)))
                self.status("Session restored. F5 will scan the current game state.")
            except Exception as error:
                self.status(str(error), True)

    def load_image(self):
        path = filedialog.askopenfilename(parent=self, filetypes=[("Screenshots", "*.png *.jpg *.jpeg *.bmp"), ("All files", "*.*")])
        if path:
            self.image_path = Path(path)
            self.start_scan()

    def use_live(self):
        self.image_path = None
        self.status("Live capture selected. Focus MTGA and press F5.")

    def calibrate(self):
        try:
            if self.last_result:
                image = self.last_result.image
            elif self.image_path:
                image = Image.open(self.image_path).convert("RGB")
            else:
                raise ValueError("Make a first F5 scan or load a screenshot before calibrating")
            stage = self.last_result.stage if self.last_result else None
            def save(layout):
                self.layout = layout
                self.save_options()
                self.status(f"Calibration saved: {layout.fixed_columns} columns × {len(layout.row_y)} rows. Press F5 to rescan.")
            Calibration(self, image, self.layout, self.layout.columns(stage), save, stage=stage)
        except Exception as error:
            self.status(str(error), True)

    def settings_dialog(self):
        dialog = tk.Toplevel(self)
        dialog.title("Draft assistant settings")
        fields = [("Tesseract executable (blank = detect)", "tesseract", self.options["tesseract"]),
                  ("MTGA window title hint", "title_hint", self.options["title_hint"]),
                  ("Scryfall set code", "set_code", self.options["set_code"]),
                  ("Cards in a fresh pack", "pack_size", self.layout.pack_size),
                  ("Columns (0 = automatic)", "fixed_columns", self.layout.fixed_columns),
                  ("Cards picked per action (1 or 2)", "picks_per_action", self.layout.picks_per_action),
                  ("Card rows (1, 2, or 3)", "rows", len(self.layout.row_y))]
        variables = {}
        for row, (label, key, value) in enumerate(fields):
            ttk.Label(dialog, text=label).grid(row=row, column=0, sticky="w", padx=12, pady=6)
            variables[key] = tk.StringVar(value=str(value))
            ttk.Entry(dialog, textvariable=variables[key], width=48).grid(row=row, column=1, padx=12, pady=6)
        strict, top = tk.BooleanVar(value=self.options["strict_count"]), tk.BooleanVar(value=self.options["topmost"])
        checks_row = len(fields)
        ttk.Checkbutton(dialog, text="Require expected card count before scoring", variable=strict).grid(row=checks_row, column=0, columnspan=2, sticky="w", padx=12)
        ttk.Checkbutton(dialog, text="Keep assistant on top", variable=top).grid(row=checks_row + 1, column=0, columnspan=2, sticky="w", padx=12)
        def save():
            try:
                layout = Layout(**self.layout.dictionary())
                for name in ("pack_size", "fixed_columns", "picks_per_action"):
                    setattr(layout, name, int(variables[name].get()))
                layout = layout.with_rows(int(variables["rows"].get()))
                self.layout = layout
                for name in ("tesseract", "title_hint", "set_code"):
                    self.options[name] = variables[name].get().strip()
                self.options.update(strict_count=strict.get(), topmost=top.get())
                self.attributes("-topmost", top.get())
                self.save_options()
                self.load_selected_model()
                dialog.destroy()
            except Exception as error:
                messagebox.showerror("Settings", str(error), parent=dialog)
        ttk.Label(dialog, text="Calibrate boxes to position each row precisely.").grid(row=checks_row + 2, column=0, columnspan=2, padx=12, pady=(8, 0))
        ttk.Button(dialog, text="Save", command=save).grid(row=checks_row + 3, column=0, columnspan=2, pady=12)

    def refresh_catalog(self):
        if self.busy or not self.advisor:
            return
        self.busy = True
        self.progress.start()
        self.status("Downloading public Scryfall card names…")
        code, names = self.options["set_code"], self.advisor.names
        def worker():
            try:
                fetch_catalog(code, names)
                self.messages.put(("catalog", None))
            except Exception as error:
                self.messages.put(("error", str(error)))
        threading.Thread(target=worker, daemon=True).start()

    def close(self):
        self.closed = True
        self.hotkey.stop()
        self.save_options()
        self.session.save(SESSION)
        self.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, help="Start with a saved MTGA screenshot instead of live capture")
    parser.add_argument("--check", action="store_true", help="Check local prerequisites without opening the GUI")
    args = parser.parse_args()
    if args.check:
        print("Tesseract:", find_tesseract())
        print("Models:", len(list(ROOT.glob("models/**/*_best.pt"))))
        print("Catalog:", HERE / "data" / "FRA_catalog.json", (HERE / "data" / "FRA_catalog.json").exists())
        return
    dpi_aware()
    DraftApp(args.image).mainloop()


if __name__ == "__main__":
    main()
