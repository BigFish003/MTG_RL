"""Resolution-scaled MTGA title-grid OCR using the installed Tesseract CLI."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import csv
import io
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np
from PIL import Image, ImageFilter, ImageOps

from .cards import CardCatalog, Match
from .session import Stage


@dataclass
class Layout:
    # Initial geometry comes from the user's 1536 x 856 example. Coordinates
    # are fractions of the game client, not absolute desktop coordinates.
    center_x: float = 0.39025
    pitch_x: float = 0.1022
    title_width: float = 0.075
    title_height: float = 0.014
    row_y: list[float] = field(default_factory=lambda: [0.1795, 0.432])
    row_offsets: list[float] = field(default_factory=list)
    stage_rect: list[float] = field(default_factory=lambda: [0.345, 0.12, 0.50, 0.146])
    reference_columns: int = 5
    fixed_columns: int = 0
    pack_size: int = 14
    picks_per_action: int = 1

    def with_rows(self, count: int) -> "Layout":
        """Resize the row list while preserving the existing calibration."""
        if not isinstance(count, int) or isinstance(count, bool) or not 1 <= count <= 3:
            raise ValueError("Card rows must be 1, 2, or 3")
        self.validate()
        layout = Layout(**self.dictionary())
        spacing = self.row_y[-1] - self.row_y[-2] if len(self.row_y) > 1 else 0.2525
        layout.row_y = self.row_y[:count]
        while len(layout.row_y) < count:
            layout.row_y.append(layout.row_y[-1] + spacing)
        offsets = self.row_offsets or [0.0] * len(self.row_y)
        layout.row_offsets = (offsets + [0.0] * count)[:count]
        try:
            layout.validate()
        except ValueError as error:
            raise ValueError("Estimated rows do not fit. Use Calibrate boxes and select the row count there.") from error
        return layout

    def calibrated(self, rectangles: list[list[float]], rows: int, columns: int) -> "Layout":
        """First title, adjacent title, each lower row's first title, stage."""
        if not isinstance(rows, int) or isinstance(rows, bool) or not 1 <= rows <= 3:
            raise ValueError("Card rows must be 1, 2, or 3")
        if len(rectangles) != rows + 2:
            raise ValueError(f"Draw {rows + 2} rectangles to calibrate {rows} rows")
        if not isinstance(columns, int) or not 2 <= columns <= 20:
            raise ValueError("Calibrate using a screenshot with at least two columns")
        for rect in rectangles:
            if len(rect) != 4 or not all(np.isfinite(value) and 0 <= value <= 1 for value in rect):
                raise ValueError("Calibration rectangles must stay inside the screenshot")
            if rect[0] >= rect[2] or rect[1] >= rect[3]:
                raise ValueError("Calibration rectangles must have a positive width and height")
        first, adjacent = rectangles[:2]
        pitch = adjacent[0] - first[0]
        if pitch <= 0:
            raise ValueError("The adjacent title must be to the right of the first title")
        layout = Layout(**self.dictionary())
        layout.pitch_x = pitch
        layout.title_width = first[2] - first[0]
        layout.title_height = first[3] - first[1]
        layout.center_x = first[0] + layout.title_width / 2 + (columns - 1) * pitch / 2
        row_titles = [first, *rectangles[2:-1]]
        layout.row_y = [rect[1] for rect in row_titles]
        layout.row_offsets = [rect[0] - first[0] for rect in row_titles]
        layout.stage_rect = list(rectangles[-1])
        layout.reference_columns = columns
        # The visible grid the user calibrated is authoritative. Remaining
        # card count cannot tell us how Arena wraps or centers its rows.
        layout.fixed_columns = columns
        layout.validate()
        return layout

    def columns(self, stage: Stage | None) -> int:
        self.validate()
        if self.fixed_columns:
            return self.fixed_columns
        if not stage:
            return self.reference_columns
        remaining = max(1, self.pack_size - (stage.pick - 1) * self.picks_per_action)
        return (remaining + len(self.row_y) - 1) // len(self.row_y)

    def boxes(self, size: tuple[int, int], stage: Stage | None) -> list[tuple[int, int, int, int]]:
        self.validate()
        width, height = size
        columns = self.columns(stage)
        start = self.center_x - (columns - 1) * self.pitch_x / 2 - self.title_width / 2
        boxes = []
        offsets = self.row_offsets or [0.0] * len(self.row_y)
        for y, offset in zip(self.row_y, offsets):
            for column in range(columns):
                left = start + column * self.pitch_x + offset
                box = (round(left * width), round(y * height), round((left + self.title_width) * width), round((y + self.title_height) * height))
                if not (0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height):
                    raise ValueError("A title box is outside the screenshot. Calibrate the grid or change the columns setting.")
                boxes.append(box)
        return boxes

    def validate(self):
        values = [self.center_x, self.pitch_x, self.title_width, self.title_height, *self.row_y, *self.stage_rect]
        if not all(np.isfinite(value) and 0 <= value <= 1 for value in values):
            raise ValueError("Layout coordinates must be finite fractions in [0, 1]")
        if not 1 <= len(self.row_y) <= 3:
            raise ValueError("Configure 1, 2, or 3 title rows")
        if self.pitch_x <= 0 or self.title_width <= 0 or self.title_height <= 0:
            raise ValueError("The title grid has an empty width, height, or row list")
        if any(lower <= upper for upper, lower in zip(self.row_y, self.row_y[1:])):
            raise ValueError("Title rows must be ordered from top to bottom")
        if any(y + self.title_height > 1 for y in self.row_y):
            raise ValueError("A title row extends below the screenshot")
        if self.row_offsets and (len(self.row_offsets) != len(self.row_y) or
                                 not all(np.isfinite(value) and -1 <= value <= 1 for value in self.row_offsets)):
            raise ValueError("Provide one finite horizontal offset per title row")
        if len(self.stage_rect) != 4 or not (self.stage_rect[0] < self.stage_rect[2] and self.stage_rect[1] < self.stage_rect[3]):
            raise ValueError("Invalid pack/pick label rectangle")
        if not 0 <= self.fixed_columns <= 20 or not 1 <= self.reference_columns <= 20 or not 1 <= self.pack_size <= 100:
            raise ValueError("Invalid columns or pack size")
        if self.picks_per_action not in (1, 2):
            raise ValueError("Picks per action must be 1 or 2")

    def dictionary(self):
        return asdict(self)


def find_tesseract(explicit: str = "") -> str:
    candidates = [explicit, shutil.which("tesseract"), r"C:\Program Files\Tesseract-OCR\tesseract.exe",
                  r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return str(Path(candidate))
    raise FileNotFoundError("Tesseract was not found. Install Tesseract OCR with English language data, or select tesseract.exe in Settings.")


def preprocess(image: Image.Image, threshold: bool = False) -> Image.Image:
    image = ImageOps.autocontrast(image.convert("L")).resize((image.width * 4, image.height * 4), Image.Resampling.LANCZOS)
    if np.asarray(image).mean() < 110:
        image = ImageOps.invert(image)
    image = image.filter(ImageFilter.UnsharpMask(radius=1, percent=130, threshold=2))
    if threshold:
        image = image.point(lambda pixel: 255 if pixel > 150 else 0)
    return ImageOps.expand(image, border=10, fill=255)


def tesseract(image: Image.Image, executable: str, psm: int = 6) -> list[dict]:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    command = [executable, "stdin", "stdout", "-l", "eng", "--oem", "1", "--psm", str(psm), "tsv"]
    result = subprocess.run(command, input=buffer.getvalue(), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            timeout=20, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if result.returncode:
        raise RuntimeError(result.stderr.decode("utf-8", errors="replace")[:800])
    return [row for row in csv.DictReader(io.StringIO(result.stdout.decode("utf-8")), delimiter="\t") if row.get("text", "").strip()]


def clean_title(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip(" |[]{}~_()<>&")
    # Mana symbols frequently become isolated digits or W/U/B/R/G glyphs.
    return re.sub(r"(?:\s+[0-9XWUBRGCO()/{}]+)+$", "", text, flags=re.IGNORECASE).strip()


def read_titles(image: Image.Image, boxes: list[tuple[int, int, int, int]], executable: str,
                threshold: bool = False) -> list[str]:
    crops = [preprocess(image.crop(box), threshold) for box in boxes]
    row_height = max(crop.height for crop in crops) + 22
    stitched = Image.new("L", (max(crop.width for crop in crops) + 24, row_height * len(crops)), 255)
    for index, crop in enumerate(crops):
        stitched.paste(crop, (12, index * row_height + 11))
    groups = [[] for _ in crops]
    for word in tesseract(stitched, executable):
        middle = int(word["top"]) + int(word["height"]) / 2
        index = int(middle // row_height)
        if 0 <= index < len(groups):
            groups[index].append((int(word["left"]), word["text"]))
    return [clean_title(" ".join(text for _, text in sorted(group))) for group in groups]


def parse_stage(text: str) -> Stage | None:
    match = re.search(r"pa[cr]k\s*(\d{1,2})\s*[/|Il]?\s*pi[cekl]{1,3}\s*(\d{1,2})", text, re.IGNORECASE)
    if match:
        return Stage(int(match[1]), int(match[2]))
    return None


@dataclass
class Slot:
    number: int
    box: tuple[int, int, int, int]
    raw: str
    match: Match


@dataclass
class ScanResult:
    image: Image.Image
    stage: Stage | None
    stage_text: str
    slots: list[Slot]


def scan(image: Image.Image, layout: Layout, catalog: CardCatalog, executable: str,
         manual_stage: Stage | None = None) -> ScanResult:
    width, height = image.size
    rect = tuple(round(value * (width if index % 2 == 0 else height)) for index, value in enumerate(layout.stage_rect))
    words = tesseract(preprocess(image.crop(rect)), executable, psm=7)
    stage_text = " ".join(word["text"] for word in words)
    stage = manual_stage or parse_stage(stage_text)
    boxes = layout.boxes(image.size, stage)
    first = read_titles(image, boxes, executable)
    second = read_titles(image, boxes, executable, threshold=True)
    slots = []
    for index, (a, b, box) in enumerate(zip(first, second, boxes), 1):
        # A flat empty slot can produce invented letters in single-line OCR.
        # It contains no readable title; card-count validation still catches
        # missing cards when a title box was placed incorrectly.
        if np.ptp(np.asarray(image.crop(box).convert("L"))) < 8:
            slots.append(Slot(index, box, "", catalog.resolve("")))
            continue
        candidates = [catalog.resolve(value) for value in (a, b)]
        if not a and not b:
            words = tesseract(preprocess(image.crop(box)), executable, psm=13)
            fallback = clean_title(" ".join(word["text"] for word in words))
            candidates.append(catalog.resolve(fallback))
        accepted = [value for value in candidates if value.status in ("exact", "matched", "outside model")]
        if len({value.name for value in accepted}) > 1:
            match = Match(a, None, max(value.score for value in accepted), "review", [value.name for value in accepted])
        else:
            match = max(candidates, key=lambda value: (value.status in ("exact", "matched", "outside model"), value.score))
        raw = match.raw or a or b
        slots.append(Slot(index, box, raw, match))
    return ScanResult(image, stage, stage_text, slots)
