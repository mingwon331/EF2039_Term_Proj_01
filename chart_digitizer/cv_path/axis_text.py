"""Read the axis tick labels with EasyOCR and attach them to the tick marks.

y tick labels: the strip left of the plot area, up to the tick marks, is cut out, padded
with white, upscaled and read with a digits-only allowlist. Every box is attached to the
tick mark nearest its vertical center. The labels are right-aligned against the axis, so
a box that ends far left of the others belongs to the rotated y-axis title and is dropped.
The text detector misses some short labels ("0", "10" in a small font); a tick left
without a label is read once more by the recognizer alone, in a box shaped like the
labels found at the other ticks.

x labels: the strip below the tick marks is read the same way, without an allowlist. Each
box is attached to the nearest x tick mark: horizontal and vertical labels are centered
on their tick, slanted labels end at it (top right). Below the labels may sit the x-axis
title; for each tick the box closest to the axis wins. The text recognizer reads upright
text only: when most boxes are much taller than wide, the labels are rotated by 90 degrees
(drawn bottom to top), so the strip is read again turned 90 degrees clockwise, and the
reading with the higher total confidence is kept.

Thousands separators: OCR sometimes reads the comma of "8,000" as a period. Periods
followed by groups of three digits are read as thousands separators when other labels on
the same axis show thousands (a comma group or four plain digits), or when every such
label ends in ".000" (a formatter would not print three zero decimals on every label).

Dropped decimal points: a label read as plain digits may have lost its point ("2.00" read
as "200"). It gets the values with the point put back as alternatives, for the
calibration to choose from: with as many decimals as the labels of the axis that kept
their point, or at every position if none did. Digits with a leading zero ("075") are
not an integer a formatter would print, so they only have their alternatives.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import cv2
import numpy as np

from chart_digitizer.ai_path.table_parsing import parse_number
from chart_digitizer.cv_path.calibration import TickReading
from chart_digitizer.cv_path.plot_area import dark_mask

Y_TICK_ALLOWLIST = "0123456789.,-"
RIGHT_ALIGN_MIN_PX = 4.0    # y labels end within this many pixels of the rightmost label ...
RIGHT_ALIGN_SHARE = 0.6     # ... or within this share of their own height
CENTER_MATCH_SHARE = 0.75   # a y label's center is at most this share of its height from its tick
SLANT_MIN_DEGREES = 15      # x labels whose top edge is tilted this much (and not vertical) are slanted
SLANT_MAX_DEGREES = 75
VERTICAL_BOX_RATIO = 1.5    # a box at least this many times taller than wide holds vertical text
PLOT_TEXT_MIN_CONFIDENCE = 0.4   # words inside the plot area (legend labels) are read at least this surely ...
PLOT_TEXT_MIN_LETTERS = 2        # ... and have this many letters (lines and markers give single symbols)
TICK_LENGTH_POINTS = 3.5    # matplotlib's default major tick length, used to estimate the font scale
# A y label read again is enlarged this many times more than the label strip, at each zoom in
# turn (chosen on train: of 8 labels that lost a digit, x1.5 and x2 each read 3 right, 4 together).
REREAD_ZOOMS = (1.5, 2.0)

PERIOD_GROUPS = re.compile(r"-?[1-9]\d{0,2}(\.\d{3})+")      # 8.000 or 1.500.000
ZERO_PERIOD_GROUPS = re.compile(r"-?[1-9]\d{0,2}(\.000)+")   # 8.000
COMMA_GROUPS = re.compile(r"-?\d{1,3}(,\d{3})+")             # 8,000
PLAIN_THOUSANDS = re.compile(r"-?\d{4,}")                    # 8000
COMMA_DECIMAL = re.compile(r"-?\d+,\d{1,2}")                 # 2,5 (a period read as a comma)


@dataclass(frozen=True)
class TextBox:
    """One piece of text that OCR found, in image coordinates."""

    text: str
    confidence: float
    left: float
    top: float
    right: float
    bottom: float
    corners: tuple          # four (x, y) points: top-left, top-right, bottom-right, bottom-left of the text

    @property
    def height(self):
        return self.bottom - self.top

    @property
    def center_y(self):
        return (self.top + self.bottom) / 2


@dataclass(frozen=True)
class XLabel:
    """The label read under one x tick mark ("" if none was found)."""

    pixel: float            # column of the tick mark
    text: str
    confidence: float


@dataclass(frozen=True)
class OcrSettings:
    """EasyOCR settings for axis text (tuned on the train split)."""

    y_scale: float = 3.0            # upscaling of the y tick-label strip
    x_scale: float = 2.0            # upscaling of the x label strip
    padding_px: int = 10            # white border around a strip, before upscaling
    text_threshold: float = 0.5     # EasyOCR (CRAFT) detection thresholds; lower than EasyOCR's
    low_text: float = 0.3           # 0.7/0.4, so that short labels such as "0" are found
    link_threshold: float = 0.4
    decoder: str = "greedy"


# --- Tick label values -------------------------------------------------------------------

def clean_label(text):
    """A tick label without spaces, with the minus sign normalized."""
    return re.sub(r"\s+", "", str(text)).replace("−", "-")


def decimal_alternatives(label, decimals):
    """Values of a plain-digit label with a decimal point put back (see the module docstring)."""
    digits = label.lstrip("-")
    if not digits.isdigit() or len(digits) < 2:
        return ()
    sign = -1.0 if label.startswith("-") else 1.0
    alternatives = []
    for point in range(len(digits) - 1, 0, -1):
        integer_part = digits[:point]
        if len(integer_part) > 1 and integer_part.startswith("0"):
            continue   # "07.5" is not a number a formatter prints
        if decimals is not None and len(digits) - point != decimals:
            continue
        alternatives.append(sign * float(f"{integer_part}.{digits[point:]}"))
    return tuple(sorted(alternatives))


def axis_decimals(labels):
    """The number of decimals of the labels that show a decimal point (most common), or None."""
    counts = {}
    for label in labels:
        if re.fullmatch(r"-?\d*\.\d+", label):
            decimals = len(label.split(".")[1])
            counts[decimals] = counts.get(decimals, 0) + 1
    return max(counts, key=lambda decimals: (counts[decimals], -decimals)) if counts else None


def tick_label_values(texts):
    """The numbers shown by the tick labels of one axis (None where a label is not a number)."""
    labels = [clean_label(text) for text in texts]

    # Decide once per axis whether periods are thousands separators (see the module docstring).
    with_period = [label for label in labels if "." in label]
    thousands_elsewhere = any(COMMA_GROUPS.fullmatch(label) or PLAIN_THOUSANDS.fullmatch(label)
                              for label in labels)
    periods_are_thousands = bool(with_period) and all(PERIOD_GROUPS.fullmatch(label) for label in with_period) and (
        thousands_elsewhere
        or (len(with_period) >= 2 and all(ZERO_PERIOD_GROUPS.fullmatch(label) for label in with_period))
    )

    values = []
    for label in labels:
        if periods_are_thousands and PERIOD_GROUPS.fullmatch(label):
            label = label.replace(".", "")
        elif COMMA_DECIMAL.fullmatch(label):
            label = label.replace(",", ".")
        values.append(parse_number(label) if re.search(r"\d", label) else None)
    return values


# --- Attaching boxes to tick marks ------------------------------------------------------

def assign_y_tick_labels(boxes, tick_rows):
    """One TickReading per tick row (in the given order), from the boxes read left of the axis."""
    boxes = [box for box in boxes if box.text.strip()]
    if boxes:
        # Tick labels are right-aligned at the axis; boxes ending well left of them are the title.
        right_edge = max(box.right for box in boxes)
        boxes = [box for box in boxes
                 if box.right >= right_edge - max(RIGHT_ALIGN_MIN_PX, RIGHT_ALIGN_SHARE * box.height)]

    # Closest (box, tick) pairs first; each box and each tick is used once.
    pairs = sorted(
        (abs(box.center_y - row), box_index, tick_index)
        for box_index, box in enumerate(boxes)
        for tick_index, row in enumerate(tick_rows)
        if abs(box.center_y - row) <= CENTER_MATCH_SHARE * box.height
    )
    box_of_tick, used_boxes = {}, set()
    for _, box_index, tick_index in pairs:
        if box_index not in used_boxes and tick_index not in box_of_tick:
            box_of_tick[tick_index] = boxes[box_index]
            used_boxes.add(box_index)

    texts = [box_of_tick[index].text if index in box_of_tick else "" for index in range(len(tick_rows))]
    values = tick_label_values(texts)

    # Plain digits may have lost a decimal point; digits with a leading zero surely have.
    labels = [clean_label(text) for text in texts]
    decimals = axis_decimals(labels)
    readings = []
    for index, row in enumerate(tick_rows):
        alternatives = decimal_alternatives(labels[index], decimals)
        value = values[index]
        if re.fullmatch(r"-?0\d+", labels[index]):
            value = None
        readings.append(TickReading(
            pixel=float(row), value=value, text=texts[index], alternatives=alternatives,
            confidence=box_of_tick[index].confidence if index in box_of_tick else 0.0,
        ))
    return readings


def anchor_x(box):
    """The x position at which an x label meets its tick."""
    (left_x, left_y), (right_x, right_y) = box.corners[0], box.corners[1]
    tilt = abs(math.degrees(math.atan2(right_y - left_y, right_x - left_x)))
    if SLANT_MIN_DEGREES <= tilt <= SLANT_MAX_DEGREES:
        return max(x for x, _ in box.corners)   # slanted text ends at its tick, top right
    return (box.left + box.right) / 2


def looks_vertical(boxes):
    """True if most boxes with text are much taller than wide (x labels rotated by 90 degrees)."""
    boxes = [box for box in boxes if box.text.strip()]
    tall = sum(box.height >= VERTICAL_BOX_RATIO * (box.right - box.left) for box in boxes)
    return bool(boxes) and tall > len(boxes) / 2


def boxes_from_rotated_strip(boxes, strip_top, strip_height, strip_left=0.0):
    """Boxes read in a strip turned 90 degrees clockwise, back in image coordinates.

    Turning the strip clockwise makes text drawn bottom to top upright: column u of the
    turned strip is image row strip_top + strip_height - u, and its row v is image column
    strip_left + v.
    """
    def to_image(point):
        column, row = point
        return (strip_left + row, strip_top + strip_height - column)

    return [
        TextBox(text=box.text, confidence=box.confidence,
                left=strip_left + box.top, right=strip_left + box.bottom,
                top=strip_top + strip_height - box.right, bottom=strip_top + strip_height - box.left,
                corners=tuple(to_image(point) for point in box.corners))
        for box in boxes
    ]


def assign_x_labels(boxes, tick_columns):
    """One XLabel per tick column (in the given order), from the boxes read below the axis."""
    boxes = [box for box in boxes if box.text.strip()]
    columns = list(tick_columns)
    spacing = float(np.min(np.diff(sorted(columns)))) if len(columns) > 1 else float("inf")

    # For every tick, the nearby boxes closest to the axis win (the x-axis title is lower).
    pairs = sorted(
        (box.top, abs(anchor_x(box) - column), box_index, tick_index)
        for box_index, box in enumerate(boxes)
        for tick_index, column in enumerate(columns)
        if abs(anchor_x(box) - column) <= 0.5 * spacing
    )
    box_of_tick, used_boxes = {}, set()
    for _, _, box_index, tick_index in pairs:
        if box_index not in used_boxes and tick_index not in box_of_tick:
            box_of_tick[tick_index] = boxes[box_index]
            used_boxes.add(box_index)
    return [
        XLabel(pixel=float(column), text=box_of_tick[index].text.strip() if index in box_of_tick else "",
               confidence=box_of_tick[index].confidence if index in box_of_tick else 0.0)
        for index, column in enumerate(columns)
    ]


# --- Tick mark length ---------------------------------------------------------------------

def tick_length(rgb, plot_area, tick_rows):
    """Median length in pixels of the y tick marks, measured outwards from the left axis."""
    dark = dark_mask(rgb)
    column = plot_area.left_axis_column
    lengths = []
    for row in tick_rows:
        row_index = int(row)
        position = column
        while position - 1 >= 0 and dark[row_index, position - 1]:
            position -= 1
        lengths.append(column - position)
    return float(np.median(lengths)) if lengths else 0.0


# --- EasyOCR ---------------------------------------------------------------------------------

class AxisTextReader:
    """Reads tick labels with EasyOCR (English models, CPU)."""

    def __init__(self, settings=None, reader=None):
        self.settings = settings or OcrSettings()
        if reader is None:
            import easyocr  # imported here: loading it pulls in torch

            reader = easyocr.Reader(["en"], gpu=False, verbose=False)
        self.reader = reader

    def read_region(self, rgb, left, top, right, bottom, scale, allowlist=None):
        """Text boxes in one rectangle of the image, in image coordinates."""
        left, top = max(int(left), 0), max(int(top), 0)
        right, bottom = min(int(right), rgb.shape[1]), min(int(bottom), rgb.shape[0])
        if right - left < 2 or bottom - top < 2:
            return []

        # White border (the detector misses text touching the edge), then upscaling.
        padding = self.settings.padding_px
        crop = np.ascontiguousarray(rgb[top:bottom, left:right])
        padded = cv2.copyMakeBorder(crop, padding, padding, padding, padding, cv2.BORDER_CONSTANT,
                                    value=(255, 255, 255))
        enlarged = cv2.resize(padded, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        results = self.reader.readtext(
            enlarged, allowlist=allowlist, decoder=self.settings.decoder,
            text_threshold=self.settings.text_threshold, low_text=self.settings.low_text,
            link_threshold=self.settings.link_threshold,
        )

        boxes = []
        for corners, text, confidence in results:
            points = tuple((float(x) / scale - padding + left, float(y) / scale - padding + top)
                           for x, y in corners)
            xs, ys = [x for x, _ in points], [y for _, y in points]
            boxes.append(TextBox(text=text, confidence=float(confidence), left=min(xs), top=min(ys),
                                 right=max(xs), bottom=max(ys), corners=points))
        return boxes

    def recognize_box(self, rgb, left, top, right, bottom, scale, allowlist=None):
        """Text and confidence in one box, read by the recognizer alone (no detection)."""
        left, top = max(int(left), 0), max(int(top), 0)
        right, bottom = min(int(np.ceil(right)), rgb.shape[1]), min(int(np.ceil(bottom)), rgb.shape[0])
        if right - left < 2 or bottom - top < 2:
            return "", 0.0
        padding = self.settings.padding_px
        gray = cv2.cvtColor(np.ascontiguousarray(rgb[top:bottom, left:right]), cv2.COLOR_RGB2GRAY)
        padded = cv2.copyMakeBorder(gray, padding, padding, padding, padding, cv2.BORDER_CONSTANT, value=255)
        enlarged = cv2.resize(padded, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        height, width = enlarged.shape
        results = self.reader.recognize(enlarged, horizontal_list=[[0, width, 0, height]], free_list=[],
                                        allowlist=allowlist, decoder=self.settings.decoder)
        if not results:
            return "", 0.0
        _, text, confidence = results[0]
        return text, float(confidence)

    def read_y_tick_labels(self, rgb, plot_area, tick_rows):
        """TickReadings for the y tick marks, from the strip left of them."""
        if not tick_rows:
            return []
        length = tick_length(rgb, plot_area, tick_rows)
        margin = max(4.0, 1.7 * length)   # about 6 points: half the height of the largest label
        boxes = self.read_region(rgb, 0, plot_area.top - margin, plot_area.left_axis_column - length - 1,
                                 plot_area.bottom + margin, self.settings.y_scale, allowlist=Y_TICK_ALLOWLIST)
        readings = assign_y_tick_labels(boxes, tick_rows)

        # Ticks the detector found no label for: recognize a box shaped like the labels found.
        found = [box for box in boxes if any(reading.text == box.text and abs(box.center_y - reading.pixel)
                                                 <= CENTER_MATCH_SHARE * box.height for reading in readings)]
        if found and any(not reading.text for reading in readings):
            right = float(np.median([box.right for box in found]))
            left = min(box.left for box in found)
            half_height = 0.6 * float(np.median([box.height for box in found]))
            boxes = list(boxes)
            for reading in readings:
                if reading.text:
                    continue
                text, confidence = self.recognize_box(rgb, left, reading.pixel - half_height, right,
                                                      reading.pixel + half_height, self.settings.y_scale,
                                                      allowlist=Y_TICK_ALLOWLIST)
                if text.strip():
                    boxes.append(TextBox(text=text, confidence=confidence, left=left,
                                         top=reading.pixel - half_height, right=right,
                                         bottom=reading.pixel + half_height,
                                         corners=((left, reading.pixel - half_height), (right, reading.pixel - half_height),
                                                  (right, reading.pixel + half_height), (left, reading.pixel + half_height))))
            readings = assign_y_tick_labels(boxes, tick_rows)
        return readings

    def reread_y_tick_labels(self, rgb, plot_area, tick_rows):
        """Per tick row, the label read again on its own: one (text, confidence) per zoom.

        For a calibration in doubt (calibration.scale_conflict: a digit may have been dropped).
        Each label is read from a band around its tick across the whole label strip, enlarged
        by each of REREAD_ZOOMS more than the strip, so that a box the detector cut short or
        read too small is read again in full; of the boxes beside the tick, the one nearest
        the axis is the label ("", 0.0 if there is none).
        """
        if not tick_rows:
            return []
        length = tick_length(rgb, plot_area, tick_rows)
        margin = max(4.0, 1.7 * length)   # about half the height of the largest label, as above
        right = plot_area.left_axis_column - length - 1
        rereads = []
        for row in tick_rows:
            candidates = []
            for zoom in REREAD_ZOOMS:
                boxes = self.read_region(rgb, 0, row - margin, right, row + margin,
                                         self.settings.y_scale * zoom, allowlist=Y_TICK_ALLOWLIST)
                beside = [box for box in boxes
                          if box.text.strip() and abs(box.center_y - row) <= CENTER_MATCH_SHARE * box.height]
                label = max(beside, key=lambda box: box.right, default=None)
                candidates.append((label.text, label.confidence) if label else ("", 0.0))
            rereads.append(candidates)
        return rereads

    def read_plot_text(self, rgb, plot_area):
        """Words inside the plot area (legend labels), as TextBoxes in image coordinates."""
        boxes = self.read_region(rgb, int(np.ceil(plot_area.left)) + 1, int(np.ceil(plot_area.top)) + 1,
                                 int(plot_area.right), int(plot_area.bottom), self.settings.x_scale)
        return [box for box in boxes if box.confidence >= PLOT_TEXT_MIN_CONFIDENCE
                and sum(character.isalpha() for character in box.text) >= PLOT_TEXT_MIN_LETTERS]

    def read_x_labels(self, rgb, plot_area, tick_columns, y_tick_rows=()):
        """XLabels for the x tick marks, from the strip below them (turned if the labels are vertical)."""
        if not tick_columns:
            return []
        length = tick_length(rgb, plot_area, y_tick_rows) if y_tick_rows else 4.0
        strip_top = int(round(plot_area.bottom_axis_row + length + 2))
        boxes = self.read_region(rgb, 0, strip_top, rgb.shape[1], rgb.shape[0], self.settings.x_scale)
        labels = assign_x_labels(boxes, tick_columns)

        # Labels rotated by 90 degrees: read the strip turned clockwise; the more confident reading wins.
        if looks_vertical(boxes):
            turned = np.ascontiguousarray(np.rot90(rgb[strip_top:], k=-1))
            turned_boxes = self.read_region(turned, 0, 0, turned.shape[1], turned.shape[0], self.settings.x_scale)
            turned_labels = assign_x_labels(
                boxes_from_rotated_strip(turned_boxes, strip_top, rgb.shape[0] - strip_top), tick_columns)
            if sum(label.confidence for label in turned_labels) > sum(label.confidence for label in labels):
                labels = turned_labels
        return labels
