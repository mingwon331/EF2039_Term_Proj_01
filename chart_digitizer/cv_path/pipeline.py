"""Read a bar chart image with the classical CV path, without any ground truth.

Steps:
1. plot area from the axis lines; without axis lines, from the positions of the y tick
   labels (a right-aligned column of numbers that fit one line);
2. y tick marks and their labels (EasyOCR), then the calibration (least squares + RANSAC);
3. x tick marks and their labels;
4. mark colors (K-means), one per series;
5. bars standing on the baseline, each in its series (color) and category (nearest x tick);
6. the table: one row per category, one column per series.

Series are named "Series 1", "Series 2", ... in their left-to-right order inside the
categories, which is the legend order of grouped bar charts. Categories are named by
their x labels; a category whose label could not be read is "Category <n>".
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from PIL import Image

from chart_digitizer.cv_path.axis_text import Y_TICK_ALLOWLIST, assign_y_tick_labels
from chart_digitizer.cv_path.bars import detect_bars
from chart_digitizer.cv_path.calibration import fit_calibration
from chart_digitizer.cv_path.colors import find_mark_colors
from chart_digitizer.cv_path.plot_area import PlotArea, find_plot_area, find_x_tick_marks, find_y_tick_marks

FALLBACK_SCALE = 2.0      # upscaling of the whole image when looking for tick labels without axes
FALLBACK_ALIGN_PX = 4.0   # labels of one y axis end within this many pixels of each other
FALLBACK_MIN_LABELS = 3


@dataclass
class CvReading:
    """Everything the CV path found in one chart, and the table it read."""

    chart_type: str
    plot_area: PlotArea | None = None
    y_ticks: list = field(default_factory=list)        # TickReadings, top to bottom
    calibration: object = None                         # AxisCalibration or None
    x_tick_columns: list = field(default_factory=list)
    category_centers: list = field(default_factory=list)   # column of every category, left to right
    x_labels: list = field(default_factory=list)       # XLabels, one per x tick mark
    mark_colors: list = field(default_factory=list)    # series colors, in series order
    bars: list = field(default_factory=list)           # DetectedBars (series index in series order)
    series_names: list = field(default_factory=list)
    categories: list = field(default_factory=list)     # category labels, left to right
    values: dict = field(default_factory=dict)         # series name -> value (or None) per category
    notes: list = field(default_factory=list)          # why something is missing
    seconds: float = 0.0

    def table_rows(self):
        """The table as rows of (series, x label, value)."""
        return [{"series": series_name, "x_label": category, "value": self.values[series_name][index]}
                for series_name in self.series_names for index, category in enumerate(self.categories)]

    def value_range(self):
        """(bottom value, top value) of the plot area by the calibration, or None."""
        if self.calibration is None or self.plot_area is None:
            return None
        return (self.calibration.value_at(self.plot_area.bottom), self.calibration.value_at(self.plot_area.top))

    def to_dict(self):
        """A JSON-ready summary: the table and what it was based on."""
        calibration = self.calibration
        return {
            "chart_type": self.chart_type,
            "plot_area": None if self.plot_area is None else {"box": list(self.plot_area.box),
                                                              "method": self.plot_area.method},
            "y_ticks": [{"pixel": tick.pixel, "text": tick.text, "value": tick.value,
                         "alternatives": list(tick.alternatives), "confidence": tick.confidence}
                        for tick in self.y_ticks],
            "calibration": None if calibration is None else {
                "slope": calibration.slope, "intercept": calibration.intercept, "r_squared": calibration.r_squared,
                "ticks_used": [{"pixel": tick.pixel, "value": tick.value, "confidence": tick.confidence}
                               for tick in calibration.ticks_used],
            },
            "value_range": self.value_range(),
            "x_labels": [{"pixel": label.pixel, "text": label.text, "confidence": label.confidence}
                         for label in self.x_labels],
            "mark_colors": [list(color.rgb) for color in self.mark_colors],
            "bars": [{"series": bar.series_index, "category": bar.category_index, "left": bar.left,
                      "right": bar.right, "top": bar.top, "bottom": bar.bottom, "value": bar.value}
                     for bar in self.bars],
            "series_names": list(self.series_names),
            "categories": list(self.categories),
            "category_centers": list(self.category_centers),
            "values": {name: list(values) for name, values in self.values.items()},
            "notes": list(self.notes),
            "seconds": self.seconds,
        }


def load_rgb(image):
    """An RGB uint8 array from a path, a PIL image or an array."""
    if isinstance(image, (str, Path)):
        with Image.open(image) as opened:
            return np.asarray(opened.convert("RGB"))
    if isinstance(image, Image.Image):
        return np.asarray(image.convert("RGB"))
    array = np.asarray(image)
    return array[..., :3] if array.ndim == 3 else np.stack([array] * 3, axis=-1)


# --- Fallback: plot area from the tick labels -------------------------------------------

def plot_area_from_tick_labels(rgb, text_reader):
    """Plot area and y tick readings from a right-aligned column of number labels, or (None, [])."""
    boxes = text_reader.read_region(rgb, 0, 0, rgb.shape[1], rgb.shape[0], FALLBACK_SCALE,
                                    allowlist=Y_TICK_ALLOWLIST)
    boxes = sorted((box for box in boxes if any(character.isdigit() for character in box.text)),
                   key=lambda box: box.right)

    # Columns of boxes whose right ends line up; the one most labels agree on wins.
    best = None
    for anchor in boxes:
        column = [box for box in boxes if abs(box.right - anchor.right) <= FALLBACK_ALIGN_PX]
        if len(column) < FALLBACK_MIN_LABELS:
            continue
        readings = assign_y_tick_labels(column, [box.center_y for box in column])
        calibration = fit_calibration(readings)
        if calibration is not None and (best is None or len(calibration.ticks_used) > len(best[1].ticks_used)):
            best = (column, calibration, readings)
    if best is None or len(best[1].ticks_used) < FALLBACK_MIN_LABELS:
        return None, []

    # The plot starts right of the labels and spans the rows of the ticks that agree.
    column, calibration, readings = best
    label_height = float(np.median([box.height for box in column]))
    left = max(box.right for box in column) + 0.5 * label_height
    used_rows = [tick.pixel for tick in calibration.ticks_used]
    plot_area = PlotArea(left=left, top=min(used_rows), right=rgb.shape[1] - 1.0, bottom=max(used_rows),
                         method="tick labels", left_axis_column=int(left), bottom_axis_row=int(round(max(used_rows))))
    return plot_area, sorted(readings, key=lambda tick: tick.pixel)


# --- Series and categories --------------------------------------------------------------

def order_series(bars, mark_colors, category_centers):
    """Keep the colors that have bars and order them left to right inside the categories.

    Returns the bars with renumbered series and the colors in the new order.
    """
    offsets = {}
    for bar in bars:
        offsets.setdefault(bar.series_index, []).append(bar.center_x - category_centers[bar.category_index])
    order = sorted(offsets, key=lambda series_index: float(np.mean(offsets[series_index])))
    new_index = {old: new for new, old in enumerate(order)}
    return ([replace(bar, series_index=new_index[bar.series_index]) for bar in bars],
            [mark_colors[old] for old in order])


def category_centers_of(bars, tick_columns):
    """Center column of every category: its tick mark, or the middle of its bars."""
    if len(tick_columns):
        return [float(column) for column in tick_columns]
    centers = {}
    for bar in bars:
        centers.setdefault(bar.category_index, []).extend([bar.left, bar.right])
    return [float(np.mean(centers[index])) for index in sorted(centers)]


# --- The whole reading ------------------------------------------------------------------

def read_bar_chart(image, text_reader):
    """Read a bar chart image into a CvReading (table plus everything found on the way)."""
    start_time = time.perf_counter()
    rgb = load_rgb(image)
    reading = CvReading(chart_type="bar")

    # 1. Plot area: axis lines, else tick-label positions.
    plot_area = find_plot_area(rgb)
    if plot_area is not None:
        reading.plot_area = plot_area
        y_tick_rows = find_y_tick_marks(rgb, plot_area)
        reading.y_ticks = text_reader.read_y_tick_labels(rgb, plot_area, y_tick_rows)
        reading.x_tick_columns = find_x_tick_marks(rgb, plot_area)
    else:
        plot_area, reading.y_ticks = plot_area_from_tick_labels(rgb, text_reader)
        if plot_area is None:
            reading.notes.append("no axis lines and no column of tick labels found")
            reading.seconds = time.perf_counter() - start_time
            return reading
        reading.plot_area = plot_area
        reading.notes.append("no axis lines: plot area from the tick-label positions")
        y_tick_rows = [tick.pixel for tick in reading.y_ticks]

    # 2. Calibration from the tick labels.
    reading.calibration = fit_calibration(reading.y_ticks)
    if reading.calibration is None:
        reading.notes.append("fewer than 2 tick labels agree on one line: no calibration")
        reading.seconds = time.perf_counter() - start_time
        return reading

    # 3-5. x labels, mark colors and bars.
    if reading.x_tick_columns:
        reading.x_labels = text_reader.read_x_labels(rgb, plot_area, reading.x_tick_columns, y_tick_rows)
    colors = find_mark_colors(rgb, plot_area)
    bars = detect_bars(rgb, plot_area, reading.calibration, colors, reading.x_tick_columns)
    if not bars:
        reading.notes.append("no bars standing on the baseline")
        reading.seconds = time.perf_counter() - start_time
        return reading
    category_centers = category_centers_of(bars, reading.x_tick_columns)
    reading.category_centers = category_centers
    reading.bars, reading.mark_colors = order_series(bars, colors, category_centers)

    # 6. The table.
    reading.series_names = [f"Series {index + 1}" for index in range(len(reading.mark_colors))]
    if reading.x_labels:
        reading.categories = [label.text or f"Category {index + 1}" for index, label in enumerate(reading.x_labels)]
    else:
        reading.categories = [f"Category {index + 1}" for index in range(len(category_centers))]
    reading.values = {name: [None] * len(reading.categories) for name in reading.series_names}
    for bar in reading.bars:
        reading.values[reading.series_names[bar.series_index]][bar.category_index] = bar.value
    reading.seconds = time.perf_counter() - start_time
    return reading
