"""Read a bar or line chart image with the classical CV path, without any ground truth.

Steps:
1. plot area from the axis lines; without axis lines, from the positions of the y tick
   labels (a right-aligned column of numbers that fit one line);
2. y tick marks and their labels (EasyOCR), then the calibration (least squares + RANSAC);
   when the winning line rests on a dropped digit (calibration.scale_conflict), the
   conflicting labels are read again on their own before the calibration is accepted;
3. x tick marks and their labels;
4. mark colors (K-means), one per series;
5. bars: the bars standing on the baseline, each in its series (color) and category
   (nearest x tick); lines: the y of every series at every x position (see lines.py);
6. the table: one row per category, one column per series.

A chart of unknown type (read_chart) is read as a bar chart if at least two bars stand on
its baseline (a single one can be a line touching it), else as a line chart.

Bar series are named "Series 1", "Series 2", ... in their left-to-right order inside the
categories, which is the legend order of grouped bar charts; line series in the order of
their pixel counts. Categories are named by their x labels; a category whose label could
not be read is "Category <n>".
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from PIL import Image

from chart_digitizer.cv_path.axis_text import Y_TICK_ALLOWLIST, assign_y_tick_labels
from chart_digitizer.cv_path.bars import detect_bars
from chart_digitizer.cv_path.calibration import fit_calibration, resolve_scale_conflict, scale_conflict
from chart_digitizer.cv_path.colors import find_line_colors, find_mark_colors
from chart_digitizer.cv_path.lines import detect_line_points, fill_even_spacing, legend_exclusions
from chart_digitizer.cv_path.plot_area import PlotArea, find_plot_area, find_x_tick_marks, find_y_tick_marks

FALLBACK_SCALE = 2.0      # upscaling of the whole image when looking for tick labels without axes
FALLBACK_ALIGN_PX = 4.0   # labels of one y axis end within this many pixels of each other
FALLBACK_MIN_LABELS = 3
MIN_BARS = 2                # a bar chart has several bars; one run on the baseline can be a line touching it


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
    points: list = field(default_factory=list)         # DetectedPoints of line charts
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
            "points": [{"series": point.series_index, "point": point.point_index, "x": point.x, "y": point.y,
                        "value": point.value} for point in self.points],
            "series_names": list(self.series_names),
            "categories": list(self.categories),
            "category_centers": list(self.category_centers),
            "values": {name: list(values) for name, values in self.values.items()},
            "notes": list(self.notes),
            "seconds": self.seconds,
        }


# PIL modes with more than 8 bits per pixel: 32-bit integers (16-bit PNGs open as "I" or
# "I;16"), 16-bit integers in either byte order, and 32-bit floats.
HIGH_DEPTH_MODES = ("I", "I;16", "I;16L", "I;16B", "I;16N", "F")


def load_rgb(image):
    """An RGB uint8 array from a path, a PIL image or an array; transparent parts become white.

    16-bit and float images keep their gray levels (rescaled to 0-255 instead of clipped,
    which made a 16-bit chart all white), and one-channel arrays become gray RGB.
    """
    if isinstance(image, (str, Path)):
        with Image.open(image) as opened:
            return np.asarray(opaque_rgb(eight_bit_image(opened)))
    if isinstance(image, Image.Image):
        return np.asarray(opaque_rgb(eight_bit_image(image)))
    array = eight_bit_levels(np.asarray(image))
    if array.ndim == 3 and array.shape[2] == 1:     # one channel: (height, width, 1)
        array = array[..., 0]
    if array.ndim == 3 and array.shape[2] == 4:
        return np.asarray(opaque_rgb(Image.fromarray(array, "RGBA")))
    return array[..., :3] if array.ndim == 3 else np.stack([array] * 3, axis=-1)


def eight_bit_levels(array):
    """An array's levels on the 0-255 scale as uint8.

    Floats are fractions of white when none exceeds 1, else levels already on 0-255;
    16-bit integers (or any integers above 255) are divided by 257, so 65535 becomes 255.
    """
    if array.dtype == np.uint8:
        return array
    if array.dtype == np.bool_:
        return array.astype(np.uint8) * 255
    if np.issubdtype(array.dtype, np.floating):
        array = np.nan_to_num(array.astype(np.float64))
        scale = 255.0 if array.size and array.max() <= 1.0 else 1.0
    else:
        sixteen_bit = array.dtype.itemsize == 2 or (array.size and array.max() > 255)
        scale = 1 / 257 if sixteen_bit else 1.0
    return np.clip(np.rint(array * scale), 0, 255).astype(np.uint8)


def eight_bit_image(image):
    """A PIL image with 8-bit levels: a 16-bit, 32-bit or float gray image becomes mode L."""
    if image.mode in HIGH_DEPTH_MODES:
        return Image.fromarray(eight_bit_levels(np.asarray(image)))
    return image


def opaque_rgb(image):
    """A PIL image in RGB; one with transparency (a chart saved with a transparent background) on white."""
    if image.mode in ("RGBA", "LA", "PA", "RGBa", "La") or "transparency" in image.info:
        rgba = image.convert("RGBA")
        return Image.alpha_composite(Image.new("RGBA", rgba.size, (255, 255, 255, 255)), rgba).convert("RGB")
    return image.convert("RGB")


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

def read_axes(rgb, text_reader, reading):
    """Steps 1-2: plot area, tick marks, y tick labels and the calibration, into the reading.

    Returns the y tick rows, or None if there is no calibration (the reading says why).
    """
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
            return None
        reading.plot_area = plot_area
        reading.notes.append("no axis lines: plot area from the tick-label positions")
        y_tick_rows = [tick.pixel for tick in reading.y_ticks]

    # 2. Calibration from the tick labels; a scale resting on a dropped digit is checked again.
    reading.calibration = fit_calibration(reading.y_ticks)
    if reading.calibration is None:
        reading.notes.append("fewer than 2 tick labels agree on one line: no calibration")
        return None
    if plot_area.left_axis_column >= 0:
        reading.y_ticks, reading.calibration, note = recheck_scale(rgb, text_reader, plot_area, reading.y_ticks,
                                                                   reading.calibration)
        if note:
            reading.notes.append(note)
    return y_tick_rows


def recheck_scale(rgb, text_reader, plot_area, ticks, calibration):
    """Step 2b: (ticks, calibration, note) after reading again the labels of a scale conflict.

    One label that lost a digit ("90" read as "9") can let the others' decimal-point
    alternatives (110, 100, 80 taken as 11.0, 10.0, 8.0) win with a scale ten times too
    small. The labels off the line of the literal readings are read again; a new reading
    is kept only if it lies on that line (calibration.resolve_scale_conflict). The note
    says what changed (None: nothing).
    """
    conflicts = scale_conflict(ticks, calibration)
    if not conflicts:
        return ticks, calibration, None
    rereads = text_reader.reread_y_tick_labels(rgb, plot_area, [ticks[index].pixel for index in conflicts])
    new_ticks, new_calibration = resolve_scale_conflict(ticks, calibration, dict(zip(conflicts, rereads)))
    if new_calibration is calibration:
        return ticks, calibration, None
    changes = ", ".join(f"'{old.text}' as '{new.text}'" for old, new in zip(ticks, new_ticks) if old is not new)
    return new_ticks, new_calibration, f"y tick labels read again: {changes}"


def fill_table(reading, category_count):
    """Step 6: series names, categories (x labels) and an empty value table."""
    reading.series_names = [f"Series {index + 1}" for index in range(len(reading.mark_colors))]
    if reading.x_labels:
        reading.categories = [label.text or f"Category {index + 1}" for index, label in enumerate(reading.x_labels)]
    else:
        reading.categories = [f"Category {index + 1}" for index in range(category_count)]
    reading.values = {name: [None] * len(reading.categories) for name in reading.series_names}


def read_bar_chart(image, text_reader):
    """Read a bar chart image into a CvReading (table plus everything found on the way)."""
    start_time = time.perf_counter()
    rgb = load_rgb(image)
    reading = CvReading(chart_type="bar")
    y_tick_rows = read_axes(rgb, text_reader, reading)
    if y_tick_rows is None:
        reading.seconds = time.perf_counter() - start_time
        return reading
    plot_area = reading.plot_area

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
    fill_table(reading, len(category_centers))
    for bar in reading.bars:
        reading.values[reading.series_names[bar.series_index]][bar.category_index] = bar.value
    reading.seconds = time.perf_counter() - start_time
    return reading


def read_line_chart(image, text_reader):
    """Read a line chart image into a CvReading (table plus everything found on the way)."""
    start_time = time.perf_counter()
    rgb = load_rgb(image)
    reading = CvReading(chart_type="line")
    y_tick_rows = read_axes(rgb, text_reader, reading)
    if y_tick_rows is None:
        reading.seconds = time.perf_counter() - start_time
        return reading
    plot_area = reading.plot_area

    # 3. x positions: the x tick marks, with missing ones filled in from the even spacing.
    x_positions = fill_even_spacing(reading.x_tick_columns)
    if not x_positions:
        reading.notes.append("no x tick marks: no x positions")
        reading.seconds = time.perf_counter() - start_time
        return reading
    reading.category_centers = x_positions
    reading.x_labels = text_reader.read_x_labels(rgb, plot_area, x_positions, y_tick_rows)

    # 4-5. Line colors and the y of every series at every x position, outside the legend.
    exclusions = legend_exclusions(text_reader.read_plot_text(rgb, plot_area))
    reading.mark_colors, reading.points = detect_line_points(
        rgb, plot_area, reading.calibration, find_line_colors(rgb, plot_area), x_positions, exclusions)
    if not reading.points:
        reading.notes.append("no line found through the x positions")

    # 6. The table.
    fill_table(reading, len(x_positions))
    for point in reading.points:
        reading.values[reading.series_names[point.series_index]][point.point_index] = point.value
    reading.seconds = time.perf_counter() - start_time
    return reading


def read_chart(image, text_reader):
    """Read a chart of unknown type: as bars if at least MIN_BARS bars stand on the baseline, else as lines."""
    rgb = load_rgb(image)
    reading = read_bar_chart(rgb, text_reader)
    if len(reading.bars) >= MIN_BARS or reading.calibration is None:
        return reading
    return read_line_chart(rgb, text_reader)
