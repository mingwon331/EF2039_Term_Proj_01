"""Find the bars of a bar chart and read their values.

For every mark color, the pixels of that color inside the plot area form connected
components. A bar is a component that stands on the baseline (the zero line, or the
bottom axis), is at least MIN_BAR_WIDTH_PX wide and nearly rectangular; legend patches and
the pale bar parts behind a semi-transparent legend do not stand on the baseline.

The top edge of a bar is read in some of its central columns. From the bar's solid part,
each column climbs up through fill color and through "tinted" fill: the bar seen through
a light semi-transparent legend box, a lighter color on the line from the fill color to
white. Interruptions of up to MAX_EDGE_ROWS rows (the legend frame, legend text) are
crossed. The bar top is then halfway between the topmost fill row and the top of the
non-background rows right above it: a drawn edge line is centered on the true bar top, so
the halfway point is the bar top with or without an edge line. Columns blocked by legend
text stop early, so a low percentile of the column results (the higher tops) is used.
The calibration turns that row into a value.

Each bar belongs to the x tick mark nearest its center (its category). Without tick marks,
bars that touch each other form one category.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import cv2
import numpy as np

from chart_digitizer.cv_path.colors import plot_background

COLOR_TOLERANCE = 30          # max RGB distance from the mark color for a pixel to be fill
MIN_BAR_WIDTH_PX = 2
MIN_FILL_SHARE = 0.85         # a bar fills at least this share of its bounding box
BASELINE_TOLERANCE_PX = 3.0   # a bar's bottom is at most this far from the baseline
MAX_EDGE_ROWS = 3             # an edge line above the fill is at most this many rows thick
BACKGROUND_SHARE = 0.25       # a pixel is background if it is this close to it, relative to the fill
GROUP_GAP_PX = 2              # without tick marks, bars at most this far apart share a category
TINT_SHARE_RANGE = (0.08, 0.7)  # tinted fill: this share of the fill color, the rest white
TINT_MAX_RESIDUAL = 6.0       # ... within this RGB distance of that mix
TINT_BACKGROUND_DISTANCE = 12.0  # pixels this close to the background are background, not tint
SAMPLE_COLUMNS = 9            # central columns in which the bar top is read
TOP_PERCENTILE = 20           # percentile of the column tops used (low = higher tops)
WHITE = np.array([255.0, 255.0, 255.0])


@dataclass(frozen=True)
class DetectedBar:
    """One bar: its series (mark color), category, pixel box and value."""

    series_index: int       # index into the mark colors
    category_index: int     # index into the categories, left to right
    left: int               # first pixel column
    right: int              # last pixel column + 1
    top: float              # top edge (continuous image row)
    bottom: float           # baseline (continuous image row)
    value: float
    area: int               # fill pixels

    @property
    def center_x(self):
        return (self.left + self.right) / 2


def baseline_row(plot_area, calibration):
    """Row the bars stand on: the zero line if it is inside the plot area, else the bottom axis."""
    if calibration is not None:
        zero_row = calibration.pixel_of(0.0)
        if plot_area.top < zero_row < plot_area.bottom - 1:
            return float(zero_row)
    return float(plot_area.bottom)


def is_fill_or_tint(pixel, fill_color, background):
    """True if a pixel shows the fill color, or the fill color seen through a light translucent box.

    A pixel that looks like the background is never tinted fill (a light gray background can
    lie on the line from white to a fill color).
    """
    pixel = np.asarray(pixel, dtype=float)
    if np.linalg.norm(pixel - fill_color) <= COLOR_TOLERANCE:
        return True
    if np.linalg.norm(pixel - background) <= TINT_BACKGROUND_DISTANCE:
        return False
    toward_fill = fill_color - WHITE
    length_squared = float(toward_fill @ toward_fill)
    if length_squared == 0:
        return False
    share = float((pixel - WHITE) @ toward_fill) / length_squared
    residual = np.linalg.norm(pixel - (WHITE + share * toward_fill))
    return TINT_SHARE_RANGE[0] <= share <= TINT_SHARE_RANGE[1] and residual <= TINT_MAX_RESIDUAL


def column_top(rgb, column, fill_row, fill_color, background, plot_top):
    """Bar top (continuous row) in one column, climbing from its first solid fill row."""
    background_limit = BACKGROUND_SHARE * np.linalg.norm(fill_color - background)

    # Climb through fill and tinted fill, crossing short interruptions.
    top_fill, interruption, row = fill_row, 0, fill_row - 1
    while row >= plot_top:
        if is_fill_or_tint(rgb[row, column], fill_color, background):
            top_fill, interruption = row, 0
        else:
            interruption += 1
            if interruption > MAX_EDGE_ROWS:
                break
        row -= 1

    # Then over the edge line / anti-aliased rows right above the topmost fill row.
    edge_row = top_fill
    while (edge_row - 1 >= plot_top and top_fill - (edge_row - 1) <= MAX_EDGE_ROWS
           and np.linalg.norm(rgb[edge_row - 1, column] - background) > background_limit):
        edge_row -= 1
    return (edge_row + top_fill) / 2


def top_edge(rgb, fill_rows, columns, fill_color, background, plot_top):
    """Top edge of a bar (continuous row), from the first solid fill row of central columns."""
    fill_color, background = np.asarray(fill_color, dtype=float), np.asarray(background, dtype=float)
    picks = np.unique(np.linspace(0, len(columns) - 1, min(SAMPLE_COLUMNS, len(columns))).round().astype(int))
    tops = [column_top(rgb, columns[index], fill_rows[index], fill_color, background, plot_top) for index in picks]
    return float(np.percentile(tops, TOP_PERCENTILE))


def assign_categories(bars, tick_columns):
    """Set each bar's category: the nearest tick mark, or touching bars as one group."""
    if len(tick_columns):
        columns = np.asarray(tick_columns, dtype=float)
        return [replace(bar, category_index=int(np.argmin(np.abs(columns - bar.center_x)))) for bar in bars]

    ordered = sorted(bars, key=lambda bar: bar.center_x)
    assigned, category, previous_right = [], -1, None
    for bar in ordered:
        if previous_right is None or bar.left - previous_right > GROUP_GAP_PX:
            category += 1
        assigned.append(replace(bar, category_index=category))
        previous_right = bar.right if previous_right is None else max(previous_right, bar.right)
    return assigned


def keep_one_bar_per_slot(bars):
    """If a series has two bars in one category, keep the larger one."""
    best = {}
    for bar in bars:
        slot = (bar.series_index, bar.category_index)
        if slot not in best or bar.area > best[slot].area:
            best[slot] = bar
    return sorted(best.values(), key=lambda bar: (bar.category_index, bar.series_index))


def detect_bars(rgb, plot_area, calibration, mark_colors, tick_columns=()):
    """All bars in the plot area with their values; empty without a calibration or mark colors."""
    if calibration is None or not mark_colors:
        return []
    rgb = np.asarray(rgb, dtype=np.int16)

    # The plot area between the axis lines.
    top, bottom = max(int(np.ceil(plot_area.top)), 0), plot_area.bottom_axis_row
    left, right = plot_area.left_axis_column + 1, int(plot_area.right)
    region = rgb[top:bottom, left:right]
    if region.size == 0:
        return []
    baseline = baseline_row(plot_area, calibration)
    background = plot_background(rgb, plot_area)

    bars = []
    for series_index, mark_color in enumerate(mark_colors):
        mask = (np.linalg.norm(region - np.asarray(mark_color.rgb), axis=2) <= COLOR_TOLERANCE).astype(np.uint8)
        component_count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=4)
        for label in range(1, component_count):
            x, y, width, height, area = (int(value) for value in stats[label])
            if width < MIN_BAR_WIDTH_PX or area < MIN_FILL_SHARE * width * height:
                continue
            if abs(top + y + height - baseline) > BASELINE_TOLERANCE_PX:
                continue   # does not stand on the baseline: a legend patch or a pale part

            # First fill row in each of the bar's central columns.
            inner_left, inner_right = x + width // 4, x + width - width // 4
            if inner_right <= inner_left:
                inner_left, inner_right = x, x + width
            column_mask = labels[:, inner_left:inner_right] == label
            fill_rows = [top + int(np.argmax(column_mask[:, index])) for index in range(column_mask.shape[1])]
            columns = [left + column for column in range(inner_left, inner_right)]
            edge_row = top_edge(rgb, fill_rows, columns, mark_color.rgb, background, top)
            bars.append(DetectedBar(
                series_index=series_index, category_index=-1, left=left + x, right=left + x + width,
                top=edge_row, bottom=baseline, value=float(calibration.value_at(edge_row)), area=area,
            ))
    return keep_one_bar_per_slot(assign_categories(bars, tick_columns))
