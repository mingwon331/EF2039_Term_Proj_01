"""Read line charts: the y of every series at every x position, without any ground truth.

x positions: a category axis has one tick mark per point. A position missing among them
(for example a tick hidden under a marker on the axis) is filled in from the even spacing
of the others.

For every series, a mask of its pixels: pixels close to its color, closer than to any other
series color or the background (similar hues get a tighter mask). A lighter series can have
exactly the color of the anti-aliased edges of a darker one (grays: #a5a5a5 lies between
#666666 and white), so pixels next to the line of a color it could be an edge of are left
out of its mask. In every pixel column of
a segment between two x positions, the mask has runs of rows; the middle of each run is a
candidate for the line's y in that column. The line between two points is straight, so
RANSAC fits one straight line through the run middles of each segment, away from the
markers at its ends. Runs of other marks of the same color (a legend sample) are not on
that line, and columns where the series is hidden (another line on top, a dash gap) just
have no run, so each series stays on its own line where lines cross. The y at an x position
is the mean of the two segment fits that meet there (one at the first and last point), and
the calibration turns it into a value.

A legend inside the plot covers the lines under it with a white tint and shows a short
sample stroke of every series color (with its marker) left of each label. Every word that
OCR finds inside the plot area is taken as a legend label; the label and the stroke left
of it are left out of the masks, so a sample is never taken for its series. A point hidden
under the legend on both sides is not read.

A color that gives values at fewer than half the x positions is not a series (a legend
frame or another mark of that color) and is dropped.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from chart_digitizer.cv_path.colors import color_distance, is_blend, plot_background

LINE_MASK_DISTANCE = 40.0       # pixels this close to a series color are its line ...
MASK_SHARE_OF_SEPARATION = 0.45  # ... unless another color is that close: then this share of their distance
PLOT_INSET_PX = 2               # stay this far inside the axis lines (dark series vs. black axes)
SEGMENT_MARGIN_SHARE = 0.2      # leave this share of the spacing out at both ends of a segment (markers)
MIN_SEGMENT_MARGIN_PX = 3
RANSAC_TOLERANCE_PX = 1.5
RANSAC_PAIRS = 300
MIN_INLIER_SHARE = 0.3          # a segment fit needs inliers in this share of its columns
MIN_POINT_SHARE = 0.5           # a color read at fewer x positions than this share is not a series
EVEN_SPACING_TOLERANCE = 0.25   # a gap within this share of k spacings misses k - 1 positions
LEGEND_SAMPLE_HEIGHTS = 3.2     # a legend sample stroke starts this many label heights left of its label
LEGEND_PAD_HEIGHTS = 0.6        # markers on the stroke reach this many label heights above and below


@dataclass(frozen=True)
class DetectedPoint:
    """One line vertex: its series, its x position and the y and value read there."""

    series_index: int
    point_index: int
    x: float
    y: float
    value: float


def fill_even_spacing(columns):
    """Sorted x positions with the ones missing from an even spacing filled in."""
    columns = sorted(float(column) for column in columns)
    if len(columns) < 3:
        return columns
    spacing = float(np.median(np.diff(columns)))
    filled = [columns[0]]
    for left, right in zip(columns, columns[1:]):
        steps = int(round((right - left) / spacing))
        if steps >= 2 and abs((right - left) - steps * spacing) <= EVEN_SPACING_TOLERANCE * spacing:
            filled.extend(left + (right - left) * step / steps for step in range(1, steps))
        filled.append(right)
    return filled


def legend_exclusions(label_boxes):
    """Rectangles (left, top, right, bottom) to leave out of the line masks: each legend
    label and the sample stroke left of it."""
    return [(box.left - LEGEND_SAMPLE_HEIGHTS * box.height, box.top - LEGEND_PAD_HEIGHTS * box.height,
             box.right + LEGEND_PAD_HEIGHTS * box.height, box.bottom + LEGEND_PAD_HEIGHTS * box.height)
            for box in label_boxes]


def series_mask(region, color, other_colors, background):
    """Pixels of the region that belong to the line of this color."""
    separations = [color_distance(color, other) for other in list(other_colors) + [background]]
    limit = min([LINE_MASK_DISTANCE] + [MASK_SHARE_OF_SEPARATION * separation for separation in separations])
    return np.linalg.norm(region.astype(float) - np.asarray(color, dtype=float), axis=2) <= limit


def run_middles(column_mask):
    """Middles (continuous rows) of the runs of True in one column of a mask."""
    padded = np.concatenate([[0], column_mask.astype(np.int8), [0]])
    edges = np.flatnonzero(np.diff(padded))
    starts, ends = edges[0::2], edges[1::2]
    return (starts + ends) / 2.0


def fit_segment(xs, ys, column_count, rng):
    """(intercept, slope) of the straight line through most points, or None."""
    xs, ys = np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)
    needed = max(3, MIN_INLIER_SHARE * column_count)
    if len(xs) < needed:
        return None
    best_inliers, best_error = None, None
    pair_count = len(xs) * (len(xs) - 1) // 2
    if pair_count <= RANSAC_PAIRS:
        pairs = [(first, second) for first in range(len(xs)) for second in range(first + 1, len(xs))]
    else:
        pairs = [tuple(rng.choice(len(xs), size=2, replace=False)) for _ in range(RANSAC_PAIRS)]
    for first, second in pairs:
        if xs[first] == xs[second]:
            continue
        slope = (ys[second] - ys[first]) / (xs[second] - xs[first])
        residuals = np.abs(ys - (ys[first] + slope * (xs - xs[first])))
        inliers = residuals <= RANSAC_TOLERANCE_PX
        error = float(residuals[inliers].sum())
        if best_inliers is None or (inliers.sum(), -error) > (best_inliers.sum(), -best_error):
            best_inliers, best_error = inliers, error
    if best_inliers is None or best_inliers.sum() < needed or np.ptp(xs[best_inliers]) == 0:
        return None
    slope, intercept = np.polyfit(xs[best_inliers], ys[best_inliers], 1)
    return float(intercept), float(slope)


def trace_series(mask, left, top, x_positions, rng):
    """y (image rows) of one series at every x position (None where it cannot be read).

    mask covers the image from column `left` and row `top` on.
    """
    spacing = float(np.median(np.diff(x_positions))) if len(x_positions) > 1 else float(mask.shape[1])
    margin = max(MIN_SEGMENT_MARGIN_PX, SEGMENT_MARGIN_SHARE * spacing)

    # One straight-line fit per segment between neighbouring x positions.
    fits = []
    for start, end in zip(x_positions, x_positions[1:]):
        first_column = max(int(np.ceil(start + margin - 0.5 - left)), 0)
        last_column = min(int(np.floor(end - margin - 0.5 - left)), mask.shape[1] - 1)
        xs, ys = [], []
        for column in range(first_column, last_column + 1):
            for middle in run_middles(mask[:, column]):
                xs.append(column + left + 0.5)
                ys.append(middle + top)
        fits.append(fit_segment(xs, ys, last_column - first_column + 1, rng))

    # The y at each x position: the mean of the fits that meet there.
    rows = []
    for index, x in enumerate(x_positions):
        meeting = [fits[segment] for segment in (index - 1, index) if 0 <= segment < len(fits) and fits[segment]]
        rows.append(float(np.mean([intercept + slope * x for intercept, slope in meeting])) if meeting else None)
    return rows


def detect_line_points(rgb, plot_area, calibration, mark_colors, x_positions, exclusions=()):
    """(series colors kept, DetectedPoints) of a line chart; series indices refer to the kept colors.

    exclusions are rectangles (left, top, right, bottom) in image coordinates left out of the masks.
    """
    rgb = np.asarray(rgb)
    top = int(np.ceil(plot_area.top)) + PLOT_INSET_PX
    bottom = int(plot_area.bottom) - PLOT_INSET_PX
    left = int(np.ceil(plot_area.left)) + PLOT_INSET_PX
    right = int(plot_area.right) - PLOT_INSET_PX
    region = rgb[max(top, 0):max(bottom, 0), max(left, 0):max(right, 0)]
    if region.size == 0 or not x_positions:
        return [], []
    background = plot_background(rgb, plot_area)
    rng = np.random.default_rng(0)
    excluded = np.zeros(region.shape[:2], dtype=bool)
    for box_left, box_top, box_right, box_bottom in exclusions:
        excluded[max(int(np.floor(box_top)) - top, 0):max(int(np.ceil(box_bottom)) - top, 0),
                 max(int(np.floor(box_left)) - left, 0):max(int(np.ceil(box_right)) - left, 0)] = True

    masks = [series_mask(region, mark_color.rgb, [other.rgb for other in mark_colors if other is not mark_color],
                         background) & ~excluded for mark_color in mark_colors]

    kept, points = [], []
    for index, mark_color in enumerate(mark_colors):
        # Not the edges of a line whose anti-aliasing has this color.
        mask = masks[index].copy()
        for other_index, other in enumerate(mark_colors):
            if other_index != index and is_blend(mark_color.rgb, other.rgb, background):
                mask &= ~cv2.dilate(masks[other_index].astype(np.uint8), np.ones((3, 3), dtype=np.uint8)).astype(bool)
        rows = trace_series(mask, left, top, list(x_positions), rng)
        if sum(row is not None for row in rows) < MIN_POINT_SHARE * len(x_positions):
            continue
        series_index = len(kept)
        kept.append(mark_color)
        points.extend(DetectedPoint(series_index=series_index, point_index=index, x=float(x), y=row,
                                    value=float(calibration.value_at(row)))
                      for index, (x, row) in enumerate(zip(x_positions, rows)) if row is not None)
    return kept, points
