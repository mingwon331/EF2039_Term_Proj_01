"""Find the plot area (the axes rectangle) and the tick marks on its left and bottom axes.

The axis lines are found with projection profiles of dark pixels:

- the bottom axis is the lowest row that is dark (almost) as often as the darkest row,
  which is the axis itself (or the top frame line, which is as long);
- the left axis is the leftmost column that is dark (almost) as often as the darkest column.

A filled mark can be as dark as an axis line, but bars stand apart from each other (so no
mark row is dark all the way across), and a tall dark bar is always to the right of the
left axis. Each axis line is then followed until real background starts, so a marker drawn
over it does not cut it short. Tick marks are the short dark runs that leave the axis lines
outwards.

Coordinates are continuous image coordinates: the origin is the top-left corner of the
image, and pixel row r covers [r, r + 1), so its center is at r + 0.5.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DARK_LUMINANCE = 110     # axis lines are black; even their anti-aliased cores stay below ~60
LONG_RUN_SHARE = 0.9     # an axis row/column has at least this share of the darkest one's dark pixels
MIN_AXIS_SHARE = 0.25    # ... and at least this share of the image width (or height)
BACKGROUND_LUMINANCE = 225   # white and the light gray axes face are at least this bright
BACKGROUND_MAX_CHROMA = 25   # ... and nearly gray (a yellow mark is bright but colorful)
BACKGROUND_RUN_PX = 3        # this many background pixels in a row end an axis line
TICK_SEARCH_PX = 12      # how far outside an axis line tick marks are looked for
MIN_TICK_LENGTH_PX = 2   # a tick mark is a dark run of at least this many pixels


@dataclass(frozen=True)
class PlotArea:
    """The axes rectangle in continuous image coordinates, and how it was found."""

    left: float
    top: float
    right: float
    bottom: float
    method: str                 # "axis lines" or "tick labels"
    left_axis_column: int       # pixel column of the left axis line (-1 if not found)
    bottom_axis_row: int        # pixel row of the bottom axis line (-1 if not found)

    @property
    def box(self):
        """(left, top, right, bottom)."""
        return (self.left, self.top, self.right, self.bottom)

    @property
    def width(self):
        return self.right - self.left

    @property
    def height(self):
        return self.bottom - self.top


# --- Pixel helpers ---------------------------------------------------------------------

def luminance(rgb):
    """Perceived brightness (0-255) of every pixel of an RGB image."""
    rgb = np.asarray(rgb, dtype=np.float32)
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


def dark_mask(rgb, threshold=DARK_LUMINANCE):
    """True where a pixel is dark enough to belong to an axis line, a tick mark or text."""
    return luminance(rgb) < threshold


def box_iou(box_a, box_b):
    """Intersection over union of two (left, top, right, bottom) boxes."""
    left, top = max(box_a[0], box_b[0]), max(box_a[1], box_b[1])
    right, bottom = min(box_a[2], box_b[2]), min(box_a[3], box_b[3])
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def group_consecutive(indices):
    """Split sorted integer indices into runs of consecutive values."""
    indices = np.asarray(indices, dtype=int)
    if indices.size == 0:
        return []
    breaks = np.flatnonzero(np.diff(indices) > 1) + 1
    return np.split(indices, breaks)


# --- Axis lines --------------------------------------------------------------------------

def background_like(rgb):
    """True for white or very light gray pixels (figure and axes backgrounds), not for marks."""
    rgb = np.asarray(rgb, dtype=np.int16)
    chroma = rgb.max(axis=-1) - rgb.min(axis=-1)
    return (luminance(rgb) >= BACKGROUND_LUMINANCE) & (chroma <= BACKGROUND_MAX_CHROMA)


def axis_end(line_pixels, start):
    """Index where an axis line ends, walking from start along line_pixels (RGB, in order).

    The walk stops at the first BACKGROUND_RUN_PX background pixels in a row. A marker drawn
    over the axis interrupts its dark pixels but is not background, so it does not end it.
    """
    background = background_like(line_pixels)
    run = 0
    for index in range(start, len(background)):
        run = run + 1 if background[index] else 0
        if run == BACKGROUND_RUN_PX:
            return index - BACKGROUND_RUN_PX   # last pixel of the axis line
    return len(background) - 1


def find_plot_area(rgb):
    """Find the axes rectangle from its left and bottom axis lines; None if they are not found."""
    rgb = np.asarray(rgb)
    dark = dark_mask(rgb)
    image_height, image_width = dark.shape

    # Rows and columns that are dark almost all the way: the axis lines (and a top/right
    # frame, if drawn). Counting dark pixels, rather than measuring one unbroken run,
    # tolerates a line marker drawn over an axis.
    row_counts, column_counts = dark.sum(axis=1), dark.sum(axis=0)
    long_rows = np.flatnonzero((row_counts >= LONG_RUN_SHARE * row_counts.max())
                               & (row_counts >= MIN_AXIS_SHARE * image_width))
    long_columns = np.flatnonzero((column_counts >= LONG_RUN_SHARE * column_counts.max())
                                  & (column_counts >= MIN_AXIS_SHARE * image_height))
    if long_rows.size == 0 or long_columns.size == 0:
        return None
    bottom_row = int(long_rows.max())
    left_column = int(long_columns.min())

    # The bottom axis runs from the left axis to the right end of the plot area; the left
    # axis runs up from the bottom axis to the top of the plot area.
    right_end = axis_end(rgb[bottom_row], left_column)
    top_end = image_height - 1 - axis_end(rgb[::-1, left_column], image_height - 1 - bottom_row)

    # Without axis lines, the darkest row and column can belong to dark bars; their lines
    # end at the bar's own edge, far short of a plot area.
    if right_end - left_column < MIN_AXIS_SHARE * image_width or bottom_row - top_end < MIN_AXIS_SHARE * image_height:
        return None
    return PlotArea(
        left=left_column + 0.5,
        top=top_end + 0.5,
        right=right_end + 0.5,
        bottom=bottom_row + 0.5,
        method="axis lines",
        left_axis_column=left_column,
        bottom_axis_row=bottom_row,
    )


# --- Tick marks --------------------------------------------------------------------------

def outer_edge(dark_line_share, start, step):
    """Walk from an axis line's center outwards while the line is still mostly dark."""
    position = start
    while 0 <= position + step < len(dark_line_share) and dark_line_share[position + step] > 0.5:
        position += step
    return position


def tick_centers(dark, darkness, search_range):
    """Centers (continuous coordinates) of the tick marks in a window outside an axis line.

    `dark` and `darkness` are oriented so that each row of the window is one position along
    the axis and its columns lead away from the axis line, starting right next to it.
    """
    # A tick touches the axis line and is at least MIN_TICK_LENGTH_PX long.
    touching = dark[:, :MIN_TICK_LENGTH_PX].all(axis=1)
    candidates = np.flatnonzero(touching)
    candidates = candidates[(candidates >= search_range[0]) & (candidates <= search_range[1])]

    centers = []
    for group in group_consecutive(candidates):
        # Darkness-weighted center over the tick's rows plus one anti-aliased row on each side.
        rows = np.arange(max(group[0] - 1, 0), min(group[-1] + 2, dark.shape[0]))
        weights = darkness[rows, :MIN_TICK_LENGTH_PX].mean(axis=1)
        centers.append(float(np.sum((rows + 0.5) * weights) / np.sum(weights)))
    return centers


def find_y_tick_marks(rgb, plot_area, search_px=TICK_SEARCH_PX):
    """Rows (continuous) of the tick marks left of the left axis, top to bottom."""
    dark = dark_mask(rgb)
    darkness = 255.0 - luminance(rgb)
    top_row, bottom_row = int(plot_area.top), plot_area.bottom_axis_row

    # The axis line can be two or three pixels wide; ticks start left of its outer edge.
    line_share = dark[top_row:bottom_row + 1].mean(axis=0)
    outer_column = outer_edge(line_share, plot_area.left_axis_column, -1)
    window_columns = np.arange(outer_column - 1, max(outer_column - 1 - search_px, -1), -1)
    if window_columns.size < MIN_TICK_LENGTH_PX:
        return []
    return tick_centers(dark[:, window_columns], darkness[:, window_columns],
                        (top_row - 2, bottom_row + 2))


def find_x_tick_marks(rgb, plot_area, search_px=TICK_SEARCH_PX):
    """Columns (continuous) of the tick marks below the bottom axis, left to right."""
    dark = dark_mask(rgb)
    darkness = 255.0 - luminance(rgb)
    left_column, right_column = plot_area.left_axis_column, int(plot_area.right)

    # As for the y axis: start below the outer edge of the bottom axis line.
    line_share = dark[:, left_column:right_column + 1].mean(axis=1)
    outer_row = outer_edge(line_share, plot_area.bottom_axis_row, 1)
    window_rows = np.arange(outer_row + 1, min(outer_row + 1 + search_px, dark.shape[0]))
    if window_rows.size < MIN_TICK_LENGTH_PX:
        return []
    return tick_centers(dark[window_rows].T, darkness[window_rows].T,
                        (left_column - 2, right_column + 2))
