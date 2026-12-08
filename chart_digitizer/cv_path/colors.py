"""Find the colors of the marks (bars, line strokes) inside the plot area with K-means.

Candidate pixels are taken from inside the plot area. With flat_radius 1 (bars) only
"flat" pixels count: pixels whose 3x3 neighbourhood has the same color. Bar fills are
flat; anti-aliased edges, text and thin grid lines are not. Then the colors that cannot be
marks are removed: the background, near-white (legend boxes, white grid lines) and pure
black (axis lines, text, black edges). The background is the most common color on the
border of the plot interior (its top rows and its outer columns): wide bars can cover
more of the plot area than the background, but they leave its border mostly free.

The remaining colors form one sharp peak per series. Colors closer than MERGE_DISTANCE
join the same peak, and peaks with fewer pixels than MIN_PEAK_SHARE of the plot area are
dropped as noise. K-means, started at the peaks with one cluster per peak, gives the final
mark colors, one per series.

Lines are too thin for flat pixels, so for line charts every pixel counts (find_line_colors).
Two kinds of colors are then left out. Grid lines: in a row (or column) of the plot interior
where one color other than the background covers most pixels, that color's pixels belong to
a horizontal (vertical) line across the plot. Anti-aliasing blends: the edge pixels of a line
mix its color with the background; a color on the segment between a more frequent mark color
and the background, with far fewer pixels than that color, is such a blend. (A gray series
also lies between a darker gray and white, but it has its own full set of pixels.) Light
grayish colors are left out too: they are chart furniture or tints (grid lines partly
hidden by a legend, legend frames, lines under a legend), while series colors are darker
or strongly colored. Thin lines have about as many edge pixels as core pixels, so the
pixel count alone does not tell an edge from a series: going from the colors farthest from
the background to the nearest, a color whose pixels mostly touch the pixels of a color
already kept is that color's edge (a real series touches other series only where they cross).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from sklearn.cluster import KMeans

FLAT_TOLERANCE = 4         # max channel difference to a neighbour for a pixel to be flat
BACKGROUND_DISTANCE = 30   # colors this close to the background are background
NEAR_WHITE = 240           # all channels at least this: white-ish (legend face, white grid)
NEAR_BLACK = 12            # all channels at most this: black (axes, text, black edges)
MERGE_DISTANCE = 30        # colors closer than this are the same mark color
MIN_PEAK_SHARE = 0.001     # a mark color covers at least this share of the plot area ...
MIN_PEAK_PIXELS = 20       # ... and at least this many pixels
MAX_COLORS = 8
INSET_PX = 3               # stay this far inside the axis lines
GRID_LINE_SHARE = 0.6      # a color covering this share of a row (column) is a grid line there
BLEND_RESIDUAL = 10.0      # a color this close to a mix of a mark color and the background ...
BLEND_SHARE_RANGE = (0.05, 0.95)   # ... (with this share of the mark color) ...
BLEND_MAX_COUNT_SHARE = 0.5        # ... and at most this share of its pixels is a blend
LIGHT_NEUTRAL_MIN = 185    # a grayish color with all channels at least this is furniture, not a line ...
NEUTRAL_MAX_CHROMA = 40    # ... (grayish: channels within this of each other)
EDGE_COLOR_TOLERANCE = 20.0   # pixels this close to a color are that color's pixels
EDGE_SHARE = 0.6              # a color with this share of its pixels next to a stronger color is its edge
BORDER_PX = 2              # rows/columns of the plot interior's border that show the background


@dataclass(frozen=True)
class MarkColor:
    """One mark color and how many candidate pixels it has."""

    rgb: tuple
    pixel_count: int


def color_distance(color_a, color_b):
    """Euclidean distance of two RGB colors."""
    return float(np.linalg.norm(np.asarray(color_a, dtype=float) - np.asarray(color_b, dtype=float)))


def plot_interior(rgb, plot_area, inset=INSET_PX):
    """The pixels inside the plot area, a few pixels away from its axis lines."""
    top, bottom = int(np.ceil(plot_area.top)) + inset, int(plot_area.bottom) - inset
    left, right = int(np.ceil(plot_area.left)) + inset, int(plot_area.right) - inset
    return np.asarray(rgb)[max(top, 0):max(bottom, 0), max(left, 0):max(right, 0)]


def plot_background(rgb, plot_area):
    """The background color of the plot area: the most common color on the border of its interior."""
    region = plot_interior(rgb, plot_area)
    if region.size == 0:
        return (255, 255, 255)
    border = np.concatenate([region[:BORDER_PX].reshape(-1, 3), region[:, :BORDER_PX].reshape(-1, 3),
                             region[:, -BORDER_PX:].reshape(-1, 3)])
    colors, _ = color_counts(border)
    return tuple(int(channel) for channel in colors[0])


def flat_pixels(region, radius):
    """Boolean mask of pixels whose (2 * radius + 1)^2 neighbourhood has their color."""
    region = region.astype(np.int16)
    height, width = region.shape[:2]
    flat = np.zeros((height, width), dtype=bool)
    if radius == 0:
        flat[:] = True
        return flat
    if height <= 2 * radius or width <= 2 * radius:
        return flat
    center = region[radius:height - radius, radius:width - radius]
    inner = np.ones(center.shape[:2], dtype=bool)
    for row_shift in range(-radius, radius + 1):
        for column_shift in range(-radius, radius + 1):
            neighbour = region[radius + row_shift:height - radius + row_shift,
                               radius + column_shift:width - radius + column_shift]
            inner &= np.abs(neighbour - center).max(axis=2) <= FLAT_TOLERANCE
    flat[radius:height - radius, radius:width - radius] = inner
    return flat


def color_counts(pixels):
    """Unique colors of an (N, 3) uint8 array and how often each occurs, most frequent first."""
    packed = (pixels[:, 0].astype(np.int64) << 16) | (pixels[:, 1].astype(np.int64) << 8) | pixels[:, 2]
    values, counts = np.unique(packed, return_counts=True)
    order = np.argsort(-counts, kind="stable")
    values, counts = values[order], counts[order]
    colors = np.stack([(values >> 16) & 255, (values >> 8) & 255, values & 255], axis=1)
    return colors, counts


def find_mark_colors(rgb, plot_area, flat_radius=1, max_colors=MAX_COLORS):
    """The mark colors in the plot area, most frequent first."""
    region = plot_interior(rgb, plot_area)
    if region.size == 0:
        return []
    pixels = region[flat_pixels(region, flat_radius)]
    return mark_colors_of(pixels, plot_background(rgb, plot_area), region.shape[0] * region.shape[1], max_colors)


def find_line_colors(rgb, plot_area, max_colors=MAX_COLORS):
    """The line colors in the plot area, most frequent first: every pixel counts, but not
    the pixels of grid lines, and anti-aliasing blends are dropped."""
    region = plot_interior(rgb, plot_area)
    if region.size == 0:
        return []
    background = plot_background(rgb, plot_area)
    pixels = region[~straight_line_mask(region, background)]
    colors = mark_colors_of(pixels, background, region.shape[0] * region.shape[1], max_colors)
    colors = [color for color in colors if not is_light_neutral(color.rgb)]
    return drop_edge_colors(region, drop_blends(colors, background), background)


def color_mask(region, color, tolerance=EDGE_COLOR_TOLERANCE):
    """Boolean mask of the pixels within tolerance of color."""
    return np.linalg.norm(np.asarray(region, dtype=float) - np.asarray(color, dtype=float), axis=2) <= tolerance


def drop_edge_colors(region, mark_colors, background):
    """The mark colors without the anti-aliased edges of others (most frequent first).

    Edges are lighter than their line (nearer the background), so colors are tested from the
    farthest from the background to the nearest, against the colors already kept.
    """
    kept, kept_pixels = [], np.zeros(np.asarray(region).shape[:2], dtype=np.uint8)
    for mark_color in sorted(mark_colors, key=lambda candidate: -color_distance(candidate.rgb, background)):
        mask = color_mask(region, mark_color.rgb)
        if kept and mask.any():
            next_to_kept = cv2.dilate(kept_pixels, np.ones((3, 3), dtype=np.uint8)).astype(bool)
            if (mask & next_to_kept).sum() >= EDGE_SHARE * mask.sum():
                continue
        kept.append(mark_color)
        kept_pixels |= mask.astype(np.uint8)
    return sorted(kept, key=lambda mark_color: -mark_color.pixel_count)


def is_light_neutral(color):
    """True for light grayish colors (grid lines, legend frames, tints under a legend)."""
    return min(color) >= LIGHT_NEUTRAL_MIN and max(color) - min(color) <= NEUTRAL_MAX_CHROMA


def straight_line_mask(region, background):
    """Pixels of horizontal and vertical lines across the region (grid lines).

    In a row (column) where one color other than the background covers GRID_LINE_SHARE of the
    pixels, the pixels of that color are marked.
    """
    region = np.asarray(region)
    packed = (region[..., 0].astype(np.int64) << 16) | (region[..., 1].astype(np.int64) << 8) | region[..., 2]
    background_packed = (int(background[0]) << 16) | (int(background[1]) << 8) | int(background[2])
    mask = np.zeros(packed.shape, dtype=bool)
    for lines, line_mask in ((packed, mask), (packed.T, mask.T)):   # rows, then columns (mask.T is a view)
        for index, line in enumerate(lines):
            values, counts = np.unique(line, return_counts=True)
            for value, count in zip(values, counts):
                if value != background_packed and count >= GRID_LINE_SHARE * line.size:
                    line_mask[index] |= line == value
    return mask


def is_blend(color, mark_color, background):
    """True if color is a mix of mark_color and the background (an anti-aliased edge)."""
    color, mark_color, background = (np.asarray(value, dtype=float) for value in (color, mark_color, background))
    direction = mark_color - background
    length_squared = float(direction @ direction)
    if length_squared == 0:
        return False
    share = float((color - background) @ direction) / length_squared
    residual = float(np.linalg.norm(background + share * direction - color))
    return BLEND_SHARE_RANGE[0] <= share <= BLEND_SHARE_RANGE[1] and residual <= BLEND_RESIDUAL


def drop_blends(mark_colors, background):
    """The mark colors without the blends of a more frequent mark color and the background."""
    kept = []
    for mark_color in sorted(mark_colors, key=lambda candidate: -candidate.pixel_count):
        if not any(is_blend(mark_color.rgb, stronger.rgb, background)
                   and mark_color.pixel_count <= BLEND_MAX_COUNT_SHARE * stronger.pixel_count
                   for stronger in kept):
            kept.append(mark_color)
    return kept


def mark_colors_of(pixels, background, area_pixels, max_colors=MAX_COLORS):
    """Mark colors among candidate pixels (an (N, 3) array) of a plot area of area_pixels pixels."""
    if pixels.size == 0:
        return []
    colors, counts = color_counts(pixels)

    # The background, near-white and black are not marks.
    background = np.asarray(background, dtype=float)
    distance_to_background = np.linalg.norm(colors.astype(float) - background, axis=1)
    keep = ((distance_to_background > BACKGROUND_DISTANCE)
            & ~(colors >= NEAR_WHITE).all(axis=1) & ~(colors <= NEAR_BLACK).all(axis=1))
    colors, counts = colors[keep], counts[keep]

    # Peaks: frequent colors, with close colors merged into the more frequent one.
    min_count = max(MIN_PEAK_PIXELS, MIN_PEAK_SHARE * area_pixels)
    peak_colors, peak_counts = [], []
    for color, count in zip(colors, counts):
        distances = [color_distance(color, peak) for peak in peak_colors]
        if distances and min(distances) < MERGE_DISTANCE:
            peak_counts[int(np.argmin(distances))] += int(count)
        else:
            peak_colors.append(color)
            peak_counts.append(int(count))
    peaks = [(color, count) for color, count in zip(peak_colors, peak_counts) if count >= min_count]
    peaks = sorted(peaks, key=lambda peak: -peak[1])[:max_colors]
    if not peaks:
        return []

    # K-means on the candidate colors (weighted by their pixel counts), one cluster per peak.
    near_a_peak = np.array([min(color_distance(color, peak) for peak, _ in peaks) < MERGE_DISTANCE
                            for color in colors])
    kmeans = KMeans(n_clusters=len(peaks), init=np.array([peak for peak, _ in peaks], dtype=float), n_init=1)
    kmeans.fit(colors[near_a_peak].astype(float), sample_weight=counts[near_a_peak].astype(float))
    cluster_counts = np.bincount(kmeans.labels_, weights=counts[near_a_peak], minlength=len(peaks))
    mark_colors = [
        MarkColor(rgb=tuple(int(round(channel)) for channel in center), pixel_count=int(count))
        for center, count in zip(kmeans.cluster_centers_, cluster_counts)
    ]
    return sorted(mark_colors, key=lambda mark_color: -mark_color.pixel_count)
