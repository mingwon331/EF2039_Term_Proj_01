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
"""

from __future__ import annotations

from dataclasses import dataclass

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
    if pixels.size == 0:
        return []
    colors, counts = color_counts(pixels)

    # The background, near-white and black are not marks.
    background = np.asarray(plot_background(rgb, plot_area), dtype=float)
    distance_to_background = np.linalg.norm(colors.astype(float) - background, axis=1)
    keep = ((distance_to_background > BACKGROUND_DISTANCE)
            & ~(colors >= NEAR_WHITE).all(axis=1) & ~(colors <= NEAR_BLACK).all(axis=1))
    colors, counts = colors[keep], counts[keep]

    # Peaks: frequent colors, with close colors merged into the more frequent one.
    min_count = max(MIN_PEAK_PIXELS, MIN_PEAK_SHARE * region.shape[0] * region.shape[1])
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
