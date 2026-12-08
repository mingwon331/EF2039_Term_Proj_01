"""Draw what the CV path found on top of the chart image (for review grids and the app).

On a matplotlib axes: the plot area (blue dashed), the y ticks used for the calibration
(green, with the value they were read as) and the rejected ones (orange), every detected
bar (black outline, read value above it), every line point read (black ring, value above
it) and extra markers given by the caller, such as misses in red for the review grid or
flagged values in red in the app.
"""

from __future__ import annotations

from matplotlib.patches import Rectangle

PLOT_AREA_COLOR = "#1f5fbf"
TICK_USED_COLOR = "#1a9850"
TICK_REJECTED_COLOR = "#f08c00"
BAR_OUTLINE_COLOR = "#000000"
POINT_COLOR = "#000000"
MISS_COLOR = "#d62728"
LEFT_LABEL_SHARE = 0.2       # markers in this right share of the image get their label on their left


def format_value(value):
    """A short label for a value (3 significant digits)."""
    return f"{value:.3g}" if value is not None else "?"


def draw_reading(ax, rgb, reading, markers=(), font_size=6, show_values=True):
    """Draw the image and the reading on ax; markers are (x, y, text, color) tuples."""
    ax.imshow(rgb)
    ax.set_axis_off()
    if reading.plot_area is not None:
        left, top, right, bottom = reading.plot_area.box
        ax.add_patch(Rectangle((left, top), right - left, bottom - top, fill=False,
                               edgecolor=PLOT_AREA_COLOR, linewidth=0.8, linestyle="--"))

        # Ticks: used ones green with their value, rejected ones orange.
        used_rows = {round(tick.pixel, 3) for tick in reading.calibration.ticks_used} if reading.calibration else set()
        for tick in reading.y_ticks:
            used = round(tick.pixel, 3) in used_rows
            color = TICK_USED_COLOR if used else TICK_REJECTED_COLOR
            ax.plot([left - 10, left], [tick.pixel, tick.pixel], color=color, linewidth=1.2)
            if reading.calibration is not None and used:
                value = reading.calibration.value_at(tick.pixel)
                ax.text(left + 2, tick.pixel, format_value(value), color=color, fontsize=font_size - 1,
                        va="center", ha="left")

    # Bars: outline and read value.
    for bar in reading.bars:
        ax.add_patch(Rectangle((bar.left - 0.5, bar.top), bar.right - bar.left, bar.bottom - bar.top,
                               fill=False, edgecolor=BAR_OUTLINE_COLOR, linewidth=0.7))
        if show_values:
            ax.text(bar.center_x, bar.top - 2, format_value(bar.value), fontsize=font_size - 1,
                    ha="center", va="bottom", color=BAR_OUTLINE_COLOR)

    # Line points: a ring where the y was read, and the value.
    for point in reading.points:
        ax.plot([point.x], [point.y], marker="o", markersize=3.5, markerfacecolor="none",
                markeredgecolor=POINT_COLOR, markeredgewidth=0.8, linestyle="none")
        if show_values:
            ax.text(point.x, point.y - 4, format_value(point.value), fontsize=font_size - 1,
                    ha="center", va="bottom", color=POINT_COLOR)

    # Marker labels go right of the marker, or left of it near the right edge of the image,
    # so that they stay inside the image.
    left_label_from = rgb.shape[1] * (1 - LEFT_LABEL_SHARE)
    for x, y, text, color in markers:
        ax.plot([x], [y], marker="x", color=color, markersize=5, markeredgewidth=1.5)
        if text:
            on_left = x > left_label_from
            ax.text(x - 3 if on_left else x + 3, y, text, color=color, fontsize=font_size - 1, va="center",
                    ha="right" if on_left else "left", fontweight="bold")
