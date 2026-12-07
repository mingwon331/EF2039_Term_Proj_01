"""Draw a ChartSpec with matplotlib and record its exact ground truth.

The figure is laid out once (tight_layout) and drawn; only then are the plot-area box and
the mark positions read from matplotlib's transforms. The layout is not changed afterwards,
so the stored pixel positions are exactly where the marks appear in the saved PNG.

Value labels are never drawn on the marks, and the y axis is always linear.
"""

from __future__ import annotations

import warnings
from dataclasses import asdict
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PIL import Image

from chart_digitizer.synth.ground_truth import ChartGroundTruth

# Spec fields that describe styling (copied into the ground truth for later analysis).
STYLE_FIELDS = (
    "x_label_kind", "palette_name", "dpi", "font_family", "font_size", "grid_mode",
    "legend_location", "title", "x_axis_label", "y_axis_label", "x_label_rotation",
    "hide_top_right_spines", "axes_facecolor", "bar_group_width", "bar_edge_color",
    "line_width", "line_marker", "marker_size", "dashed_extra_series",
)
GRID_COLOR_ON_WHITE = "#c8c8c8"
GRID_COLOR_ON_GRAY = "#ffffff"


def figure_inches(pixels, dpi):
    """Return a size in inches that matplotlib turns into exactly `pixels` pixels.

    matplotlib truncates the canvas size (inches * dpi) to whole pixels, so a product of
    342.99999999999994 would silently lose a pixel. Nudging the inch value up by a few
    ulps guarantees that the product is at least `pixels`.
    """
    inches = pixels / dpi
    while inches * dpi < pixels:
        inches = float(np.nextafter(inches, np.inf))
    return inches


def draw_bars(ax, spec, positions):
    """Draw (grouped) vertical bars; return {series: [(x, value)]} of bar top centers."""
    n_series = len(spec.series_names)
    bar_width = spec.bar_group_width / n_series
    mark_points = {}
    for series_index, series_name in enumerate(spec.series_names):
        # Bars of one category sit side by side, centered on the category position.
        offset = (series_index - (n_series - 1) / 2) * bar_width
        centers = positions + offset
        values = spec.values[series_name]
        ax.bar(
            centers, values, width=bar_width, color=spec.series_colors[series_name],
            edgecolor=spec.bar_edge_color or "none", linewidth=0.8 if spec.bar_edge_color else 0.0,
            label=series_name, zorder=2,
        )
        mark_points[series_name] = list(zip(centers, values))
    ax.set_xlim(-0.6, len(positions) - 0.4)
    return mark_points


def draw_lines(ax, spec, positions):
    """Draw one line per series; return {series: [(x, value)]} of line vertices."""
    mark_points = {}
    for series_index, series_name in enumerate(spec.series_names):
        line_style = "--" if spec.dashed_extra_series and series_index > 0 else "-"
        values = spec.values[series_name]
        ax.plot(
            positions, values, color=spec.series_colors[series_name], linewidth=spec.line_width,
            linestyle=line_style, marker=spec.line_marker, markersize=spec.marker_size,
            label=series_name, zorder=3,
        )
        mark_points[series_name] = list(zip(positions, values))
    ax.set_xlim(-0.4, len(positions) - 0.6)
    return mark_points


def style_axes(ax, spec, positions):
    """Apply ticks, grid, spines, title, axis labels and legend."""
    ax.set_facecolor(spec.axes_facecolor)

    # Linear y axis with the sampled limits and ticks.
    ax.set_ylim(*spec.y_limits)
    ax.set_yticks(spec.y_ticks, labels=spec.y_tick_labels)

    # One x tick per category; slanted labels are anchored at their right end.
    slanted = spec.x_label_rotation in (30, 45)
    ax.set_xticks(
        positions, labels=spec.x_labels, rotation=spec.x_label_rotation,
        ha="right" if slanted else "center", rotation_mode="anchor" if slanted else "default",
    )

    # Optional grid behind the marks and optional top/right spines.
    if spec.grid_mode != "none":
        grid_color = GRID_COLOR_ON_WHITE if spec.axes_facecolor == "#ffffff" else GRID_COLOR_ON_GRAY
        ax.grid(True, axis="y" if spec.grid_mode == "y" else "both", color=grid_color, linewidth=0.8)
        ax.set_axisbelow(True)
    if spec.hide_top_right_spines:
        ax.spines[["top", "right"]].set_visible(False)

    # Axis labels.
    if spec.x_axis_label:
        ax.set_xlabel(spec.x_axis_label)
    if spec.y_axis_label:
        ax.set_ylabel(spec.y_axis_label)

    # Legend inside, to the right of, or above the plot area.
    title_pad = 6.0
    if spec.legend_location == "outside right":
        ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0))
    elif spec.legend_location == "above":
        # The legend sits a fixed half font size above the axes; the title is lifted over
        # it by the measured legend height plus a small gap.
        legend = ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(spec.series_names))
        renderer = ax.figure.canvas.get_renderer()
        legend_height_points = legend.get_window_extent(renderer).height * 72 / ax.figure.dpi
        title_pad = legend_height_points + 0.8 * spec.font_size + 4.0
    elif spec.legend_location:
        ax.legend(loc=spec.legend_location)
    if spec.title:
        ax.set_title(spec.title, pad=title_pad)


def chart_rc_settings(spec):
    """matplotlib settings (font family and size) used while drawing and saving a chart."""
    return {"font.family": spec.font_family, "font.size": spec.font_size}


def build_figure(spec):
    """Create, lay out and draw the figure of a spec; return (figure, axes, mark_points).

    The layout is final when this returns, so pixel positions read from the axes
    transforms match the image that savefig writes later.
    """
    figure_size = (figure_inches(spec.width_px, spec.dpi), figure_inches(spec.height_px, spec.dpi))
    with matplotlib.rc_context(chart_rc_settings(spec)):
        # A plain Figure with an Agg canvas avoids pyplot's global figure list.
        figure = Figure(figsize=figure_size, dpi=spec.dpi, facecolor="#ffffff")
        canvas = FigureCanvasAgg(figure)
        ax = figure.add_subplot()

        # Marks, then everything around them.
        positions = np.arange(len(spec.x_labels), dtype=float)
        if spec.chart_type == "bar":
            mark_points = draw_bars(ax, spec, positions)
        else:
            mark_points = draw_lines(ax, spec, positions)
        style_axes(ax, spec, positions)

        # Fix the layout once; a crowded chart may not fit perfectly, which is fine.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            figure.tight_layout()
        canvas.draw()
    return figure, ax, mark_points


def render_chart(spec, image_path):
    """Draw the chart, save it as PNG at image_path and return its ChartGroundTruth."""
    image_path = Path(image_path)
    figure, ax, mark_points = build_figure(spec)

    # Read geometry from the final layout. Display coordinates have their origin at the
    # bottom-left, image pixels at the top-left, hence the vertical flip. The Agg
    # renderer flips with the whole-pixel canvas height, so the same is done here.
    canvas_height = int(figure.bbox.height)
    axes_box = ax.get_window_extent()
    plot_bbox = (axes_box.x0, canvas_height - axes_box.y1, axes_box.x1, canvas_height - axes_box.y0)
    mark_pixels = {}
    for series_name, points in mark_points.items():
        display_points = ax.transData.transform(np.asarray(points, dtype=float))
        mark_pixels[series_name] = [
            (round(float(x), 3), round(float(canvas_height - y), 3)) for x, y in display_points
        ]

    # Save without changing dpi (so the layout stays) and without a version stamp.
    image_path.parent.mkdir(parents=True, exist_ok=True)
    with matplotlib.rc_context(chart_rc_settings(spec)):
        figure.savefig(image_path, dpi="figure", metadata={"Software": None})

    # The canvas size was chosen to be exact, so the PNG must match it pixel for pixel.
    with Image.open(image_path) as saved_image:
        image_size = saved_image.size
    if image_size != (spec.width_px, spec.height_px):
        raise RuntimeError(f"{image_path.name}: saved {image_size}, expected {(spec.width_px, spec.height_px)}")

    spec_fields = asdict(spec)
    return ChartGroundTruth(
        chart_id=spec.chart_id,
        split=spec.split,
        seed=spec.seed,
        chart_type=spec.chart_type,
        series_names=list(spec.series_names),
        x_labels=list(spec.x_labels),
        values={name: list(values) for name, values in spec.values.items()},
        y_limits=tuple(spec.y_limits),
        y_ticks=list(spec.y_ticks),
        y_tick_labels=list(spec.y_tick_labels),
        series_colors=dict(spec.series_colors),
        image_size=tuple(image_size),
        plot_bbox=tuple(round(float(coordinate), 3) for coordinate in plot_bbox),
        mark_pixels=mark_pixels,
        style={field_name: spec_fields[field_name] for field_name in STYLE_FIELDS},
    )
