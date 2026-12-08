"""Write the model-selection report: a markdown table, a bar chart of the errors and a README.

The chart shows the capped mean error, the metric the selection rule ranks by.

The chart follows fixed mark specs: thin columns with a rounded data end and a square
base, a 2 px gap between neighbours, hairline gridlines, text in neutral inks, a legend,
and value labels only on the "all charts" group, each placed where it covers no other
column or label. Every model keeps its color (blue, orange, aqua in a fixed order),
whichever models are shown.
"""

from pathlib import Path

import matplotlib.ticker as ticker
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle

from chart_digitizer.eval.metrics import SELECTION_COLUMN

MODEL_DISPLAY_NAMES = {"deplot": "DePlot", "unichart": "UniChart", "onechart": "OneChart"}
# Categorical slots 1-3 (checked for color-vision deficiency with the palette validator).
MODEL_COLORS = {"deplot": "#257de0", "unichart": "#f47230", "onechart": "#00b894"}
CHART_TYPE_TITLES = {"bar": "Bar charts", "line": "Line charts", "all": "All charts"}
# Chart title and description of each error column the chart can show.
ERROR_CHART_TEXT = {
    "capped_mean_error_pct": ("Capped mean error of the chart-to-table models",
                              "Error as % of the y-axis range, each capped at 100% (missing value = 100%); lower is better."),
    "mean_error_pct": ("Mean error of the chart-to-table models",
                       "Absolute error as % of the y-axis range, lower is better."),
}
# Why and when the selection rule changed (Day 2), kept in the generated README.
RULE_CHANGE_NOTE = [
    "## Rule change after the validation results",
    "",
    "The rule first ranked by the plain mean error, which chose UniChart on Day 1 (24.83%",
    "against 32.71% for DePlot). It was changed to the capped mean after the validation",
    "results had been seen. On val_0092 (a 0-2 axis) DePlot dropped decimal points, reading",
    "1.5 as 150 and 1.07 as 107, and that one chart held about 90% of DePlot's summed error",
    "(see \"What decides the plain mean error\" above). The capped mean counts each error as",
    "at most 100% of the range, so one chart cannot decide it. The plain mean, the median and",
    "the within-2% / 5% shares are still reported as other criteria.",
    "The test split has not been used, so the final evaluation stays clean.",
    "",
]

# Neutral inks and chart chrome on a white surface.
SURFACE = "#ffffff"
INK_PRIMARY = "#191919"
INK_SECONDARY = "#666666"
GRIDLINE = "#e7e7e7"
BASELINE = "#c2c2c2"
FONT_FAMILY = ["Segoe UI", "DejaVu Sans"]

# Mark specs in screen pixels; the PNG is drawn at twice that resolution.
DPI = 200
PIXEL_SCALE = DPI / 100
COLUMN_WIDTH_PX = 24
COLUMN_GAP_PX = 2
CORNER_RADIUS_PX = 4


def px_to_points(pixels):
    """Convert screen pixels to matplotlib points at the chart's resolution."""
    return pixels * PIXEL_SCALE * 72 / DPI


def display_name(model_name):
    """Readable model name ("unichart" -> "UniChart")."""
    return MODEL_DISPLAY_NAMES.get(model_name, model_name)


def markdown_summary_table(summary):
    """Return the summary as a markdown table, one row per model and chart type."""
    header = ("| Model | Charts | Chart type | Parse success | Point-count match | Coverage | Mean error "
              "| Median error | Capped mean | Within 2% | Within 5% | Seconds per chart | Device |")
    lines = [header, "|" + "---|" * 13]
    for row in summary.itertuples():
        lines.append(
            f"| {display_name(row.model)} | {row.charts} | {row.chart_type} | {row.parse_success_pct:.1f}% "
            f"| {row.count_match_pct:.1f}% | {row.coverage_pct:.1f}% | {row.mean_error_pct:.2f}% "
            f"| {row.median_error_pct:.2f}% | {row.capped_mean_error_pct:.2f}% | {row.within_2_pct:.1f}% "
            f"| {row.within_5_pct:.1f}% | {row.seconds_per_chart:.1f} | {row.device} |")
    return "\n".join(lines)


def draw_column(ax, left, width, height, color, x_units_per_px, y_units_per_px):
    """Draw one column with a rounded top and a square base (sizes in data units)."""
    radius_px = min(CORNER_RADIUS_PX * PIXEL_SCALE, (height / y_units_per_px) / 2)
    if radius_px < 0.5:
        ax.add_patch(Rectangle((left, 0), width, height, facecolor=color, edgecolor="none"))
        return
    # Rounded box, with the corner radius corrected so that the corners are circular on screen.
    ax.add_patch(FancyBboxPatch(
        (left, 0), width, height, boxstyle=f"round,pad=0,rounding_size={radius_px * x_units_per_px}",
        mutation_aspect=y_units_per_px / x_units_per_px, facecolor=color, edgecolor="none"))
    # Square off the base: cover the two bottom corners.
    ax.add_patch(Rectangle((left, 0), width, radius_px * y_units_per_px, facecolor=color, edgecolor="none"))


def place_value_label(ax, renderer, column_left, column_width, label_y, label, obstacles):
    """Write a value label on a column's cap where it covers no obstacle; return its box.

    A label is wider than its 24 px column, so centered it can reach over a taller
    neighbour. It is tried centered, then running right from the column's left edge, then
    running left from the column's right edge. If none fits, no label is written (the
    README table has every value) and None is returned. obstacles: display-space boxes of
    the columns and of the labels placed so far.
    """
    placements = ((column_left + column_width / 2, "center"), (column_left, "left"),
                  (column_left + column_width, "right"))
    for label_x, alignment in placements:
        text = ax.text(label_x, label_y, label, ha=alignment, va="bottom", fontsize=8.5,
                       color=INK_PRIMARY, family=FONT_FAMILY)
        label_box = text.get_window_extent(renderer)
        if not any(label_box.overlaps(obstacle) for obstacle in obstacles):
            return label_box
        text.remove()
    return None


def plot_mean_errors(summary, image_path, subtitle, column=SELECTION_COLUMN):
    """Save a grouped column chart of an error column per chart type, one column per model.

    column is a summary column in ERROR_CHART_TEXT; by default the capped mean error that
    the selection rule ranks by. Returns the matplotlib Figure (already saved to image_path).
    """
    model_names = [name for name in MODEL_COLORS if name in set(summary["model"])]
    model_names += [name for name in summary["model"].unique() if name not in model_names]
    mean_errors = summary.set_index(["model", "chart_type"])[column]
    title, description = ERROR_CHART_TEXT[column]

    figure = Figure(figsize=(7.2, 4.2), dpi=DPI, facecolor=SURFACE)
    FigureCanvasAgg(figure)
    ax = figure.add_axes((0.08, 0.1, 0.9, 0.58), facecolor=SURFACE)

    # Axis limits first: the column geometry is set in screen pixels.
    group_count = len(CHART_TYPE_TITLES)
    ax.set_xlim(-0.5, group_count - 0.5)
    top_error = max(mean_errors.max(skipna=True), 1.0)
    tick_locator = ticker.MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10])
    ax.set_ylim(0, tick_locator.tick_values(0, top_error * 1.15)[-1])  # clean top tick above the tallest column
    ax.yaxis.set_major_locator(tick_locator)
    axes_box = ax.get_window_extent()
    x_units_per_px = (ax.get_xlim()[1] - ax.get_xlim()[0]) / axes_box.width
    y_units_per_px = (ax.get_ylim()[1] - ax.get_ylim()[0]) / axes_box.height

    # Columns: one group per chart type, models side by side with a 2 px gap.
    column_width = COLUMN_WIDTH_PX * PIXEL_SCALE * x_units_per_px
    column_step = column_width + COLUMN_GAP_PX * PIXEL_SCALE * x_units_per_px
    group_width = column_step * len(model_names) - (column_step - column_width)
    labeled_columns = []  # (left edge, mean error) of the "all charts" columns
    for group_index, chart_type in enumerate(CHART_TYPE_TITLES):
        group_left = group_index - group_width / 2
        for model_index, model_name in enumerate(model_names):
            error = mean_errors.get((model_name, chart_type))
            if error is None or error != error:  # no matched values: no column
                continue
            left = group_left + model_index * column_step
            draw_column(ax, left, column_width, error, MODEL_COLORS.get(model_name, INK_SECONDARY),
                        x_units_per_px, y_units_per_px)
            if chart_type == "all":
                labeled_columns.append((left, error))

    # Values are labeled on the "all charts" group only; the axis and table carry the rest.
    # Labels are placed after all columns exist, so that each is measured against both neighbours.
    renderer = figure.canvas.get_renderer()
    obstacles = [patch.get_window_extent(renderer) for patch in ax.patches]
    label_lift = 4 * PIXEL_SCALE * y_units_per_px
    for left, error in labeled_columns:
        label_box = place_value_label(ax, renderer, left, column_width, error + label_lift, f"{error:.2f}%",
                                      obstacles)
        if label_box is not None:
            obstacles.append(label_box)

    # Recessive axes: hairline horizontal grid, baseline, no tick marks.
    ax.set_xticks(range(group_count), list(CHART_TYPE_TITLES.values()))
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda value, _: f"{value:g}%"))
    ax.tick_params(length=0, labelsize=8.5, labelcolor=INK_SECONDARY, pad=6)
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_family(FONT_FAMILY)
    ax.grid(axis="y", color=GRIDLINE, linewidth=px_to_points(1), linestyle="-")
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(BASELINE)
    ax.spines["bottom"].set_linewidth(px_to_points(1))

    # Title, subtitle and legend above the plot area, left-aligned.
    figure.text(0.08, 0.94, title, fontsize=11.5, fontweight="semibold",
                color=INK_PRIMARY, family=FONT_FAMILY, va="top")
    # Description and chart set on two lines, so that a long subtitle is not cut at the edge.
    figure.text(0.08, 0.875, f"{description}\n{subtitle}", linespacing=1.6,
                fontsize=8.5, color=INK_SECONDARY, family=FONT_FAMILY, va="top")
    handles = [Patch(facecolor=MODEL_COLORS.get(name, INK_SECONDARY), label=display_name(name)) for name in model_names]
    legend = figure.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.072, 0.785), ncol=len(handles),
                           frameon=False, handlelength=0.9, handleheight=0.9, columnspacing=1.6,
                           prop={"family": FONT_FAMILY, "size": 8.5})
    for text in legend.get_texts():
        text.set_color(INK_SECONDARY)

    Path(image_path).parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(image_path, dpi=DPI, facecolor=SURFACE, metadata={"Software": None})
    return figure


def write_readme(output_dir, common_summary, full_summary, chosen_model, reason, subset_notes,
                 missing_models, image_name, robustness_lines=(), concentration_lines=()):
    """Write results/model_selection/README.md with the tables, the chart and the decision.

    robustness_lines say which model other criteria would favor on the same charts;
    concentration_lines show how much of each model's mean error comes from one chart.
    """
    decision = (f"**{display_name(chosen_model)}** is selected for the AI path." if chosen_model
                else "**No model** meets the selection rule yet.")
    lines = [
        "# Model selection for the AI path",
        "",
        "Chart-to-table models compared on the synthetic validation charts (seed 2039).",
        "Generated by `python scripts/evaluate_models.py` from the raw model outputs in",
        "`outputs/raw/` (not committed).",
        "",
        "## Decision",
        "",
        decision,
        "",
        reason,
        "",
        "Rule: among the models that parse at least 90% of the charts, the lowest capped mean error wins;",
        "if another model is within 0.5 percentage points, the faster one wins (speeds are only",
        "compared between models timed on the same device). The rule is applied to the charts that",
        "every model read.",
        "",
    ]
    if robustness_lines:
        lines += ["Other criteria on the same charts (not part of the rule):", ""]
        lines += [f"- {line}" for line in robustness_lines]
        lines.append("")
    if concentration_lines:
        lines += ["### What decides the plain mean error", "",
                  "The chart with the largest summed error of each model, and the mean without it:", ""]
        lines += [f"- {line}" for line in concentration_lines]
        lines.append("")
    lines += RULE_CHANGE_NOTE
    lines += [
        "## Charts compared",
        "",
    ]
    lines += [f"- {note}" for note in subset_notes]
    for model_name in missing_models:
        if model_name == "onechart":
            lines.append(
                "- OneChart is not in this comparison yet: it needs a CUDA GPU. Run "
                "`notebooks/onechart_val_colab.ipynb` on Google Colab, import its results with "
                "`python scripts/import_onechart_results.py --input onechart_val_raw.json`, and run "
                "`python scripts/evaluate_models.py` again; OneChart is then added and the decision "
                "re-made.")
        else:
            lines.append(f"- {display_name(model_name)} has no raw outputs yet.")
    lines += [
        "",
        "## Results on the charts every model read",
        "",
        markdown_summary_table(common_summary),
        "",
        f"![Capped mean error per model and chart type]({image_name})",
        "",
        "## Results on all charts each model read",
        "",
        markdown_summary_table(full_summary),
        "",
        "## Metrics",
        "",
        "- **Error**: |predicted - true| as a percentage of the chart's y-axis range (top - bottom).",
        "  Mean and median are over the values that could be paired with a true value. The mean",
        "  is sensitive to a few very wrong values (a value read as 347 instead of 3,473 on a",
        "  3,100-3,500 axis is an error of 782% of the range); the median and the within-2% / 5%",
        "  shares show the typical case.",
        "- **Capped mean**: the mean over all true values with each error capped at 100% of the",
        "  range and a missing value counted as 100%, so a few wildly wrong values cannot decide it",
        "  and skipping values does not help.",
        "- **Matching**: predicted series are assigned to true series by the one-to-one assignment",
        "  with the lowest total error (models invent or swap series names). Points pair by x label",
        "  (case, spaces and \"1997.0\" = \"1997\" normalized); the points left pair by label",
        "  similarity (normalized edit distance at most 0.5, e.g. \"Wad\" for \"Wed\"); the points",
        "  still left pair by position when both sides have as many left; the rest are missing.",
        "  `value_errors.csv` gives the method of every pair (`match_method`).",
        "- **Parse success**: the output gave a table with at least one number.",
        "- **Point-count match**: as many series as the truth, and as many values as x labels in each.",
        "- **Coverage**: share of the true values that got a predicted value.",
        "- **Within 2% / 5%**: share of all true values predicted within 2% / 5% of the y range",
        "  (a missing value counts as a miss).",
        "- **Seconds per chart**: measured where each model ran (the Device column). On the CPU:",
        "  model inference and decoding with half the physical cores (4 threads here) at",
        "  below-normal priority, image loading excluded. On the Colab GPU (OneChart): the whole",
        "  `chat()` call, including its reliability check.",
        "",
        "## Files",
        "",
        "- `summary.csv`: the tables above (`subset` = `common` or `all`).",
        "- `chart_results.csv`: one row per model and chart.",
        "- `value_errors.csv`: one row per model and true value, with the paired prediction.",
        f"- `{image_name}`: the chart above.",
        "",
    ]
    Path(output_dir, "README.md").write_text("\n".join(lines), encoding="utf-8")
