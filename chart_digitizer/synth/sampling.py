"""Random but reproducible chart specifications for the synthetic dataset.

A ChartSpec holds every random choice for one chart: the data table, the y-axis ticks and
all styling options. Drawing the spec is done separately in render.py, so this module
does not touch matplotlib figures.

Only fonts bundled with matplotlib are used, so the same seed gives the same image on
Windows, Linux and Google Colab.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from matplotlib import colormaps
from matplotlib.colors import to_hex

# --- Option pools --------------------------------------------------------------------

# Fonts shipped with matplotlib itself (identical on every platform).
FONT_FAMILIES = ("DejaVu Sans", "DejaVu Serif", "DejaVu Sans Mono", "STIXGeneral")

# Word labels for the x axis. Ordered sets keep their natural order.
WORD_LABEL_SETS = {
    "fruits": ["Apple", "Banana", "Cherry", "Grape", "Lemon", "Mango", "Orange", "Peach",
               "Pear", "Plum", "Kiwi", "Melon", "Lime", "Fig", "Papaya"],
    "countries": ["Brazil", "Canada", "Chile", "Egypt", "France", "Germany", "India", "Japan",
                  "Kenya", "Mexico", "Norway", "Peru", "Spain", "Sweden", "Turkey", "Vietnam"],
    "cities": ["Berlin", "Cairo", "Dublin", "Lima", "London", "Madrid", "Oslo", "Paris",
               "Rome", "Seoul", "Sydney", "Tokyo", "Vienna", "Lisbon", "Prague"],
    "departments": ["Sales", "Marketing", "Finance", "Support", "Research", "Legal", "Design",
                    "Operations", "HR", "IT", "Logistics", "Training", "Security", "Quality", "Admin"],
    "products": [f"Product {letter}" for letter in "ABCDEFGHIJKLMNO"],
    "months": ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"],
    "weekdays": ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
}
ORDERED_LABEL_SETS = {"months", "weekdays"}
X_AXIS_NAMES = {
    "fruits": "Fruit", "countries": "Country", "cities": "City", "departments": "Department",
    "products": "Product", "months": "Month", "weekdays": "Day", "years": "Year",
}

# Series names: one name for single-series charts, groups of three for multi-series charts.
SINGLE_SERIES_NAMES = ["Sales", "Revenue", "Visitors", "Score", "Count", "Production",
                       "Users", "Temperature", "Price", "Orders"]
SERIES_NAME_GROUPS = [
    ["North", "South", "East"], ["Online", "Retail", "Wholesale"], ["Revenue", "Cost", "Profit"],
    ["Men", "Women", "Children"], ["Team A", "Team B", "Team C"], ["Plan", "Actual", "Forecast"],
    ["Model X", "Model Y", "Model Z"], ["Asia", "Europe", "America"],
]
MULTI_SERIES_TITLES = ["Annual comparison", "Regional overview", "Survey results",
                       "Performance summary", "Monthly report", "Market overview", "Yearly trend"]
MULTI_SERIES_Y_LABELS = ["Value", "Amount", "Units", "Score", "Count", "Index"]

# Distinct-color palettes (hex) and single-hue colormaps for "similar hues" charts.
QUALITATIVE_PALETTES = {
    "tab10": ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f"],
    "set1": ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00", "#a65628", "#f781bf", "#999999"],
    "dark2": ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e", "#e6ab02", "#a6761d", "#666666"],
    "set2": ["#66c2a5", "#fc8d62", "#8da0cb", "#e78ac3", "#a6d854", "#ffd92f", "#e5c494", "#b3b3b3"],
    "office": ["#4472c4", "#ed7d31", "#a5a5a5", "#ffc000", "#5b9bd5", "#70ad47"],
    "paired_dark": ["#1f78b4", "#33a02c", "#e31a1c", "#ff7f00", "#6a3d9a", "#b15928"],
}
SIMILAR_HUE_COLORMAPS = ("Blues", "Greens", "Oranges", "Purples", "Reds", "Greys")

# Upper end of the value range ("0-1", "0-100", "0-5000", ...) and tick-step mantissas.
VALUE_MAGNITUDES = (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 50000)
NICE_STEP_MANTISSAS = (1, 2, 2.5, 5, 10)

# 'best' lets matplotlib avoid the data, so it is preferred over fixed inside corners.
LEGEND_LOCATIONS = ("best", "upper left", "upper right", "upper center", "outside right", "above")
LEGEND_WEIGHTS = (0.40, 0.10, 0.10, 0.05, 0.15, 0.20)
GRID_MODES = ("none", "y", "both")
LINE_MARKERS = ("o", "s", "^", "D")


@dataclass
class ChartSpec:
    """All random choices needed to draw one chart."""

    chart_id: str
    split: str
    seed: int
    chart_type: str                  # "bar" or "line"
    series_names: list[str]
    x_labels: list[str]
    x_label_kind: str                # "years" or the name of a WORD_LABEL_SETS entry
    values: dict[str, list[float]]   # series name -> values aligned with x_labels
    y_limits: tuple[float, float]
    y_ticks: list[float]
    y_tick_labels: list[str]
    series_colors: dict[str, str]
    palette_name: str
    width_px: int
    height_px: int
    dpi: int
    font_family: str
    font_size: int
    grid_mode: str
    legend_location: str | None
    title: str | None
    x_axis_label: str | None
    y_axis_label: str | None
    x_label_rotation: int
    hide_top_right_spines: bool
    axes_facecolor: str
    bar_group_width: float
    bar_edge_color: str | None
    line_width: float
    line_marker: str | None
    marker_size: float
    dashed_extra_series: bool


# --- Small helpers -------------------------------------------------------------------

def pick(rng, options):
    """Pick one element of a sequence uniformly, returning the original Python object."""
    return options[int(rng.integers(len(options)))]


def pick_weighted(rng, options, weights):
    """Pick one element of a sequence with the given probabilities."""
    return options[int(rng.choice(len(options), p=weights))]


def clean_float(number):
    """Round away floating-point noise (0.30000000000000004 -> 0.3) and negative zero."""
    return float(f"{number:.12g}") + 0.0


def nice_step(raw_step):
    """Return the smallest 'nice' tick step (1, 2, 2.5 or 5 times a power of ten) >= raw_step."""
    exponent = math.floor(math.log10(raw_step))
    for mantissa in NICE_STEP_MANTISSAS:
        step = clean_float(mantissa * 10.0 ** exponent)
        if step >= raw_step * (1 - 1e-9):
            return step
    return clean_float(10.0 ** (exponent + 1))


def decimals_needed(number):
    """Number of decimal places needed to write a tick step exactly (0.25 -> 2, 50 -> 0)."""
    for decimals in range(7):
        if abs(round(number, decimals) - number) < 1e-9 * max(1.0, abs(number)):
            return decimals
    return 6


def value_decimals(magnitude):
    """Decimal places used for data values of a given magnitude (1 -> 2, 10 -> 1, 100 -> 0)."""
    return int(np.clip(2 - math.floor(math.log10(magnitude)), 0, 3))


# --- Sampling of the data table --------------------------------------------------------

def sample_x_labels(rng, chart_type, n_points):
    """Return (labels, kind): consecutive years or a set of words."""
    use_years = rng.random() < (0.5 if chart_type == "line" else 0.3)
    if use_years:
        first_year = int(rng.integers(1990, 2016))
        return [str(first_year + offset) for offset in range(n_points)], "years"

    # Only word sets that are long enough for this chart are candidates.
    candidate_sets = [name for name, words in WORD_LABEL_SETS.items() if len(words) >= n_points]
    set_name = pick(rng, candidate_sets)
    words = WORD_LABEL_SETS[set_name]
    if set_name in ORDERED_LABEL_SETS:
        return words[:n_points], set_name
    chosen_indices = rng.choice(len(words), size=n_points, replace=False)
    return [words[int(index)] for index in chosen_indices], set_name


def sample_series_names(rng, n_series):
    """Return n_series distinct series names."""
    if n_series == 1:
        return [pick(rng, SINGLE_SERIES_NAMES)]
    return pick(rng, SERIES_NAME_GROUPS)[:n_series]


def sample_values(rng, chart_type, n_series, n_points):
    """Return (values array [series, point], zero_based) for one chart.

    Bars always start at zero. Line charts are random walks and in half of the cases
    live in a band away from zero, so their y axis gets a non-zero minimum.
    """
    magnitude = pick(rng, VALUE_MAGNITUDES)
    decimals = value_decimals(magnitude)

    if chart_type == "bar":
        zero_based = True
        raw_values = rng.uniform(0.08, 1.0, size=(n_series, n_points)) * magnitude
    else:
        zero_based = rng.random() < 0.5
        low = 0.0 if zero_based else rng.uniform(0.3, 0.75) * magnitude
        high = float(magnitude)
        span = high - low
        raw_values = np.empty((n_series, n_points))
        band_bottom = low + 0.03 * span
        for series_index in range(n_series):
            # Random walk with a small drift.
            start = rng.uniform(low + 0.2 * span, high - 0.2 * span)
            drift = rng.uniform(-0.04, 0.04) * span
            steps = rng.normal(0.0, 0.12 * span, size=n_points - 1) + drift
            walk = start + np.concatenate([[0.0], np.cumsum(steps)])
            # If the walk leaves the band, squeeze it back in linearly. (Clipping would
            # leave flat runs along the band edges.)
            walk_min, walk_max = walk.min(), walk.max()
            if walk_min < band_bottom or walk_max > high:
                target_min, target_max = max(walk_min, band_bottom), min(walk_max, high)
                walk = target_min + (walk - walk_min) * (target_max - target_min) / (walk_max - walk_min)
            raw_values[series_index] = walk

    return np.round(raw_values, decimals), zero_based


def sample_y_axis(rng, data_min, data_max, zero_based):
    """Choose y limits and evenly spaced 'nice' ticks that cover the data.

    The number of tick intervals (4-8) is random, which randomizes the tick spacing.
    """
    target_intervals = int(rng.integers(4, 9))
    axis_floor = 0.0 if zero_based else data_min
    step = nice_step(max(data_max - axis_floor, 1e-9) / target_intervals)

    # Bottom: zero, or the last tick below the data for non-zero-based line charts.
    if zero_based:
        y_min = 0.0
    else:
        y_min = math.floor(data_min / step) * step
        if data_min - y_min < 0.05 * step:
            y_min -= step
        y_min = max(y_min, 0.0)

    # Top: the first tick above the data, sometimes with one extra step of headroom.
    y_max = math.ceil(data_max / step) * step
    if y_max - data_max < 0.05 * step or rng.random() < 0.3:
        y_max += step

    y_min, y_max = clean_float(y_min), clean_float(y_max)
    n_intervals = int(round((y_max - y_min) / step))
    ticks = [clean_float(y_min + interval * step) for interval in range(n_intervals + 1)]

    # Tick labels: enough decimals for the step, optional thousands separator.
    decimals = decimals_needed(step)
    use_thousands_separator = y_max >= 1000 and rng.random() < 0.5
    number_format = f"{{:,.{decimals}f}}" if use_thousands_separator else f"{{:.{decimals}f}}"
    tick_labels = [number_format.format(tick) for tick in ticks]
    return (y_min, y_max), ticks, tick_labels


def sample_colors(rng, series_names):
    """Return ({series: hex color}, palette name); a quarter of the multi-series charts use similar hues."""
    n_series = len(series_names)
    if n_series > 1 and rng.random() < 0.25:
        colormap_name = pick(rng, SIMILAR_HUE_COLORMAPS)
        colormap = colormaps[colormap_name]
        positions = np.linspace(0.45, 0.9, n_series)
        colors = [to_hex(colormap(float(position))) for position in positions]
        palette_name = f"similar:{colormap_name}"
    else:
        palette_name = pick(rng, list(QUALITATIVE_PALETTES))
        palette = QUALITATIVE_PALETTES[palette_name]
        first_color = int(rng.integers(len(palette)))
        colors = [palette[(first_color + offset) % len(palette)] for offset in range(n_series)]
    return dict(zip(series_names, colors)), palette_name


# --- Full chart specification --------------------------------------------------------

def sample_chart_spec(rng, chart_id, split, seed, chart_type, n_series):
    """Draw every random choice for one chart and return them as a ChartSpec."""
    # Data table: x labels, series names and values.
    n_points = int(rng.integers(3, 13)) if chart_type == "bar" else int(rng.integers(5, 16))
    x_labels, x_label_kind = sample_x_labels(rng, chart_type, n_points)
    series_names = sample_series_names(rng, n_series)
    value_array, zero_based = sample_values(rng, chart_type, n_series, n_points)
    values = {name: [float(value) for value in value_array[row]] for row, name in enumerate(series_names)}

    # Y axis: limits, ticks and tick labels.
    y_limits, y_ticks, y_tick_labels = sample_y_axis(
        rng, float(value_array.min()), float(value_array.max()), zero_based
    )

    # Canvas: dpi 72-150, width 5-9 inches, height/width aspect 0.5-0.85.
    dpi = int(rng.integers(72, 151))
    width_inches = rng.uniform(5.0, 9.0)
    width_px = int(round(width_inches * dpi))
    height_px = int(round(width_px * rng.uniform(0.5, 0.85)))

    # Text: font, title and axis labels. Text stays at least 9 px high, also at low dpi.
    font_family = pick(rng, FONT_FAMILIES)
    font_size = max(int(rng.integers(8, 15)), math.ceil(9 * 72 / dpi))
    x_axis_name = X_AXIS_NAMES[x_label_kind]
    if n_series == 1:
        title = f"{series_names[0]} by {x_axis_name.lower()}"
        y_axis_label = series_names[0]
    else:
        title = pick(rng, MULTI_SERIES_TITLES)
        y_axis_label = pick(rng, MULTI_SERIES_Y_LABELS)
    title = title if rng.random() < 0.6 else None
    x_axis_label = x_axis_name if rng.random() < 0.5 else None
    y_axis_label = y_axis_label if rng.random() < 0.6 else None

    # X tick label rotation: sometimes by choice, always when horizontal labels would collide.
    x_label_rotation = pick(rng, (30, 45, 90)) if rng.random() < 0.3 else 0
    longest_label = max(len(label) for label in x_labels)
    estimated_label_width_pt = 0.62 * font_size * longest_label
    category_width_pt = 0.75 * (width_px / dpi) * 72 / n_points
    if x_label_rotation == 0 and estimated_label_width_pt > category_width_pt:
        x_label_rotation = pick(rng, (45, 90))

    # Legend: always for multi-series charts, rarely for single-series charts.
    if n_series > 1 or rng.random() < 0.2:
        legend_location = pick_weighted(rng, LEGEND_LOCATIONS, LEGEND_WEIGHTS)
    else:
        legend_location = None

    series_colors, palette_name = sample_colors(rng, series_names)

    return ChartSpec(
        chart_id=chart_id,
        split=split,
        seed=seed,
        chart_type=chart_type,
        series_names=series_names,
        x_labels=x_labels,
        x_label_kind=x_label_kind,
        values=values,
        y_limits=y_limits,
        y_ticks=y_ticks,
        y_tick_labels=y_tick_labels,
        series_colors=series_colors,
        palette_name=palette_name,
        width_px=width_px,
        height_px=height_px,
        dpi=dpi,
        font_family=font_family,
        font_size=font_size,
        grid_mode=pick_weighted(rng, GRID_MODES, (0.35, 0.45, 0.20)),
        legend_location=legend_location,
        title=title,
        x_axis_label=x_axis_label,
        y_axis_label=y_axis_label,
        x_label_rotation=int(x_label_rotation),
        hide_top_right_spines=bool(rng.random() < 0.4),
        axes_facecolor="#eaeaf2" if rng.random() < 0.15 else "#ffffff",
        bar_group_width=float(rng.uniform(0.55, 0.85)),
        bar_edge_color=pick_weighted(rng, (None, "#000000", "#ffffff"), (0.7, 0.15, 0.15)),
        line_width=float(rng.uniform(1.0, 3.0)),
        line_marker=pick_weighted(rng, (None, *LINE_MARKERS), (0.4, 0.15, 0.15, 0.15, 0.15)),
        marker_size=float(rng.uniform(3.0, 7.0)),
        dashed_extra_series=bool(rng.random() < 0.3),
    )
