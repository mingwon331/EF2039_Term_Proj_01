"""Mark colors and bars found in the committed sample bar charts, against their ground truth.

The calibration here comes from the true tick values at the found tick marks, so these
tests check color separation and bar reading without depending on OCR.
"""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from chart_digitizer.cv_path.bars import detect_bars
from chart_digitizer.cv_path.calibration import TickReading, fit_calibration
from chart_digitizer.cv_path.colors import color_distance, find_mark_colors
from chart_digitizer.cv_path.plot_area import find_plot_area, find_x_tick_marks, find_y_tick_marks
from chart_digitizer.synth.ground_truth import ChartGroundTruth

SAMPLES_DIR = Path(__file__).resolve().parents[1] / "data" / "samples"
BAR_SAMPLE_IDS = sorted(
    path.stem for path in SAMPLES_DIR.glob("*.json")
    if ChartGroundTruth.load_json(path).chart_type == "bar"
)


def hex_to_rgb(hex_color):
    """'#1f77b4' -> (31, 119, 180)."""
    return tuple(int(hex_color[index:index + 2], 16) for index in (1, 3, 5))


def load_sample(chart_id):
    """The sample's RGB image and its ground truth."""
    ground_truth = ChartGroundTruth.load_json(SAMPLES_DIR / f"{chart_id}.json")
    with Image.open(SAMPLES_DIR / f"{chart_id}.png") as image:
        rgb = np.asarray(image.convert("RGB"))
    return rgb, ground_truth


def true_tick_calibration(rgb, plot_area, ground_truth):
    """Calibration from the found tick marks labelled with the true tick values (top to bottom)."""
    rows = find_y_tick_marks(rgb, plot_area)
    values = sorted(ground_truth.y_ticks, reverse=True)
    return fit_calibration([TickReading(pixel=row, value=value) for row, value in zip(rows, values)])


def test_there_are_bar_samples():
    assert len(BAR_SAMPLE_IDS) == 7


def test_color_distance_is_euclidean_in_rgb():
    assert color_distance((0, 0, 0), (3, 4, 0)) == pytest.approx(5.0)


BAR_COLOR = (31, 119, 180)


def synthetic_chart(bar_spans, bar_top_rows):
    """A white 200 x 300 image with black axes (left column 40, bottom row 170) and blue bars.

    The y axis runs from 0 at row 170.5 to 150 at row 20.5 (one value per pixel row).
    """
    rgb = np.full((200, 300, 3), 255, dtype=np.uint8)
    rgb[20:171, 40] = 0          # left axis
    rgb[170, 40:281] = 0         # bottom axis
    for (left, right), top_row in zip(bar_spans, bar_top_rows):
        rgb[top_row:170, left:right] = BAR_COLOR
    calibration = fit_calibration([TickReading(pixel=170.5, value=0.0), TickReading(pixel=20.5, value=150.0)])
    return rgb, calibration


def test_a_bar_color_covering_most_of_the_plot_is_not_taken_for_the_background():
    # Wide single-series bars cover more of the plot area than the white background does.
    rgb, _ = synthetic_chart([(44, 124), (128, 208), (212, 276)], [40, 60, 45])
    colors = find_mark_colors(rgb, find_plot_area(rgb))
    assert [color.rgb for color in colors] == [BAR_COLOR]


def test_a_bar_behind_a_semi_transparent_legend_is_read_up_to_its_top():
    rgb, calibration = synthetic_chart([(100, 140), (180, 220)], [60, 120])
    # A legend box (white at 80% opacity, gray frame) over the top of the first bar.
    box = rgb[30:91, 90:201].astype(float)
    rgb[30:91, 90:201] = np.round(0.8 * 255 + 0.2 * box).astype(np.uint8)
    rgb[30, 90:201] = rgb[90, 90:201] = rgb[30:91, 90] = rgb[30:91, 200] = (204, 204, 204)
    plot_area = find_plot_area(rgb)
    bars = detect_bars(rgb, plot_area, calibration, find_mark_colors(rgb, plot_area))
    # Bar tops at rows 60 and 120 are values 110.5 and 50.5 on this axis.
    assert [bar.value for bar in bars] == pytest.approx([110.5, 50.5], abs=0.25)


@pytest.mark.parametrize("chart_id", BAR_SAMPLE_IDS)
def test_one_mark_color_per_series(chart_id):
    rgb, ground_truth = load_sample(chart_id)
    colors = find_mark_colors(rgb, find_plot_area(rgb))
    assert len(colors) == len(ground_truth.series_names)
    for series_name in ground_truth.series_names:
        true_color = hex_to_rgb(ground_truth.series_colors[series_name])
        assert min(color_distance(color.rgb, true_color) for color in colors) <= 10


@pytest.mark.parametrize("chart_id", BAR_SAMPLE_IDS)
def test_every_bar_is_found_and_read_within_one_percent(chart_id):
    rgb, ground_truth = load_sample(chart_id)
    plot_area = find_plot_area(rgb)
    calibration = true_tick_calibration(rgb, plot_area, ground_truth)
    colors = find_mark_colors(rgb, plot_area)
    tick_columns = find_x_tick_marks(rgb, plot_area)
    bars = detect_bars(rgb, plot_area, calibration, colors, tick_columns)

    n_series, n_points = len(ground_truth.series_names), len(ground_truth.x_labels)
    assert len(bars) == n_series * n_points
    value_range = ground_truth.y_limits[1] - ground_truth.y_limits[0]
    for series_name in ground_truth.series_names:
        # The series is the color closest to its true color; categories follow the tick order.
        true_color = hex_to_rgb(ground_truth.series_colors[series_name])
        series_index = min(range(len(colors)), key=lambda index: color_distance(colors[index].rgb, true_color))
        series_bars = sorted((bar for bar in bars if bar.series_index == series_index),
                             key=lambda bar: bar.category_index)
        assert [bar.category_index for bar in series_bars] == list(range(n_points))
        for bar, true_value in zip(series_bars, ground_truth.values[series_name]):
            assert abs(bar.value - true_value) <= 0.01 * value_range
