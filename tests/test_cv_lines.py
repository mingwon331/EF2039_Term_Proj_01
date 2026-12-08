"""CV path for line charts: line colors, x positions and the values at the vertices."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from chart_digitizer.cv_path.axis_text import TextBox
from chart_digitizer.cv_path.calibration import AxisCalibration
from chart_digitizer.cv_path.colors import (
    MarkColor,
    color_distance,
    drop_blends,
    drop_edge_colors,
    find_line_colors,
    straight_line_mask,
)
from chart_digitizer.cv_path.lines import detect_line_points, fill_even_spacing, legend_exclusions
from chart_digitizer.cv_path.pipeline import load_rgb
from chart_digitizer.cv_path.plot_area import PlotArea, find_plot_area

SAMPLES_DIR = Path(__file__).resolve().parents[1] / "data" / "samples"
SAMPLE_LINE_CHARTS = ["sample_0001", "sample_0003", "sample_0005", "sample_0007", "sample_0009", "sample_0011"]
WHITE = (255, 255, 255)


# --- Line colors -----------------------------------------------------------------------------

def test_grid_lines_are_masked_but_a_diagonal_series_is_not():
    region = np.full((40, 60, 3), 255, dtype=np.uint8)
    region[10, :] = (200, 200, 200)            # horizontal grid line
    region[:, 30] = (200, 200, 200)            # vertical grid line
    for step in range(40):                     # a series line across both
        region[step, step] = (31, 119, 180)
    mask = straight_line_mask(region, WHITE)
    assert mask[10, :].sum() == 59 and mask[:, 30].sum() == 39   # all but the series pixel on each
    assert not mask[np.arange(40), np.arange(40)].any()
    assert mask.sum() == 59 + 39 - 1


def test_a_lighter_mix_of_a_line_color_and_the_background_is_dropped_as_a_blend():
    gray, edge, dark = MarkColor((166, 166, 166), 2000), MarkColor((212, 212, 212), 900), MarkColor((103, 103, 103), 1800)
    assert drop_blends([gray, edge, dark], WHITE) == [gray, dark]


def test_a_light_series_as_frequent_as_a_dark_one_is_not_a_blend():
    # #a5a5a5 lies between #666666 and white, but a blend has far fewer pixels than its line.
    dark, light = MarkColor((102, 102, 102), 2000), MarkColor((165, 165, 165), 1500)
    assert drop_blends([dark, light], WHITE) == [dark, light]


def test_a_color_found_only_along_the_edges_of_a_stronger_line_is_dropped():
    region = np.full((80, 100, 3), 255, dtype=np.uint8)
    blue, blue_edge, red = (31, 119, 180), (143, 187, 217), (214, 39, 40)
    region[20:23, 5:95] = blue
    region[[19, 23], 5:95] = blue_edge          # anti-aliased edge rows of the blue line
    region[50:53, 5:95] = red                   # a second line, away from the blue one
    colors = [MarkColor(blue, 270), MarkColor(blue_edge, 180), MarkColor(red, 250)]
    assert drop_edge_colors(region, colors, WHITE) == [colors[0], colors[2]]


@pytest.mark.parametrize("chart_id", SAMPLE_LINE_CHARTS)
def test_the_line_colors_of_the_sample_charts_are_the_series_colors(chart_id):
    ground_truth = json.loads((SAMPLES_DIR / f"{chart_id}.json").read_text(encoding="utf-8"))
    true_colors = [tuple(int(hex_color[index:index + 2], 16) for index in (1, 3, 5))
                   for hex_color in ground_truth["series_colors"].values()]
    rgb = load_rgb(SAMPLES_DIR / f"{chart_id}.png")
    found = find_line_colors(rgb, find_plot_area(rgb))
    assert len(found) == len(true_colors)
    for true_color in true_colors:
        assert min(color_distance(true_color, color.rgb) for color in found) <= 12


# --- x positions -------------------------------------------------------------------------------

def test_missing_x_positions_are_filled_from_the_even_spacing():
    assert fill_even_spacing([100.0, 150.0, 250.0, 300.0]) == pytest.approx([100, 150, 200, 250, 300])
    assert fill_even_spacing([100.0, 150.0, 300.0, 350.0]) == pytest.approx([100, 150, 200, 250, 300, 350])
    assert fill_even_spacing([100.0, 150.0, 200.0]) == pytest.approx([100, 150, 200])


# --- Values at the vertices --------------------------------------------------------------------

BLUE, RED = (31, 119, 180), (214, 39, 40)
VERTICES_X = [40, 100, 160, 220, 280]
VERTICES_Y = [150, 60, 120, 40, 100]
PLOT_AREA = PlotArea(left=10.0, top=10.0, right=310.0, bottom=190.0, method="axis lines",
                     left_axis_column=10, bottom_axis_row=190)
IDENTITY = AxisCalibration(slope=1.0, intercept=0.0, r_squared=1.0, ticks_used=(), ticks_rejected=(), residuals=())


def two_line_chart():
    """Blue through the vertices, with a dash gap around x = 160; red drawn over it, through blue's vertex there."""
    image = np.full((200, 320, 3), 255, dtype=np.uint8)
    cv2.polylines(image, [np.array(list(zip(VERTICES_X, VERTICES_Y)), dtype=np.int32)], False, BLUE,
                  thickness=2, lineType=cv2.LINE_AA)
    gap = image[:, 150:171]
    gap[np.linalg.norm(gap.astype(float) - BLUE, axis=2) < 120] = 255
    red_vertices = [(40, 30), (100, 170), (160, 120), (220, 175), (280, 20)]
    cv2.polylines(image, [np.array(red_vertices, dtype=np.int32)], False, RED, thickness=2, lineType=cv2.LINE_AA)
    return image


def test_the_values_at_the_vertices_come_from_the_segments_around_them():
    colors = [MarkColor(BLUE, 500), MarkColor(RED, 500)]
    kept, points = detect_line_points(two_line_chart(), PLOT_AREA, IDENTITY, colors, [x + 0.5 for x in VERTICES_X])
    assert kept == colors
    blue = sorted((point for point in points if point.series_index == 0), key=lambda point: point.point_index)
    assert [point.point_index for point in blue] == [0, 1, 2, 3, 4]
    # A pixel row y of cv2 is centered at y + 0.5; the vertex at x = 160 is hidden by the gap and by red.
    assert [point.value for point in blue] == pytest.approx([y + 0.5 for y in VERTICES_Y], abs=1.0)


def test_a_color_seen_at_few_x_positions_is_not_a_series():
    image = two_line_chart()
    cv2.rectangle(image, (230, 15), (300, 45), (120, 200, 120), thickness=1)   # a frame-like mark near one position
    colors = [MarkColor(BLUE, 500), MarkColor(RED, 500), MarkColor((120, 200, 120), 200)]
    kept, points = detect_line_points(image, PLOT_AREA, IDENTITY, colors, [x + 0.5 for x in VERTICES_X])
    assert kept == colors[:2]
    assert {point.series_index for point in points} == {0, 1}


# --- Legends inside the plot --------------------------------------------------------------------

def test_a_legend_label_excludes_itself_and_the_sample_stroke_left_of_it():
    label = TextBox(text="Team A", confidence=0.9, left=200.0, top=20.0, right=250.0, bottom=32.0,
                    corners=((200, 20), (250, 20), (250, 32), (200, 32)))
    ((left, top, right, bottom),) = legend_exclusions([label])
    assert left <= 200 - 2.8 * 12 and right >= 250        # the sample: 2.8 label heights to the left
    assert top < 20 and bottom > 32 and bottom - top <= 2.5 * 12


def test_a_legend_sample_over_a_hidden_segment_is_not_taken_for_the_line():
    image = two_line_chart()
    columns = image[:, 226:275]
    columns[np.linalg.norm(columns.astype(float) - BLUE, axis=2) < 120] = 255   # the line under the legend
    cv2.line(image, (230, 25), (262, 25), BLUE, thickness=2, lineType=cv2.LINE_AA)  # the legend's blue sample
    colors = [MarkColor(BLUE, 500), MarkColor(RED, 500)]
    _, points = detect_line_points(image, PLOT_AREA, IDENTITY, colors, [x + 0.5 for x in VERTICES_X],
                                   exclusions=[(225.0, 15.0, 300.0, 35.0)])
    blue = {point.point_index: point.value for point in points if point.series_index == 0}
    assert sorted(blue) == [0, 1, 2, 3]                    # the last point is hidden: not read
    assert [blue[index] for index in range(4)] == pytest.approx([y + 0.5 for y in VERTICES_Y[:4]], abs=1.0)


def test_the_light_edges_of_a_darker_gray_line_are_not_taken_for_a_lighter_gray_series():
    # Light gray (166) is hidden on its last segment; the edges of the dark gray line below are
    # the same light gray, but they touch the dark line, so they are not the light series.
    image = np.full((200, 320, 3), 255, dtype=np.uint8)
    light, dark = (166, 166, 166), (103, 103, 103)
    cv2.polylines(image, [np.array(list(zip(VERTICES_X, VERTICES_Y)), dtype=np.int32)], False, light,
                  thickness=2, lineType=cv2.LINE_AA)
    image[:, 226:300] = 255                                                       # hidden last segment
    cv2.polylines(image, [np.array([(40, 180), (100, 175), (160, 170), (220, 165), (280, 160)], dtype=np.int32)],
                  False, dark, thickness=2, lineType=cv2.LINE_AA)
    colors = [MarkColor(light, 500), MarkColor(dark, 500)]
    _, points = detect_line_points(image, PLOT_AREA, IDENTITY, colors, [x + 0.5 for x in VERTICES_X])
    light_points = {point.point_index: point.value for point in points if point.series_index == 0}
    assert 4 not in light_points or abs(light_points[4] - 100.5) <= 1.0           # never the dark line's edge
    assert light_points[3] == pytest.approx(40.5, abs=1.0)
