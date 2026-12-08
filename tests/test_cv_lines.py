"""CV path for line charts: the line colors."""

import json
from pathlib import Path

import numpy as np
import pytest

from chart_digitizer.cv_path.colors import (
    MarkColor,
    color_distance,
    drop_blends,
    drop_edge_colors,
    find_line_colors,
    straight_line_mask,
)
from chart_digitizer.cv_path.pipeline import load_rgb
from chart_digitizer.cv_path.plot_area import find_plot_area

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
