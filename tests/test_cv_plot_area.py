"""Plot area and tick marks found in the committed sample charts, checked against their ground truth.

The ground truth is used here for scoring only; the functions under test see the image alone.
"""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from chart_digitizer.cv_path.plot_area import box_iou, find_plot_area, find_x_tick_marks, find_y_tick_marks
from chart_digitizer.synth.ground_truth import ChartGroundTruth, value_to_pixel_y

SAMPLES_DIR = Path(__file__).resolve().parents[1] / "data" / "samples"
SAMPLE_IDS = sorted(path.stem for path in SAMPLES_DIR.glob("*.json"))


def load_sample(chart_id):
    """The sample's RGB image and its ground truth."""
    ground_truth = ChartGroundTruth.load_json(SAMPLES_DIR / f"{chart_id}.json")
    with Image.open(SAMPLES_DIR / f"{chart_id}.png") as image:
        rgb = np.asarray(image.convert("RGB"))
    return rgb, ground_truth


def test_box_iou_of_two_overlapping_boxes():
    assert box_iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
    assert box_iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(50 / 150)
    assert box_iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0


@pytest.mark.parametrize("chart_id", SAMPLE_IDS)
def test_the_plot_area_is_the_axes_box(chart_id):
    rgb, ground_truth = load_sample(chart_id)
    plot_area = find_plot_area(rgb)
    assert plot_area.method == "axis lines"
    assert box_iou(plot_area.box, ground_truth.plot_bbox) >= 0.97
    for found_edge, true_edge in zip(plot_area.box, ground_truth.plot_bbox):
        assert abs(found_edge - true_edge) <= 1.5


def test_a_marker_drawn_over_the_bottom_axis_does_not_hide_it():
    # A gray line marker sitting on the bottom axis splits the axis's dark pixels in two
    # (train_0175 had one); the plot area must still end at the bottom axis.
    rgb, ground_truth = load_sample("sample_0001")
    left, top, right, bottom = ground_truth.plot_bbox
    marked = rgb.copy()
    rows, columns = np.ogrid[:rgb.shape[0], :rgb.shape[1]]
    center_x = int(left + 0.5 * (right - left))
    marker = (rows - int(bottom)) ** 2 + (columns - center_x) ** 2 <= 9 ** 2
    marked[marker] = (127, 127, 127)
    plot_area = find_plot_area(marked)
    for found_edge, true_edge in zip(plot_area.box, ground_truth.plot_bbox):
        assert abs(found_edge - true_edge) <= 1.5


@pytest.mark.parametrize("chart_id", SAMPLE_IDS)
def test_every_y_tick_mark_is_found_at_its_row(chart_id):
    rgb, ground_truth = load_sample(chart_id)
    tick_rows = find_y_tick_marks(rgb, find_plot_area(rgb))
    true_rows = sorted(value_to_pixel_y(tick, ground_truth.plot_bbox, ground_truth.y_limits)
                       for tick in ground_truth.y_ticks)
    assert len(tick_rows) == len(true_rows)
    assert np.max(np.abs(np.asarray(tick_rows) - true_rows)) <= 1.0


@pytest.mark.parametrize("chart_id", SAMPLE_IDS)
def test_every_x_tick_mark_is_found_at_its_category(chart_id):
    rgb, ground_truth = load_sample(chart_id)
    tick_columns = find_x_tick_marks(rgb, find_plot_area(rgb))
    # A category's center is the mean x of its marks over all series (bars sit symmetrically).
    true_columns = np.mean([[x for x, _ in ground_truth.mark_pixels[name]]
                            for name in ground_truth.series_names], axis=0)
    assert len(tick_columns) == len(true_columns)
    assert np.max(np.abs(np.asarray(tick_columns) - true_columns)) <= 1.0
