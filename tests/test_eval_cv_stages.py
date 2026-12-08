"""Stage-by-stage scoring of CV readings against the ground truth of the demo chart val_0092."""

from dataclasses import replace
from pathlib import Path

import pytest

from chart_digitizer.cv_path.calibration import TickReading, fit_calibration
from chart_digitizer.cv_path.colors import MarkColor
from chart_digitizer.cv_path.pipeline import CvReading
from chart_digitizer.cv_path.plot_area import PlotArea
from chart_digitizer.eval.cv_stages import failure_type, hex_to_rgb, score_chart
from chart_digitizer.synth.ground_truth import ChartGroundTruth, value_to_pixel_y

GROUND_TRUTH = ChartGroundTruth.load_json(Path(__file__).resolve().parents[1] / "data" / "samples" / "val_0092.json")


def perfect_reading(ground_truth=GROUND_TRUTH, tick_scale=1.0):
    """A CvReading with exactly the true geometry and values (ticks optionally scaled)."""
    left, top, right, bottom = ground_truth.plot_bbox
    ticks = [TickReading(pixel=value_to_pixel_y(tick, ground_truth.plot_bbox, ground_truth.y_limits),
                         value=tick * tick_scale, text=label)
             for tick, label in zip(ground_truth.y_ticks, ground_truth.y_tick_labels)]
    names = [f"Series {index + 1}" for index in range(len(ground_truth.series_names))]
    return CvReading(
        chart_type="bar",
        plot_area=PlotArea(left, top, right, bottom, "axis lines", int(left), int(bottom)),
        y_ticks=ticks,
        calibration=fit_calibration(ticks),
        mark_colors=[MarkColor(hex_to_rgb(ground_truth.series_colors[name]), 100) for name in ground_truth.series_names],
        series_names=names,
        categories=list(ground_truth.x_labels),
        values={name: list(ground_truth.values[true_name]) for name, true_name in zip(names, ground_truth.series_names)},
    )


def category_centers(ground_truth=GROUND_TRUTH):
    """The true category centers (mean x of the marks of each category)."""
    columns = [[x for x, _ in ground_truth.mark_pixels[name]] for name in ground_truth.series_names]
    return [sum(values) / len(values) for values in zip(*columns)]


def test_a_perfect_reading_is_right_at_every_stage():
    chart_row, value_rows = score_chart(perfect_reading(), GROUND_TRUTH, category_centers())
    assert chart_row["plot_iou"] == pytest.approx(1.0)
    assert chart_row["ticks_read_right"] == chart_row["ticks_true"] == len(GROUND_TRUTH.y_ticks)
    assert chart_row["calibrated"] and chart_row["calibration_right"]
    assert chart_row["mark_count_match"]
    assert chart_row["values_within_2_pct"] == chart_row["marks_true"] == len(value_rows)
    assert chart_row["x_labels_right"] == len(GROUND_TRUTH.x_labels)
    assert failure_type(chart_row) == ""


def test_value_rows_carry_the_index_of_their_point():
    _, value_rows = score_chart(perfect_reading(), GROUND_TRUTH, category_centers())
    point_count = len(GROUND_TRUTH.x_labels)
    assert [row["point_index"] for row in value_rows] == list(range(point_count)) * len(GROUND_TRUTH.series_names)


def test_a_value_that_was_not_read_counts_as_a_full_error():
    reading = perfect_reading()
    reading.values["Series 1"][0] = None
    chart_row, value_rows = score_chart(reading, GROUND_TRUTH, category_centers())
    assert chart_row["values_within_2_pct"] == chart_row["marks_true"] - 1
    assert chart_row["mean_error_pct"] == pytest.approx(100.0 / chart_row["marks_true"], abs=0.01)
    assert value_rows[0]["read_value"] is None and not value_rows[0]["within_2_pct"]
    assert failure_type(chart_row) == "marks missing or extra"


def test_series_are_paired_by_color_not_by_their_order():
    reading = perfect_reading()
    reading = replace(reading, mark_colors=reading.mark_colors[::-1], series_names=reading.series_names[::-1])
    chart_row, _ = score_chart(reading, GROUND_TRUTH, category_centers())
    assert chart_row["values_within_2_pct"] == chart_row["marks_true"]


def test_tick_labels_read_ten_times_too_large_are_a_wrong_calibration():
    reading = perfect_reading(tick_scale=10.0)
    reading.values = {name: [value * 10 for value in values] for name, values in reading.values.items()}
    chart_row, _ = score_chart(reading, GROUND_TRUTH, category_centers())
    assert chart_row["calibrated"] and not chart_row["calibration_right"]
    assert chart_row["ticks_read_right"] == 1   # only 0.00 is still right
    assert failure_type(chart_row) == "wrong calibration (tick labels misread)"


def test_a_calibration_off_by_one_percent_of_the_range_is_not_right():
    reading = perfect_reading()
    shifted = [replace(tick, value=tick.value + 0.02) for tick in reading.y_ticks]   # 1% of 0-2
    reading = replace(reading, y_ticks=shifted, calibration=fit_calibration(shifted))
    chart_row, _ = score_chart(reading, GROUND_TRUTH, category_centers())
    assert chart_row["calibrated"] and not chart_row["calibration_right"]
    assert chart_row["calibration_max_error_pct"] == pytest.approx(1.0, abs=0.01)


def test_one_read_color_is_paired_with_one_true_series_only():
    # Two true series in close grays; one read gray within reach of both goes to one only.
    ground_truth = replace(GROUND_TRUTH, series_colors={"Online": "#7f7f7f", "Retail": "#8f8f8f"})
    reading = replace(perfect_reading(), mark_colors=[MarkColor((140, 140, 140), 100)], series_names=["Series 1"],
                      values={"Series 1": list(GROUND_TRUTH.values["Online"])})
    _, value_rows = score_chart(reading, ground_truth, category_centers())
    paired = {row["series"] for row in value_rows if row["read_value"] is not None}
    assert paired == {"Retail"}   # (140, 140, 140) is nearer to #8f8f8f (143)
