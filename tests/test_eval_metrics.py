"""Tests for the per-value and per-chart evaluation, the summary table and the selection rule."""

from types import SimpleNamespace

import pandas as pd
import pytest

from chart_digitizer.eval.metrics import (error_concentration, evaluate_chart, robustness_check, select_model,
                                        summarize)

# A two-series bar chart; the y axis spans 0-50, so an error of 1 is 2% of the range.
BAR_CHART = SimpleNamespace(
    chart_id="val_0000", chart_type="bar", series_names=["A", "B"], x_labels=["Mon", "Tue"],
    values={"A": [10.0, 20.0], "B": [30.0, 40.0]}, y_limits=(0.0, 50.0),
)
LINE_CHART = SimpleNamespace(
    chart_id="val_0001", chart_type="line", series_names=["S"], x_labels=["1", "2"],
    values={"S": [1.0, 2.0]}, y_limits=(0.0, 10.0),
)


def test_evaluate_chart_gives_one_row_per_true_value():
    prediction = {"first": {"Mon": 11.0, "Tue": 20.0}, "second": {"Mon": 30.0}}
    value_rows, chart_row = evaluate_chart("m", BAR_CHART, prediction, parsed=True, seconds=2.5)

    errors = {(row["series"], row["x_label"]): row["norm_error_pct"] for row in value_rows}
    assert errors == {("A", "Mon"): pytest.approx(2.0), ("A", "Tue"): 0.0, ("B", "Mon"): 0.0, ("B", "Tue"): None}
    missing_row = value_rows[-1]
    assert missing_row["match_method"] == "missing" and missing_row["pred_value"] is None
    assert value_rows[0]["pred_series"] == "first" and value_rows[0]["y_range"] == 50.0
    assert chart_row == {
        "model": "m", "chart_id": "val_0000", "chart_type": "bar", "n_series": 2, "n_points": 2,
        "parsed": True, "count_match": False, "n_values": 4, "n_matched": 3, "seconds": 2.5,
        "device": "CPU", "truncated": False,
    }


def test_a_reading_cut_at_the_token_limit_is_marked_in_its_chart_row():
    _, chart_row = evaluate_chart("m", BAR_CHART, {"x": {"Mon": 10.0}}, parsed=True, seconds=1.0, truncated=True)
    assert chart_row["truncated"] is True


def test_matching_counts_are_a_count_match():
    prediction = {"x": {"Mon": 10.0, "Tue": 20.0}, "y": {"Mon": 30.0, "Tue": 40.0}}
    _, chart_row = evaluate_chart("m", BAR_CHART, prediction, parsed=True, seconds=1.0)
    assert chart_row["count_match"] and chart_row["n_matched"] == 4


def test_each_value_row_says_how_its_own_point_was_paired():
    # "Tue" read as "Tux": only that point is paired by similarity; "Mon" keeps its label.
    prediction = {"first": {"Mon": 10.0, "Tux": 20.0}, "second": {"Mon": 30.0, "Tue": 40.0}}
    value_rows, _ = evaluate_chart("m", BAR_CHART, prediction, parsed=True, seconds=1.0)
    assert [row["match_method"] for row in value_rows] == ["label", "fuzzy", "label", "label"]


def test_an_unparsed_reading_leaves_every_value_missing():
    value_rows, chart_row = evaluate_chart("m", BAR_CHART, {}, parsed=False, seconds=9.0)
    assert [row["match_method"] for row in value_rows] == ["missing"] * 4
    assert not chart_row["parsed"] and not chart_row["count_match"] and chart_row["n_matched"] == 0


def test_summary_per_model_and_chart_type():
    bar_values, bar_chart = evaluate_chart(
        "m", BAR_CHART, {"first": {"Mon": 11.0, "Tue": 20.0}, "second": {"Mon": 30.0}}, parsed=True, seconds=2.0)
    line_values, line_chart = evaluate_chart("m", LINE_CHART, {}, parsed=False, seconds=4.0)

    summary = summarize([bar_chart, line_chart], bar_values + line_values).set_index(["model", "chart_type"])

    bar_row = summary.loc[("m", "bar")]
    assert bar_row["charts"] == 1
    assert bar_row["parse_success_pct"] == 100.0
    assert bar_row["count_match_pct"] == 0.0
    assert bar_row["coverage_pct"] == pytest.approx(75.0)
    assert bar_row["mean_error_pct"] == pytest.approx(2.0 / 3)
    assert bar_row["median_error_pct"] == 0.0
    assert bar_row["within_2_pct"] == pytest.approx(75.0)  # the missing value is not within 2%
    assert bar_row["within_5_pct"] == pytest.approx(75.0)
    assert bar_row["capped_mean_error_pct"] == pytest.approx((2.0 + 0.0 + 0.0 + 100.0) / 4)
    all_row = summary.loc[("m", "all")]
    assert all_row["charts"] == 2
    assert all_row["parse_success_pct"] == 50.0
    assert all_row["coverage_pct"] == pytest.approx(50.0)  # 3 of 6 true values
    assert all_row["within_2_pct"] == pytest.approx(50.0)
    assert all_row["seconds_per_chart"] == 3.0
    assert all_row["capped_mean_error_pct"] == pytest.approx((2.0 + 100.0 * 3) / 6)
    assert summary.loc[("m", "bar"), "device"] == "CPU"
    assert pd.isna(summary.loc[("m", "line"), "mean_error_pct"])


def summary_of(*models):
    """A summary table with only the columns the selection rule reads ('all' rows).

    Each model is (name, parse success %, capped mean error %, seconds per chart[, device]).
    """
    return pd.DataFrame([
        {"model": model[0], "chart_type": "all", "parse_success_pct": model[1], "capped_mean_error_pct": model[2],
         "seconds_per_chart": model[3], "device": model[4] if len(model) > 4 else "CPU"}
        for model in models
    ])


def test_selection_takes_the_lowest_capped_mean_error_among_models_that_parse_90_percent():
    summary = summary_of(("a", 100.0, 3.0, 10.0), ("b", 80.0, 1.0, 5.0), ("c", 95.0, 4.0, 2.0))
    chosen, reason = select_model(summary)
    assert chosen == "a"
    assert "b" in reason and "80" in reason  # the excluded model is named with its parse rate


def test_selection_takes_the_faster_model_within_half_a_point():
    chosen, reason = select_model(summary_of(("a", 100.0, 3.0, 10.0), ("c", 95.0, 3.4, 2.0)))
    assert chosen == "c"
    assert "faster" in reason


def test_selection_reason_uses_display_names():
    _, reason = select_model(summary_of(("unichart", 100.0, 2.0, 15.0)), display_name=str.upper)
    assert reason.startswith("UNICHART has the lowest capped mean error")


def test_selection_ranks_by_the_capped_mean_not_the_plain_mean():
    # Day 1 on the validation charts: one chart read without decimal points (150 for 1.50)
    # gave DePlot the higher plain mean, although its values were better almost everywhere.
    summary = pd.DataFrame([
        {"model": "deplot", "chart_type": "all", "parse_success_pct": 100.0, "mean_error_pct": 32.71,
         "capped_mean_error_pct": 4.39, "seconds_per_chart": 13.5, "device": "CPU"},
        {"model": "unichart", "chart_type": "all", "parse_success_pct": 99.2, "mean_error_pct": 24.83,
         "capped_mean_error_pct": 12.86, "seconds_per_chart": 17.3, "device": "CPU"},
    ])
    chosen, reason = select_model(summary)
    assert chosen == "deplot"
    assert "4.39%" in reason


def test_selection_without_an_eligible_model():
    chosen, reason = select_model(summary_of(("a", 50.0, 1.0, 1.0)))
    assert chosen is None
    assert "90" in reason


def test_capped_mean_limits_each_error_to_the_full_axis_range():
    chart = SimpleNamespace(chart_id="val_0002", chart_type="line", series_names=["S"], x_labels=["a", "b"],
                            values={"S": [1.0, 1.5]}, y_limits=(0.0, 2.0))
    # 150 read for 1.50 on a 0-2 axis is an error of 7,425% of the range; capped it counts 100%.
    values, chart_row = evaluate_chart("m", chart, {"S": {"a": 1.0, "b": 150.0}}, parsed=True, seconds=1.0)
    row = summarize([chart_row], values).set_index("chart_type").loc["all"]
    assert row["mean_error_pct"] == pytest.approx(7425.0 / 2)
    assert row["capped_mean_error_pct"] == pytest.approx(50.0)


def test_speed_breaks_a_tie_only_between_models_measured_on_the_same_device():
    # OneChart was timed on a Colab GPU; its seconds say nothing about CPU speed.
    summary = summary_of(("unichart", 100.0, 3.0, 15.0, "CPU"), ("onechart", 100.0, 3.3, 0.8, "GPU (Tesla T4)"))
    chosen, reason = select_model(summary)
    assert chosen == "unichart"
    assert "not comparable" in reason


def test_robustness_check_names_the_winner_of_each_other_criterion():
    summary = pd.DataFrame([
        {"model": "deplot", "chart_type": "all", "mean_error_pct": 32.7, "median_error_pct": 0.5,
         "within_2_pct": 90.0, "within_5_pct": 80.0},
        {"model": "unichart", "chart_type": "all", "mean_error_pct": 24.8, "median_error_pct": 0.2,
         "within_2_pct": 70.0, "within_5_pct": 85.0},
    ])
    lines = robustness_check(summary, display_name=str.upper)
    assert lines == [
        "Lowest mean error: UNICHART (24.80%)",
        "Lowest median error: UNICHART (0.20%)",
        "Most values within 2% of the range: DEPLOT (90.0%)",
        "Most values within 5% of the range: UNICHART (85.0%)",
    ]


def test_error_concentration_names_the_chart_that_decides_the_mean():
    value_rows = [
        {"model": "m", "chart_id": "val_0000", "norm_error_pct": 1.0},
        {"model": "m", "chart_id": "val_0000", "norm_error_pct": 3.0},
        {"model": "m", "chart_id": "val_0001", "norm_error_pct": 7425.0},
        {"model": "m", "chart_id": "val_0001", "norm_error_pct": None},  # missing values do not count
        {"model": "n", "chart_id": "val_0000", "norm_error_pct": 0.0},
    ]
    lines = error_concentration(value_rows, display_name=str.upper)
    assert lines == [
        "M: val_0001 holds 99.9% of the summed error; mean error without it 2.00% (with it 2476.33%)",
        "N: val_0000 holds 0.0% of the summed error; mean error without it n/a (with it 0.00%)",
    ]
