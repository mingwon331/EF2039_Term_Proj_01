"""The final evaluation's pieces: value errors with missing values, and a held-out report's counts read back."""

import math

import numpy as np


def test_value_errors_count_a_missing_value_at_the_cap_and_outside_both_tolerances():
    from scripts.evaluate_final import error_summary

    summary = error_summary(np.array([0.5, 3.0, np.nan, 250.0]), missing_extra=1)
    assert summary["values"] == 5 and summary["missing"] == 2
    assert math.isclose(summary["mean"], 84.5) and summary["median"] == 3.0
    assert math.isclose(summary["capped_mean"], (0.5 + 3.0 + 100.0 * 3) / 5)
    assert summary["within_2"] == 0.2 and summary["within_5"] == 0.4


def test_the_counts_of_a_held_out_flag_report_are_read_back_by_chart_type():
    from scripts.evaluate_final import parse_flag_table

    report = "\n".join([
        "| Chart type | Charts | Rows | Errors caught (TP) | False alarms (FP) | Missed errors (FN) "
        "| Correct, no flag (TN) | Precision |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        "| All | 120 | 2093 | 74 | 87 | 3 | 1929 | 46.0% |",
        "| bar | 60 | 870 | 26 | 44 | 0 | 800 | 37.1% |"])
    assert parse_flag_table(report) == {"All": (120, 2093, 74, 87, 3, 1929), "bar": (60, 870, 26, 44, 0, 800)}
