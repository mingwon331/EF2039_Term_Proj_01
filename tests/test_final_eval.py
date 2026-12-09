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


def test_a_cv_only_row_whose_true_value_deplot_reads_in_another_row_is_not_scored_again():
    from chart_digitizer.eval.flags import scored_once

    deplot = [10.5, np.nan, np.nan, 20.4, 5.0]
    truth = [10.0, 20.0, 30.0, 20.0, np.nan]
    wrong = [0, 0, 1, 0, 1]
    # Row 2 stands for the 20 that row 4 reads (not wrong); row 3 for a 30 DePlot missed.
    assert list(scored_once(deplot, truth, wrong)) == [True, False, True, True, False]


def test_the_value_errors_count_every_true_value_once_and_score_the_cv_path_on_its_own():
    import pandas as pd

    from scripts.evaluate_final import error_summary, value_errors

    records = pd.DataFrame({"true_chart_type": ["bar"] * 4, "deplot_value": [10.5, np.nan, np.nan, 20.4],
                            "cv_value": [10.0, 20.0, 31.0, np.nan], "true_value": [10.0, 20.0, 30.0, 20.0],
                            "true_y_range": [100.0] * 4, "wrong": [0, 0, 1, 0]})
    flags = np.array([False, True, True, False])
    cv_errors = {"All": np.array([0.0, 1.0, np.nan]), "bar": np.array([0.0, 1.0, np.nan]), "line": np.array([])}
    summaries, errors = value_errors(records, flags, {"All": 1, "bar": 1, "line": 0}, cv_errors)
    deplot, fused = summaries["bar"]["DePlot"], summaries["bar"]["fused"]
    # Truths 10, 20, 30 and one no row stands for: DePlot misses 30 and that one; 20 counts once.
    assert deplot["values"] == 4 and deplot["missing"] == 2
    assert fused["values"] == 4 and fused["missing"] == 1 and fused["within_2"] == 0.75
    assert summaries["bar"]["CV path"] == error_summary(cv_errors["bar"])
    assert len(errors["DePlot"]) == 4 and len(errors["CV path"]) == 3


def test_two_runs_per_value_records_are_compared_column_by_column():
    import pandas as pd

    from scripts.rerun_test_flags import compare_records

    before = pd.DataFrame({"chart_id": ["a", "b"], "series": ["S", "S"], "x_label": ["1", "2"],
                           "cv_value": [1.0, 2.0], "reasons": ["", "one_path"], "min_ocr_confidence": [0.9, 0.5]})
    assert compare_records(before, before.copy()) == []
    assert compare_records(before, before.assign(min_ocr_confidence=[0.9, 0.8])) == [("min_ocr_confidence", 1, 0.3)]
    assert compare_records(before, before.assign(reasons=["", ""])) == [("reasons", 1, None)]
    assert compare_records(before, before.iloc[:1]) == [("rows", 2, 1)]
