"""Scoring the cross-check flags: which reported values are wrong, and precision/recall over tau."""

import math

import pytest

from chart_digitizer.crosscheck.compare import CheckedValue, cross_check
from chart_digitizer.eval.flags import choose_tau, flagged_at, label_values, reasons_at, sweep


def cv_reading(values, categories, value_range=(0.0, 50.0)):
    """A CV reading in its JSON form, with the fields the cross-check uses."""
    return {
        "series_names": list(values),
        "categories": list(categories),
        "values": {name: list(series_values) for name, series_values in values.items()},
        "calibration": {"r_squared": 1.0,
                        "ticks_used": [{"pixel": 10.0 * index, "value": 0.0, "confidence": 0.9} for index in range(5)]},
        "value_range": list(value_range),
    }


def checked_value(disagreement_pct, reasons=()):
    """A CheckedValue with only the fields the flag scoring reads."""
    return CheckedValue("Sales", "Series 1", "A", 10.0, 10.0, disagreement_pct, tuple(reasons))


def labels_by_x(checked, labels):
    """{x label: TruthLabel}."""
    return {value.x_label: label for value, label in zip(checked, labels)}


def test_a_deplot_value_is_wrong_beyond_two_percent_of_the_y_range_or_without_a_true_value():
    ground_truth = {"Sales": {"A": 10.0, "B": 20.0}}
    deplot = {"Sales": {"A": 10.5, "B": 22.0, "C": 5.0}}
    checked = cross_check(deplot, True, cv_reading({"Series 1": [10.4, 21.9]}, ["A", "B"]), tau_pct=5.0)
    labels, uncovered = label_values(checked, deplot, cv_reading({"Series 1": [10.4, 21.9]}, ["A", "B"]),
                                     ground_truth, y_range=50.0)
    by_x = labels_by_x(checked, labels)
    assert by_x["A"].true_value == 10.0 and by_x["A"].error_pct == pytest.approx(1.0) and not by_x["A"].wrong
    assert by_x["B"].error_pct == pytest.approx(4.0) and by_x["B"].wrong
    assert by_x["C"].true_value is None and by_x["C"].error_pct is None and by_x["C"].wrong
    assert uncovered == 0


def test_a_cv_value_that_deplot_missed_is_wrong_and_a_cv_value_without_a_true_value_is_not():
    ground_truth = {"Sales": {"A": 10.0, "B": 20.0, "C": 30.0}}
    deplot = {"Sales": {"A": 10.0, "B": 20.0}}
    reading = cv_reading({"Series 1": [10.0, 20.0, 30.0, 45.0]}, ["A", "B", "C", "D"])
    checked = cross_check(deplot, True, reading, tau_pct=5.0)
    labels, uncovered = label_values(checked, deplot, reading, ground_truth, y_range=50.0)
    by_x = labels_by_x(checked, labels)
    assert by_x["C"].true_value == 30.0 and by_x["C"].error_pct is None and by_x["C"].wrong
    assert by_x["D"].true_value is None and not by_x["D"].wrong
    assert not by_x["A"].wrong and not by_x["B"].wrong
    assert uncovered == 0


def test_a_true_value_missed_by_both_paths_has_no_row_and_is_counted():
    ground_truth = {"Sales": {"A": 10.0, "B": 20.0}}
    deplot = {"Sales": {"A": 10.0}}
    reading = cv_reading({"Series 1": [10.0]}, ["A"])
    checked = cross_check(deplot, True, reading, tau_pct=5.0)
    labels, uncovered = label_values(checked, deplot, reading, ground_truth, y_range=50.0)
    assert len(labels) == 1 and not labels[0].wrong
    assert uncovered == 1


def test_a_value_is_flagged_at_tau_by_its_other_reasons_or_a_disagreement_above_tau():
    assert flagged_at(checked_value(4.0, ["disagreement"]), 3.0)
    assert not flagged_at(checked_value(4.0, ["disagreement"]), 5.0)
    assert flagged_at(checked_value(1.0, ["outside_axis"]), 10.0)
    assert flagged_at(checked_value(None, ["one_path"]), 10.0)
    assert not flagged_at(checked_value(None), 0.5)


def test_the_reasons_at_tau_put_the_disagreement_first_when_it_is_above_tau():
    assert reasons_at(checked_value(4.0, ["disagreement", "outside_axis"]), 5.0) == ("outside_axis",)
    assert reasons_at(checked_value(4.0, ["outside_axis"]), 3.0) == ("disagreement", "outside_axis")
    assert reasons_at(checked_value(None, ["one_path"]), 0.5) == ("one_path",)


def test_the_sweep_counts_flagged_against_wrong_values_at_every_tau():
    values = [checked_value(1.0), checked_value(3.0), checked_value(6.0), checked_value(None, ["one_path"])]
    wrong = [False, True, True, False]
    at_2, at_5 = sweep(values, wrong, [2.0, 5.0])
    assert (at_2.true_positives, at_2.false_positives, at_2.false_negatives, at_2.true_negatives) == (2, 1, 0, 1)
    assert at_2.precision == pytest.approx(2 / 3) and at_2.recall == 1.0 and at_2.f1 == pytest.approx(0.8)
    assert (at_5.true_positives, at_5.false_positives, at_5.false_negatives, at_5.true_negatives) == (1, 1, 1, 1)
    assert at_5.f1 == pytest.approx(0.5)
    assert choose_tau([at_2, at_5]).tau_pct == 2.0


def test_tau_is_chosen_by_f1_and_the_larger_tau_wins_a_tie():
    rows = sweep([checked_value(1.0), checked_value(8.0)], [False, True], [2.0, 5.0])
    assert [row.f1 for row in rows] == [1.0, 1.0]
    assert choose_tau(rows).tau_pct == 5.0


def test_with_nothing_flagged_precision_is_undefined_and_f1_is_zero():
    (row,) = sweep([checked_value(1.0), checked_value(2.0)], [False, True], [5.0])
    assert row.flagged == 0 and math.isnan(row.precision) and row.recall == 0.0 and row.f1 == 0.0


def test_a_reason_can_be_taken_out_to_measure_what_it_adds():
    from chart_digitizer.eval.flags import without_reasons

    both = CheckedValue("Sales", "Series 1", "A", 10.0, 10.0, 0.0, ("duplicate_label_mismatch", "one_path"))
    alone = CheckedValue("Sales", "Series 1", "B", 10.0, 10.0, 0.0, ("duplicate_label_mismatch",))
    kept, unflagged = without_reasons([both, alone], ("duplicate_label_mismatch",))
    assert kept.reasons == ("one_path",) and kept.x_label == "A"
    assert not flagged_at(unflagged, 2.0)
