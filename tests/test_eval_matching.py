"""Tests for matching predicted tables to the ground truth (series and points)."""

import pytest

from chart_digitizer.eval.matching import match_points, match_series, normalize_label


@pytest.mark.parametrize("label, normalized", [
    ("  Jan ", "jan"),
    ("Product   A", "product a"),
    ("1997.0", "1997"),
    ("1997", "1997"),
    ("2.50", "2.5"),
    ("Q1 2001", "q1 2001"),
])
def test_normalize_label(label, normalized):
    assert normalize_label(label) == normalized


def test_points_are_matched_by_label_in_any_order_and_case():
    pairs, method = match_points({"Jan": 1.0, "Feb": 2.0}, {"feb": 2.1, "JAN ": 0.9})
    assert method == "label"
    assert [(pair.gt_label, pair.pred_label) for pair in pairs] == [("Jan", "JAN "), ("Feb", "feb")]


def test_year_labels_written_as_floats_match_by_label():
    pairs, method = match_points({"1997": 740.0, "1998": 707.0}, {"1997.0": 740.0, "1998.0": 707.0})
    assert method == "label"
    assert [pair.pred_label for pair in pairs] == ["1997.0", "1998.0"]


def test_points_fall_back_to_order_when_labels_differ_but_counts_match():
    # UniChart read "Tue" as "Tic" on sample_0004.
    pairs, method = match_points({"Mon": 21.5, "Tue": 16.0, "Wed": 18.6}, {"Mon": 21.5, "Tic": 15.9, "Wad": 18.5})
    assert method == "order"
    assert [pair.pred_label for pair in pairs] == ["Mon", "Tic", "Wad"]


def test_only_matching_labels_pair_up_when_counts_differ():
    pairs, method = match_points({"A": 1.0, "B": 2.0, "C": 3.0}, {"A": 1.0, "X": 9.0})
    assert method == "partial label"
    assert [(pair.gt_label, pair.pred_label) for pair in pairs] == [("A", "A"), ("B", None), ("C", None)]


def test_series_are_assigned_by_the_lowest_total_error():
    # On sample_0005 UniChart put the values of Model Y under "Model X" and so on.
    truth = {"Model X": {"a": 13.6, "b": 13.4}, "Model Y": {"a": 16.7, "b": 15.5}}
    prediction = {"Model X": {"a": 17.0, "b": 16.0}, "Model Y": {"a": 13.0, "b": 13.0}}
    matches = match_series(truth, prediction, y_range=20.0)
    assert [(match.gt_series, match.pred_series) for match in matches] == [("Model X", "Model Y"), ("Model Y", "Model X")]


def test_a_true_series_without_a_predicted_partner_is_missing():
    truth = {"A": {"x": 1.0}, "B": {"x": 5.0}}
    matches = match_series(truth, {"only": {"x": 4.9}}, y_range=10.0)
    assert [(match.gt_series, match.pred_series, match.method) for match in matches] == [
        ("A", None, "missing"),
        ("B", "only", "label"),
    ]
    assert matches[0].point_matches[0].pred_label is None


def test_extra_predicted_series_are_ignored():
    truth = {"A": {"x": 1.0}}
    matches = match_series(truth, {"noise": {"x": 9.0}, "good": {"x": 1.1}}, y_range=10.0)
    assert [(match.gt_series, match.pred_series) for match in matches] == [("A", "good")]
