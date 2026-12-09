"""Tests for matching predicted tables to the ground truth (series and points)."""

import pytest

from chart_digitizer.eval.matching import label_distance, match_points, match_series, normalize_label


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


def pairs_of(point_matches):
    """(true label, predicted label, method) of every pair, for short assertions."""
    return [(pair.gt_label, pair.pred_label, pair.method) for pair in point_matches]


def test_points_are_matched_by_label_in_any_order_and_case():
    pairs = match_points({"Jan": 1.0, "Feb": 2.0}, {"feb": 2.1, "JAN ": 0.9})
    assert pairs_of(pairs) == [("Jan", "JAN ", "label"), ("Feb", "feb", "label")]


def test_year_labels_written_as_floats_match_by_label():
    pairs = match_points({"1997": 740.0, "1998": 707.0}, {"1997.0": 740.0, "1998.0": 707.0})
    assert pairs_of(pairs) == [("1997", "1997.0", "label"), ("1998", "1998.0", "label")]


def test_a_misread_label_is_paired_by_similarity_and_the_others_keep_their_labels():
    # The prediction lists the points in another order, so pairing the whole series by
    # position (the Day 1 fallback for one misread label) would pair every point wrongly.
    pairs = match_points({"Mon": 21.5, "Tue": 16.0, "Wed": 18.6}, {"Wed": 18.5, "Mon": 21.5, "Tux": 15.9})
    assert pairs_of(pairs) == [("Mon", "Mon", "label"), ("Tue", "Tux", "fuzzy"), ("Wed", "Wed", "label")]


def test_points_left_after_labels_and_similarity_pair_by_position_when_counts_match():
    # UniChart read "Tue" as "Tic" on sample_0004: too different to count as similar.
    pairs = match_points({"Mon": 21.5, "Tue": 16.0, "Wed": 18.6}, {"Mon": 21.5, "Tic": 15.9, "Wad": 18.5})
    assert pairs_of(pairs) == [("Mon", "Mon", "label"), ("Tue", "Tic", "order"), ("Wed", "Wad", "fuzzy")]


def test_a_dropped_point_and_a_misread_label_in_the_same_series():
    pairs = match_points({"Jan": 1.0, "Feb": 2.0, "Mar": 3.0, "Apr": 4.0}, {"Jan": 1.0, "Mar": 3.0, "Apx": 4.0})
    assert pairs_of(pairs) == [
        ("Jan", "Jan", "label"), ("Feb", None, "missing"), ("Mar", "Mar", "label"), ("Apr", "Apx", "fuzzy")]


def test_points_left_unpaired_stay_missing_when_the_counts_left_differ():
    pairs = match_points({"A": 1.0, "B": 2.0, "C": 3.0}, {"A": 1.0, "X": 9.0})
    assert pairs_of(pairs) == [("A", "A", "label"), ("B", None, "missing"), ("C", None, "missing")]


@pytest.mark.parametrize("label_a, label_b, distance", [
    ("Wed", "wed ", 0.0),
    ("1997.0", "1997", 0.0),
    ("Wed", "Wad", 1 / 3),
    ("Product F", "Product - F", 2 / 11),
    ("abc", "xyz", 1.0),
])
def test_label_distance_is_the_normalized_edit_distance(label_a, label_b, distance):
    assert label_distance(label_a, label_b) == pytest.approx(distance)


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


def run_with_time_limit(function, seconds):
    """(finished, result) of function() run in a daemon thread for at most the given time."""
    import threading

    result = {}
    thread = threading.Thread(target=lambda: result.update(value=function()), daemon=True)
    thread.start()
    thread.join(seconds)
    return not thread.is_alive(), result.get("value")


def test_many_series_are_matched_in_time():
    # Trying every permutation took minutes from 7 series a side; 9 a side must not hang.
    gt_table = {f"True {index}": {"A": 10.0 * index, "B": 10.0 * index + 1} for index in range(9)}
    pred_table = {f"Pred {index}": dict(gt_table[f"True {8 - index}"]) for index in range(9)}
    finished, matches = run_with_time_limit(lambda: match_series(gt_table, pred_table, 100.0), 10.0)
    assert finished
    assert [(match.gt_series, match.pred_series) for match in matches] == [
        (f"True {index}", f"Pred {8 - index}") for index in range(9)]


@pytest.mark.parametrize("max_permutations", [100_000, 0])   # every assignment tried / Hungarian
def test_the_best_assignment_has_the_lowest_total_cost_of_all_assignments(max_permutations):
    import itertools
    import random

    from chart_digitizer.eval.matching import best_assignment

    generator = random.Random(2039)
    for _ in range(200):
        rows = [f"r{index}" for index in range(generator.randint(1, 3))]
        columns = [f"c{index}" for index in range(generator.randint(0, 4))]
        pair_costs = {(row, column): generator.choice([0.0, 0.5, 1.0, 2.0, generator.random() * 3])
                      for row in rows for column in columns}
        missing_costs = {row: generator.choice([1.0, 2.0, 3.0]) for row in rows}

        def total(assignment):
            return sum(missing_costs[row] if column is None else pair_costs[row, column]
                       for row, column in zip(rows, assignment))

        lowest = min(total(assignment)
                     for assignment in itertools.permutations(columns + [None] * len(rows), len(rows)))
        assignment = best_assignment(rows, columns, lambda row, column: pair_costs[row, column],
                                     lambda row: missing_costs[row], max_permutations=max_permutations)
        partners = [column for column in assignment if column is not None]
        assert len(assignment) == len(rows) and len(partners) == len(set(partners))
        assert total(assignment) == pytest.approx(lowest)


def test_a_tie_keeps_the_pairing_in_order():
    from chart_digitizer.eval.matching import best_assignment

    # Equal totals, as when every error is capped or all values lie on one side of both series:
    # a-x + b-y = 5 + 1 = a-y + b-x = 3 + 3. The pairing in order wins the tie.
    costs = {("a", "x"): 5.0, ("a", "y"): 3.0, ("b", "x"): 3.0, ("b", "y"): 1.0}
    assert best_assignment(["a", "b"], ["x", "y"], lambda row, column: costs[row, column], lambda row: 20.0) == ["x", "y"]
    for rows, columns in ((["a", "b", "c"], ["x", "y", "z"]), (["a"], ["x", "y"])):
        assert best_assignment(rows, columns, lambda row, column: 1.0, lambda row: 5.0) == columns[:len(rows)]


def test_numeric_labels_pair_only_when_they_are_the_same_number():
    # DePlot's 2001 must not pair with the CV path's 2004, neither as similar labels nor by order.
    matches = match_points({"2001": 1.0, "2002": 2.0, "2003": 3.0}, {"2002": 2.0, "2003": 3.0, "2004": 4.0})
    assert [(match.gt_label, match.pred_label, match.method) for match in matches] == [
        ("2001", None, "missing"), ("2002", "2002", "label"), ("2003", "2003", "label")]
    assert match_points({"2001": 1.0}, {"2004": 1.0})[0].method == "missing"
    # The same number spelled differently still pairs; text labels still pair by similarity or order.
    assert match_points({"1997": 1.0}, {"1997.0": 1.0})[0].method == "label"
    assert match_points({"Wed": 1.0}, {"Wad": 1.0})[0].method == "fuzzy"
    assert match_points({"2001": 1.0}, {"20O1": 1.0})[0].method == "fuzzy"
    assert match_points({"North": 1.0}, {"Category 1": 1.0})[0].method == "order"
