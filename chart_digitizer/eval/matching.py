"""Match a predicted table to the ground truth: which series and which points belong together.

Series: predicted series are assigned one-to-one to the true series by the assignment with
the lowest total error (series names are not trusted: models invent or swap them).
Points: by x label after normalization (case, spaces, "1997.0" == "1997"); when the labels
do not all match but both series have the same number of points, by position; otherwise
only the points whose labels match are paired and the rest count as missing.
"""

import itertools
import math
import re
from dataclasses import dataclass

WHITESPACE = re.compile(r"\s+")
PLAIN_NUMBER = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)")


@dataclass(frozen=True)
class PointMatch:
    """A true point and the predicted point paired with it (None: the model gave none)."""

    gt_label: str
    pred_label: str | None


@dataclass
class SeriesMatch:
    """A true series, the predicted series assigned to it, and how their points were paired."""

    gt_series: str
    pred_series: str | None     # None: no predicted series was left for this true series
    point_matches: list         # one PointMatch per true point, in the true order
    method: str                 # "label", "order", "partial label" or "missing"


def normalize_label(label):
    """Lower-case the label and squeeze spaces; a label that is a plain number gets one spelling."""
    text = WHITESPACE.sub(" ", str(label)).strip().lower()
    if PLAIN_NUMBER.fullmatch(text):
        number = float(text)
        return str(int(number)) if number.is_integer() else repr(number)
    return text


def match_points(gt_points, pred_points):
    """Pair the points of a true series with those of a predicted series.

    Both arguments map x labels to values, in reading order. Returns the pairs (one per
    true point, in the true order) and the method used: "label", "order" or "partial label".
    """
    # Predicted labels by normalized text; the first of equal labels wins.
    pred_label_by_key = {}
    for pred_label in pred_points:
        pred_label_by_key.setdefault(normalize_label(pred_label), pred_label)
    label_pairs = [PointMatch(gt_label, pred_label_by_key.get(normalize_label(gt_label))) for gt_label in gt_points]

    if all(pair.pred_label is not None for pair in label_pairs):
        return label_pairs, "label"
    if len(pred_points) == len(gt_points):
        return [PointMatch(gt_label, pred_label) for gt_label, pred_label in zip(gt_points, pred_points)], "order"
    return label_pairs, "partial label"


def pair_cost(gt_points, pred_points, point_matches, y_range):
    """Total error of a series pairing in units of the y range: each point at most 1, a missing point 1."""
    cost = 0.0
    for pair in point_matches:
        if pair.pred_label is None:
            cost += 1.0
        else:
            cost += min(abs(pred_points[pair.pred_label] - gt_points[pair.gt_label]) / y_range, 1.0)
    return cost


def match_series(gt_table, pred_table, y_range):
    """Assign predicted series to true series by the lowest total error; return one SeriesMatch per true series.

    Every one-to-one assignment is tried (charts have at most a few series); a true series
    may stay without a partner, and extra predicted series are ignored.
    """
    if y_range <= 0:
        raise ValueError(f"the y range must be positive, got {y_range}")
    gt_names, pred_names = list(gt_table), list(pred_table)

    # Point pairs and cost of every (true series, predicted series) combination.
    pairings = {}
    for gt_name, pred_name in itertools.product(gt_names, pred_names):
        point_matches, method = match_points(gt_table[gt_name], pred_table[pred_name])
        cost = pair_cost(gt_table[gt_name], pred_table[pred_name], point_matches, y_range)
        pairings[gt_name, pred_name] = (point_matches, method, cost)

    # The assignment with the lowest total cost; None = no partner (all its points missing).
    best_assignment, best_cost = None, math.inf
    for assignment in itertools.permutations(pred_names + [None] * len(gt_names), len(gt_names)):
        cost = sum(len(gt_table[gt_name]) if pred_name is None else pairings[gt_name, pred_name][2]
                   for gt_name, pred_name in zip(gt_names, assignment))
        if cost < best_cost:
            best_assignment, best_cost = assignment, cost

    # One SeriesMatch per true series, in the true order.
    matches = []
    for gt_name, pred_name in zip(gt_names, best_assignment):
        if pred_name is None:
            missing_points = [PointMatch(gt_label, None) for gt_label in gt_table[gt_name]]
            matches.append(SeriesMatch(gt_name, None, missing_points, "missing"))
        else:
            point_matches, method, _ = pairings[gt_name, pred_name]
            matches.append(SeriesMatch(gt_name, pred_name, point_matches, method))
    return matches
