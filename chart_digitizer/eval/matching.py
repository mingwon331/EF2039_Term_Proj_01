"""Match a predicted table to the ground truth: which series and which points belong together.

Series: predicted series are assigned one-to-one to the true series by the assignment with
the lowest total error (series names are not trusted: models invent or swap them); see
best_assignment.
Points, in three passes:
1. by x label after normalization (case, spaces, "1997.0" == "1997");
2. the points left, by label similarity (normalized edit distance at most
   FUZZY_MAX_DISTANCE), most similar first, so that one misread label ("Wad" for "Wed")
   is paired without disturbing the other points;
3. the points still left, by position, when both sides have the same number left.
Two labels that are both plain numbers pair in pass 1 only, when they are the same number:
2001 and 2004 are different categories however similar their digits, so passes 2 and 3
never pair them (a misread "20O1" is text, and can still pair with "2001" by similarity).
Points left after that count as missing. Every pair records the pass that paired it.
"""

import itertools
import math
import re
from dataclasses import dataclass

WHITESPACE = re.compile(r"\s+")
PLAIN_NUMBER = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)")
# Labels at most this far apart (edit distance / length of the longer label) count as similar.
FUZZY_MAX_DISTANCE = 0.5
# Up to this many assignments of series every one is tried; above it, the Hungarian algorithm.
MAX_PERMUTATIONS = 100_000


@dataclass(frozen=True)
class PointMatch:
    """A true point, the predicted point paired with it (None: none), and how they were paired."""

    gt_label: str
    pred_label: str | None
    method: str = "missing"     # "label", "fuzzy", "order" or "missing"


@dataclass
class SeriesMatch:
    """A true series, the predicted series assigned to it, and how their points were paired."""

    gt_series: str
    pred_series: str | None     # None: no predicted series was left for this true series
    point_matches: list         # one PointMatch per true point, in the true order
    method: str                 # "label" (every point by label), "mixed" or "missing"


def normalize_label(label):
    """Lower-case the label and squeeze spaces; a label that is a plain number gets one spelling."""
    text = WHITESPACE.sub(" ", str(label)).strip().lower()
    if PLAIN_NUMBER.fullmatch(text):
        number = float(text)
        return str(int(number)) if number.is_integer() else repr(number)
    return text


def is_number_label(label):
    """True when the label is a plain number ("2001", "1.5"): such labels pair only when equal."""
    return PLAIN_NUMBER.fullmatch(WHITESPACE.sub(" ", str(label)).strip()) is not None


def edit_distance(text_a, text_b):
    """Levenshtein distance: the fewest single-character insertions, deletions and substitutions."""
    previous_row = list(range(len(text_b) + 1))
    for index_a, char_a in enumerate(text_a, start=1):
        current_row = [index_a]
        for index_b, char_b in enumerate(text_b, start=1):
            current_row.append(min(previous_row[index_b] + 1,                            # deletion
                                   current_row[index_b - 1] + 1,                         # insertion
                                   previous_row[index_b - 1] + (char_a != char_b)))      # substitution
        previous_row = current_row
    return previous_row[-1]


def label_distance(label_a, label_b):
    """Normalized edit distance of two labels after normalize_label: 0 = equal, 1 = nothing shared."""
    text_a, text_b = normalize_label(label_a), normalize_label(label_b)
    longest = max(len(text_a), len(text_b))
    return edit_distance(text_a, text_b) / longest if longest else 0.0


def match_points(gt_points, pred_points):
    """Pair the points of a true series with those of a predicted series.

    Both arguments map x labels to values, in reading order. Returns one PointMatch per
    true point, in the true order; its method says which pass paired it.
    """
    gt_labels, pred_labels = list(gt_points), list(pred_points)
    pred_keys = [normalize_label(label) for label in pred_labels]
    gt_numbers = [is_number_label(label) for label in gt_labels]
    pred_numbers = [is_number_label(label) for label in pred_labels]
    partner = {}                                  # true index -> (predicted index, method)
    free_pred = list(range(len(pred_labels)))     # unpaired predicted points, in reading order

    # 1. Equal labels after normalization; repeated labels pair in reading order.
    for gt_index, gt_label in enumerate(gt_labels):
        gt_key = normalize_label(gt_label)
        pred_index = next((index for index in free_pred if pred_keys[index] == gt_key), None)
        if pred_index is not None:
            partner[gt_index] = (pred_index, "label")
            free_pred.remove(pred_index)

    # 2. Similar labels among the points left: most similar first, ties by closest position.
    #    Two different numbers are never similar labels.
    candidates = sorted(
        (label_distance(gt_labels[gt_index], pred_labels[pred_index]), abs(gt_index - pred_index), gt_index, pred_index)
        for gt_index in range(len(gt_labels)) if gt_index not in partner
        for pred_index in free_pred if not (gt_numbers[gt_index] and pred_numbers[pred_index]))
    for distance, _, gt_index, pred_index in candidates:
        if distance > FUZZY_MAX_DISTANCE:
            break
        if gt_index not in partner and pred_index in free_pred:
            partner[gt_index] = (pred_index, "fuzzy")
            free_pred.remove(pred_index)

    # 3. Position: the points still left pair in reading order if both sides have as many left
    #    (two different numbers excepted: they stay unpaired).
    free_gt = [index for index in range(len(gt_labels)) if index not in partner]
    if free_gt and len(free_gt) == len(free_pred):
        for gt_index, pred_index in zip(free_gt, free_pred):
            if not (gt_numbers[gt_index] and pred_numbers[pred_index]):
                partner[gt_index] = (pred_index, "order")

    return [PointMatch(gt_label, pred_labels[partner[index][0]], partner[index][1]) if index in partner
            else PointMatch(gt_label, None, "missing")
            for index, gt_label in enumerate(gt_labels)]


def series_method(point_matches):
    """How a series was paired overall: "label" (every point by label), "missing" (none) or "mixed"."""
    methods = {pair.method for pair in point_matches}
    if methods == {"label"}:
        return "label"
    return "missing" if methods == {"missing"} else "mixed"


def pair_cost(gt_points, pred_points, point_matches, y_range):
    """Total error of a series pairing in units of the y range: each point at most 1, a missing point 1."""
    cost = 0.0
    for pair in point_matches:
        if pair.pred_label is None:
            cost += 1.0
        else:
            cost += min(abs(pred_points[pair.pred_label] - gt_points[pair.gt_label]) / y_range, 1.0)
    return cost


def best_assignment(row_names, column_names, pair_cost, missing_cost, max_permutations=MAX_PERMUTATIONS):
    """The one-to-one assignment of columns to rows with the lowest total cost: one column or None per row.

    pair_cost(row, column) is the cost of a pairing, missing_cost(row) that of a row left
    without a partner (None); columns may stay unassigned. While there are at most
    max_permutations assignments (every chart in scope), each is tried in order and the first
    with the lowest cost wins, so a tie (every error capped, or all values on one side of
    both series) keeps the pairing in order. Beyond that, trying each would take minutes (7
    series a side) and the Hungarian algorithm (scipy's linear_sum_assignment) finds an
    assignment with the same lowest cost in polynomial time.
    """
    rows, columns = list(row_names), list(column_names)
    if not rows:
        return []
    # One column per partner, then one "no partner" column per row; any row may take any of those.
    costs = [[pair_cost(row, column) for column in columns] + [missing_cost(row)] * len(rows) for row in rows]
    if math.perm(len(columns) + len(rows), len(rows)) <= max_permutations:
        best, best_cost = None, math.inf
        for assignment in itertools.permutations(range(len(columns) + len(rows)), len(rows)):
            cost = sum(costs[row][column] for row, column in enumerate(assignment))
            if cost < best_cost:
                best, best_cost = assignment, cost
    else:
        from scipy.optimize import linear_sum_assignment

        best = linear_sum_assignment(costs)[1]
    return [columns[column] if column < len(columns) else None for column in best]


def match_series(gt_table, pred_table, y_range):
    """Assign predicted series to true series by the lowest total error; return one SeriesMatch per true series.

    The one-to-one assignment with the lowest total cost wins (best_assignment); a true series
    may stay without a partner, and extra predicted series are ignored.
    """
    if y_range <= 0:
        raise ValueError(f"the y range must be positive, got {y_range}")
    gt_names, pred_names = list(gt_table), list(pred_table)

    # Point pairs and cost of every (true series, predicted series) combination.
    pairings = {}
    for gt_name, pred_name in itertools.product(gt_names, pred_names):
        point_matches = match_points(gt_table[gt_name], pred_table[pred_name])
        cost = pair_cost(gt_table[gt_name], pred_table[pred_name], point_matches, y_range)
        pairings[gt_name, pred_name] = (point_matches, series_method(point_matches), cost)

    # The assignment with the lowest total cost; None = no partner (all its points missing).
    assignment = best_assignment(gt_names, pred_names, lambda gt_name, pred_name: pairings[gt_name, pred_name][2],
                                 lambda gt_name: len(gt_table[gt_name]))

    # One SeriesMatch per true series, in the true order.
    matches = []
    for gt_name, pred_name in zip(gt_names, assignment):
        if pred_name is None:
            missing_points = [PointMatch(gt_label, None) for gt_label in gt_table[gt_name]]
            matches.append(SeriesMatch(gt_name, None, missing_points, "missing"))
        else:
            point_matches, method, _ = pairings[gt_name, pred_name]
            matches.append(SeriesMatch(gt_name, pred_name, point_matches, method))
    return matches
