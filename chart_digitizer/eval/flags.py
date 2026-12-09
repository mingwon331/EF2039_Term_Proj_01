"""Score the cross-check flags against the ground truth: which values are wrong, and how well flags find them.

The table the app reports is DePlot's, checked by the CV path. A row of the cross-check is
"wrong" when the reported value misses the truth by more than 2% of the chart's y range:
- a DePlot value is wrong when it is that far from its true value, or when it has no true
  value at all (an extra series or label);
- a row only the CV path found is wrong when its true value is one DePlot missed (the
  reported table lacks it), and not wrong when it has no true value (a CV artifact that
  DePlot rightly left out).
True values are paired with DePlot's and with the CV path's values by eval.matching (series
by the lowest total error, points by label, similar label, then order). A true value that
DePlot missed and that no row stands for cannot be flagged; those are counted separately.
A row only the CV path found can also stand for a true value DePlot reads in another row
(not wrong); scored_once leaves it out when values are scored, so that every true value
counts once.

The sweep then counts flagged against wrong values for a list of thresholds tau and picks
the tau with the highest F1 (the larger tau on a tie: fewer flags for the same F1). Ground
truth is used here only for scoring, never by the cross-check itself.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from chart_digitizer.crosscheck.compare import cv_table
from chart_digitizer.eval.matching import match_series

WRONG_PCT = 2.0   # a reported value further than this from the truth (% of the y range) is wrong


@dataclass(frozen=True)
class TruthLabel:
    """The true value behind a cross-checked row (None: none), DePlot's error and whether the row is wrong."""

    true_value: float | None
    error_pct: float | None     # |DePlot - true| as % of the y range; None without one of the two
    wrong: bool


@dataclass(frozen=True)
class SweepRow:
    """Flagged against wrong values at one threshold tau."""

    tau_pct: float
    flagged: int
    true_positives: int
    false_positives: int
    false_negatives: int
    true_negatives: int
    precision: float            # NaN when nothing is flagged
    recall: float               # NaN when nothing is wrong
    f1: float


def truth_of(gt_table, pred_table, y_range):
    """{(predicted series, predicted label): (true series, true label)} for the predicted values paired with truth."""
    pairs = {}
    for series_match in match_series(gt_table, pred_table, y_range):
        if series_match.pred_series is None:
            continue
        for point in series_match.point_matches:
            if point.pred_label is not None:
                pairs[series_match.pred_series, point.pred_label] = (series_match.gt_series, point.gt_label)
    return pairs


def label_values(checked, deplot_table, cv_reading, gt_table, y_range):
    """(a TruthLabel per CheckedValue, the number of true values DePlot missed that no row stands for).

    deplot_table and cv_reading must be the inputs the cross-check got, so that the series
    and labels of its rows can be found again.
    """
    deplot = {name: dict(points) for name, points in (deplot_table or {}).items() if points}
    cv = {name: {label: value for label, value in points.items() if value is not None}
          for name, points in cv_table(cv_reading).items()}
    cv = {name: points for name, points in cv.items() if points}
    deplot_truth = truth_of(gt_table, deplot, y_range) if deplot and gt_table else {}
    cv_truth = truth_of(gt_table, cv, y_range) if cv and gt_table else {}
    missed = {(series, label) for series, points in gt_table.items() for label in points} - set(deplot_truth.values())

    labels, covered = [], set()
    for value in checked:
        if value.deplot_value is not None:
            true_key = deplot_truth.get((value.series, value.x_label))
            if true_key is None:
                labels.append(TruthLabel(None, None, True))
                continue
            true_value = float(gt_table[true_key[0]][true_key[1]])
            error_pct = 100.0 * abs(value.deplot_value - true_value) / y_range
            labels.append(TruthLabel(true_value, error_pct, error_pct > WRONG_PCT))
        else:
            # A row only the CV path found: wrong if it stands for a true value DePlot missed.
            true_key = cv_truth.get((value.cv_series, value.x_label))
            true_value = None if true_key is None else float(gt_table[true_key[0]][true_key[1]])
            stands_for_a_miss = true_key in missed
            if stands_for_a_miss:
                covered.add(true_key)
            labels.append(TruthLabel(true_value, None, stands_for_a_miss))
    return labels, len(missed - covered)


def scored_once(deplot_value, true_value, wrong):
    """Which per-value records score a true value of their own: each true value once.

    A row only the CV path found that stands for a true value DePlot reads in another row
    is not wrong (label_values) but carries that true value too; scoring it as well would
    count the true value twice, once as a value DePlot missed. Rows without a true value
    are not scored.
    """
    deplot_value = np.asarray(deplot_value, dtype=float)
    true_value = np.asarray(true_value, dtype=float)
    wrong = np.asarray(wrong, dtype=bool)
    return ~np.isnan(true_value) & ~(np.isnan(deplot_value) & ~wrong)


def reasons_at(value, tau_pct):
    """The reasons of a CheckedValue at threshold tau: its disagreement reason judged again at tau, then the others."""
    others = tuple(reason for reason in value.reasons if reason != "disagreement")
    above_tau = value.disagreement_pct is not None and value.disagreement_pct > tau_pct
    return ("disagreement",) + others if above_tau else others


def without_reasons(checked, dropped):
    """The CheckedValues with the reasons in dropped taken out: to measure what a reason adds."""
    return [replace(value, reasons=tuple(reason for reason in value.reasons if reason not in dropped))
            for value in checked]


def flagged_at(value, tau_pct):
    """Whether a CheckedValue is flagged at threshold tau."""
    return bool(reasons_at(value, tau_pct))


def sweep(checked, wrong, taus):
    """A SweepRow per tau: the flagged values (flagged_at) against the wrong labels."""
    rows = []
    for tau_pct in taus:
        flags = [flagged_at(value, tau_pct) for value in checked]
        true_positives = sum(flag and is_wrong for flag, is_wrong in zip(flags, wrong))
        false_positives = sum(flag and not is_wrong for flag, is_wrong in zip(flags, wrong))
        false_negatives = sum(not flag and is_wrong for flag, is_wrong in zip(flags, wrong))
        true_negatives = len(flags) - true_positives - false_positives - false_negatives
        flagged, wrong_count = true_positives + false_positives, true_positives + false_negatives
        denominator = 2 * true_positives + false_positives + false_negatives
        rows.append(SweepRow(
            tau_pct=float(tau_pct), flagged=flagged, true_positives=true_positives,
            false_positives=false_positives, false_negatives=false_negatives, true_negatives=true_negatives,
            precision=true_positives / flagged if flagged else math.nan,
            recall=true_positives / wrong_count if wrong_count else math.nan,
            f1=2 * true_positives / denominator if denominator else 0.0))
    return rows


def choose_tau(sweep_rows):
    """The SweepRow with the highest F1; on a tie the one with the larger tau."""
    return max(sweep_rows, key=lambda row: (row.f1, row.tau_pct))
