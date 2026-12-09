"""Cross-check the AI path (DePlot) with the CV path, value by value.

The two tables are aligned first. Series: the one-to-one pairing of DePlot series with CV
series with the lowest total disagreement (eval.matching.best_assignment; series names are
not compared: the CV path only knows "Series 1", "Series 2", ...). Points: by x label (equal,
then similar), then by order when as many are left on both sides; two different numbers
never pair (eval.matching.match_points). The CV table keeps its unread categories (value None) during
the alignment, so that a point the CV path could not read does not shift the pairing by
order.

Every value then gets the DePlot value, the CV value, their disagreement as % of the
calibrated y range of the CV path, and the reasons to flag it:
a) "disagreement": the two values differ by more than tau;
b) "outside_axis": the DePlot value lies outside the calibrated axis range (with a margin);
c) "one_path": only one path has the value;
d) "deplot_unparsed": the DePlot output was truncated or could not be parsed;
e) "weak_calibration": the CV calibration rests on fewer than 2 ticks or has a low R^2 (the
   R^2 is over the ticks within 1.5 px of the line, so about 1: in practice (e) means no
   calibration).
With original DePlot row labels, a repeated AI label paired with a different OCR tick
adds "duplicate_label_mismatch". Stored benchmark tables can reproduce the original
numeric rules without that metadata. A value is flagged when any reason applies.
"""

from __future__ import annotations

import itertools
from collections import Counter
from dataclasses import dataclass

from chart_digitizer.eval.matching import best_assignment, match_points, normalize_label

TAU_PCT = 2.0                # flag threshold on the disagreement, % of the calibrated y range;
                             # chosen on val (results/crosscheck/val_tau_sweep.md)
OUTSIDE_MARGIN_SHARE = 0.02  # a DePlot value this share of the range beyond the axis ends is outside it
MIN_TICKS = 2
MIN_R_SQUARED = 0.999        # tick labels on one straight line give an R^2 of 1 up to rounding
# Every reason a value can be flagged for (a-e above, then the repeated-label check).
REASONS = ("disagreement", "outside_axis", "one_path", "deplot_unparsed", "weak_calibration",
           "duplicate_label_mismatch")


@dataclass(frozen=True)
class CheckedValue:
    """One value of the chart as both paths read it and the reasons to doubt it.

    Without a flag rule's decision a value is flagged when it has a reason; the app's flag
    rule (crosscheck/classifier.py) sets decision and, for a classifier, its score.
    """

    series: str                 # DePlot series name (the CV series name for a value only CV found)
    cv_series: str | None
    x_label: str                # DePlot x label (the CV label for a value only CV found)
    deplot_value: float | None
    cv_value: float | None
    disagreement_pct: float | None
    reasons: tuple
    cv_x_label: str | None = None   # the CV label the value was aligned with (None: none)

    ai_label: str | None = None     # literal labels before either path disambiguated repeats
    ocr_label: str | None = None

    score: float | None = None      # the flag classifier's score (higher: more suspect; not a probability)
    decision: bool | None = None    # the flag rule's decision (None: flagged when it has a reason)

    @property
    def flagged(self):
        return bool(self.reasons) if self.decision is None else self.decision


def unique_labels(categories):
    """The category labels with repeats made unique in reading order: A, A -> A, A #2."""
    labels = []
    for label in categories:
        unique, copy = label, 2
        while unique in labels:
            unique, copy = f"{label} #{copy}", copy + 1
        labels.append(unique)
    return labels


def cv_table(cv_reading):
    """{series: {x label: value or None}} from a CV reading in its JSON form; labels made unique."""
    labels = unique_labels(cv_reading.get("categories", []))
    return {name: {label: None if value is None else float(value)
                   for label, value in zip(labels, cv_reading["values"][name])}
            for name in cv_reading.get("series_names", [])}


def calibrated_range(cv_reading):
    """(low, high) values of the plot area by the CV calibration, or None."""
    value_range = cv_reading.get("value_range")
    if not value_range or cv_reading.get("calibration") is None:
        return None
    low, high = sorted(float(value) for value in value_range)
    return (low, high) if high > low else None


def calibration_is_weak(cv_reading):
    """True without a calibration, with fewer than MIN_TICKS ticks or with an R^2 below MIN_R_SQUARED."""
    calibration = cv_reading.get("calibration")
    return (calibration is None or len(calibration.get("ticks_used", [])) < MIN_TICKS
            or calibration.get("r_squared", 0.0) < MIN_R_SQUARED)


def pairing_cost(deplot_points, cv_points, point_matches, span):
    """Total disagreement of a series pairing in units of the y range (a missing value costs 1)."""
    cost = 0.0
    for pair in point_matches:
        cv_value = cv_points.get(pair.pred_label) if pair.pred_label is not None else None
        if cv_value is None:
            cost += 1.0
        else:
            cost += min(abs(cv_value - deplot_points[pair.gt_label]) / span, 1.0)
    return cost


def align(deplot, cv, span):
    """[(DePlot series, DePlot label, CV series or None, CV label or None)] for every DePlot value."""
    deplot_names, cv_names = list(deplot), list(cv)
    pairings = {(deplot_name, cv_name): match_points(deplot[deplot_name], cv[cv_name])
                for deplot_name, cv_name in itertools.product(deplot_names, cv_names)}

    def cost(deplot_name, cv_name):
        return pairing_cost(deplot[deplot_name], cv[cv_name], pairings[deplot_name, cv_name], span)

    # The series pairing with the lowest total disagreement; an unpaired DePlot series costs 1 per value.
    assignment = best_assignment(deplot_names, cv_names, cost, lambda deplot_name: len(deplot[deplot_name]))
    pairs = []
    for deplot_name, cv_name in zip(deplot_names, assignment):
        for label in deplot[deplot_name]:
            pairs.append((deplot_name, label, None, None))
        if cv_name is not None:
            pairs[-len(deplot[deplot_name]):] = [
                (deplot_name, pair.gt_label, cv_name if pair.pred_label is not None else None, pair.pred_label)
                for pair in pairings[deplot_name, cv_name]]
    return pairs


def cross_check(deplot_table, deplot_ok, cv_reading, tau_pct=TAU_PCT, *, source_labels=None):
    """CheckedValues for one chart: every DePlot value, then the CV values DePlot does not have.

    deplot_table is {series: {x label: value}}; deplot_ok is False when the DePlot output was
    truncated or not parsed; cv_reading is the CV reading in its JSON form (CvReading.to_dict()).
    """
    deplot = {name: dict(points) for name, points in (deplot_table or {}).items() if points}
    cv = cv_table(cv_reading)
    axis = calibrated_range(cv_reading)
    span = axis[1] - axis[0] if axis else None
    weak = calibration_is_weak(cv_reading)

    # Align the tables; then the CV values that no DePlot value took.
    if deplot and cv and span:
        pairs = align(deplot, cv, span)
    else:
        pairs = [(name, label, None, None) for name, points in deplot.items() for label in points]
    taken = {(cv_name, cv_label) for _, _, cv_name, cv_label in pairs if cv_label is not None}
    pairs += [(None, None, name, label) for name, points in cv.items() for label, value in points.items()
              if value is not None and (name, label) not in taken]

    # Count original category rows once per chart, independent of the number of series.
    source_labels = source_labels or {}
    occurrences = Counter(normalize_label(label) for label in source_labels.values() if label)
    categories = cv_reading.get("categories", [])
    tick_text = [tick.get("text") for tick in cv_reading.get("x_labels", [])]
    ocr_labels = dict(zip(unique_labels(categories), tick_text))

    checked = []
    for deplot_name, deplot_label, cv_name, cv_label in pairs:
        deplot_value = deplot[deplot_name][deplot_label] if deplot_name is not None else None
        cv_value = cv[cv_name][cv_label] if cv_label is not None else None
        disagreement = (100.0 * abs(deplot_value - cv_value) / span
                        if deplot_value is not None and cv_value is not None and span else None)
        reasons = []
        ai_label = source_labels.get(deplot_label, deplot_label)
        ocr_label = ocr_labels.get(cv_label) or None
        if ai_label and ocr_label:
            normalized = normalize_label(ai_label)
            if occurrences[normalized] > 1 and normalized != normalize_label(ocr_label):
                reasons.append("duplicate_label_mismatch")
        if disagreement is not None and disagreement > tau_pct:
            reasons.append("disagreement")
        if deplot_value is not None and axis is not None:
            margin = OUTSIDE_MARGIN_SHARE * span
            if not axis[0] - margin <= deplot_value <= axis[1] + margin:
                reasons.append("outside_axis")
        if (deplot_value is None) != (cv_value is None):
            reasons.append("one_path")
        if not deplot_ok:
            reasons.append("deplot_unparsed")
        if weak:
            reasons.append("weak_calibration")
        checked.append(CheckedValue(
            series=deplot_name if deplot_name is not None else cv_name,
            cv_series=cv_name if cv_value is not None else None,
            x_label=deplot_label if deplot_label is not None else cv_label,
            deplot_value=deplot_value, cv_value=cv_value, disagreement_pct=disagreement, reasons=tuple(reasons),
            cv_x_label=cv_label, ai_label=ai_label, ocr_label=ocr_label))
    return checked
