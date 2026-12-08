"""Features of a cross-checked chart for a learned flag classifier, from inference-time data only.

The cross-check flags a value by fixed rules (compare.py). A logistic-regression classifier
trained on the per-value records (scripts/crosscheck.py) can weigh the same evidence
instead; these are the chart-level features it gets, besides the value's own disagreement:
how solid the CV calibration is (R^2, ticks used, the lowest OCR confidence among those
ticks), how far the two tables differ in size, whether DePlot stopped at its token limit,
the chart type the CV path detected and the series counts. Two more describe the x labels:
a repeated DePlot label (written "label #2") is a sign that DePlot dropped or misread one,
which shifts its labels against the values; and the share of x labels the CV path could
read (an unread one is "Category <n>") says whether the alignment could use labels at all
or fell back to the order. Nothing here reads ground truth.
"""

from __future__ import annotations

import math
import re

REPEATED_LABEL = re.compile(r" #\d+$")   # table_parsing marks a repeated label like this


def chart_features(cv_reading, deplot_table, truncated):
    """The features shared by every value of one chart (a dict, NaN where the CV path has no calibration)."""
    calibration = cv_reading.get("calibration")
    ticks_used = calibration["ticks_used"] if calibration else []
    deplot_count = sum(len(points) for points in (deplot_table or {}).values())
    cv_count = sum(value is not None for values in cv_reading.get("values", {}).values() for value in values)
    deplot_labels = {label for points in (deplot_table or {}).values() for label in points}
    categories = cv_reading.get("categories", [])
    read_labels = [label != f"Category {index + 1}" for index, label in enumerate(categories)]
    return {
        "r_squared": float(calibration["r_squared"]) if calibration else math.nan,
        "ticks_used": len(ticks_used),
        "min_ocr_confidence": min(float(tick["confidence"]) for tick in ticks_used) if ticks_used else math.nan,
        "count_mismatch": abs(deplot_count - cv_count),
        "truncated": bool(truncated),
        "chart_type": cv_reading.get("chart_type"),
        "deplot_series_count": len(deplot_table or {}),
        "cv_series_count": len(cv_reading.get("series_names", [])),
        "deplot_repeated_labels": sum(bool(REPEATED_LABEL.search(label)) for label in deplot_labels),
        "cv_labels_read": sum(read_labels) / len(read_labels) if read_labels else math.nan,
    }
