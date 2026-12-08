"""Stage-by-stage scores of the CV path on generated charts (ground truth for scoring only).

For one chart and its CvReading:
- plot area: IoU with the true axes box;
- tick labels: share of the true ticks whose mark was found and whose label was read as
  the true value; whether a calibration was fitted, and whether it is right (every true
  tick within 0.5% of the y range of its value);
- calibration at the true mark pixels: the calibration applied to the true bar tops (or
  line vertices), compared with the true values, as % of the y range;
- mark count: marks found against the true count;
- final: every true value against the value read for its series and category, as % of
  the y range; a value that was not read counts as an error of 100%.

Series are paired by color (the true series color is in the ground truth) and categories
by position (the true mark x positions), so a misread x label does not hide a right value.
"""

from __future__ import annotations

import numpy as np

from chart_digitizer.cv_path.colors import color_distance
from chart_digitizer.cv_path.plot_area import box_iou
from chart_digitizer.eval.matching import normalize_label
from chart_digitizer.synth.ground_truth import value_to_pixel_y

TICK_MATCH_PX = 1.5            # a found tick mark belongs to a true tick within this distance
CALIBRATION_RIGHT_SHARE = 0.005
SERIES_COLOR_MAX_DISTANCE = 40.0
MISSING_ERROR_PCT = 100.0


def hex_to_rgb(hex_color):
    """'#1f77b4' -> (31, 119, 180)."""
    return tuple(int(hex_color[index:index + 2], 16) for index in (1, 3, 5))


def series_pairing(reading, ground_truth):
    """{true series name: reading series name} by nearest color (each reading series used once)."""
    pairs = sorted(
        (color_distance(mark_color.rgb, hex_to_rgb(ground_truth.series_colors[name])), name, index)
        for name in ground_truth.series_names
        for index, mark_color in enumerate(reading.mark_colors)
    )
    pairing, used = {}, set()
    for distance, name, index in pairs:
        if distance <= SERIES_COLOR_MAX_DISTANCE and name not in pairing and index not in used:
            pairing[name] = reading.series_names[index]
            used.add(index)
    return pairing


def category_pairing(reading, ground_truth, category_centers):
    """{true point index: reading category index} by the nearest category center."""
    true_centers = np.mean([[x for x, _ in ground_truth.mark_pixels[name]] for name in ground_truth.series_names],
                           axis=0)
    spacing = float(np.min(np.diff(true_centers))) if len(true_centers) > 1 else float("inf")
    pairing = {}
    for point_index, true_center in enumerate(true_centers):
        if not category_centers:
            break
        distances = np.abs(np.asarray(category_centers) - true_center)
        nearest = int(np.argmin(distances))
        if distances[nearest] <= 0.5 * spacing:
            pairing[point_index] = nearest
    return pairing


def score_chart(reading, ground_truth, category_centers):
    """(chart row, value rows) for one chart; category_centers are the reading's category columns."""
    value_range = ground_truth.y_limits[1] - ground_truth.y_limits[0]
    true_rows = [value_to_pixel_y(tick, ground_truth.plot_bbox, ground_truth.y_limits) for tick in ground_truth.y_ticks]

    # Tick labels: found at the true position and read as the true value.
    ticks_right = 0
    for true_row, true_value in zip(true_rows, ground_truth.y_ticks):
        nearby = [tick for tick in reading.y_ticks if abs(tick.pixel - true_row) <= TICK_MATCH_PX]
        if nearby and nearby[0].value is not None and abs(nearby[0].value - true_value) <= 1e-9 * max(1, abs(true_value)):
            ticks_right += 1
    calibration = reading.calibration
    calibration_right = calibration is not None and all(
        abs(calibration.value_at(row) - value) <= CALIBRATION_RIGHT_SHARE * value_range
        for row, value in zip(true_rows, ground_truth.y_ticks))

    # Values: every true value against the reading, and the calibration at the true mark.
    series_names = series_pairing(reading, ground_truth)
    categories = category_pairing(reading, ground_truth, category_centers)
    value_rows = []
    for name in ground_truth.series_names:
        for point_index, true_value in enumerate(ground_truth.values[name]):
            read_value = None
            if name in series_names and point_index in categories:
                read_value = reading.values[series_names[name]][categories[point_index]]
            true_y = ground_truth.mark_pixels[name][point_index][1]
            calibration_error = (100 * abs(calibration.value_at(true_y) - true_value) / value_range
                                 if calibration is not None else None)
            error = 100 * abs(read_value - true_value) / value_range if read_value is not None else None
            value_rows.append({
                "chart_id": ground_truth.chart_id, "series": name, "point_index": point_index,
                "x_label": ground_truth.x_labels[point_index],
                "true_value": true_value, "read_value": read_value,
                "error_pct": None if error is None else round(error, 4),
                "calibration_error_pct": None if calibration_error is None else round(calibration_error, 4),
                "within_2_pct": error is not None and error <= 2.0,
            })

    # x labels: read as the true label (after normalization)?
    x_labels_right = sum(
        1 for point_index, category_index in categories.items()
        if category_index < len(reading.categories)
        and normalize_label(reading.categories[category_index]) == normalize_label(ground_truth.x_labels[point_index])
    )
    marks_found = sum(value is not None for values in reading.values.values() for value in values)
    errors = [row["error_pct"] if row["error_pct"] is not None else MISSING_ERROR_PCT for row in value_rows]
    calibration_errors = [row["calibration_error_pct"] for row in value_rows if row["calibration_error_pct"] is not None]
    chart_row = {
        "chart_id": ground_truth.chart_id,
        "chart_type": ground_truth.chart_type,
        "n_series": len(ground_truth.series_names),
        "n_points": len(ground_truth.x_labels),
        "plot_found": reading.plot_area is not None,
        "plot_method": reading.plot_area.method if reading.plot_area is not None else "",
        "plot_iou": round(box_iou(reading.plot_area.box, ground_truth.plot_bbox), 4) if reading.plot_area else 0.0,
        "ticks_true": len(true_rows),
        "ticks_read_right": ticks_right,
        "ticks_used": len(calibration.ticks_used) if calibration is not None else 0,
        "calibrated": calibration is not None,
        "calibration_right": calibration_right,
        "r_squared": round(calibration.r_squared, 6) if calibration is not None else None,
        "calibration_max_error_pct": round(max(calibration_errors), 4) if calibration_errors else None,
        "marks_true": len(value_rows),
        "marks_found": marks_found,
        "mark_count_match": marks_found == len(value_rows) and len(series_names) == len(ground_truth.series_names),
        "values_within_2_pct": sum(row["within_2_pct"] for row in value_rows),
        "mean_error_pct": round(float(np.mean(errors)), 4),
        "x_labels_right": x_labels_right,
        "seconds": round(reading.seconds, 3),
        "notes": "; ".join(reading.notes),
    }
    return chart_row, value_rows


def failure_type(chart_row):
    """The first stage at which a chart went wrong ("" if every value is within 2%)."""
    if chart_row["values_within_2_pct"] == chart_row["marks_true"]:
        return ""
    if not chart_row["plot_found"] or chart_row["plot_iou"] < 0.9:
        return "plot area"
    if not chart_row["calibrated"]:
        return "no calibration (fewer than 2 tick labels agree)"
    if not chart_row["calibration_right"]:
        return "wrong calibration (tick labels misread)"
    if not chart_row["mark_count_match"]:
        return "marks missing or extra"
    return "mark position misread"
