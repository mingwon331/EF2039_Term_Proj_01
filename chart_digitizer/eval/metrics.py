"""Error metrics of chart-to-table models against the ground truth, and the selection rule.

evaluate_chart compares one model reading with its chart and gives one row per true value
(predicted value, error as a percentage of the chart's y-axis range) and one row per chart
(parsed, same number of series and points, values matched, seconds). summarize turns those
rows into the model-selection table; select_model applies the selection rule to it,
robustness_check says which model other criteria would favor, and error_concentration
shows when a single chart decides a model's mean error.
"""

import pandas as pd

from chart_digitizer.eval.matching import match_series

CHART_TYPES = ("bar", "line", "all")
MIN_PARSE_SUCCESS_PCT = 90.0   # a model must parse at least this share of the charts
TIE_MARGIN_PP = 0.5            # errors this close (percentage points) count as a tie
ERROR_CAP_PCT = 100.0          # the capped mean counts each value as at most one full axis range
# The selection rule ranks by the capped mean (changed from the plain mean after Day 1: one
# chart read without decimal points decided the plain mean; see results/model_selection).
SELECTION_COLUMN = "capped_mean_error_pct"
SELECTION_DESCRIPTION = "capped mean error"
# Other criteria reported next to the decision: (column, description, best is lowest?, format).
ROBUSTNESS_CRITERIA = (
    ("mean_error_pct", "Lowest mean error", True, "{:.2f}%"),
    ("median_error_pct", "Lowest median error", True, "{:.2f}%"),
    ("within_2_pct", "Most values within 2% of the range", False, "{:.1f}%"),
    ("within_5_pct", "Most values within 5% of the range", False, "{:.1f}%"),
)


def ground_truth_table(ground_truth):
    """Return {series: {x label: value}} of a chart's ground truth."""
    return {
        series_name: dict(zip(ground_truth.x_labels, ground_truth.values[series_name]))
        for series_name in ground_truth.series_names
    }


def evaluate_chart(model_name, ground_truth, pred_table, parsed, seconds, device="CPU", truncated=False):
    """Compare a predicted table with a chart's ground truth; return (value_rows, chart_row).

    There is one value row per true value; a value the model did not give (or that could
    not be paired) has match_method "missing" and no error. device says where the model
    ran, since seconds are only comparable on the same device; truncated marks an output
    that stopped at the model's length limit.
    """
    y_bottom, y_top = ground_truth.y_limits
    y_range = y_top - y_bottom
    gt_table = ground_truth_table(ground_truth)

    # One row per true value, with the paired predicted value and its error.
    value_rows = []
    for series_match in match_series(gt_table, pred_table, y_range):
        gt_points = gt_table[series_match.gt_series]
        pred_points = pred_table.get(series_match.pred_series, {})
        for pair in series_match.point_matches:
            gt_value = gt_points[pair.gt_label]
            matched = pair.pred_label is not None
            pred_value = pred_points[pair.pred_label] if matched else None
            abs_error = abs(pred_value - gt_value) if matched else None
            value_rows.append({
                "model": model_name,
                "chart_id": ground_truth.chart_id,
                "chart_type": ground_truth.chart_type,
                "n_series": len(gt_table),
                "series": series_match.gt_series,
                "pred_series": series_match.pred_series,
                "x_label": pair.gt_label,
                "pred_x_label": pair.pred_label,
                "match_method": pair.method,
                "gt_value": gt_value,
                "pred_value": pred_value,
                "abs_error": abs_error,
                "norm_error_pct": 100.0 * abs_error / y_range if matched else None,
                "y_range": y_range,
            })

    # One row per chart: did the table parse, and does it have the true shape?
    point_count = len(ground_truth.x_labels)
    count_match = len(pred_table) == len(gt_table) and all(
        len(points) == point_count for points in pred_table.values())
    chart_row = {
        "model": model_name,
        "chart_id": ground_truth.chart_id,
        "chart_type": ground_truth.chart_type,
        "n_series": len(gt_table),
        "n_points": point_count,
        "parsed": parsed,
        "count_match": count_match,
        "n_values": len(value_rows),
        "n_matched": sum(row["pred_value"] is not None for row in value_rows),
        "seconds": seconds,
        "device": device,
        "truncated": bool(truncated),
    }
    return value_rows, chart_row


def summarize(chart_rows, value_rows):
    """Return the model-selection table: one row per model and chart type (bar, line, all).

    Mean and median errors are over the matched values; coverage, the shares within 2% and
    5% of the y range and the capped mean are over all true values. The capped mean counts
    each error as at most 100% of the range and a missing value as 100%, so a few wildly
    wrong values cannot decide it and skipping values does not help.
    """
    charts = pd.DataFrame(chart_rows)
    values = pd.DataFrame(value_rows)
    summary_rows = []
    for model_name in charts["model"].unique():
        for chart_type in CHART_TYPES:
            # Charts and values of this model (and chart type, unless "all").
            chart_mask = charts["model"] == model_name
            value_mask = values["model"] == model_name
            if chart_type != "all":
                chart_mask &= charts["chart_type"] == chart_type
                value_mask &= values["chart_type"] == chart_type
            chart_subset, value_subset = charts[chart_mask], values[value_mask]
            errors = pd.to_numeric(value_subset["norm_error_pct"], errors="coerce")
            matched_errors = errors.dropna()
            capped_errors = errors.fillna(ERROR_CAP_PCT).clip(upper=ERROR_CAP_PCT)
            value_count = max(len(value_subset), 1)
            devices = chart_subset["device"].unique()

            summary_rows.append({
                "model": model_name,
                "chart_type": chart_type,
                "charts": len(chart_subset),
                "parse_success_pct": 100.0 * chart_subset["parsed"].mean(),
                "count_match_pct": 100.0 * chart_subset["count_match"].mean(),
                "coverage_pct": 100.0 * chart_subset["n_matched"].sum() / max(chart_subset["n_values"].sum(), 1),
                "mean_error_pct": matched_errors.mean() if len(matched_errors) else float("nan"),
                "median_error_pct": matched_errors.median() if len(matched_errors) else float("nan"),
                "capped_mean_error_pct": capped_errors.mean() if len(capped_errors) else float("nan"),
                "within_2_pct": 100.0 * (errors <= 2.0).sum() / value_count,
                "within_5_pct": 100.0 * (errors <= 5.0).sum() / value_count,
                "seconds_per_chart": chart_subset["seconds"].mean(),
                "device": devices[0] if len(devices) == 1 else "mixed",
            })
    return pd.DataFrame(summary_rows)


def select_model(summary, min_parse_success_pct=MIN_PARSE_SUCCESS_PCT, tie_margin_pp=TIE_MARGIN_PP,
                 display_name=str):
    """Apply the selection rule to the "all" rows of a summary; return (model name or None, reason).

    Rule: among models that parse at least 90% of the charts, take the lowest capped mean
    error; if others are within 0.5 percentage points of it, take the fastest of those.
    Speeds are only compared between models timed on the same device (a GPU time says
    nothing about CPU speed). display_name turns model names into the names used in the
    reason.
    """
    overall = summary[summary["chart_type"] == "all"]
    eligible = overall[(overall["parse_success_pct"] >= min_parse_success_pct) & overall[SELECTION_COLUMN].notna()]
    excluded = overall[~overall.index.isin(eligible.index)]
    excluded_note = "".join(
        f" {display_name(row.model)} was excluded (parsed {row.parse_success_pct:.0f}% of the charts, below {min_parse_success_pct:.0f}%)."
        for row in excluded.itertuples())
    if eligible.empty:
        return None, f"No model parsed at least {min_parse_success_pct:.0f}% of the charts.{excluded_note}"

    # Lowest capped mean error; within the tie margin, the fastest model timed on the same device.
    most_accurate = eligible.loc[eligible[SELECTION_COLUMN].idxmin()]
    close = eligible[eligible[SELECTION_COLUMN] <= most_accurate[SELECTION_COLUMN] + tie_margin_pp]
    if "device" in close.columns:
        same_device = close[close["device"] == most_accurate.device]
    else:
        same_device = close
    chosen = same_device.sort_values(["seconds_per_chart", SELECTION_COLUMN]).iloc[0]
    if len(same_device) == 1:
        reason = (f"{display_name(chosen.model)} has the lowest {SELECTION_DESCRIPTION} "
                  f"({chosen[SELECTION_COLUMN]:.2f}% of the y range) among the models that parsed at least "
                  f"{min_parse_success_pct:.0f}% of the charts.")
    else:
        others = ", ".join(f"{display_name(row['model'])} {row[SELECTION_COLUMN]:.2f}% / {row['seconds_per_chart']:.1f} s"
                           for _, row in same_device.iterrows() if row["model"] != chosen.model)
        reason = (f"{SELECTION_DESCRIPTION.capitalize()}s within {tie_margin_pp} percentage points "
                  f"({display_name(chosen.model)} {chosen[SELECTION_COLUMN]:.2f}% / {chosen.seconds_per_chart:.1f} s; "
                  f"{others}), so the faster model, {display_name(chosen.model)}, was chosen.")

    # Models within the margin but timed elsewhere: their speed cannot break the tie.
    other_devices = close[~close.index.isin(same_device.index)]
    device_note = "".join(
        f" {display_name(row['model'])} ({row[SELECTION_COLUMN]:.2f}%) is within {tie_margin_pp} points but was "
        f"timed on {row['device']}, so the speeds are not comparable and the lower error decides."
        for _, row in other_devices.iterrows())
    return chosen.model, reason + device_note + excluded_note


def robustness_check(summary, display_name=str):
    """Name the model each other criterion would favor on the "all" rows, one line per criterion."""
    overall = summary[summary["chart_type"] == "all"]
    lines = []
    for column, description, lower_is_better, value_format in ROBUSTNESS_CRITERIA:
        values = overall[column]
        if values.notna().sum() == 0:
            continue
        best = overall.loc[values.idxmin() if lower_is_better else values.idxmax()]
        lines.append(f"{description}: {display_name(best.model)} ({value_format.format(best[column])})")
    return lines


def error_concentration(value_rows, display_name=str):
    """For each model, the chart that holds the largest part of its summed error, and the mean without it.

    One wildly wrong chart (e.g. 150 read for 1.50 on a 0-2 axis) can decide a mean error;
    one line per model makes that visible next to the decision.
    """
    values = pd.DataFrame(value_rows)
    lines = []
    for model_name in values["model"].unique():
        model_values = values[values["model"] == model_name]
        errors = pd.to_numeric(model_values["norm_error_pct"], errors="coerce")
        chart_error_sums = errors.groupby(model_values["chart_id"]).sum()  # missing values add nothing
        worst_chart = chart_error_sums.idxmax()
        total_error = chart_error_sums.sum()
        share = 100.0 * chart_error_sums[worst_chart] / total_error if total_error > 0 else 0.0

        # Mean over the matched values, with and without the worst chart.
        matched_errors = errors.dropna()
        errors_without = errors[model_values["chart_id"] != worst_chart].dropna()
        mean_without = f"{errors_without.mean():.2f}%" if len(errors_without) else "n/a"
        mean_with = f"{matched_errors.mean():.2f}%" if len(matched_errors) else "n/a"
        lines.append(f"{display_name(model_name)}: {worst_chart} holds {share:.1f}% of the summed error; "
                     f"mean error without it {mean_without} (with it {mean_with})")
    return lines
