"""Error metrics of chart-to-table models against the ground truth, and the selection rule.

evaluate_chart compares one model reading with its chart and gives one row per true value
(predicted value, error as a percentage of the chart's y-axis range) and one row per chart
(parsed, same number of series and points, values matched, seconds). summarize turns those
rows into the model-selection table; select_model applies the selection rule to it.
"""

import pandas as pd

from chart_digitizer.eval.matching import match_series

CHART_TYPES = ("bar", "line", "all")
MIN_PARSE_SUCCESS_PCT = 90.0   # a model must parse at least this share of the charts
TIE_MARGIN_PP = 0.5            # mean errors this close (percentage points) count as a tie


def ground_truth_table(ground_truth):
    """Return {series: {x label: value}} of a chart's ground truth."""
    return {
        series_name: dict(zip(ground_truth.x_labels, ground_truth.values[series_name]))
        for series_name in ground_truth.series_names
    }


def evaluate_chart(model_name, ground_truth, pred_table, parsed, seconds):
    """Compare a predicted table with a chart's ground truth; return (value_rows, chart_row).

    There is one value row per true value; a value the model did not give (or that could
    not be paired) has match_method "missing" and no error.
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
                "match_method": series_match.method if matched else "missing",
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
    }
    return value_rows, chart_row


def summarize(chart_rows, value_rows):
    """Return the model-selection table: one row per model and chart type (bar, line, all).

    Mean and median errors are over the matched values; coverage and the shares within 2%
    and 5% of the y range are over all true values (a missing value is never within).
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
            value_count = max(len(value_subset), 1)

            summary_rows.append({
                "model": model_name,
                "chart_type": chart_type,
                "charts": len(chart_subset),
                "parse_success_pct": 100.0 * chart_subset["parsed"].mean(),
                "count_match_pct": 100.0 * chart_subset["count_match"].mean(),
                "coverage_pct": 100.0 * chart_subset["n_matched"].sum() / max(chart_subset["n_values"].sum(), 1),
                "mean_error_pct": matched_errors.mean() if len(matched_errors) else float("nan"),
                "median_error_pct": matched_errors.median() if len(matched_errors) else float("nan"),
                "within_2_pct": 100.0 * (errors <= 2.0).sum() / value_count,
                "within_5_pct": 100.0 * (errors <= 5.0).sum() / value_count,
                "seconds_per_chart": chart_subset["seconds"].mean(),
            })
    return pd.DataFrame(summary_rows)


def select_model(summary, min_parse_success_pct=MIN_PARSE_SUCCESS_PCT, tie_margin_pp=TIE_MARGIN_PP,
                 display_name=str):
    """Apply the selection rule to the "all" rows of a summary; return (model name or None, reason).

    Rule: among models that parse at least 90% of the charts, take the lowest mean
    normalized error; if others are within 0.5 percentage points of it, take the fastest
    of those. display_name turns model names into the names used in the reason.
    """
    overall = summary[summary["chart_type"] == "all"]
    eligible = overall[(overall["parse_success_pct"] >= min_parse_success_pct) & overall["mean_error_pct"].notna()]
    excluded = overall[~overall.index.isin(eligible.index)]
    excluded_note = "".join(
        f" {display_name(row.model)} was excluded (parsed {row.parse_success_pct:.0f}% of the charts, below {min_parse_success_pct:.0f}%)."
        for row in excluded.itertuples())
    if eligible.empty:
        return None, f"No model parsed at least {min_parse_success_pct:.0f}% of the charts.{excluded_note}"

    # Lowest mean error, then the fastest model among those within the tie margin.
    best_error = eligible["mean_error_pct"].min()
    close = eligible[eligible["mean_error_pct"] <= best_error + tie_margin_pp]
    chosen = close.sort_values(["seconds_per_chart", "mean_error_pct"]).iloc[0]
    if len(close) == 1:
        reason = (f"{display_name(chosen.model)} has the lowest mean error ({chosen.mean_error_pct:.2f}% of the y range) "
                  f"among the models that parsed at least {min_parse_success_pct:.0f}% of the charts.")
    else:
        others = ", ".join(f"{display_name(row.model)} {row.mean_error_pct:.2f}% / {row.seconds_per_chart:.1f} s"
                           for row in close.itertuples() if row.model != chosen.model)
        reason = (f"Mean errors within {tie_margin_pp} percentage points ({display_name(chosen.model)} "
                  f"{chosen.mean_error_pct:.2f}% / {chosen.seconds_per_chart:.1f} s; {others}), "
                  f"so the faster model, {display_name(chosen.model)}, was chosen.")
    return chosen.model, reason + excluded_note
