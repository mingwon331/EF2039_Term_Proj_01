"""Score a filled comparison template against the ground truth: WebPlotDigitizer by hand, or a general AI.

A template (comparisons/<kit>/template.csv) has one row per value read from a chart:

    chart_id, series, x_label, value, seconds

seconds is the time spent on the chart; it may be on any of the chart's rows (the largest
counts). Every chart of the kit is scored, and a chart without rows counts as unread: all
its true values are missing. The ground truth is read from data/generated, never from the
kits. The scores use the same pairing and metrics as the model selection
(eval.matching, eval.metrics): errors as % of the chart's y range, the capped mean (a
missing value counts as 100%), the shares within 2% and 5%, and the coverage.
"""

import csv
import math

from chart_digitizer.ai_path.table_parsing import parse_number
from chart_digitizer.eval.metrics import evaluate_chart, summarize
from chart_digitizer.synth.ground_truth import ChartGroundTruth

TEMPLATE_COLUMNS = ("chart_id", "series", "x_label", "value", "seconds")
SUMMARY_COLUMNS = ("chart_type", "charts", "coverage_pct", "capped_mean_error_pct", "mean_error_pct",
                   "median_error_pct", "within_2_pct", "within_5_pct", "seconds_per_chart")


def read_template(path):
    """{chart id: ({series: {x label: value}}, seconds or None)} of the rows that hold a number.

    The file may come from Excel (UTF-8 with a byte order mark). A label repeated within a
    series keeps both values, the second as "<label> #2", as the DePlot parser does.
    """
    charts = {}
    with open(path, encoding="utf-8-sig", newline="") as template:
        for row in csv.DictReader(template):
            value = parse_number((row.get("value") or "").strip())
            chart_id = (row.get("chart_id") or "").strip()
            if not chart_id or value is None or not math.isfinite(value):
                continue
            table, seconds = charts.setdefault(chart_id, ({}, None))
            points = table.setdefault((row.get("series") or "").strip() or "Series 1", {})
            label = (row.get("x_label") or "").strip()
            unique, copy = label, 2
            while unique in points:
                unique, copy = f"{label} #{copy}", copy + 1
            points[unique] = value
            spent = parse_number((row.get("seconds") or "").strip())
            if spent is not None and (seconds is None or spent > seconds):
                charts[chart_id] = (table, spent)
    return charts


def ground_truth_of(chart_id, data_dir):
    """The ground truth of a generated chart: data_dir/<split>/<chart id>.json."""
    split = chart_id.rsplit("_", 1)[0]
    return ChartGroundTruth.load_json(data_dir / split / f"{chart_id}.json")


def score_template(path, chart_ids, data_dir, method):
    """The summary table (one row per chart type: bar, line, all) of a filled template.

    method names who read the charts ("WebPlotDigitizer by hand", "a general AI"). Raises
    ValueError when the template holds no value yet.
    """
    charts = read_template(path)
    if not charts:
        raise ValueError(f"{path} has no values yet: fill it in first")
    value_rows, chart_rows = [], []
    for chart_id in chart_ids:
        table, seconds = charts.get(chart_id, ({}, None))
        values, chart_row = evaluate_chart(method, ground_truth_of(chart_id, data_dir), table, parsed=bool(table),
                                           seconds=seconds if seconds is not None else math.nan, device=method)
        value_rows += values
        chart_rows.append(chart_row)
    return summarize(chart_rows, value_rows)


def markdown_table(summary):
    """The summary as a Markdown table (percentages with one decimal, seconds per chart)."""
    lines = ["| chart type | charts | coverage | capped mean | mean error | median error | within 2% | within 5% "
             "| seconds per chart |", "|---|---|---|---|---|---|---|---|---|"]
    for row in summary.to_dict("records"):
        cells = [row["chart_type"], str(row["charts"])]
        cells += ["-" if math.isnan(row[column]) else f"{row[column]:.1f}%" for column in SUMMARY_COLUMNS[2:8]]
        cells.append("-" if math.isnan(row["seconds_per_chart"]) else f"{row['seconds_per_chart']:.0f}")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
