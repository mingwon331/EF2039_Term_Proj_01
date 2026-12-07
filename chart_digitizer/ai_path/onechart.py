"""OneChart (kppkkp/OneChart): chart-to-JSON model with a built-in reliability check.

OneChart needs a CUDA GPU, so it runs in notebooks/onechart_val_colab.ipynb on Google
Colab. This module parses the text that its chat(..., reliable_check=True) returns:

    {"title": ..., "x_title": ..., "y_title": ..., "values": {...}}
    <Chart>: [numbers predicted by the auxiliary number head, normalized to 0..1]
    reliable_distence: tensor(0.0123)
    After OneChart checking, this prediction is reliable.   (or "This prediction may be has error!")

The reliability distance is the L1 distance between the numbers written in the JSON
(normalized to 0..1) and the auxiliary head's numbers; OneChart calls a prediction
reliable when it is below 0.1. ("distence" is the model's own spelling.)
"""

import json
import re

from chart_digitizer.ai_path.reading import ChartReading
from chart_digitizer.ai_path.table_parsing import TableParseError, parse_number

ONECHART_MODEL_ID = "kppkkp/OneChart"
RELIABLE_DISTANCE_PATTERN = re.compile(r"reliable_distence:\s*tensor\(\s*([-+0-9.eE]+)")
RELIABLE_VERDICT = "this prediction is reliable"
UNRELIABLE_VERDICT = "this prediction may be has error"
EMPTY_TITLES = {"", "none", "null"}


def load_onechart_json(raw_output):
    """Decode the JSON object at the start of a OneChart output."""
    start = raw_output.find("{")
    if start < 0:
        raise TableParseError("no JSON object in the OneChart output")
    try:
        data, _ = json.JSONDecoder().raw_decode(raw_output[start:])
    except json.JSONDecodeError as error:
        raise TableParseError(f"invalid JSON: {error}") from error
    if not isinstance(data, dict):
        raise TableParseError("the OneChart output is not a JSON object")
    return data


def parse_onechart_output(raw_output):
    """Return {series: {x label: value}} from a OneChart output.

    "values" maps x labels to numbers for a single series, or series names to such maps
    for several series. A single series is named after the y-axis title when there is one.
    """
    data = load_onechart_json(raw_output)
    values = data.get("values")
    if not isinstance(values, dict) or not values:
        raise TableParseError("no 'values' dictionary in the OneChart output")

    # Nested dictionaries are series; plain entries form one series together.
    table = {}
    single_series = {}
    for key, value in values.items():
        if isinstance(value, dict):
            parsed_points = {str(x_label): parse_number(cell) for x_label, cell in value.items()}
            table[str(key)] = {x_label: number for x_label, number in parsed_points.items() if number is not None}
        else:
            number = parse_number(value)
            if number is not None:
                single_series[str(key)] = number
    if single_series:
        y_title = str(data.get("y_title") or "").strip()
        series_name = y_title if y_title.lower() not in EMPTY_TITLES else "value"
        table.setdefault(series_name, {}).update(single_series)

    # Keep only series with at least one number.
    table = {series_name: points for series_name, points in table.items() if points}
    if not table:
        raise TableParseError("no numeric values in the OneChart output")
    return table


def parse_onechart_reliability(raw_output):
    """Return OneChart's own reliability check: {"reliable_distance": float|None, "reliable": bool|None}.

    reliable is None when the check did not run (reliable_check=False).
    """
    match = RELIABLE_DISTANCE_PATTERN.search(raw_output)
    lowered_output = raw_output.lower()
    if RELIABLE_VERDICT in lowered_output:
        reliable = True
    elif UNRELIABLE_VERDICT in lowered_output:
        reliable = False
    else:
        reliable = None
    return {"reliable_distance": float(match.group(1)) if match else None, "reliable": reliable}


def readings_from_colab_results(colab_results, ground_truths):
    """Turn the Colab notebook's results into ChartReadings, keyed by chart id.

    ground_truths maps chart ids to the locally generated ChartGroundTruth. A record whose
    data-table fingerprint differs from the local chart was computed on a different
    chart; it is left out and its id returned in mismatched_ids. Each reading notes the
    Colab GPU in extra["device"], since its timing is not comparable with CPU timings.
    """
    device = f"GPU ({colab_results.get('gpu', 'unknown')})"
    readings = {}
    mismatched_ids = []
    for record in colab_results["records"]:
        chart_id = record["chart_id"]
        local_ground_truth = ground_truths.get(chart_id)
        if local_ground_truth is None or local_ground_truth.table_fingerprint() != record["ground_truth_fingerprint"]:
            mismatched_ids.append(chart_id)
            continue

        # Parse the table; a failed chat() call or an unreadable output is a parse failure.
        raw_output = record["raw_output"]
        table, parse_error = {}, record.get("error")
        if parse_error is None:
            try:
                table = parse_onechart_output(raw_output)
            except TableParseError as error:
                parse_error = str(error)
        readings[chart_id] = ChartReading(
            model_name="onechart",
            image_path=record["image_file"],
            raw_output=raw_output,
            table=table,
            seconds=record["seconds"],
            parse_error=parse_error,
            extra={**parse_onechart_reliability(raw_output), "device": device},
        )
    return readings, mismatched_ids
