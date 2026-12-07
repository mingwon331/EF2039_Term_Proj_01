"""Resumable OneChart run for notebooks/onechart_val_colab.ipynb, kept here so that it is tested.

The notebook passes OneChart's chat function in (it needs a CUDA GPU). The results file is
saved after every chart. A re-run keeps the charts that succeeded and retries the ones that
failed. After three failures in a row the run stops with the error, because a broken setup
would otherwise record a failure for every chart within seconds. smoke_test reads one
single-series and one multi-series chart first and shows the raw output and the parsed
table, so that a problem shows up before the long run.

Only the standard library, Pillow (through the parser module) and the project's own
modules are imported: the notebook's Python is Colab's, not the project environment.
"""

import csv
import json
import time
import traceback
from pathlib import Path

from chart_digitizer.ai_path.onechart import parse_onechart_output, parse_onechart_reliability
from chart_digitizer.ai_path.table_parsing import TableParseError
from chart_digitizer.synth.ground_truth import ChartGroundTruth

MAX_CONSECUTIVE_FAILURES = 3


def charts_to_read(data_dir, split="val"):
    """Return the charts of one split as run_charts needs them, from the dataset's index.csv.

    Each chart: chart id, image path relative to data_dir and absolute, number of series,
    and the fingerprint of its data table (checked again by the import on the laptop).
    """
    data_dir = Path(data_dir)
    with open(data_dir / "index.csv", encoding="utf-8", newline="") as index_file:
        rows = [row for row in csv.DictReader(index_file) if row["split"] == split]
    charts = []
    for row in sorted(rows, key=lambda row: row["chart_id"]):
        ground_truth = ChartGroundTruth.load_json(data_dir / row["json_file"])
        charts.append({
            "chart_id": row["chart_id"],
            "image_file": row["image_file"],
            "image_path": str(data_dir / row["image_file"]),
            "n_series": int(row["n_series"]),
            "ground_truth_fingerprint": ground_truth.table_fingerprint(),
        })
    return charts


def load_results(results_path, metadata):
    """Return the results of an earlier run without its failed charts, or new empty results.

    Failed charts are dropped so that they are read again; the current metadata (model,
    versions, GPU) replaces the old one.
    """
    results_path = Path(results_path)
    if not results_path.exists():
        return {**metadata, "records": []}
    earlier = json.loads(results_path.read_text(encoding="utf-8"))
    finished = [record for record in earlier["records"] if record.get("error") is None]
    return {**earlier, **metadata, "records": finished}


def read_chart(chat, chart):
    """Run chat on one chart and return its record; a failure keeps the full traceback."""
    start_time = time.perf_counter()
    try:
        raw_output, error = chat(chart["image_path"]), None
    except Exception:  # noqa: BLE001 - recorded; run_charts decides whether to stop
        raw_output, error = "", traceback.format_exc()
    seconds = time.perf_counter() - start_time
    return {
        "chart_id": chart["chart_id"],
        "image_file": chart["image_file"],
        "raw_output": raw_output,
        "seconds": round(seconds, 3),
        "reliable_distance": parse_onechart_reliability(raw_output)["reliable_distance"],
        "error": error,
        "ground_truth_fingerprint": chart["ground_truth_fingerprint"],
    }


def run_charts(chat, charts, results_path, metadata, log=print, max_consecutive_failures=MAX_CONSECUTIVE_FAILURES):
    """Read every chart that has no successful record yet, saving the results after each one.

    Returns the results ({**metadata, "records": [...]}). Raises RuntimeError after
    max_consecutive_failures failures in a row; the results file keeps everything so far.
    """
    results_path = Path(results_path)
    results = load_results(results_path, metadata)
    finished_ids = {record["chart_id"] for record in results["records"]}
    consecutive_failures = 0
    for chart in charts:
        if chart["chart_id"] in finished_ids:
            continue
        record = read_chart(chat, chart)
        results["records"].append(record)
        results_path.write_text(json.dumps(results, indent=1), encoding="utf-8")

        # Show every result; stop when the setup is clearly broken.
        if record["error"] is None:
            consecutive_failures = 0
            log(f"{record['chart_id']}: {record['seconds']:.1f} s  {record['raw_output'][:80]!r}")
        else:
            consecutive_failures += 1
            log(f"{record['chart_id']}: FAILED\n{record['error']}")
            if consecutive_failures >= max_consecutive_failures:
                raise RuntimeError(
                    f"OneChart failed on {consecutive_failures} charts in a row, so the run stopped. Fix the "
                    f"problem shown above and run this cell again: finished charts are kept, failed ones retried.")
    return results


def smoke_test(chat, charts, log=print):
    """Read the first single-series and the first multi-series chart and show the output.

    Prints the raw output and the parsed table of each; raises RuntimeError if chat fails.
    """
    single_series = next(chart for chart in charts if chart["n_series"] == 1)
    multi_series = next(chart for chart in charts if chart["n_series"] > 1)
    for chart in (single_series, multi_series):
        record = read_chart(chat, chart)
        if record["error"] is not None:
            raise RuntimeError(f"OneChart failed on {chart['chart_id']}:\n{record['error']}")
        try:
            table = parse_onechart_output(record["raw_output"])
        except TableParseError as error:
            table = f"NOT parsed ({error})"
        log(f"--- {chart['chart_id']} ({chart['n_series']} series), {record['seconds']:.1f} s\n"
            f"{record['raw_output']}\nparsed: {table}")
