"""Run a chart-to-table model over many charts of the generated dataset, resumably.

Each reading is appended to a JSONL file (outputs/raw/<model>_<split>.jsonl) as soon as
its chart is read. A run that stops can be started again: charts already in the file
are skipped.
"""

import time
from dataclasses import replace
from pathlib import Path

from chart_digitizer.ai_path.reading import ChartReading, append_record, load_records


def select_charts(index_rows, split, limit=None):
    """Return the index rows of one split in chart-id order; only the first `limit` if given.

    The generator alternates bar and line charts, so the first 2k charts of a split are
    k bar charts and k line charts.
    """
    split_rows = sorted((row for row in index_rows if row["split"] == split), key=lambda row: row["chart_id"])
    return split_rows[:limit] if limit else split_rows


def read_done_chart_ids(output_path):
    """Return the chart ids already recorded in a raw-output file (empty when there is no file)."""
    output_path = Path(output_path)
    if not output_path.exists():
        return set()
    return {record["chart_id"] for record in load_records(output_path)}


def run_model_on_charts(runner, chart_rows, data_dir, output_path, log=print):
    """Read every chart that is not yet in output_path with runner.run and append its record.

    chart_rows are dataset index rows; their image paths are relative to data_dir and are
    stored that way. An exception inside the model is saved as a failed reading and the
    run goes on. Returns the readings made by this call.
    """
    done_chart_ids = read_done_chart_ids(output_path)
    readings = []
    for position, row in enumerate(chart_rows, start=1):
        if row["chart_id"] in done_chart_ids:
            continue

        # Read the chart; a crash of the model becomes a failed reading.
        start_time = time.perf_counter()
        try:
            reading = runner.run(Path(data_dir) / row["image_file"])
        except Exception as error:  # noqa: BLE001 - any model failure must not stop a long run
            reading = ChartReading(runner.model_name, row["image_file"], "", {},
                                   time.perf_counter() - start_time, parse_error=f"inference failed: {error!r}")

        # Save it at once, so an interrupted run loses at most one chart.
        reading = replace(reading, image_path=row["image_file"])
        append_record(output_path, reading.to_record(row["chart_id"]))
        readings.append(reading)
        status = "parsed" if reading.parsed else f"NOT parsed ({reading.parse_error})"
        log(f"[{position}/{len(chart_rows)}] {row['chart_id']} {row['chart_type']}: {reading.seconds:.1f} s, {status}")
    return readings
