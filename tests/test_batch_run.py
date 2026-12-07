"""Tests for running a model over many charts: chart selection, resuming and error handling.

FakeRunner stands in for DePlot/UniChart, which take seconds to minutes per chart.
"""

from pathlib import Path

from chart_digitizer.ai_path.batch_run import run_model_on_charts, select_charts
from chart_digitizer.ai_path.reading import ChartReading, load_records

INDEX_ROWS = [
    {"chart_id": "val_0001", "split": "val", "chart_type": "line", "image_file": "val/val_0001.png"},
    {"chart_id": "train_0000", "split": "train", "chart_type": "bar", "image_file": "train/train_0000.png"},
    {"chart_id": "val_0000", "split": "val", "chart_type": "bar", "image_file": "val/val_0000.png"},
    {"chart_id": "val_0002", "split": "val", "chart_type": "bar", "image_file": "val/val_0002.png"},
]


class FakeRunner:
    """Returns a fixed one-value table, remembers which images it read, and can fail on one chart."""

    model_name = "fake"

    def __init__(self, failing_chart_id=None):
        self.read_image_names = []
        self.failing_chart_id = failing_chart_id

    def run(self, image_path):
        self.read_image_names.append(Path(image_path).name)
        if Path(image_path).stem == self.failing_chart_id:
            raise RuntimeError("out of memory")
        return ChartReading("fake", str(image_path), "A | 1", {"s": {"A": 1.0}}, 0.5)


def ignore_log(message):
    """Swallow progress messages in tests."""


def test_select_charts_keeps_one_split_in_chart_order_up_to_the_limit():
    assert [row["chart_id"] for row in select_charts(INDEX_ROWS, "val")] == ["val_0000", "val_0001", "val_0002"]
    assert [row["chart_id"] for row in select_charts(INDEX_ROWS, "val", limit=2)] == ["val_0000", "val_0001"]


def test_a_run_resumes_after_the_charts_already_saved(tmp_path):
    output_path = tmp_path / "raw" / "fake_val.jsonl"
    charts = select_charts(INDEX_ROWS, "val")
    run_model_on_charts(FakeRunner(), charts[:2], tmp_path, output_path, log=ignore_log)

    resumed_runner = FakeRunner()
    run_model_on_charts(resumed_runner, charts, tmp_path, output_path, log=ignore_log)

    assert resumed_runner.read_image_names == ["val_0002.png"]
    records = load_records(output_path)
    assert [record["chart_id"] for record in records] == ["val_0000", "val_0001", "val_0002"]
    assert records[0]["image_path"] == "val/val_0000.png"  # relative to the dataset root


def test_a_model_error_is_saved_and_the_run_goes_on(tmp_path):
    output_path = tmp_path / "fake_val.jsonl"
    runner = FakeRunner(failing_chart_id="val_0001")

    readings = run_model_on_charts(runner, select_charts(INDEX_ROWS, "val"), tmp_path, output_path, log=ignore_log)

    assert [reading.parsed for reading in readings] == [True, False, True]
    failed_record = load_records(output_path)[1]
    assert failed_record["chart_id"] == "val_0001"
    assert "out of memory" in failed_record["parse_error"]
