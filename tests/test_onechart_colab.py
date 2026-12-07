"""Tests for the resumable OneChart run of the Colab notebook, with a stand-in chat function.

OneChart needs a CUDA GPU; these tests replace model.chat by small functions so that the
notebook's loop (resume, retries, stop on repeated failures, smoke test) is checked here.
"""

import json

import pytest

from chart_digitizer.ai_path.onechart import readings_from_colab_results
from chart_digitizer.ai_path.onechart_colab import charts_to_read, run_charts, smoke_test
from chart_digitizer.synth.dataset import generate_splits
from chart_digitizer.synth.ground_truth import ChartGroundTruth
from test_onechart_parser import MULTI_SERIES_UNRELIABLE, SINGLE_SERIES_RELIABLE

METADATA = {"model_id": "kppkkp/OneChart", "gpu": "Tesla T4", "transformers": "4.37.2"}


def fake_charts(count):
    """Chart descriptions as charts_to_read returns them (no image files needed by fake chats)."""
    return [{"chart_id": f"val_{index:04d}", "image_file": f"val/val_{index:04d}.png",
             "image_path": f"/content/data/val/val_{index:04d}.png", "n_series": 1 + index % 3,
             "ground_truth_fingerprint": f"{index:040d}"} for index in range(count)]


def failing_chat_for(failing_chart_ids):
    """A chat that fails on the given charts and answers every other chart."""
    def chat(image_path):
        if any(chart_id in image_path for chart_id in failing_chart_ids):
            raise RuntimeError("CUDA error: device-side assert triggered")
        return SINGLE_SERIES_RELIABLE
    return chat


def test_a_rerun_keeps_finished_charts_and_retries_failed_ones(tmp_path):
    results_path = tmp_path / "onechart_val_raw.json"
    charts = fake_charts(3)
    run_charts(failing_chat_for({"val_0001"}), charts, results_path, METADATA, log=lambda message: None)
    first_run = json.loads(results_path.read_text(encoding="utf-8"))
    failed_record = next(record for record in first_run["records"] if record["chart_id"] == "val_0001")
    assert "CUDA error" in failed_record["error"] and "Traceback" in failed_record["error"]

    read_paths = []

    def counting_chat(image_path):
        read_paths.append(image_path)
        return SINGLE_SERIES_RELIABLE

    results = run_charts(counting_chat, charts, results_path, METADATA, log=lambda message: None)

    assert read_paths == ["/content/data/val/val_0001.png"]
    assert sorted(record["chart_id"] for record in results["records"]) == ["val_0000", "val_0001", "val_0002"]
    assert all(record["error"] is None for record in results["records"])
    assert results["gpu"] == "Tesla T4"
    assert results["records"][0]["reliable_distance"] == pytest.approx(0.0123)


def test_the_run_stops_after_three_failures_in_a_row(tmp_path):
    results_path = tmp_path / "onechart_val_raw.json"
    messages = []
    always_failing = failing_chat_for({"val_"})

    with pytest.raises(RuntimeError, match="3 charts in a row"):
        run_charts(always_failing, fake_charts(10), results_path, METADATA, log=messages.append)

    saved = json.loads(results_path.read_text(encoding="utf-8"))
    assert len(saved["records"]) == 3
    assert any("CUDA error" in message for message in messages)  # the error is shown, not only stored


def test_smoke_test_shows_a_single_and_a_multi_series_chart():
    outputs = {"val_0000": SINGLE_SERIES_RELIABLE, "val_0001": MULTI_SERIES_UNRELIABLE}
    messages = []

    smoke_test(lambda image_path: outputs[image_path[-12:-4]], fake_charts(3), log=messages.append)

    report = "\n".join(messages)
    assert "val_0000 (1 series)" in report and "val_0001 (2 series)" in report
    assert "parsed: {'value': {'Jan': 8.6" in report


def test_smoke_test_stops_when_onechart_fails():
    with pytest.raises(RuntimeError, match="val_0000"):
        smoke_test(failing_chat_for({"val_0000"}), fake_charts(3), log=lambda message: None)


def test_results_of_real_charts_import_on_the_laptop(tmp_path):
    data_dir = tmp_path / "generated"
    generate_splits(seed=2039, output_root=data_dir, splits=["val"], sizes={"val": 2})
    charts = charts_to_read(data_dir, "val")
    assert [chart["chart_id"] for chart in charts] == ["val_0000", "val_0001"]
    assert charts[0]["image_path"] == str(data_dir / "val" / "val_0000.png")

    results = run_charts(lambda image_path: SINGLE_SERIES_RELIABLE, charts, tmp_path / "raw.json", METADATA,
                         log=lambda message: None)
    ground_truths = {chart["chart_id"]: ChartGroundTruth.load_json(data_dir / "val" / f"{chart['chart_id']}.json")
                     for chart in charts}
    readings, mismatched_ids = readings_from_colab_results(results, ground_truths)

    assert mismatched_ids == [] and sorted(readings) == ["val_0000", "val_0001"]
    assert readings["val_0000"].parsed
