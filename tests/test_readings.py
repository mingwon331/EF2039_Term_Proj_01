"""Tests for the common model-reading records and the import of OneChart's Colab results."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from chart_digitizer.ai_path.deplot import parse_deplot_output
from chart_digitizer.ai_path.onechart import readings_from_colab_results
from chart_digitizer.ai_path.reading import (ChartReading, load_model_records, load_records, read_chart_image,
                                            save_records)
from chart_digitizer.synth.dataset import generate_chart
from test_onechart_parser import SINGLE_SERIES_RELIABLE

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_IMAGE = REPO_ROOT / "data" / "samples" / "sample_0002.png"


def test_records_survive_a_jsonl_round_trip(tmp_path):
    reading = ChartReading(
        model_name="deplot", image_path="val/val_0000.png", raw_output="A | 1",
        table={"value": {"A": 1.0}}, seconds=12.3456, parse_error=None,
    )
    output_path = tmp_path / "raw" / "deplot_val.jsonl"
    save_records(output_path, [reading.to_record("val_0000"), reading.to_record("val_0001")])
    records = load_records(output_path)
    assert [record["chart_id"] for record in records] == ["val_0000", "val_0001"]
    assert records[0]["table"] == {"value": {"A": 1.0}}
    assert records[0]["seconds"] == pytest.approx(12.346)


def test_reading_counts_as_parsed_only_with_numbers():
    with_numbers = ChartReading("m", "x.png", "raw", {"s": {"A": 1.0}}, 1.0)
    empty_table = ChartReading("m", "x.png", "raw", {}, 1.0)
    failed = ChartReading("m", "x.png", "raw", {}, 1.0, parse_error="no table")
    assert with_numbers.parsed and not empty_table.parsed and not failed.parsed


def test_colab_results_become_readings_and_fingerprints_are_checked(tmp_path):
    first_chart = generate_chart(seed=2039, split="val", index=0, output_dir=tmp_path)
    second_chart = generate_chart(seed=2039, split="val", index=1, output_dir=tmp_path)
    third_chart = generate_chart(seed=2039, split="val", index=2, output_dir=tmp_path)
    colab_results = {"gpu": "Tesla T4", "records": [
        {"chart_id": "val_0000", "image_file": "val/val_0000.png", "raw_output": SINGLE_SERIES_RELIABLE,
         "seconds": 1.5, "reliable_distance": 0.0123, "error": None,
         "ground_truth_fingerprint": first_chart.table_fingerprint()},
        {"chart_id": "val_0001", "image_file": "val/val_0001.png", "raw_output": SINGLE_SERIES_RELIABLE,
         "seconds": 1.2, "reliable_distance": 0.0123, "error": None,
         "ground_truth_fingerprint": "0" * 40},  # Colab generated a different chart
        {"chart_id": "val_0002", "image_file": "val/val_0002.png", "raw_output": "",
         "seconds": 0.4, "reliable_distance": None, "error": "RuntimeError: CUDA error",
         "ground_truth_fingerprint": third_chart.table_fingerprint()},
    ]}
    ground_truths = {"val_0000": first_chart, "val_0001": second_chart, "val_0002": third_chart}

    readings, mismatched_ids = readings_from_colab_results(colab_results, ground_truths)

    assert mismatched_ids == ["val_0001"]
    assert sorted(readings) == ["val_0000", "val_0002"]
    reliable_reading = readings["val_0000"]
    assert reliable_reading.model_name == "onechart"
    assert reliable_reading.table == {"value": {"Jan": 8.6, "Feb": 1600.0, "Mar": 9.8}}
    assert reliable_reading.seconds == 1.5
    assert reliable_reading.extra == {"reliable_distance": 0.0123, "reliable": True, "device": "GPU (Tesla T4)"}
    failed_reading = readings["val_0002"]
    assert not failed_reading.parsed
    assert "CUDA error" in failed_reading.parse_error


def test_read_chart_image_gives_the_model_an_rgb_image_and_parses_its_output():
    seen_images = []

    def fake_generate(image):
        seen_images.append((image.mode, image.size))
        return "TITLE |  <0x0A> City | Revenue <0x0A> Tokyo | 103.8"

    reading = read_chart_image("deplot", fake_generate, parse_deplot_output, SAMPLE_IMAGE)

    assert seen_images and seen_images[0][0] == "RGB"
    assert reading.model_name == "deplot"
    assert reading.raw_output == "TITLE |  <0x0A> City | Revenue <0x0A> Tokyo | 103.8"
    assert reading.table == {"Revenue": {"Tokyo": 103.8}}
    assert reading.parsed and reading.seconds >= 0


def test_read_chart_image_records_a_parse_failure_instead_of_raising():
    reading = read_chart_image("deplot", lambda image: "no table here", parse_deplot_output, SAMPLE_IMAGE)
    assert not reading.parsed
    assert reading.table == {}
    assert "no header and data rows" in reading.parse_error


def test_load_model_records_skips_models_without_records(tmp_path):
    first = ChartReading("deplot", "val/val_0000.png", "A | 1", {"s": {"A": 1.0}}, 1.0).to_record("val_0000")
    rerun = dict(first, seconds=2.0)
    other_split = dict(first, chart_id="test_0000")
    save_records(tmp_path / "deplot_val.jsonl", [first, rerun, other_split])
    save_records(tmp_path / "onechart_val.jsonl", [])  # an import that matched no chart

    records = load_model_records(tmp_path, ["deplot", "unichart", "onechart"], "val", chart_ids={"val_0000"})

    assert list(records) == ["deplot"]
    assert records["deplot"]["val_0000"]["seconds"] == 2.0  # the last record of a chart wins


def test_import_refuses_results_that_match_no_local_chart(tmp_path):
    data_dir = tmp_path / "generated"
    generate_chart(seed=2039, split="val", index=0, output_dir=data_dir / "val")
    colab_path = tmp_path / "onechart_val_raw.json"
    colab_path.write_text(json.dumps({"gpu": "Tesla T4", "records": [
        {"chart_id": "val_0000", "image_file": "val/val_0000.png", "raw_output": SINGLE_SERIES_RELIABLE,
         "seconds": 1.0, "reliable_distance": 0.01, "error": None, "ground_truth_fingerprint": "0" * 40},
    ]}), encoding="utf-8")
    output_path = tmp_path / "onechart_val.jsonl"

    completed = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "import_onechart_results.py"), "--input", str(colab_path),
         "--data", str(data_dir), "--output", str(output_path)],
        capture_output=True, text=True)

    assert completed.returncode != 0
    assert "No OneChart result matches" in completed.stdout + completed.stderr
    assert not output_path.exists()
