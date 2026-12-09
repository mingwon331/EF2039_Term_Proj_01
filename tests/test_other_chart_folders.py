"""Tests for reading charts from another folder (the Altair charts): the CV runner and the cross-check."""

from pathlib import Path

import pytest

import scripts.crosscheck as crosscheck
from scripts.run_cv import DATA_DIR, parse_arguments


def test_the_cv_runner_reads_another_chart_folder_under_its_own_split_name():
    arguments = parse_arguments(["--split", "altair", "--data", "data/generated/altair"])

    assert arguments.split == "altair"
    assert arguments.data == Path("data/generated/altair")


def test_the_cv_runner_reads_the_generated_splits_by_default():
    assert parse_arguments(["--split", "val"]).data == DATA_DIR


def test_the_cross_check_lists_the_charts_of_the_given_folder(tmp_path, monkeypatch):
    # A folder whose index lists one chart that has neither a DePlot output nor a CV reading.
    (tmp_path / "index.csv").write_text("chart_id,split,chart_type,json_file\n"
                                        "other_0000,other,bar,other_0000.json\n", encoding="utf-8")
    (tmp_path / "other_readings.jsonl").write_text("", encoding="utf-8")
    monkeypatch.setattr(crosscheck, "RAW_DIR", tmp_path)
    monkeypatch.setattr(crosscheck, "CV_DIR", tmp_path)

    with pytest.raises(SystemExit, match="other_0000"):
        crosscheck.check_split("other", tokenizer=None, data_dir=tmp_path)



def test_the_cv_runner_stops_before_touching_saved_readings_when_the_folder_has_no_such_charts(tmp_path, monkeypatch):
    import sys

    import scripts.run_cv as run_cv

    # The folder holds only Altair charts; the saved train readings must survive "--split train".
    (tmp_path / "index.csv").write_text("chart_id,split,chart_type,image_file\n"
                                        "altair_0000,altair,bar,altair_0000.png\n", encoding="utf-8")
    saved = tmp_path / "train_readings.jsonl"
    saved.write_text('{"chart_id": "train_0000"}\n', encoding="utf-8")
    monkeypatch.setattr(run_cv, "CV_DIR", tmp_path)
    monkeypatch.setattr(run_cv, "limit_cpu_usage", lambda threads: 1)
    monkeypatch.setattr(sys, "argv", ["run_cv.py", "--split", "train", "--data", str(tmp_path)])

    with pytest.raises(SystemExit, match="No 'train' charts"):
        run_cv.main()

    assert saved.read_text(encoding="utf-8") == '{"chart_id": "train_0000"}\n'
