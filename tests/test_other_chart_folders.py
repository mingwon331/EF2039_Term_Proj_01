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

