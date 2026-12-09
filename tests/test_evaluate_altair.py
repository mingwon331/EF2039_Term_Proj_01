"""Tests for the scoring of the Altair charts (scripts/evaluate_altair.py)."""

import pandas as pd

import scripts.crosscheck as crosscheck
from scripts.evaluate_altair import altair_records


def test_the_altair_records_carry_each_charts_true_y_range(tmp_path, monkeypatch):
    def write_two_records(path, rows, tau):
        pd.DataFrame({"chart_id": ["altair_0000", "altair_0001"], "wrong": [0, 1]}).to_csv(path, index=False)

    monkeypatch.setattr(crosscheck, "write_values", write_two_records)
    index = pd.DataFrame({"chart_id": ["altair_0001", "altair_0000"], "y_min": [30.0, 0.0], "y_max": [80.0, 12.0]})

    records = altair_records([], index, tmp_path)

    assert records["true_y_range"].tolist() == [12.0, 50.0]
