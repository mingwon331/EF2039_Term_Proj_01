"""Category-level review when a repeated DePlot label conflicts with the aligned OCR tick."""

import pandas as pd

from app import review_rows
from chart_digitizer.ai_path.deplot import parse_deplot_output
from chart_digitizer.crosscheck.compare import cross_check
from chart_digitizer.digitize import TABLE_COLUMNS, table_rows


def review_readings(ai_labels, tick_labels):
    """Give both paths equal numeric values so only category identity can trigger a flag."""
    raw = "X | Plan | Actual\n" + "\n".join(f"{label} | 10 | 12" for label in ai_labels)
    source_labels = {}
    table = parse_deplot_output(raw, source_labels=source_labels)
    count = len(tick_labels)
    reading = {
        "categories": [text or f"Category {i + 1}" for i, text in enumerate(tick_labels)],
        "x_labels": [{"text": text} for text in tick_labels],
        "series_names": ["S1", "S2"], "values": {"S1": [10] * count, "S2": [12] * count},
        "value_range": [0, 20], "calibration": {"r_squared": 1, "ticks_used": [0, 20]},
    }
    checked = cross_check(table, True, reading, source_labels=source_labels)
    return pd.DataFrame(table_rows(checked), columns=TABLE_COLUMNS)


def test_different_tick_for_repeated_label_appears_in_review_for_each_series():
    full = review_readings(["A", "A", "C"], ["B", "A", "C"])
    flagged, _ = review_rows(full)
    assert list(flagged["series"]) == ["Plan", "Actual"]
    assert list(flagged["ai_label"]) == ["A", "A"]
    assert list(flagged["ocr_label"]) == ["B", "B"]
    assert (flagged["difference_pct"] == 0).all()
    assert (flagged["reasons"] == "duplicate_label_mismatch").all()


def test_agreeing_repeats_and_literal_numbered_names_do_not_trigger_warning():
    full = review_readings(["Phase", "Phase", "Test", "Test #2"], ["Phase", "phase", "Trial", "Test #2"])
    assert not full["flagged"].any()
    assert full.loc[full["x_label"] == "Phase #2", "ai_label"].tolist() == ["Phase", "Phase"]


def test_missing_ocr_text_is_empty_instead_of_a_synthetic_tick_label():
    full = review_readings(["A", "A"], ["A", ""])
    assert not full["flagged"].any()
    assert full["ocr_label"].isna().sum() == 2
