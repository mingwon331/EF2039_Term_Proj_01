"""The Gradio app's pieces: the example charts and one analysis with stand-in models."""

import csv
from dataclasses import replace

import numpy as np
import pandas as pd

import app
from chart_digitizer.crosscheck.classifier import FinalFlagRule
from chart_digitizer.cv_path.bars import DetectedBar
from chart_digitizer.cv_path.calibration import AxisCalibration, TickReading
from chart_digitizer.cv_path.pipeline import CvReading
from chart_digitizer.cv_path.plot_area import PlotArea
from chart_digitizer.digitize import TABLE_COLUMNS, ChartDigitizer

IMAGE = np.full((120, 160, 3), 255, dtype=np.uint8)


class FakeDeplot:
    """Stands in for DeplotRunner: DePlot reads B as 150 on a 0-2 axis, as on val_0092."""

    last_generation = {"stopped_at_limit": False}

    def generate(self, image):
        return "TITLE |  <0x0A> Quarter | Sales <0x0A> A | 1.5 <0x0A> B | 150"

    def output_truncated(self, raw_output):
        return self.last_generation["stopped_at_limit"]


def cv_reading(rgb):
    """A bar reading of A = 1.5 and B = 2.0 on a 0-2 axis (rows 100 to 0)."""
    ticks = ()
    return CvReading(
        "bar", plot_area=PlotArea(20.0, 0.0, 150.0, 100.0, "axis lines", 20, 100),
        calibration=AxisCalibration(slope=-0.02, intercept=2.0, r_squared=1.0, ticks_used=ticks,
                                    ticks_rejected=(), residuals=()),
        category_centers=[50.0, 110.0], series_names=["Series 1"], categories=["A", "B"],
        values={"Series 1": [1.5, 2.0]},
        bars=[DetectedBar(0, 0, 40, 60, 25.0, 100.0, 1.5, 1500), DetectedBar(0, 1, 100, 120, 0.0, 100.0, 2.0, 2000)])


def test_the_examples_are_the_sample_charts_with_val_0092_first():
    examples = app.example_paths()
    assert examples[0].name == "val_0092.png"
    assert {path.name for path in examples} == {path.name for path in app.SAMPLES_DIR.glob("*.png")}
    assert len(examples) >= 13


def test_one_analysis_gives_the_overlay_the_table_and_the_csv():
    # The reason rule, so that the flags below do not depend on the trained classifier.
    digitizer = ChartDigitizer(deplot_runner=FakeDeplot(), read_cv=cv_reading,
                               flag_rule=FinalFlagRule("tau + duplicate"))
    overlay, table, csv_path, summary = app.analyze(digitizer, IMAGE)
    assert overlay.shape == (240, 320, 3)
    assert list(table.columns) == list(TABLE_COLUMNS)
    assert table["flagged"].tolist() == [True, True]   # weak calibration (no ticks) flags both; B also 150
    with open(csv_path, encoding="utf-8", newline="") as csv_file:
        assert [row["x_label"] for row in csv.DictReader(csv_file)] == ["A", "B"]
    assert summary.startswith("2 values, 2 flagged")


def test_the_page_sends_no_usage_data_to_gradio(monkeypatch):
    import gradio.analytics

    # Gradio's telemetry is on unless switched off; record its calls instead of letting them go out.
    calls = []
    monkeypatch.delenv("GRADIO_ANALYTICS_ENABLED", raising=False)
    for name in ("version_check", "initiated_analytics", "launched_analytics", "_do_analytics_request"):
        monkeypatch.setattr(gradio.analytics, name, lambda *args, name=name, **kwargs: calls.append(name))
    page = app.build_app(ChartDigitizer(deplot_runner=FakeDeplot(), read_cv=cv_reading))
    assert page.analytics_enabled is False
    assert calls == []


def test_the_uploaded_chart_reaches_the_reader_as_the_original_file():
    import gradio as gr

    # image_mode=None: Gradio would otherwise convert an RGBA upload to RGB, its transparent parts black.
    page = app.build_app(ChartDigitizer(deplot_runner=FakeDeplot(), read_cv=cv_reading))
    inputs = [block for block in page.blocks.values() if isinstance(block, gr.Image) and block.label == "Chart image"]
    assert len(inputs) == 1 and inputs[0].type == "filepath" and inputs[0].image_mode is None


def test_the_summary_says_what_went_wrong():
    class CutDeplot(FakeDeplot):
        last_generation = {"stopped_at_limit": True}

    _, _, _, summary = app.analyze(ChartDigitizer(deplot_runner=CutDeplot(), read_cv=cv_reading), IMAGE)
    assert "DePlot stopped at its token limit" in summary


def test_review_selects_only_b_and_the_csv_still_contains_both_rows():
    def calibrated_reading(rgb):
        # Two reliable ticks let A pass the cross-check while B is outside the axis range.
        reading = cv_reading(rgb)
        ticks = (TickReading(100, 0), TickReading(0, 2))
        return replace(reading, calibration=replace(reading.calibration, ticks_used=ticks))

    digitizer = ChartDigitizer(deplot_runner=FakeDeplot(), read_cv=calibrated_reading)
    _, full, csv_path, _ = app.analyze(digitizer, IMAGE)
    flagged, message = app.review_rows(full)
    assert flagged["x_label"].tolist() == ["B"]
    assert flagged["deplot_value"].tolist() == [150]
    assert message == "Showing 1 of 2 values."
    assert full["x_label"].tolist() == ["A", "B"]
    with open(csv_path, encoding="utf-8", newline="") as csv_file:
        assert [row["x_label"] for row in csv.DictReader(csv_file)] == ["A", "B"]


def test_review_distinguishes_no_flags_from_no_extracted_values():
    full = pd.DataFrame([{"flagged": False}], columns=TABLE_COLUMNS)
    for table, expected in [(full, "No values were flagged for review."),
                            (full.iloc[:0], "No values were extracted.")]:
        flagged, message = app.review_rows(table)
        assert flagged.empty and list(flagged.columns) == list(TABLE_COLUMNS)
        assert message == expected


def test_the_app_does_not_present_the_flag_score_as_a_probability():
    from app import INTRODUCTION

    # The classifiers are fitted with balanced classes: a score orders values by suspicion only.
    assert "not a probability" in INTRODUCTION and "estimate that" not in INTRODUCTION
