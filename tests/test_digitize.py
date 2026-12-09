"""Reading a chart with both paths: table rows, flag markers for the overlay, and the run itself."""

import csv

import numpy as np
from PIL import Image

from chart_digitizer.crosscheck.compare import CheckedValue
from chart_digitizer.cv_path.calibration import AxisCalibration
from chart_digitizer.cv_path.pipeline import CvReading
from chart_digitizer.cv_path.plot_area import PlotArea
from chart_digitizer.digitize import (
    FLAG_COLOR, TABLE_COLUMNS, ChartDigitizer, flag_markers, overlay_image, table_rows, value_positions)


def reading_dict(**fields):
    """A CV reading in its JSON form: two bar series over the categories A, B and A again."""
    reading = {
        "chart_type": "bar",
        "series_names": ["Series 1", "Series 2"],
        "categories": ["A", "B", "A"],
        "category_centers": [15.0, 45.0, 75.0],
        "values": {"Series 1": [1.5, 2.0, None], "Series 2": [None, None, 1.0]},
        "bars": [{"series": 0, "category": 0, "left": 10.0, "right": 20.0, "top": 50.0, "bottom": 100.0, "value": 1.5},
                 {"series": 0, "category": 1, "left": 40.0, "right": 50.0, "top": 30.0, "bottom": 100.0, "value": 2.0},
                 {"series": 1, "category": 2, "left": 70.0, "right": 80.0, "top": 70.0, "bottom": 100.0, "value": 1.0}],
        "points": [],
        "plot_area": {"box": [5.0, 0.0, 95.0, 100.0], "method": "axes"},
        "calibration": {"slope": -0.02, "intercept": 2.0, "r_squared": 1.0,
                        "ticks_used": [{"pixel": 0.0, "value": 2.0, "confidence": 0.9},
                                       {"pixel": 100.0, "value": 0.0, "confidence": 0.9}]},
        "value_range": [0.0, 2.0],
    }
    reading.update(fields)
    return reading


def checked(x_label, deplot_value, cv_value, reasons=(), cv_series="Series 1", cv_x_label=None, disagreement=None):
    """A CheckedValue of the series Sales."""
    return CheckedValue("Sales", cv_series, x_label, deplot_value, cv_value, disagreement, tuple(reasons),
                        cv_x_label=cv_x_label if cv_x_label is not None else x_label)


def test_table_rows_show_both_values_the_difference_and_the_reasons():
    rows = table_rows([checked("A", 1.5, 1.5, disagreement=0.0),
                       checked("B", 150.0, 2.0, ["disagreement", "outside_axis"], disagreement=7400.0)])
    assert list(rows[0]) == list(TABLE_COLUMNS)
    assert rows[0] == {"series": "Sales", "ai_label": None, "ocr_label": None, "x_label": "A", "deplot_value": 1.5, "cv_value": 1.5,
                       "difference_pct": 0.0, "flagged": False, "reasons": "", "score": None}
    assert rows[1]["flagged"] and rows[1]["reasons"] == "disagreement, outside_axis"


def test_table_rows_show_the_flag_rule_score_beside_the_reasons():
    from dataclasses import replace

    rows = table_rows([replace(checked("A", 1.5, 1.5, disagreement=0.0), score=0.01234, decision=False),
                       replace(checked("B", 1.6, 1.5, disagreement=1.9), score=0.97332, decision=True)])
    assert list(TABLE_COLUMNS).index("score") == list(TABLE_COLUMNS).index("reasons") + 1
    assert [(row["flagged"], row["reasons"], row["score"]) for row in rows] == [(False, "", 0.012), (True, "", 0.973)]


def test_value_positions_are_bar_tops_and_line_points_under_unique_labels():
    assert value_positions(reading_dict()) == {("Series 1", "A"): (15.0, 50.0), ("Series 1", "B"): (45.0, 30.0),
                                               ("Series 2", "A #2"): (75.0, 70.0)}
    lines = reading_dict(chart_type="line", bars=[], points=[{"series": 1, "point": 1, "x": 44.5, "y": 20.0, "value": 1.6}])
    assert value_positions(lines) == {("Series 2", "B"): (44.5, 20.0)}


def test_flagged_values_are_marked_where_the_cv_path_read_them_with_the_deplot_value():
    values = [checked("A", 1.5, 1.5, disagreement=0.0),
              checked("B", 150.0, 2.0, ["disagreement", "outside_axis"], disagreement=7400.0)]
    assert flag_markers(values, reading_dict()) == [(45.0, 30.0, "DePlot 150", FLAG_COLOR)]


def test_a_flagged_value_the_cv_path_did_not_read_is_marked_at_deplots_height_in_its_category():
    # DePlot 1.0 in category B, which the CV path has but did not read for this series: row 50.
    value = checked("B", 1.0, None, ["one_path"], cv_series=None, cv_x_label="B")
    assert flag_markers([value], reading_dict()) == [(45.0, 50.0, "DePlot 1", FLAG_COLOR)]
    # Far outside the axis: kept at the plot edge.
    value = checked("B", 150.0, None, ["one_path", "outside_axis"], cv_series=None, cv_x_label="B")
    assert flag_markers([value], reading_dict())[0][:2] == (45.0, 0.0)


def test_a_value_only_the_cv_path_found_is_marked_without_a_deplot_value():
    value = CheckedValue("Series 2", "Series 2", "A #2", None, 1.0, None, ("one_path",), cv_x_label="A #2")
    assert flag_markers([value], reading_dict()) == [(75.0, 70.0, "DePlot -", FLAG_COLOR)]


class FakeDeplot:
    """Stands in for DeplotRunner: a fixed output, cut at the token limit or not."""

    def __init__(self, output, stopped_at_limit=False):
        self.output = output
        self.last_generation = {"stopped_at_limit": stopped_at_limit}

    def generate(self, image):
        return self.output

    def output_truncated(self, raw_output):
        return self.last_generation["stopped_at_limit"]


class FakeCvReading:
    """Stands in for a CvReading: only its JSON form is used by the cross-check."""

    def __init__(self, reading):
        self.reading = reading

    def to_dict(self):
        return self.reading


IMAGE = np.full((100, 100, 3), 255, dtype=np.uint8)
OUTPUT = "TITLE |  <0x0A> Quarter | Sales <0x0A> A | 1.5 <0x0A> B | 150"


def test_digitize_cross_checks_the_deplot_table_with_the_cv_reading():
    reading = reading_dict(series_names=["Series 1"], categories=["A", "B"], values={"Series 1": [1.5, 2.0]})
    digitizer = ChartDigitizer(deplot_runner=FakeDeplot(OUTPUT), read_cv=lambda rgb: FakeCvReading(reading))
    result = digitizer.digitize(IMAGE)
    assert result.deplot_table == {"Sales": {"A": 1.5, "B": 150.0}} and result.deplot_ok
    assert [(value.x_label, value.reasons) for value in result.checked] == [
        ("A", ()), ("B", ("disagreement", "outside_axis"))]


def test_digitize_flags_with_its_final_rule_and_gives_its_scores():
    from chart_digitizer.crosscheck.classifier import FinalFlagRule

    class SameScore:
        """A stand-in classifier that scores every value 0.9 (threshold 0.5)."""

        threshold = 0.5

        def __init__(self, score):
            self.score = score

        def scores(self, features):
            return np.full(len(features), self.score)

    reading = reading_dict(series_names=["Series 1"], categories=["A", "B"], values={"Series 1": [1.5, 2.0]})
    result = ChartDigitizer(deplot_runner=FakeDeplot(OUTPUT), read_cv=lambda rgb: FakeCvReading(reading),
                            flag_rule=FinalFlagRule("decision tree", SameScore(0.9))).digitize(IMAGE)
    assert [(value.x_label, value.flagged, value.score) for value in result.checked] == [("A", True, 0.9),
                                                                                         ("B", True, 0.9)]


def test_a_truncated_deplot_output_flags_every_value():
    reading = reading_dict(series_names=["Series 1"], categories=["A", "B"], values={"Series 1": [1.5, 2.0]})
    digitizer = ChartDigitizer(deplot_runner=FakeDeplot(OUTPUT, stopped_at_limit=True),
                               read_cv=lambda rgb: FakeCvReading(reading))
    result = digitizer.digitize(IMAGE)
    assert result.truncated and not result.deplot_ok
    assert all("deplot_unparsed" in value.reasons for value in result.checked)


def test_the_overlay_is_an_image_of_the_chart_size_with_the_flags_in_red():
    reading = CvReading("bar", plot_area=PlotArea(5.0, 0.0, 95.0, 100.0, "axis lines", 5, 100),
                        calibration=AxisCalibration(slope=-0.02, intercept=2.0, r_squared=1.0, ticks_used=(),
                                                    ticks_rejected=(), residuals=()))
    image = overlay_image(IMAGE, reading, [(50.0, 50.0, "DePlot 150", FLAG_COLOR)])
    assert image.shape == IMAGE.shape and image.dtype == np.uint8
    red = (image[..., 0] > 180) & (image[..., 1] < 80) & (image[..., 2] < 80)
    assert red[40:60, 40:60].any() and not red[:, :30].any()



def test_the_command_line_writes_the_cross_checked_table_as_csv(tmp_path, capsys):
    from chart_digitizer import cli

    reading = reading_dict(series_names=["Series 1"], categories=["A", "B"], values={"Series 1": [1.5, 2.0]})
    image_path = tmp_path / "chart.png"
    Image.fromarray(IMAGE).save(image_path)
    digitizer = ChartDigitizer(deplot_runner=FakeDeplot(OUTPUT), read_cv=lambda rgb: FakeCvReading(reading))
    cli.main([str(image_path), "--out", str(tmp_path / "table.csv")], digitizer=digitizer)
    with open(tmp_path / "table.csv", encoding="utf-8-sig", newline="") as csv_file:   # UTF-8 with a BOM
        rows = list(csv.DictReader(csv_file))
    assert list(rows[0]) == list(TABLE_COLUMNS)
    assert [(row["x_label"], row["deplot_value"], row["flagged"]) for row in rows] == [
        ("A", "1.5", "False"), ("B", "150.0", "True")]
    assert "2 values, 1 flagged" in capsys.readouterr().out


def test_what_went_wrong_is_told_to_the_user():
    from chart_digitizer.digitize import status_notes

    failed = reading_dict(series_names=[], categories=[], values={}, bars=[], calibration=None, value_range=None,
                          notes=["fewer than 2 tick labels agree on one line: no calibration"])
    result = ChartDigitizer(deplot_runner=FakeDeplot("not a table"),
                            read_cv=lambda rgb: FakeCvReading(failed)).digitize(IMAGE)
    assert status_notes(result) == ["DePlot's output could not be read as a table",
                                    "CV path: fewer than 2 tick labels agree on one line: no calibration",
                                    "neither path read any value"]
    reading = reading_dict(series_names=["Series 1"], categories=["A", "B"], values={"Series 1": [1.5, 2.0]})
    cut = ChartDigitizer(deplot_runner=FakeDeplot(OUTPUT, stopped_at_limit=True),
                         read_cv=lambda rgb: FakeCvReading(reading)).digitize(IMAGE)
    assert status_notes(cut) == ["DePlot stopped at its token limit: the rows after its last one are missing"]
    good = ChartDigitizer(deplot_runner=FakeDeplot(OUTPUT), read_cv=lambda rgb: FakeCvReading(reading)).digitize(IMAGE)
    assert status_notes(good) == []


def test_the_command_line_fails_when_neither_path_read_a_value(tmp_path, capsys):
    from chart_digitizer import cli

    failed = reading_dict(series_names=[], categories=[], values={}, bars=[], calibration=None, value_range=None,
                          notes=["no axis lines and no column of tick labels found"])
    image_path = tmp_path / "chart.png"
    Image.fromarray(IMAGE).save(image_path)
    digitizer = ChartDigitizer(deplot_runner=FakeDeplot("not a table"), read_cv=lambda rgb: FakeCvReading(failed))
    assert cli.main([str(image_path), "--out", str(tmp_path / "table.csv")], digitizer=digitizer) == 1
    output = capsys.readouterr().out
    assert "0 values" in output and "neither path read any value" in output


def test_the_digitizer_asks_the_runner_whether_the_output_was_cut():
    # The runner decides by the re-encoded token count, as for the training records, even
    # when its last generation did not record a stop at the limit.
    class CountedAsCut(FakeDeplot):
        def output_truncated(self, raw_output):
            return True

    reading = reading_dict(series_names=["Series 1"], categories=["A", "B"], values={"Series 1": [1.5, 2.0]})
    result = ChartDigitizer(deplot_runner=CountedAsCut(OUTPUT, stopped_at_limit=False),
                            read_cv=lambda rgb: FakeCvReading(reading)).digitize(IMAGE)
    assert result.truncated


def test_the_csv_has_a_byte_order_mark_so_that_excel_reads_its_labels(tmp_path):
    from chart_digitizer.digitize import write_table_csv

    # Excel on Korean Windows reads a CSV without the mark as cp949 and garbles UTF-8 labels.
    path = tmp_path / "table.csv"
    write_table_csv(table_rows([checked("서울", 1.5, 1.5, disagreement=0.0)]), path)
    assert path.read_bytes().startswith(b"\xef\xbb\xbf")
    assert "서울" in path.read_text(encoding="utf-8-sig")


def test_the_command_line_prints_through_a_cp949_pipe(tmp_path, monkeypatch):
    import io
    import sys

    from chart_digitizer import cli

    # Korean Windows encodes redirected output as cp949, which has no emoji: printing one must not fail.
    stdout = io.TextIOWrapper(io.BytesIO(), encoding="cp949")
    monkeypatch.setattr(sys, "stdout", stdout)
    image_path = tmp_path / "chart.png"
    Image.fromarray(IMAGE).save(image_path)
    reading = reading_dict(series_names=["Series 1"], categories=["A", "B"], values={"Series 1": [1.5, 2.0]})
    digitizer = ChartDigitizer(deplot_runner=FakeDeplot(OUTPUT.replace("Sales", "Sales \U0001F4C8")),
                               read_cv=lambda rgb: FakeCvReading(reading))
    assert cli.main([str(image_path), "--out", str(tmp_path / "table.csv")], digitizer=digitizer) == 0
    stdout.flush()
    assert "flagged: Sales ? / B" in stdout.buffer.getvalue().decode("cp949")


def test_a_large_chart_is_scaled_down_before_both_paths():
    from chart_digitizer.digitize import MAX_IMAGE_SIDE

    sizes = {}

    class SizedDeplot(FakeDeplot):
        def generate(self, image):
            sizes["deplot"] = image.size
            return self.output

    def read_cv(rgb):
        sizes["cv"] = rgb.shape[:2]
        return FakeCvReading(reading_dict())

    # A 4:3 chart one and a half times the limit wide is read at the limit, with its proportions.
    width, height = MAX_IMAGE_SIDE * 3 // 2, MAX_IMAGE_SIDE * 9 // 8
    result = ChartDigitizer(deplot_runner=SizedDeplot(OUTPUT), read_cv=read_cv).digitize(
        np.full((height, width, 3), 255, dtype=np.uint8))
    assert sizes == {"deplot": (MAX_IMAGE_SIDE, MAX_IMAGE_SIDE * 3 // 4), "cv": (MAX_IMAGE_SIDE * 3 // 4, MAX_IMAGE_SIDE)}
    assert result.rgb.shape[:2] == sizes["cv"]
    # A chart within the limit is read at its own size.
    ChartDigitizer(deplot_runner=SizedDeplot(OUTPUT), read_cv=read_cv).digitize(IMAGE)
    assert sizes["cv"] == IMAGE.shape[:2]
