"""Cross-checking the DePlot table with the CV reading, value by value."""

import math

import pytest

from chart_digitizer.crosscheck.compare import cross_check


def cv_reading(values, categories, value_range=(0.0, 50.0), r_squared=1.0, ticks_used=5):
    """A CV reading in its JSON form, with the fields the cross-check uses."""
    return {
        "series_names": list(values),
        "categories": list(categories),
        "values": {name: list(series_values) for name, series_values in values.items()},
        "calibration": {"r_squared": r_squared,
                        "ticks_used": [{"pixel": 10.0 * index, "value": 0.0, "confidence": 0.9}
                                       for index in range(ticks_used)]},
        "value_range": list(value_range),
    }


def by_label(checked):
    """{x label: CheckedValue}."""
    return {value.x_label: value for value in checked}


def test_values_that_agree_are_not_flagged():
    checked = cross_check({"Sales": {"A": 10.0, "B": 20.0}}, True,
                          cv_reading({"Series 1": [10.1, 19.9]}, ["A", "B"]), tau_pct=2.0)
    assert [value.reasons for value in checked] == [(), ()]
    assert by_label(checked)["A"].disagreement_pct == pytest.approx(0.2)   # 0.1 of a 0-50 axis
    assert by_label(checked)["A"].cv_value == 10.1


def test_a_disagreement_above_tau_is_flagged():
    checked = cross_check({"Sales": {"A": 10.0, "B": 20.0}}, True,
                          cv_reading({"Series 1": [10.1, 25.0]}, ["A", "B"]), tau_pct=5.0)
    assert by_label(checked)["B"].reasons == ("disagreement",)
    assert by_label(checked)["A"].reasons == ()


def test_a_deplot_value_outside_the_calibrated_axis_is_flagged():
    # val_0092: DePlot reads "1.5" as 150 on a 0-2 axis.
    checked = cross_check({"Online": {"Q1": 150.0}}, True,
                          cv_reading({"Series 1": [1.5]}, ["Q1"], value_range=(0.0, 2.0)), tau_pct=5.0)
    assert by_label(checked)["Q1"].reasons == ("disagreement", "outside_axis")


def test_a_value_found_by_one_path_only_is_flagged():
    checked = cross_check({"Sales": {"A": 10.0, "B": 20.0}}, True,
                          cv_reading({"Series 1": [10.0, None, 30.0]}, ["A", "B", "C"]), tau_pct=5.0)
    values = by_label(checked)
    assert values["B"].reasons == ("one_path",) and values["B"].cv_value is None
    assert values["C"].reasons == ("one_path",) and values["C"].deplot_value is None and values["C"].cv_value == 30.0


def test_without_a_parsed_deplot_table_every_cv_value_is_flagged():
    checked = cross_check({}, False, cv_reading({"Series 1": [10.0, 20.0]}, ["A", "B"]), tau_pct=5.0)
    assert [value.reasons for value in checked] == [("one_path", "deplot_unparsed")] * 2


def test_a_weak_calibration_flags_every_value():
    checked = cross_check({"Sales": {"A": 10.0}}, True,
                          cv_reading({"Series 1": [10.0]}, ["A"], r_squared=0.9), tau_pct=5.0)
    assert checked[0].reasons == ("weak_calibration",)


def test_series_are_aligned_by_their_values_not_their_names():
    deplot = {"Online": {"A": 10.0, "B": 12.0}, "Retail": {"A": 40.0, "B": 42.0}}
    reading = cv_reading({"Series 1": [40.2, 41.8], "Series 2": [10.1, 12.1]}, ["A", "B"])
    checked = cross_check(deplot, True, reading, tau_pct=2.0)
    assert {(value.series, value.cv_series) for value in checked} == {("Online", "Series 2"), ("Retail", "Series 1")}
    assert all(value.reasons == () for value in checked)


def test_points_are_aligned_by_similar_labels_then_by_order():
    checked = cross_check({"Sales": {"Wed": 10.0, "Thu": 20.0}}, True,
                          cv_reading({"Series 1": [10.0, 20.0]}, ["Wad", "Category 2"]), tau_pct=2.0)
    assert [(value.x_label, value.cv_value) for value in checked] == [("Wed", 10.0), ("Thu", 20.0)]
    assert all(value.reasons == () for value in checked)


def test_chart_features_describe_the_calibration_and_how_well_the_two_tables_agree_in_size():
    from chart_digitizer.crosscheck.features import chart_features

    reading = cv_reading({"Series 1": [10.0, None, 30.0]}, ["A", "B", "C"], r_squared=0.9995, ticks_used=3)
    for tick, confidence in zip(reading["calibration"]["ticks_used"], (0.9, 0.6, 0.8)):
        tick["confidence"] = confidence
    reading["chart_type"] = "bar"
    deplot = {"Sales": {"A": 10.0, "B": 20.0, "C": 30.0, "D": 40.0}, "Cost": {"A": 1.0}}
    assert chart_features(reading, deplot, truncated=True) == {
        "r_squared": 0.9995, "ticks_used": 3, "min_ocr_confidence": 0.6, "count_mismatch": 3,
        "truncated": True, "chart_type": "bar", "deplot_series_count": 2, "cv_series_count": 1,
        "deplot_repeated_labels": 0, "cv_labels_read": 1.0}


def test_chart_features_count_repeated_deplot_labels_and_the_share_of_x_labels_the_cv_path_read():
    from chart_digitizer.crosscheck.features import chart_features

    # DePlot dropped a label and repeated another (labels shifted); the CV path read 2 of 4 labels.
    reading = cv_reading({"Series 1": [1.0, 2.0, 3.0, 4.0]}, ["Mon", "Category 2", "Wed", "Category 4"])
    deplot = {"Sales": {"Mon": 1.0, "Tue": 2.0, "Tue #2": 3.0, "Thu": 4.0}}
    features = chart_features(reading, deplot, truncated=False)
    assert features["deplot_repeated_labels"] == 1 and features["cv_labels_read"] == 0.5


def test_chart_features_without_a_calibration_have_no_r_squared_and_no_ticks():
    from chart_digitizer.crosscheck.features import chart_features

    reading = cv_reading({}, [])
    reading.update(calibration=None, chart_type=None)
    features = chart_features(reading, {}, truncated=False)
    assert math.isnan(features["r_squared"]) and math.isnan(features["min_ocr_confidence"])
    assert features["ticks_used"] == 0 and features["count_mismatch"] == 0 and features["cv_series_count"] == 0
    assert math.isnan(features["cv_labels_read"])


def test_a_value_keeps_the_cv_label_it_was_aligned_with():
    checked = cross_check({"Sales": {"Wed": 10.0, "Thu": 20.0, "Fri": 5.0}}, True,
                          cv_reading({"Series 1": [10.0, None]}, ["Wad", "Thu"]), tau_pct=2.0)
    assert [(value.x_label, value.cv_x_label) for value in checked] == [("Wed", "Wad"), ("Thu", "Thu"), ("Fri", None)]


def test_repeated_cv_labels_are_made_unique_in_reading_order():
    from chart_digitizer.crosscheck.compare import unique_labels

    assert unique_labels(["A", "B", "A", "A"]) == ["A", "B", "A #2", "A #3"]


def test_charts_with_many_series_are_aligned_in_time():
    import threading

    # Trying every permutation took minutes from 7 series a side; 9 a side must not hang.
    deplot = {f"Sales {index}": {"A": 5.0 * index, "B": 5.0 * index + 1} for index in range(9)}
    values = {f"Series {index + 1}": [5.0 * (8 - index), 5.0 * (8 - index) + 1] for index in range(9)}
    result = {}
    thread = threading.Thread(daemon=True, target=lambda: result.update(
        checked=cross_check(deplot, True, cv_reading(values, ["A", "B"]), tau_pct=2.0)))
    thread.start()
    thread.join(10.0)
    assert not thread.is_alive()
    assert all(not value.reasons for value in result["checked"])
    assert {value.series: value.cv_series for value in result["checked"]} == {
        f"Sales {index}": f"Series {9 - index}" for index in range(9)}


class OneTokenPerWord:
    """Stands in for DePlot's tokenizer: one token per word (the outputs here are far from the limit)."""

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": text.split()}


def test_the_records_get_the_duplicate_label_reason_as_the_app_does():
    from chart_digitizer.crosscheck.compare import REASONS
    from scripts.crosscheck import check_chart

    # DePlot wrote "A" twice; the second one is aligned with the tick the OCR read as "B".
    raw_output = "TITLE |  <0x0A> X | Plan <0x0A> A | 10 <0x0A> A | 10 <0x0A> C | 10"
    reading = cv_reading({"Series 1": [10.0, 10.0, 10.0]}, ["A", "B", "C"])
    reading["x_labels"] = [{"text": "A"}, {"text": "B"}, {"text": "C"}]
    checked, deplot_table, parsed, truncated = check_chart(raw_output, reading, OneTokenPerWord())
    assert parsed and not truncated and list(deplot_table["Plan"]) == ["A", "A #2", "C"]
    assert [(value.x_label, value.cv_x_label, value.reasons) for value in checked] == [
        ("A", "A", ()), ("A #2", "B", ("duplicate_label_mismatch",)), ("C", "C", ())]
    # Every reason the cross-check gives has its column in the records.
    assert set(REASONS) >= {reason for value in checked for reason in value.reasons}
