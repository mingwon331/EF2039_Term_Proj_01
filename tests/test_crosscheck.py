"""Cross-checking the DePlot table with the CV reading, value by value."""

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


def test_a_value_keeps_the_cv_label_it_was_aligned_with():
    checked = cross_check({"Sales": {"Wed": 10.0, "Thu": 20.0, "Fri": 5.0}}, True,
                          cv_reading({"Series 1": [10.0, None]}, ["Wad", "Thu"]), tau_pct=2.0)
    assert [(value.x_label, value.cv_x_label) for value in checked] == [("Wed", "Wad"), ("Thu", "Thu"), ("Fri", None)]


def test_repeated_cv_labels_are_made_unique_in_reading_order():
    from chart_digitizer.crosscheck.compare import unique_labels

    assert unique_labels(["A", "B", "A", "A"]) == ["A", "B", "A #2", "A #3"]
