"""Pixel-to-value calibration of the y axis from read tick labels (least squares with RANSAC)."""

import pytest

from chart_digitizer.cv_path.calibration import TickReading, fit_calibration

# A y axis from 0 at row 400 up to 100 at row 100: value = -pixel / 3 + 400 / 3.
AXIS_ROWS = [400.0, 325.0, 250.0, 175.0, 100.0]
AXIS_VALUES = [0.0, 25.0, 50.0, 75.0, 100.0]


def ticks(values, rows=AXIS_ROWS):
    """Tick readings with the given values at the given rows."""
    return [TickReading(pixel=row, value=value, text=str(value)) for row, value in zip(rows, values)]


def test_exact_ticks_give_their_line():
    calibration = fit_calibration(ticks(AXIS_VALUES))
    assert calibration.value_at(400.0) == pytest.approx(0.0)
    assert calibration.value_at(100.0) == pytest.approx(100.0)
    assert calibration.value_at(137.5) == pytest.approx(87.5)
    assert calibration.pixel_of(50.0) == pytest.approx(250.0)
    assert calibration.r_squared == pytest.approx(1.0)
    assert len(calibration.ticks_used) == 5 and calibration.ticks_rejected == ()
    assert max(abs(residual) for residual in calibration.residuals) < 1e-9


def test_a_misread_tick_label_is_left_out():
    calibration = fit_calibration(ticks([0.0, 25.0, 50.0, 750.0, 100.0]))
    assert [tick.value for tick in calibration.ticks_rejected] == [750.0]
    assert len(calibration.ticks_used) == 4
    assert calibration.value_at(175.0) == pytest.approx(75.0)


def test_a_dropped_decimal_point_is_left_out():
    rows = [400.0, 300.0, 200.0, 100.0, 0.0]
    calibration = fit_calibration(ticks([0.0, 0.5, 1.0, 15.0, 2.0], rows))
    assert [tick.text for tick in calibration.ticks_rejected] == ["15.0"]
    assert calibration.value_at(100.0) == pytest.approx(1.5)


def test_unreadable_labels_are_rejected_but_do_not_stop_the_fit():
    calibration = fit_calibration(ticks([0.0, None, 50.0, None, 100.0]))
    assert len(calibration.ticks_used) == 3 and len(calibration.ticks_rejected) == 2
    assert calibration.value_at(325.0) == pytest.approx(25.0)


def test_two_ticks_are_enough():
    calibration = fit_calibration(ticks([0.0, 100.0], [400.0, 100.0]))
    assert len(calibration.ticks_used) == 2
    assert calibration.value_at(250.0) == pytest.approx(50.0)


@pytest.mark.parametrize("values, rows", [
    ([], []),                                     # nothing read
    ([50.0], [250.0]),                            # one tick
    ([50.0, 50.0], [250.0, 175.0]),               # two ticks, one value
    ([0.0, 100.0], [100.0, 400.0]),               # values growing downwards
    ([0.0, None, None], [400.0, 325.0, 250.0]),   # only one readable label
])
def test_fewer_than_two_consistent_ticks_give_no_calibration(values, rows):
    assert fit_calibration(ticks(values, rows)) is None


def test_labels_read_without_their_decimal_point_are_restored_by_one_kept_point():
    # What OCR read on the demo chart val_0092 (true labels 2.00, 1.75, ..., 0.00 at these rows).
    rows = [33.5, 81.5, 128.5, 176.5, 224.5, 272.5, 319.5, 367.5, 415.5]
    readings = [
        TickReading(33.5, 200.0, "200", alternatives=(2.0, 20.0)),
        TickReading(81.5, 175.0, "175", alternatives=(1.75, 17.5)),
        TickReading(128.5, 130.0, "130", alternatives=(1.3, 13.0)),
        TickReading(176.5, 135.0, "135", alternatives=(1.35, 13.5)),
        TickReading(224.5, 1.0, "1.00"),
        TickReading(272.5, None, "075", alternatives=(0.75,)),
        TickReading(319.5, None, "050", alternatives=(0.5,)),
        TickReading(367.5, None, "03", alternatives=(0.3,)),
        TickReading(415.5, None, "00", alternatives=(0.0,)),
    ]
    calibration = fit_calibration(readings)
    assert calibration.value_at(rows[0]) == pytest.approx(2.0, abs=0.01)
    assert calibration.value_at(rows[-1]) == pytest.approx(0.0, abs=0.01)
    assert sorted(tick.text for tick in calibration.ticks_rejected) == ["03", "130", "135"]
    assert [tick.value for tick in calibration.ticks_used] == pytest.approx([2.0, 1.75, 1.0, 0.75, 0.5, 0.0])


def test_integer_labels_are_kept_as_read_when_a_decimal_reading_fits_as_well():
    # 0, 25, ..., 100 also fit a line as 0, 2.5, ..., 10.0; the labels as read win the tie.
    values = [100.0, 75.0, 50.0, 25.0, 0.0]
    alternatives = [(1.0, 10.0), (7.5,), (5.0,), (2.5,), ()]
    readings = [TickReading(row, value, str(int(value)), alternatives=alternative)
                for row, value, alternative in zip(AXIS_ROWS[::-1], values, alternatives)]
    calibration = fit_calibration(readings)
    assert [tick.value for tick in calibration.ticks_used] == values
    assert calibration.value_at(250.0) == pytest.approx(50.0)


def test_slightly_misplaced_ticks_are_fitted_by_least_squares():
    rows = [400.4, 324.6, 250.3, 174.8, 100.1]
    calibration = fit_calibration(ticks(AXIS_VALUES, rows))
    assert len(calibration.ticks_used) == 5
    assert 0.9999 < calibration.r_squared < 1.0
    assert calibration.value_at(250.0) == pytest.approx(50.0, abs=0.2)


def ocr_ticks(texts, confidence=0.99):
    """Tick readings as the y-label reader makes them (decimal-point alternatives included), rows 10-210."""
    from chart_digitizer.cv_path.axis_text import assign_y_tick_labels

    class Box:
        def __init__(self, text, row):
            self.text, self.confidence, self.center_y, self.height, self.right = text, confidence, row, 10.0, 50.0

    rows = [10.0 + 40.0 * index for index in range(len(texts))]
    return assign_y_tick_labels([Box(text, row) for text, row in zip(texts, rows)], rows)


def test_a_dropped_zero_that_turns_the_scale_by_ten_is_a_conflict_to_read_again():
    from chart_digitizer.cv_path.calibration import scale_conflict

    # test_0010: "200" read as "20". Taking 500, 400, 300 and 100 as 50, 40, 30 and 10 fits all six
    # ticks and wins; it overrides four confident labels and divides the scale by ten.
    readings = ocr_ticks(["500", "400", "300", "20", "100", "0"])
    calibration = fit_calibration(readings)
    assert calibration.value_at(10.0) == pytest.approx(50.0)
    assert scale_conflict(readings, calibration) == (3,)
    # No conflict when the labels were read right, or when the overridden labels are not confident.
    right = ocr_ticks(["500", "400", "300", "200", "100", "0"])
    assert scale_conflict(right, fit_calibration(right)) == ()
    unsure = ocr_ticks(["500", "400", "300", "20", "100", "0"], confidence=0.3)
    assert scale_conflict(unsure, fit_calibration(unsure)) == ()
    # Decimal points put back on most labels of a 0-2 axis is the winning fit doing its job: no
    # confident label disagrees with it by a factor of ten while agreeing with the others.
    decimals = ocr_ticks(["2.00", "150", "100", "050", "0.00"])
    assert scale_conflict(decimals, fit_calibration(decimals)) == ()


def test_a_conflicting_label_read_again_replaces_the_reading_only_if_it_fits_the_literal_labels():
    from chart_digitizer.cv_path.calibration import resolve_scale_conflict

    readings = ocr_ticks(["500", "400", "300", "20", "100", "0"])
    calibration = fit_calibration(readings)
    fixed_ticks, fixed = resolve_scale_conflict(readings, calibration, {3: [("2", 0.9), ("200", 0.97)]})
    assert fixed.value_at(10.0) == pytest.approx(500.0) and fixed_ticks[3].value == 200.0
    # Read the same way again (or as something that fits neither line): the fit stands.
    for reread in ({3: [("20", 0.9)]}, {3: [("", 0.0)]}, {3: [("700", 0.9)]}, {3: []}):
        kept_ticks, kept = resolve_scale_conflict(readings, calibration, reread)
        assert kept is calibration and kept_ticks == readings


def test_a_label_read_again_with_fewer_digits_cannot_overturn_decimal_points_put_back():
    from chart_digitizer.cv_path.calibration import resolve_scale_conflict, scale_conflict

    # A 0-2.5 axis with every decimal point dropped: the winning fit puts them back. "05" read again
    # as "5" lies on the line of the literal labels, but a re-read must recover a digit, not lose one.
    readings = ocr_ticks(["25", "20", "15", "10", "05", "00"])
    calibration = fit_calibration(readings)
    assert calibration.value_at(10.0) == pytest.approx(2.5) and scale_conflict(readings, calibration) == (4, 5)
    kept_ticks, kept = resolve_scale_conflict(readings, calibration, {4: [("5", 0.9)], 5: [("0", 0.9)]})
    assert kept is calibration
