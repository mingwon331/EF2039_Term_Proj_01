"""Tick-label parsing and box-to-tick assignment of the CV path (no OCR model needed)."""

import pytest

from chart_digitizer.cv_path.axis_text import (
    TextBox,
    anchor_x,
    assign_x_labels,
    assign_y_tick_labels,
    boxes_from_rotated_strip,
    looks_vertical,
    tick_label_values,
)


def box(text, left, top, right, bottom, confidence=0.9, corners=None):
    """A horizontal text box (or a slanted one, given its corners)."""
    return TextBox(text=text, confidence=confidence, left=left, top=top, right=right, bottom=bottom,
                   corners=corners or ((left, top), (right, top), (right, bottom), (left, bottom)))


# --- Tick label values -------------------------------------------------------------------

def test_plain_labels_are_parsed_as_numbers():
    assert tick_label_values(["0", "2.5", "5.0", "7.5", "10.0"]) == [0.0, 2.5, 5.0, 7.5, 10.0]
    assert tick_label_values(["1,000", "2,000", "500"]) == [1000.0, 2000.0, 500.0]


def test_unreadable_labels_give_none():
    assert tick_label_values(["", "-", ".", "12"]) == [None, None, None, 12.0]


def test_a_comma_read_as_a_period_is_a_thousands_separator_when_other_labels_have_thousands():
    # "8,000" read as "8.000" next to "4000" (comma dropped): all are thousands.
    labels = ["8.000", "7.000", "4000", "2,000", "0"]
    assert tick_label_values(labels) == [8000.0, 7000.0, 4000.0, 2000.0, 0.0]


def test_three_zero_decimals_on_every_label_mean_thousands():
    # A formatter would not print ".000" on every label; those are thousands separators.
    assert tick_label_values(["0", "1.000", "2.000", "3.000"]) == [0.0, 1000.0, 2000.0, 3000.0]


def test_real_three_decimal_labels_stay_decimals():
    labels = ["0.700", "0.725", "0.750", "0.775"]
    assert tick_label_values(labels) == [0.7, 0.725, 0.75, 0.775]


# --- y tick labels -----------------------------------------------------------------------

def test_each_tick_gets_the_label_box_centered_on_it():
    boxes = [box("0", 40, 195, 50, 205), box("50", 33, 95, 50, 105), box("100", 26, -5, 50, 5)]
    readings = assign_y_tick_labels(boxes, [0.0, 100.0, 200.0])
    assert [(reading.pixel, reading.value, reading.text) for reading in readings] == [
        (0.0, 100.0, "100"), (100.0, 50.0, "50"), (200.0, 0.0, "0")]


def test_the_rotated_y_axis_title_far_left_is_not_a_tick_label():
    # The title's box (digits from the allowlist) sits left of the right-aligned labels.
    boxes = [box("3", 2, 90, 12, 110, confidence=0.6), box("50", 33, 95, 50, 105), box("0", 40, 195, 50, 205)]
    readings = assign_y_tick_labels(boxes, [100.0, 200.0])
    assert [reading.text for reading in readings] == ["50", "0"]


def test_a_tick_without_a_label_box_is_kept_unread():
    readings = assign_y_tick_labels([box("0", 40, 195, 50, 205)], [100.0, 200.0])
    assert [(reading.value, reading.text) for reading in readings] == [(None, ""), (0.0, "0")]


def test_tick_values_are_parsed_together():
    boxes = [box("8.000", 20, 95, 50, 105), box("4000", 25, 145, 50, 155), box("0", 44, 195, 50, 205)]
    readings = assign_y_tick_labels(boxes, [100.0, 150.0, 200.0])
    assert [reading.value for reading in readings] == [8000.0, 4000.0, 0.0]


def test_labels_without_a_decimal_point_get_the_axis_decimals_as_alternatives():
    # "1.00" shows that this axis has two decimals; "200" may be "2.00", "075" can only be 0.75.
    boxes = [box("200", 30, 95, 50, 105), box("1.00", 26, 145, 50, 155), box("075", 30, 195, 50, 205)]
    readings = assign_y_tick_labels(boxes, [100.0, 150.0, 200.0])
    assert (readings[0].value, readings[0].alternatives) == (200.0, (2.0,))
    assert (readings[1].value, readings[1].alternatives) == (1.0, ())
    assert (readings[2].value, readings[2].alternatives) == (None, (0.75,))


def test_without_a_decimal_label_every_point_position_is_an_alternative():
    readings = assign_y_tick_labels([box("125", 30, 95, 50, 105), box("0", 44, 195, 50, 205)], [100.0, 200.0])
    assert readings[0].alternatives == (1.25, 12.5)
    assert readings[1].alternatives == ()


# --- x labels -----------------------------------------------------------------------------

def test_horizontal_x_labels_are_matched_by_their_centers():
    boxes = [box("Apple", 80, 310, 120, 322), box("Pear", 182, 310, 218, 322)]
    labels = assign_x_labels(boxes, [100.0, 200.0, 300.0])
    assert [label.text for label in labels] == ["Apple", "Pear", ""]


def test_slanted_x_labels_are_matched_by_their_right_ends():
    # Labels rotated by 45 degrees end at their tick, at the top right of the text.
    slanted = box("Operations", 40, 305, 101, 360, corners=((40, 345), (95, 305), (101, 315), (48, 360)))
    labels = assign_x_labels([slanted], [100.0, 200.0])
    assert [label.text for label in labels] == ["Operations", ""]


def test_the_x_axis_title_below_the_labels_loses_to_the_label():
    boxes = [box("Mango", 180, 310, 220, 322), box("Fruit", 185, 340, 215, 352)]
    labels = assign_x_labels(boxes, [100.0, 200.0, 300.0])
    assert [label.text for label in labels] == ["", "Mango", ""]


def test_boxes_read_in_the_clockwise_rotated_strip_map_back_to_upright_image_boxes():
    # A strip 100 rows high from image row 200, turned 90 degrees clockwise: a word read at
    # columns 10-40 and rows 50-62 of the turned strip stands at image columns 50-62, rows 260-290.
    turned = box("Admin", 10, 50, 40, 62)
    (mapped,) = boxes_from_rotated_strip([turned], strip_top=200, strip_height=100)
    assert (mapped.text, mapped.left, mapped.right, mapped.top, mapped.bottom) == ("Admin", 50, 62, 260, 290)
    assert anchor_x(mapped) == pytest.approx(56)   # vertical text is centered on its tick


def test_mostly_tall_boxes_mean_vertical_labels():
    vertical_misreads = [box("1", 80, 4, 100, 60), box("L", 222, 2, 248, 77), box("Department", 396, 100, 502, 124)]
    assert looks_vertical(vertical_misreads)
    assert not looks_vertical([box("Apple", 80, 310, 120, 322), box("Pear", 182, 310, 218, 322)])
    assert not looks_vertical([])
