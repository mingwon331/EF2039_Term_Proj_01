"""Tests for the UniChart output parser.

The SAMPLE_* strings are real UniChart outputs on the committed samples (shortened).
"""

import pytest

from chart_digitizer.ai_path.table_parsing import TableParseError
from chart_digitizer.ai_path.unichart import parse_unichart_output, unichart_output_truncated

SAMPLE_0000_SINGLE_SERIES = (
    "<extract_data_table><s_answer> Characteristic | Value & Jan | 8.6 & Feb | 1.6 & Mar | 9.8 & Apr | 5.98</s>"
)
SAMPLE_0002_TWO_SERIES = (
    "<extract_data_table><s_answer> Characteristic | Revenue | Cost & Tokyo | 100.0 | 570.0 "
    "& Dublin | 555.0 | 820.0 & Sydney | 910.0 | 800.0</s>"
)
SAMPLE_0003_REPEATED_LABEL = (
    "<extract_data_table><s_answer> Characteristic | Plan | Actual & 2005.0 | 680.0 | 964.0 "
    "& 2002.0 | 690.0 | 964.0 & 2005.0 | 680.0 | 964.0</s>"
)


def test_single_series_keeps_the_header_name():
    assert parse_unichart_output(SAMPLE_0000_SINGLE_SERIES) == {
        "Value": {"Jan": 8.6, "Feb": 1.6, "Mar": 9.8, "Apr": 5.98}
    }


def test_two_series_keep_their_columns():
    assert parse_unichart_output(SAMPLE_0002_TWO_SERIES) == {
        "Revenue": {"Tokyo": 100.0, "Dublin": 555.0, "Sydney": 910.0},
        "Cost": {"Tokyo": 570.0, "Dublin": 820.0, "Sydney": 800.0},
    }


def test_repeated_x_labels_stay_separate_points_in_order():
    table = parse_unichart_output(SAMPLE_0003_REPEATED_LABEL)
    assert list(table["Plan"].items()) == [("2005.0", 680.0), ("2002.0", 690.0), ("2005.0 #2", 680.0)]


def test_padding_tokens_are_ignored():
    raw_output = "<extract_data_table><s_answer> Characteristic | Value & A | 1.5 & B | 2.5</s><pad><pad>"
    assert parse_unichart_output(raw_output) == {"Value": {"A": 1.5, "B": 2.5}}


def test_text_without_the_prompt_is_parsed_too():
    assert parse_unichart_output("Characteristic | Value & A | 1.5") == {"Value": {"A": 1.5}}


def test_output_cut_at_the_length_limit_drops_its_last_row():
    # Without the end token "</s>" the output ran into the length limit, so its last row
    # ("C | 3", maybe from "C | 3.75") cannot be trusted.
    raw_output = "<extract_data_table><s_answer> Characteristic | Value & A | 1.5 & B | 2.5 & C | 3"
    assert parse_unichart_output(raw_output) == {"Value": {"A": 1.5, "B": 2.5}}


def test_ampersands_inside_labels_are_not_row_breaks():
    raw_output = "<extract_data_table><s_answer> Characteristic | Value & R&D | 4.0 & Sales | 2.0</s>"
    assert parse_unichart_output(raw_output) == {"Value": {"R&D": 4.0, "Sales": 2.0}}


@pytest.mark.parametrize("raw_output", [
    "",
    "<extract_data_table><s_answer></s>",
    "<extract_data_table><s_answer> Characteristic | Value</s>",
    "<extract_data_table><s_answer> Characteristic | Value & A | n/a</s>",
])
def test_output_without_numbers_is_a_parse_error(raw_output):
    with pytest.raises(TableParseError):
        parse_unichart_output(raw_output)


def test_an_output_without_its_end_token_was_cut_at_the_length_limit():
    assert unichart_output_truncated("<extract_data_table><s_answer> Characteristic | Value & 2001 | 4.0 & 2002 | 5")
    assert not unichart_output_truncated("<extract_data_table><s_answer> Characteristic | Value & 2001 | 4.0</s>")
