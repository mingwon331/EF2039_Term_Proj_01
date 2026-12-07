"""Tests for the OneChart output parser.

The example strings follow OneChart's chat() code (modeling_OneChart.py on the model
card): the JSON table, then "<Chart>: [...]" with the auxiliary head's normalized
numbers, "reliable_distence: tensor(...)" and a verdict line. The JSON layout of the
values follows the authors' README.
"""

import pytest

from chart_digitizer.ai_path.onechart import parse_onechart_output, parse_onechart_reliability
from chart_digitizer.ai_path.table_parsing import TableParseError

SINGLE_SERIES_RELIABLE = (
    '{"title": "Score by month", "source": "None", "x_title": "None", "y_title": "None", '
    '"values": {"Jan": "8.6", "Feb": "1,600", "Mar": 9.8}}'
    "\n<Chart>: [0.85, 0.02, 1.0]"
    "\nreliable_distence: tensor(0.0123)"
    "\nAfter OneChart checking, this prediction is reliable."
)
MULTI_SERIES_UNRELIABLE = (
    '{"title": "None", "source": "None", "x_title": "Year", "y_title": "None", '
    '"values": {"North": {"2001": "12.5", "2002": "13"}, "South": {"2001": "7%", "2002": "8%"}}}'
    "\n<Chart>: [0.5, 0.6, 0.0, 0.1]"
    "\nreliable_distence: tensor(0.1532)"
    "\nThis prediction may be has error! "
)
TRUNCATED_JSON = (
    '{"title": "Sales", "values": {"A": 1, "B": '
    "\nThis prediction may be has error! "
    "\nExpecting value: line 1 column 40 (char 39)"
)
WITHOUT_RELIABILITY_CHECK = '{"title": "None", "y_title": "Revenue", "values": {"A": "5", "B": "-"}}'


def test_single_series_values_become_one_series():
    assert parse_onechart_output(SINGLE_SERIES_RELIABLE) == {"value": {"Jan": 8.6, "Feb": 1600.0, "Mar": 9.8}}


def test_nested_values_become_one_series_each():
    assert parse_onechart_output(MULTI_SERIES_UNRELIABLE) == {
        "North": {"2001": 12.5, "2002": 13.0},
        "South": {"2001": 7.0, "2002": 8.0},
    }


def test_y_title_names_a_single_series_and_missing_cells_are_dropped():
    assert parse_onechart_output(WITHOUT_RELIABILITY_CHECK) == {"Revenue": {"A": 5.0}}


def test_truncated_json_is_a_parse_error():
    with pytest.raises(TableParseError):
        parse_onechart_output(TRUNCATED_JSON)


def test_reliability_of_a_reliable_prediction():
    assert parse_onechart_reliability(SINGLE_SERIES_RELIABLE) == {"reliable_distance": 0.0123, "reliable": True}


def test_reliability_of_a_flagged_prediction():
    assert parse_onechart_reliability(MULTI_SERIES_UNRELIABLE) == {"reliable_distance": 0.1532, "reliable": False}


def test_reliability_when_the_check_failed_or_did_not_run():
    assert parse_onechart_reliability(TRUNCATED_JSON) == {"reliable_distance": None, "reliable": False}
    assert parse_onechart_reliability(WITHOUT_RELIABILITY_CHECK) == {"reliable_distance": None, "reliable": None}
