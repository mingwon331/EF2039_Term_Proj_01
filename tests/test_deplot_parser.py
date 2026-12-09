"""Tests for the DePlot output parser.

The SAMPLE_* strings are real DePlot outputs on the committed samples (shortened); the
other cases cover missing cells, decorated numbers and malformed output.
"""

from types import SimpleNamespace

import pytest

from chart_digitizer.ai_path.deplot import DeplotRunner, deplot_output_truncated, parse_deplot_output
from chart_digitizer.ai_path.table_parsing import TableParseError

SAMPLE_0000_EMPTY_HEADER = (
    "TITLE | Score by month <0x0A>  |  <0x0A> Jan | 8.6 <0x0A> Feb | 1.6 <0x0A> Mar | 9.8 <0x0A> Apr | 6.0"
)
SAMPLE_0001_NAMED_HEADER = "TITLE |  <0x0A> Department | Price <0x0A> Admin | 0.66 <0x0A> Finance | 0.72"
SAMPLE_0002_TWO_SERIES = (
    "TITLE |  <0x0A> City | Revenue | Cost <0x0A> Tokyo | 103.8 | 576 <0x0A> Dublin | 556.8 | 828 "
    "<0x0A> Sydney | 916.3 | 800"
)
SAMPLE_0003_REPEATED_LABEL = (
    "TITLE | Market overview <0x0A> Index | Plan | Actual <0x0A> 1961 | 741 | 896 <0x0A> 1961 | 705 | 901 "
    "<0x0A> 1962 | 675 | 922"
)
SAMPLE_0004_NO_SPACES = (
    "TITLE | Market overview<0x0A>Year | Model X | Model Y | Model Z<0x0A>2009 | 3.16 | 4.04 | 2.97"
    "<0x0A>2010 | 15.99 | 4.76 | 2.84"
)


def test_single_series_with_empty_header_gets_a_default_name():
    assert parse_deplot_output(SAMPLE_0000_EMPTY_HEADER) == {
        "series 1": {"Jan": 8.6, "Feb": 1.6, "Mar": 9.8, "Apr": 6.0}
    }


def test_header_names_the_series():
    assert parse_deplot_output(SAMPLE_0001_NAMED_HEADER) == {"Price": {"Admin": 0.66, "Finance": 0.72}}


def test_two_series_keep_their_columns():
    assert parse_deplot_output(SAMPLE_0002_TWO_SERIES) == {
        "Revenue": {"Tokyo": 103.8, "Dublin": 556.8, "Sydney": 916.3},
        "Cost": {"Tokyo": 576.0, "Dublin": 828.0, "Sydney": 800.0},
    }


def test_repeated_x_labels_stay_separate_points_in_order():
    # DePlot read "1961" twice on sample_0003. Both rows are kept, in reading order, so
    # the evaluation can still pair the points by position.
    table = parse_deplot_output(SAMPLE_0003_REPEATED_LABEL)
    assert table == {
        "Plan": {"1961": 741.0, "1961 #2": 705.0, "1962": 675.0},
        "Actual": {"1961": 896.0, "1961 #2": 901.0, "1962": 922.0},
    }
    assert list(table["Plan"]) == ["1961", "1961 #2", "1962"]


def test_row_separators_without_spaces():
    assert parse_deplot_output(SAMPLE_0004_NO_SPACES) == {
        "Model X": {"2009": 3.16, "2010": 15.99},
        "Model Y": {"2009": 4.04, "2010": 4.76},
        "Model Z": {"2009": 2.97, "2010": 2.84},
    }


def test_repeated_series_names_stay_separate_series():
    assert parse_deplot_output("TITLE | <0x0A> Year | A | A <0x0A> 2001 | 5 | 9") == {
        "A": {"2001": 5.0},
        "A #2": {"2001": 9.0},
    }


def test_missing_cells_are_skipped():
    raw_output = "TITLE | Sales <0x0A> Year | A | B <0x0A> 2001 | 5 |  <0x0A> 2002 | 6 | 7 <0x0A> 2003 | - | 8"
    assert parse_deplot_output(raw_output) == {"A": {"2001": 5.0, "2002": 6.0}, "B": {"2002": 7.0, "2003": 8.0}}


def test_percent_thousands_and_units_are_removed():
    raw_output = "TITLE | <0x0A> Country | Share | Weight <0x0A> Haiti | 6.12% | 1,234 kg <0x0A> Libya | 5.3 % | $980"
    assert parse_deplot_output(raw_output) == {
        "Share": {"Haiti": 6.12, "Libya": 5.3},
        "Weight": {"Haiti": 1234.0, "Libya": 980.0},
    }


def test_real_newlines_and_a_missing_title_row_are_accepted():
    assert parse_deplot_output("Year | Sales\n2001 | 5\n2002 | 7") == {"Sales": {"2001": 5.0, "2002": 7.0}}


def test_rows_longer_than_the_header_add_unnamed_series():
    raw_output = "TITLE | <0x0A> Year | A <0x0A> 2001 | 5 | 9 <0x0A> 2002 | 6 | 10"
    assert parse_deplot_output(raw_output) == {
        "A": {"2001": 5.0, "2002": 6.0},
        "series 2": {"2001": 9.0, "2002": 10.0},
    }


@pytest.mark.parametrize("raw_output", ["", "TITLE | Sales", "no table here", "TITLE | <0x0A> Year | A <0x0A> 2001 | -"])
def test_output_without_numbers_is_a_parse_error(raw_output):
    with pytest.raises(TableParseError):
        parse_deplot_output(raw_output)


# DePlot cut at a token limit on sample_0003: the last row stops inside the table.
SAMPLE_0003_CUT_AT_40_TOKENS = "TITLE |  <0x0A> Year | Exports | Imports <0x0A> 1960 | 741 | 896 <0x0A> 1961 | 705"


class OneTokenPerWord:
    """Stand-in tokenizer: one token per space-separated word."""

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": text.split()}


def test_a_truncated_output_loses_its_last_row_which_may_be_cut_inside_a_number():
    assert parse_deplot_output(SAMPLE_0003_CUT_AT_40_TOKENS, truncated=True) == {
        "Exports": {"1960": 741.0}, "Imports": {"1960": 896.0}}
    # Without the mark, the cut row is read as it stands.
    assert parse_deplot_output(SAMPLE_0003_CUT_AT_40_TOKENS)["Exports"]["1961"] == 705.0


def test_a_saved_output_within_two_tokens_of_the_limit_counts_as_truncated():
    # Re-encoding DePlot's decoded text gives back 0-1 tokens fewer than were generated.
    assert not deplot_output_truncated("a b c", OneTokenPerWord(), max_new_tokens=10)
    assert not deplot_output_truncated(" ".join(["w"] * 7), OneTokenPerWord(), max_new_tokens=10)
    assert deplot_output_truncated(" ".join(["w"] * 8), OneTokenPerWord(), max_new_tokens=10)


def test_the_runner_decides_truncation_by_the_token_count_as_the_records_do():
    # The records the flag classifier learns from carry no stop flag, so the app decides by the
    # same re-encoded token count: the flag a new run records does not change the decision.
    runner = object.__new__(DeplotRunner)          # the decision needs the tokenizer, not the model
    runner.processor = SimpleNamespace(tokenizer=OneTokenPerWord())
    runner.max_new_tokens = 10
    runner.last_generation = {"stopped_at_limit": False}
    assert runner.output_truncated(" ".join(["w"] * 8))
    runner.last_generation = {"stopped_at_limit": True}
    assert not runner.output_truncated("a b c")
