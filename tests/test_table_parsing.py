"""Tests for the number parsing shared by the chart-to-table output parsers."""

import pytest

from chart_digitizer.ai_path.table_parsing import parse_number


@pytest.mark.parametrize(
    "cell, expected",
    [
        ("12", 12.0),
        ("12.5", 12.5),
        ("-3.2", -3.2),
        (".5", 0.5),
        ("  7 ", 7.0),
        ("1,234", 1234.0),               # thousands separator
        ("1,234,567.8", 1234567.8),
        ("45%", 45.0),                   # percent sign: value stays in axis units
        ("45 %", 45.0),
        ("$1,200", 1200.0),              # currency
        ("€3.5", 3.5),
        ("12.5 kg", 12.5),               # unit after the number
        ("approx. 8", 8.0),
        ("−4", -4.0),               # unicode minus sign
        ("1.2e3", 1200.0),
    ],
)
def test_parse_number_reads_numbers_with_decorations(cell, expected):
    assert parse_number(cell) == pytest.approx(expected)


@pytest.mark.parametrize(
    "cell, expected",
    [
        ("1.5k", 1500.0),                # metric suffixes right after the number
        ("1.5K", 1500.0),
        ("2.3M", 2_300_000.0),
        ("$2.3M", 2_300_000.0),
        ("-1.5k", -1500.0),
        ("4B", 4e9),
        ("4bn", 4e9),
        ("3 473", 3473.0),               # spaces as thousands separators
        ("12 345 678", 12_345_678.0),
        ("3 473.5", 3473.5),
        ("3 473", 3473.0),          # narrow no-break space
        ("3 473", 3473.0),          # no-break space
    ],
)
def test_parse_number_reads_metric_suffixes_and_spaced_thousands(cell, expected):
    assert parse_number(cell) == pytest.approx(expected)


@pytest.mark.parametrize(
    "cell, expected",
    [
        ("1.5kg", 1.5),                  # a unit, not a suffix
        ("12 km", 12.0),
        ("2010s", 2010.0),
        ("2007 2008", 2007.0),           # two numbers, not a spaced thousand
        ("0.5 100", 0.5),
        ("10 20", 10.0),
    ],
)
def test_parse_number_does_not_mistake_units_or_neighbouring_numbers(cell, expected):
    assert parse_number(cell) == pytest.approx(expected)


@pytest.mark.parametrize("cell", ["", " ", "-", "−", "nan", "NaN", "N/A", "n/a", "None", "null", "abc"])
def test_parse_number_returns_none_for_missing_cells(cell):
    assert parse_number(cell) is None
