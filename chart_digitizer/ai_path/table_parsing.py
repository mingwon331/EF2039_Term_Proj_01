"""Helpers shared by the parsers of chart-to-table model outputs.

Model outputs are text tables whose cells may carry percent signs, thousands
separators, currency symbols or units ("$1,200", "45%", "12.5 kg"). parse_number keeps
only the number, in the units of the chart's axis.
"""

import re

# A signed decimal number, optionally with an exponent: "12", "-3.2", ".5", "1.2e3".
NUMBER_PATTERN = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")
# A comma between digits followed by exactly three digits is a thousands separator.
THOUSANDS_SEPARATOR = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
MISSING_MARKERS = {"", "-", "nan", "n/a", "na", "none", "null"}


class TableParseError(ValueError):
    """A model output could not be turned into a table with at least one number."""


def parse_number(cell):
    """Return the number in a table cell as a float, or None when the cell holds no number."""
    text = str(cell).strip().replace("−", "-")  # unicode minus -> ASCII minus
    if text.lower() in MISSING_MARKERS:
        return None
    text = THOUSANDS_SEPARATOR.sub("", text)
    match = NUMBER_PATTERN.search(text)
    return float(match.group()) if match else None
