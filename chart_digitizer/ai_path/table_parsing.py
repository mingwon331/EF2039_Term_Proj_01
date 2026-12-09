"""Helpers shared by the parsers of chart-to-table model outputs.

Model outputs are text tables whose cells may carry percent signs, thousands
separators, currency symbols, units or metric suffixes ("$1,200", "3 473", "45%",
"12.5 kg", "2.3M"). parse_number keeps only the number, in the units of the chart's axis.
"""

import re

# A signed decimal number, optionally with an exponent: "12", "-3.2", ".5", "1.2e3".
NUMBER_PATTERN = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")
# A comma between digits followed by exactly three digits is a thousands separator.
THOUSANDS_SEPARATOR = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
# Spaces as thousands separators: a group of 1-3 digits, then groups of exactly three
# ("3 473", "12 345 678"). "2007 2008" or "10 20" are two numbers, not one.
SPACED_THOUSANDS = re.compile(r"(?<![\d.])\d{1,3}(?: \d{3})+(?!\d)")
# No-break and thin spaces that typesetting puts between digit groups.
SPACE_CHARACTERS = str.maketrans({" ": " ", " ": " ", " ": " "})
# A metric suffix right after the number, not the start of a unit word ("1.5kg").
METRIC_SUFFIX = re.compile(r"(k|K|M|B|bn)(?![A-Za-z])")
SUFFIX_MULTIPLIERS = {"k": 1e3, "K": 1e3, "M": 1e6, "B": 1e9, "bn": 1e9}
MISSING_MARKERS = {"", "-", "nan", "n/a", "na", "none", "null"}


class TableParseError(ValueError):
    """A model output could not be turned into a table with at least one number."""


def parse_number(cell):
    """Return the number in a table cell as a float, or None when the cell holds no number.

    Thousands separators (commas or spaces) are dropped and a metric suffix multiplies
    the number: "1.5k" -> 1500, "2.3M" -> 2,300,000, "4bn" -> 4e9.
    """
    text = str(cell).translate(SPACE_CHARACTERS).strip().replace("−", "-")  # unicode minus -> ASCII
    if text.lower() in MISSING_MARKERS:
        return None

    # Join digit groups, then take the first number in the cell.
    text = THOUSANDS_SEPARATOR.sub("", text)
    text = SPACED_THOUSANDS.sub(lambda match: match.group().replace(" ", ""), text)
    match = NUMBER_PATTERN.search(text)
    if not match:
        return None

    # Scale by a metric suffix written directly after the number.
    suffix = METRIC_SUFFIX.match(text, match.end())
    return float(match.group()) * (SUFFIX_MULTIPLIERS[suffix.group(1)] if suffix else 1.0)


def unique_name(name, used_names):
    """Return name, or name + " #2", " #3", ... when name is already in used_names."""
    if name not in used_names:
        return name
    occurrence = 2
    while f"{name} #{occurrence}" in used_names:
        occurrence += 1
    return f"{name} #{occurrence}"


def table_from_rows(header_cells, data_rows, *, source_labels=None):
    """Build {series name: {x label: value}} from a text table split into cells.

    The first cell of every row is the x label; the other cells hold one value per series.
    Series without a name in the header are called "series N" (N = column number).
    Repeated series names and x labels get " #2", " #3", ... so that no column or row is
    lost and the reading order is kept (the evaluation can then pair points by position).
    Cells without a number are skipped. If supplied, source_labels maps the unique row
    key back to its literal label, including labels that already contain a suffix.
    """
    # Series names: header cells after the first one (which names the x axis).
    series_count = max([len(header_cells)] + [len(cells) for cells in data_rows]) - 1
    series_names = []
    for column_number in range(1, series_count + 1):
        header_name = header_cells[column_number].strip() if column_number < len(header_cells) else ""
        series_names.append(unique_name(header_name or f"series {column_number}", set(series_names)))

    # Values, row by row, in reading order.
    table = {series_name: {} for series_name in series_names}
    used_x_labels = set()
    for cells in data_rows:
        literal = cells[0].strip()
        x_label = unique_name(literal, used_x_labels)
        if source_labels is not None:
            source_labels[x_label] = literal
        used_x_labels.add(x_label)
        for series_name, cell in zip(series_names, cells[1:]):
            number = parse_number(cell)
            if number is not None:
                table[series_name][x_label] = number

    # Keep only series with at least one number.
    table = {series_name: points for series_name, points in table.items() if points}
    if not table:
        raise TableParseError("no numeric values in the table")
    return table
