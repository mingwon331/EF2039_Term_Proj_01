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


def unique_name(name, used_names):
    """Return name, or name + " #2", " #3", ... when name is already in used_names."""
    if name not in used_names:
        return name
    occurrence = 2
    while f"{name} #{occurrence}" in used_names:
        occurrence += 1
    return f"{name} #{occurrence}"


def table_from_rows(header_cells, data_rows):
    """Build {series name: {x label: value}} from a text table split into cells.

    The first cell of every row is the x label; the other cells hold one value per series.
    Series without a name in the header are called "series N" (N = column number).
    Repeated series names and x labels get " #2", " #3", ... so that no column or row is
    lost and the reading order is kept (the evaluation can then pair points by position).
    Cells without a number are skipped.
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
        x_label = unique_name(cells[0].strip(), used_x_labels)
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
