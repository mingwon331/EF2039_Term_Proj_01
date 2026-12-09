"""Read a chart image with both paths and cross-check them: what the app and the command line run.

DePlot (the AI path) writes the chart's table. The CV path reads the same image with its
own geometry, the chart type found in the image (bars standing on the baseline, else
lines). The cross-check aligns the two value by value and lists the reasons to doubt each
value (crosscheck/compare.py); the flag rule chosen on val (crosscheck/classifier.py, a
decision tree) scores every value and flags the values to verify. The result is one row
per value (series, x label, DePlot value, CV value, difference as % of the calibrated y
range, flagged, reasons, score) and an overlay: the CV reading drawn on the chart, with
every flagged value marked in red and labelled with the value DePlot gave.

Both paths read the same 8-bit RGB image: 16-bit, float and one-channel images are
converted (cv_path.pipeline.load_rgb), and a chart longer than MAX_IMAGE_SIDE on either
side is scaled down first. Both models load on first use (DePlot from the Hugging Face
cache, EasyOCR from its model folder); stand-ins can be passed for tests.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass

import numpy as np

from chart_digitizer.crosscheck.compare import TAU_PCT, cross_check, unique_labels
from chart_digitizer.crosscheck.features import chart_features
from chart_digitizer.cv_path.overlay import MISS_COLOR, draw_reading, format_value

# Charts with a longer side are scaled down to it before both paths read them: a 4K screenshot
# slows the CV path and OCR many times over and gives DePlot no more detail (it reads at most
# 2048 patches). Every generated chart is smaller (at most 1327 px), so no result changes.
MAX_IMAGE_SIDE = 2000
TABLE_COLUMNS = ("series", "ai_label", "ocr_label", "x_label", "deplot_value", "cv_value", "difference_pct", "flagged", "reasons",
                 "score")
FLAG_COLOR = MISS_COLOR   # flagged values are red on the overlay


@dataclass
class DigitizedChart:
    """Both readings of one chart and their cross-check."""

    rgb: np.ndarray
    deplot_output: str          # DePlot's raw text
    deplot_table: dict          # {series: {x label: value}}; empty if not parsed
    parsed: bool
    truncated: bool             # DePlot stopped at its token limit
    cv_reading: object          # CvReading
    checked: list               # CheckedValues, one per value

    @property
    def deplot_ok(self):
        return self.parsed and not self.truncated


def status_notes(result):
    """What the user should know about how the chart was read (empty when both paths read it)."""
    notes = []
    if not result.parsed:
        notes.append("DePlot's output could not be read as a table")
    elif result.truncated:
        notes.append("DePlot stopped at its token limit: the rows after its last one are missing")
    notes += [f"CV path: {note}" for note in result.cv_reading.to_dict().get("notes", [])]
    if not result.checked:
        notes.append("neither path read any value")
    return notes


def table_rows(checked):
    """One dict per CheckedValue with the TABLE_COLUMNS (CV values to 4 decimals, differences to 2, scores to 3)."""
    return [{"series": value.series,
             "ai_label": value.ai_label,
             "ocr_label": value.ocr_label,
             "x_label": value.x_label,
             "deplot_value": value.deplot_value,
             "cv_value": None if value.cv_value is None else round(value.cv_value, 4),
             "difference_pct": None if value.disagreement_pct is None else round(value.disagreement_pct, 2),
             "flagged": value.flagged,
             "reasons": ", ".join(value.reasons),
             "score": None if value.score is None else round(value.score, 3)}
            for value in checked]


def scale_down(rgb, max_side):
    """The RGB array with its longer side at most max_side, proportions kept.

    Area averaging (PIL's box filter): every new pixel is the mean of the pixels it covers,
    so edges blend but no color appears that the chart did not have nearby (no ringing).
    """
    from PIL import Image

    height, width = rgb.shape[:2]
    if max(height, width) <= max_side:
        return rgb
    scale = max_side / max(height, width)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return np.asarray(Image.fromarray(rgb).resize(size, Image.Resampling.BOX))


def write_table_csv(rows, path):
    """Write table rows as CSV with the TABLE_COLUMNS (empty cells for missing values).

    UTF-8 with a byte order mark: without it, Excel on Korean Windows reads the file as cp949
    and garbles every label outside ASCII.
    """
    with open(path, "w", encoding="utf-8-sig", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(TABLE_COLUMNS))
        writer.writeheader()
        writer.writerows(rows)


def value_positions(cv_reading):
    """{(series name, unique x label): (x, y)} of every value the CV path read: bar tops and line points."""
    names, labels = cv_reading.get("series_names", []), unique_labels(cv_reading.get("categories", []))
    positions = {}
    for bar in cv_reading.get("bars", []):
        positions[names[bar["series"]], labels[bar["category"]]] = ((bar["left"] + bar["right"]) / 2, bar["top"])
    for point in cv_reading.get("points", []):
        positions[names[point["series"]], labels[point["point"]]] = (point["x"], point["y"])
    return positions


def deplot_position(value, cv_reading):
    """(x, y) of a DePlot value in a category the CV path has: its center, at DePlot's height in the plot."""
    calibration, plot_area = cv_reading.get("calibration"), cv_reading.get("plot_area")
    labels = unique_labels(cv_reading.get("categories", []))
    label = value.cv_x_label if value.cv_x_label is not None else value.x_label
    if value.deplot_value is None or calibration is None or plot_area is None or label not in labels:
        return None
    _, top, _, bottom = plot_area["box"]
    row = (value.deplot_value - calibration["intercept"]) / calibration["slope"]
    return cv_reading["category_centers"][labels.index(label)], float(min(max(row, top), bottom))


def flag_markers(checked, cv_reading):
    """(x, y, text, color) overlay markers for the flagged values, labelled with DePlot's value.

    A value is marked where the CV path read it; one the CV path did not read is marked in
    its category at the height of DePlot's value (kept inside the plot); one with neither
    position stays in the table only.
    """
    positions = value_positions(cv_reading)
    markers = []
    for value in checked:
        if not value.flagged:
            continue
        position = positions.get((value.cv_series, value.cv_x_label)) or deplot_position(value, cv_reading)
        if position is not None:
            text = "DePlot -" if value.deplot_value is None else f"DePlot {format_value(value.deplot_value)}"
            markers.append((float(position[0]), float(position[1]), text, FLAG_COLOR))
    return markers


def overlay_image(rgb, cv_reading, markers, scale=1.0):
    """The chart with the CV reading and the markers drawn on it, as an RGB array (scale x the image size)."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    height, width = rgb.shape[:2]
    figure = Figure(figsize=(width / 100, height / 100), dpi=100 * scale)
    canvas = FigureCanvasAgg(figure)
    ax = figure.add_axes((0, 0, 1, 1))
    draw_reading(ax, rgb, cv_reading, markers=markers)
    canvas.draw()
    return np.asarray(canvas.buffer_rgba())[..., :3].copy()


class ChartDigitizer:
    """Both reading paths, loaded once; digitize() reads a chart and cross-checks it."""

    def __init__(self, deplot_runner=None, read_cv=None, tau_pct=TAU_PCT, flag_rule=None):
        self._deplot_runner = deplot_runner
        self._read_cv = read_cv
        self.tau_pct = tau_pct
        self._flag_rule = flag_rule

    @property
    def flag_rule(self):
        """The flag rule chosen on val (models/flag_classifier), loaded on first use."""
        if self._flag_rule is None:
            from chart_digitizer.crosscheck.classifier import load_final_rule

            self._flag_rule = load_final_rule()
        return self._flag_rule

    @property
    def deplot_runner(self):
        if self._deplot_runner is None:
            from chart_digitizer.ai_path.deplot import DeplotRunner

            self._deplot_runner = DeplotRunner()
        return self._deplot_runner

    def read_cv(self, rgb):
        """The CV reading of an RGB image (EasyOCR loads on the first call)."""
        if self._read_cv is None:
            from chart_digitizer.cv_path.axis_text import AxisTextReader
            from chart_digitizer.cv_path.pipeline import read_chart

            text_reader = AxisTextReader()
            self._read_cv = lambda image: read_chart(image, text_reader)
        return self._read_cv(rgb)

    def digitize(self, image):
        """Read a chart (path, PIL image or array) with both paths; return a DigitizedChart."""
        from PIL import Image

        from chart_digitizer.ai_path.deplot import parse_deplot_output
        from chart_digitizer.ai_path.table_parsing import TableParseError
        from chart_digitizer.cv_path.pipeline import load_rgb

        rgb = scale_down(load_rgb(image), MAX_IMAGE_SIDE)

        # AI path: DePlot's table (the last row is dropped if it stopped at the token limit).
        output = self.deplot_runner.generate(Image.fromarray(rgb))
        # Cut at the token limit: decided by the re-encoded token count, as in the training records.
        truncated = bool(self.deplot_runner.output_truncated(output))
        source_labels = {}
        try:
            deplot_table, parsed = parse_deplot_output(output, truncated=truncated, source_labels=source_labels), True
        except TableParseError:
            deplot_table, parsed = {}, False

        # CV path, then the cross-check: the reasons to doubt each value.
        cv_reading = self.read_cv(rgb)
        reading = cv_reading.to_dict()
        checked = cross_check(deplot_table, parsed and not truncated, reading, tau_pct=self.tau_pct,
                              source_labels=source_labels)
        # The flag rule decides which values to flag, from the same features as its training records.
        checked = self.flag_rule.apply(checked, chart_features(reading, deplot_table, truncated))
        return DigitizedChart(rgb=rgb, deplot_output=output, deplot_table=deplot_table, parsed=parsed,
                              truncated=truncated, cv_reading=cv_reading, checked=checked)
