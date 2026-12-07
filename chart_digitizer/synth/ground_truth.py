"""Ground-truth record of one synthetic chart, plus pixel <-> value conversion helpers.

All pixel coordinates use the image convention: the origin is the top-left corner of the
PNG, x grows to the right and y grows downwards. ``plot_bbox`` is the plot area (the axes
rectangle) given as (left, top, right, bottom) in those coordinates.
"""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


# --- Linear y-axis mapping ---------------------------------------------------------

def value_to_pixel_y(value, plot_bbox, y_limits):
    """Return the image row (float) at which a data value is drawn on a linear y axis."""
    _, top, _, bottom = plot_bbox
    y_min, y_max = y_limits
    fraction_of_range = (value - y_min) / (y_max - y_min)
    return bottom - fraction_of_range * (bottom - top)


def pixel_y_to_value(pixel_y, plot_bbox, y_limits):
    """Return the data value shown at an image row; the inverse of value_to_pixel_y."""
    _, top, _, bottom = plot_bbox
    y_min, y_max = y_limits
    fraction_of_range = (bottom - pixel_y) / (bottom - top)
    return y_min + fraction_of_range * (y_max - y_min)


# --- Ground-truth record -----------------------------------------------------------

@dataclass
class ChartGroundTruth:
    """Everything that is known exactly about one generated chart."""

    chart_id: str
    split: str
    seed: int
    chart_type: str                      # "bar" or "line"
    series_names: list[str]
    x_labels: list[str]
    values: dict[str, list[float]]       # series name -> values aligned with x_labels
    y_limits: tuple[float, float]        # (bottom, top) of the y axis in data units
    y_ticks: list[float]
    y_tick_labels: list[str]
    series_colors: dict[str, str]        # series name -> "#rrggbb"
    image_size: tuple[int, int]          # (width, height) in pixels
    plot_bbox: tuple[float, float, float, float]  # (left, top, right, bottom) in pixels
    mark_pixels: dict[str, list[tuple[float, float]]]  # series -> [(x, y)] in pixels
    style: dict = field(default_factory=dict)  # rendering choices, kept for analysis

    def to_dict(self):
        """Return a JSON-ready dictionary (tuples become lists)."""
        return json.loads(json.dumps(asdict(self)))

    def save_json(self, path):
        """Write the record as pretty-printed JSON."""
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load_json(cls, path):
        """Read a record written by save_json, restoring the tuple-typed fields."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        data["y_limits"] = tuple(data["y_limits"])
        data["image_size"] = tuple(data["image_size"])
        data["plot_bbox"] = tuple(data["plot_bbox"])
        data["mark_pixels"] = {
            series_name: [tuple(point) for point in points]
            for series_name, points in data["mark_pixels"].items()
        }
        return cls(**data)

    def table_fingerprint(self):
        """SHA-1 of the data table (type, series, x labels, values, y limits).

        Two machines that generated the same chart get the same fingerprint, which is how
        results computed on Colab are matched safely to the charts on a laptop.
        """
        table = {
            "chart_type": self.chart_type,
            "series_names": self.series_names,
            "x_labels": self.x_labels,
            "values": self.values,
            "y_limits": list(self.y_limits),
        }
        canonical_text = json.dumps(table, sort_keys=True, separators=(",", ":"))
        return hashlib.sha1(canonical_text.encode("utf-8")).hexdigest()

    def save_csv(self, path):
        """Write the data table: one row per x label, one column per series."""
        with open(path, "w", encoding="utf-8", newline="") as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(["x_label", *self.series_names])
            for point_index, x_label in enumerate(self.x_labels):
                writer.writerow([x_label, *(self.values[name][point_index] for name in self.series_names)])
