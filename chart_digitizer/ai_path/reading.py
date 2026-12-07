"""Common result type of the chart-to-table model runners, and its JSONL dump files.

Raw outputs are stored one JSON record per line (outputs/raw/<model>_<split>.jsonl), so
a long run can be resumed and the evaluation can re-parse the raw text later.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

from chart_digitizer.ai_path.table_parsing import TableParseError


@dataclass
class ChartReading:
    """What one model read from one chart image."""

    model_name: str
    image_path: str
    raw_output: str                  # decoded model text, before any parsing
    table: dict                      # series name -> {x label: value}
    seconds: float                   # inference time (generation + decoding)
    parse_error: str | None = None   # why parsing failed, if it did
    extra: dict = field(default_factory=dict)  # model-specific data (e.g. OneChart reliability)

    @property
    def parsed(self):
        """True when the output was parsed into at least one numeric value."""
        return self.parse_error is None and any(self.table.values())

    def to_record(self, chart_id):
        """Return a JSON-ready dictionary for the raw-output dumps."""
        return {
            "model": self.model_name,
            "chart_id": chart_id,
            "image_path": self.image_path,
            "raw_output": self.raw_output,
            "seconds": round(self.seconds, 3),
            "table": self.table,
            "parse_error": self.parse_error,
            "extra": self.extra,
        }


def read_chart_image(model_name, generate, parse_output, image_path):
    """Run a model on one chart image file, time it and parse its text into a ChartReading.

    generate(image) returns the model's text for an RGB PIL image; parse_output(text)
    returns the table or raises TableParseError. The time covers generate only (model
    inference and decoding), not loading the image. A parse failure is recorded in the
    reading instead of being raised, so a long run keeps going.
    """
    image = Image.open(image_path).convert("RGB")
    start_time = time.perf_counter()
    raw_output = generate(image)
    seconds = time.perf_counter() - start_time
    try:
        table, parse_error = parse_output(raw_output), None
    except TableParseError as error:
        table, parse_error = {}, str(error)
    return ChartReading(model_name, str(image_path), raw_output, table, seconds, parse_error)


def save_records(path, records):
    """Write records to a JSONL file (one JSON object per line), replacing the file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as jsonl_file:
        for record in records:
            jsonl_file.write(json.dumps(record, ensure_ascii=False) + "\n")


def append_record(path, record):
    """Append one record to a JSONL file (used to save progress after every chart)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as jsonl_file:
        jsonl_file.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_records(path):
    """Read all records of a JSONL file."""
    with open(path, encoding="utf-8") as jsonl_file:
        return [json.loads(line) for line in jsonl_file if line.strip()]
