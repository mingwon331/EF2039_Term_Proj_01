"""Common result type of the chart-to-table model runners, and its JSONL dump files.

Raw outputs are stored one JSON record per line (outputs/raw/<model>_<split>.jsonl), so
a long run can be resumed and the evaluation can re-parse the raw text later.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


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
