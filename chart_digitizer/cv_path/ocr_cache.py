"""An AxisTextReader whose EasyOCR results are kept on disk, for repeated evaluation runs.

A result is keyed by the exact pixels read, the rectangle, the call options and the OCR
settings, so a cached answer is only reused for the very same read. Re-running an
evaluation after a change in the later stages (colors, bars, lines, cross-check) then takes
a fraction of a second per chart instead of several seconds of OCR. Caches written by
other runs (for example per chart type) can be read in as well.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from chart_digitizer.cv_path.axis_text import AxisTextReader, TextBox


def plain_json(value):
    """json.dumps fallback: numpy numbers as Python numbers."""
    return value.item() if hasattr(value, "item") else str(value)


class CachedTextReader(AxisTextReader):
    """AxisTextReader with read_region and recognize_box answered from a JSON cache when possible."""

    def __init__(self, cache_path, extra_cache_paths=(), settings=None, reader=None):
        super().__init__(settings=settings, reader=reader)
        self.cache_path = Path(cache_path)
        self.cache = {}
        for path in [*map(Path, extra_cache_paths), self.cache_path]:
            if path.exists():
                self.cache.update(json.loads(path.read_text(encoding="utf-8")))
        self.new_entries = 0

    def key(self, kind, rgb, box, *options):
        """Cache key of one OCR call: the pixels of the box, the box, the options and the settings."""
        left, top, right, bottom = (int(value) for value in box)
        pixels = rgb[max(top, 0):max(bottom, 0), max(left, 0):max(right, 0)]
        description = repr((kind, tuple(box), options, sorted(asdict(self.settings).items())))
        return hashlib.sha1(description.encode("utf-8") + pixels.tobytes()).hexdigest()

    def read_region(self, rgb, left, top, right, bottom, scale, allowlist=None):
        key = self.key("region", rgb, (left, top, right, bottom), scale, allowlist)
        if key not in self.cache:
            boxes = super().read_region(rgb, left, top, right, bottom, scale, allowlist)
            self.cache[key] = json.loads(json.dumps([asdict(box) for box in boxes], default=plain_json))
            self.new_entries += 1
        return [TextBox(**{**entry, "corners": tuple(tuple(point) for point in entry["corners"])})
                for entry in self.cache[key]]

    def recognize_box(self, rgb, left, top, right, bottom, scale, allowlist=None):
        key = self.key("box", rgb, (left, top, right, bottom), scale, allowlist)
        if key not in self.cache:
            self.cache[key] = list(super().recognize_box(rgb, left, top, right, bottom, scale, allowlist))
            self.new_entries += 1
        text, confidence = self.cache[key]
        return text, float(confidence)

    def save(self):
        """Write the cache (with the entries read from other caches) to cache_path."""
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(json.dumps(self.cache, default=plain_json), encoding="utf-8")
