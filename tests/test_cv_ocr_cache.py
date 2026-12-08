"""The OCR cache answers a repeated read from disk instead of calling EasyOCR again."""

import numpy as np

from chart_digitizer.cv_path.ocr_cache import CachedTextReader


class CountingReader:
    """A stand-in for easyocr.Reader that returns one fixed word and counts its calls."""

    def __init__(self):
        self.calls = 0

    def readtext(self, image, **options):
        self.calls += 1
        return [([[0, 0], [20, 0], [20, 10], [0, 10]], "42", np.float64(0.9))]

    def recognize(self, image, **options):
        self.calls += 1
        return [(None, "7", np.float64(0.8))]


IMAGE = np.full((40, 60, 3), 255, dtype=np.uint8)


def test_a_repeated_read_comes_from_the_cache_also_after_saving(tmp_path):
    cache_path = tmp_path / "cache.json"
    first = CachedTextReader(cache_path, reader=CountingReader())
    boxes = first.read_region(IMAGE, 0, 0, 60, 40, 2.0)
    assert first.read_region(IMAGE, 0, 0, 60, 40, 2.0) == boxes and first.reader.calls == 1
    first.save()

    second = CachedTextReader(cache_path, reader=CountingReader())
    assert second.read_region(IMAGE, 0, 0, 60, 40, 2.0) == boxes and second.reader.calls == 0
    assert second.recognize_box(IMAGE, 5, 5, 30, 20, 3.0) == ("7", 0.8) and second.reader.calls == 1


def test_other_pixels_or_other_settings_are_read_again(tmp_path):
    reader = CachedTextReader(tmp_path / "cache.json", reader=CountingReader())
    reader.read_region(IMAGE, 0, 0, 60, 40, 2.0)
    darker = IMAGE.copy()
    darker[5, 5] = 0
    reader.read_region(darker, 0, 0, 60, 40, 2.0)
    reader.read_region(IMAGE, 0, 0, 60, 40, 3.0)
    assert reader.reader.calls == 3


def test_caches_of_other_runs_are_read_too(tmp_path):
    other = CachedTextReader(tmp_path / "other.json", reader=CountingReader())
    other.read_region(IMAGE, 0, 0, 60, 40, 2.0)
    other.save()
    reader = CachedTextReader(tmp_path / "mine.json", extra_cache_paths=[tmp_path / "other.json"],
                              reader=CountingReader())
    reader.read_region(IMAGE, 0, 0, 60, 40, 2.0)
    assert reader.reader.calls == 0
