"""EasyOCR runner: detect and read the text in a chart image on the CPU.

EasyOCR finds text regions with CRAFT (a VGG-based CNN) and reads each region with a
CRNN (CNN + BiLSTM + CTC). The CV path uses the y-axis tick labels it reads to map pixel
rows to values.
"""

import time
from dataclasses import dataclass
from pathlib import Path


@dataclass
class OcrDetection:
    """One piece of text found in the image."""

    text: str
    box: list            # four corner points [[x, y], ...] in image pixels, clockwise from top-left
    confidence: float    # 0..1


@dataclass
class OcrReading:
    """Everything EasyOCR found in one image, and how long it took."""

    image_path: str
    detections: list
    seconds: float


class EasyOcrRunner:
    """Loads the EasyOCR English models once and reads images on the CPU."""

    model_name = "easyocr"

    def __init__(self, languages=("en",)):
        import easyocr  # imported here: loading it pulls in torch and OpenCV

        self.reader = easyocr.Reader(list(languages), gpu=False, verbose=False)

    def run(self, image_path):
        """Read all text in the image at image_path."""
        # The image is passed as encoded bytes, which EasyOCR decodes itself; this also
        # works for paths that OpenCV cannot open (e.g. non-ASCII folders on Windows).
        image_bytes = Path(image_path).read_bytes()
        start_time = time.perf_counter()
        results = self.reader.readtext(image_bytes)
        seconds = time.perf_counter() - start_time

        detections = [
            OcrDetection(
                text=text,
                box=[[float(x), float(y)] for x, y in box],
                confidence=float(confidence),
            )
            for box, text, confidence in results
        ]
        return OcrReading(image_path=str(image_path), detections=detections, seconds=seconds)
