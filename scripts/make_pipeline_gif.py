"""Draw the pipeline on one chart as an animated GIF: input, plot area and ticks, calibration, marks, table, flags.

The chart is val_0092 (data/samples), on which DePlot reads "1.5" as 150. The CV path reads
it with EasyOCR (from the OCR cache in outputs/cv when it holds the chart); DePlot's text is
taken from outputs/raw/deplot_val.jsonl when it is there, else DePlot runs. The flags and
scores are the app's: the final flag rule of models/flag_classifier. Each frame shows the
chart on the left and what the step found on the right.

Writes docs/assets/pipeline_val_0092.gif.

Usage (from the repository root):
    python scripts/make_pipeline_gif.py
"""

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

# Make the repository root importable when this file is run as a script.
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from chart_digitizer.runtime import limit_cpu_usage  # noqa: E402

CHART_ID = "val_0092"
IMAGE_PATH = REPO_ROOT / "data" / "samples" / f"{CHART_ID}.png"
CV_DIR = REPO_ROOT / "outputs" / "cv"
DEPLOT_OUTPUTS = REPO_ROOT / "outputs" / "raw" / "deplot_val.jsonl"
OUT_PATH = REPO_ROOT / "docs" / "assets" / f"pipeline_{CHART_ID}.gif"
FRAME_SIZE = (11.0, 4.6)     # inches at 100 dpi
FRAME_MS = (1800, 2400, 2800, 2600, 2800, 4500)
TEXT, MUTED, FLAG = "#222222", "#666666", "#d62728"
USED, REJECTED = "#1a9850", "#f08c00"


class SavedDeplot:
    """Stands in for DeplotRunner with a saved DePlot output (same truncation rule as the app)."""

    def __init__(self, raw_output, tokenizer):
        self.raw_output, self.tokenizer = raw_output, tokenizer

    def generate(self, image):
        return self.raw_output

    def output_truncated(self, raw_output):
        from chart_digitizer.ai_path.deplot import deplot_output_truncated

        return deplot_output_truncated(raw_output, self.tokenizer)


def deplot_runner():
    """A runner that gives DePlot's saved output for the chart, or DePlot itself."""
    if DEPLOT_OUTPUTS.exists():
        with open(DEPLOT_OUTPUTS, encoding="utf-8") as lines:
            saved = [json.loads(line) for line in lines if line.strip()]
        for record in saved:
            if record["chart_id"] == CHART_ID:
                from transformers import AutoTokenizer

                from chart_digitizer.ai_path.deplot import DEPLOT_MODEL_ID, DEPLOT_REVISION

                return SavedDeplot(record["raw_output"],
                                   AutoTokenizer.from_pretrained(DEPLOT_MODEL_ID, revision=DEPLOT_REVISION))
    from chart_digitizer.ai_path.deplot import DeplotRunner

    return DeplotRunner()


def text_reader():
    """EasyOCR behind the OCR cache when the cache exists (no new file is written), else EasyOCR."""
    from chart_digitizer.cv_path.axis_text import AxisTextReader
    from chart_digitizer.cv_path.ocr_cache import CachedTextReader

    caches = sorted(CV_DIR.glob("ocr_cache_*.json"))
    if caches:
        return CachedTextReader(CV_DIR / "ocr_cache_val.json", extra_cache_paths=caches)
    return AxisTextReader()


def side_text(ax, title, lines, colors=None):
    """A titled block of monospaced lines on an empty axis."""
    ax.set_axis_off()
    ax.text(0.0, 1.0, title, fontsize=11, color=TEXT, va="top", ha="left", fontweight="bold",
            transform=ax.transAxes)
    spacing = min(0.065, 0.86 / max(len(lines), 1))
    for number, line in enumerate(lines):
        ax.text(0.0, 0.88 - spacing * number, line, fontsize=9 if spacing >= 0.06 else 8, family="monospace",
                va="top", ha="left", color=(colors[number] if colors else TEXT), transform=ax.transAxes)


def calibration_panel(ax, reading):
    """Tick rows against the values read, with the least-squares line."""
    calibration = reading.calibration
    used = [(tick.pixel, tick.value) for tick in calibration.ticks_used]
    rejected = [(tick.pixel, tick.value) for tick in calibration.ticks_rejected if tick.value is not None]
    rows = np.array([row for row, _ in used + rejected])
    span = np.linspace(rows.min() - 10, rows.max() + 10, 50)
    ax.plot(span, calibration.slope * span + calibration.intercept, color=MUTED, linewidth=1.2,
            label="least-squares line")
    ax.plot(*zip(*used), "o", color=USED, markersize=6, label="ticks that agree (used)")
    if rejected:
        ax.plot(*zip(*rejected), "o", color=REJECTED, markersize=6, label="ticks rejected")
    ax.set_xlabel("pixel row of the tick mark", fontsize=9, color=MUTED)
    ax.set_ylabel("value of its label (OCR)", fontsize=9, color=MUTED)
    ax.set_title(f"value = {calibration.slope:.5f} x row + {calibration.intercept:.3f}   "
                 f"(R^2 = {calibration.r_squared:.5f})", fontsize=9, color=TEXT, loc="left")
    ax.grid(color="#e3e3e3", linewidth=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(labelsize=8, colors=MUTED)
    ax.legend(frameon=False, fontsize=8, loc="upper right")


def frame(step, caption, rgb, reading, markers, right):
    """One frame: the step caption, the chart (with what the CV path drew) and the right panel."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    from chart_digitizer.cv_path.overlay import draw_reading

    figure = Figure(figsize=FRAME_SIZE, dpi=100)
    canvas = FigureCanvasAgg(figure)
    figure.text(0.015, 0.96, f"{step}  {caption}", fontsize=13, color=TEXT, va="top", fontweight="bold")
    chart = figure.add_axes((0.01, 0.02, 0.48, 0.84))
    if reading is None:
        chart.imshow(rgb)
        chart.set_axis_off()
    else:
        draw_reading(chart, rgb, reading, markers=markers, font_size=7)
    panel = figure.add_axes((0.56, 0.12, 0.42, 0.72))
    right(panel)
    canvas.draw()
    from PIL import Image

    return Image.fromarray(np.asarray(canvas.buffer_rgba())[..., :3].copy())


def main():
    """Read the chart with both paths and save the six frames as a GIF."""
    limit_cpu_usage(1)
    from chart_digitizer.cv_path.pipeline import load_rgb, read_chart
    from chart_digitizer.digitize import ChartDigitizer, flag_markers

    rgb = load_rgb(IMAGE_PATH)
    reading = read_chart(rgb, text_reader())
    digitizer = ChartDigitizer(deplot_runner=deplot_runner(), read_cv=lambda image: reading)
    result = digitizer.digitize(rgb)
    rule = digitizer.flag_rule.name
    reading_dict = reading.to_dict()
    axes_only = replace(reading, bars=[], points=[])
    flagged = [value for value in result.checked if value.flagged]
    markers = flag_markers(result.checked, reading_dict)

    ticks = [f"row {tick.pixel:6.1f}   '{tick.text}'   conf {tick.confidence:.2f}" for tick in reading.y_ticks]
    cv_rows = [f"{row['series'][:14]:<14} {str(row['x_label'])[:10]:<10} {row['value']:>8.3f}"
               for row in reading.table_rows() if row["value"] is not None]
    deplot_rows = [f"{series[:14]:<14} {label[:10]:<10} {value:>8g}" for series, points in result.deplot_table.items()
                   for label, value in points.items()]
    deplot_colors = [FLAG if any(value.flagged and value.series == series and value.x_label == label
                                 for value in result.checked) else TEXT
                     for series, points in result.deplot_table.items() for label in points]
    def shown(number):
        return "-" if number is None else f"{number:.3g}"

    flag_lines = [f"{value.series[:8]:<8} {value.x_label[:6]:<6} DePlot {shown(value.deplot_value):>5}  "
                  f"CV {shown(value.cv_value):>5}  score {value.score:.3f}" for value in flagged]
    reasons = sorted({reason for value in flagged for reason in value.reasons})
    flag_lines += ["", f"reasons: {', '.join(reasons) or '-'}"]

    frames = [
        frame(1, "Input: a chart image", rgb, None, (),
              lambda ax: side_text(ax, CHART_ID, ["A validation chart the generator drew.",
                                                  "DePlot and the CV path read it",
                                                  "independently; the cross-check",
                                                  "compares them value by value."])),
        frame(2, "CV path: plot area and y tick labels (EasyOCR)", rgb, axes_only, (),
              lambda ax: side_text(ax, "Tick labels read by OCR", ticks[:18])),
        frame(3, "Calibration: least squares on the ticks that agree (RANSAC)", rgb, axes_only, (),
              lambda ax: calibration_panel(ax, reading)),
        frame(4, "CV path: bars found by color (K-means) and their values", rgb, reading, (),
              lambda ax: side_text(ax, "CV table", cv_rows[:18])),
        frame(5, "DePlot: the table it writes", rgb, None, (),
              lambda ax: side_text(ax, "DePlot table (red: flagged below)", deplot_rows[:18], deplot_colors[:18])),
        frame(6, f"Cross-check and flag rule ({rule}): red x = check this value", rgb, reading, markers,
              lambda ax: side_text(ax, f"{len(flagged)} of {len(result.checked)} values flagged",
                                   flag_lines[:18], [FLAG] * (len(flag_lines[:18]) - 2) + [MUTED, MUTED])),
    ]
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    palette_frames = [image.quantize(colors=128, method=2) for image in frames]
    palette_frames[0].save(OUT_PATH, save_all=True, append_images=palette_frames[1:], duration=list(FRAME_MS),
                           loop=0, optimize=True, disposal=2)
    print(f"wrote {OUT_PATH} ({OUT_PATH.stat().st_size // 1024} KB, {len(frames)} frames)")


if __name__ == "__main__":
    main()
