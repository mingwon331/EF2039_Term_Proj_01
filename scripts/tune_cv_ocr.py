"""Compare EasyOCR settings for reading the y tick labels, on the train split.

For every setting, each chart's y tick labels are read, attached to the tick marks and
compared with the true labels; the calibration fitted from them is checked at the true
tick positions. The ground truth is used for scoring only. Only train charts are allowed
here: settings are tuned on train, thresholds are chosen on val, and test stays untouched.

Usage (from the repository root):
    python scripts/tune_cv_ocr.py --every 6
writes results/cv_path/ocr_tuning_train.md and .csv.
"""

import argparse
import csv
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

# Make the repository root importable when this file is run as a script.
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from chart_digitizer.runtime import limit_cpu_usage  # noqa: E402

DATA_DIR = REPO_ROOT / "data" / "generated"
OUTPUT_DIR = REPO_ROOT / "results" / "cv_path"
CALIBRATION_TOLERANCE = 0.005   # a calibration is right if every true tick is within 0.5% of the range


def parse_arguments():
    """Read the command-line options."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--every", type=int, default=6, help="use every n-th train chart (default: 6)")
    parser.add_argument("--threads", type=int, default=None, help="CPU threads (default: half the cores)")
    return parser.parse_args()


def setting_variants(base):
    """The settings compared: the default and one change at a time."""
    return {
        "default (y x3, pad 10, text 0.7, low 0.4)": base,
        "y x2": replace(base, y_scale=2.0),
        "y x4": replace(base, y_scale=4.0),
        "no padding": replace(base, padding_px=0),
        "text 0.5, low 0.3": replace(base, text_threshold=0.5, low_text=0.3),
        "beam search": replace(base, decoder="beamsearch"),
    }


def score_chart(text_reader, rgb, ground_truth):
    """Tick-level and calibration results of one chart."""
    from chart_digitizer.cv_path.calibration import fit_calibration
    from chart_digitizer.cv_path.plot_area import find_plot_area, find_y_tick_marks
    from chart_digitizer.synth.ground_truth import value_to_pixel_y

    true_rows = [value_to_pixel_y(tick, ground_truth.plot_bbox, ground_truth.y_limits)
                 for tick in ground_truth.y_ticks]
    plot_area = find_plot_area(rgb)
    tick_rows = find_y_tick_marks(rgb, plot_area) if plot_area else []
    readings = text_reader.read_y_tick_labels(rgb, plot_area, tick_rows) if tick_rows else []

    # Each true tick: was a tick mark found there, and was its label read as the true value?
    correct = unread = 0
    for true_row, true_value in zip(true_rows, ground_truth.y_ticks):
        nearby = [reading for reading in readings if abs(reading.pixel - true_row) <= 1.5]
        if not nearby or nearby[0].value is None:
            unread += 1
        elif abs(nearby[0].value - true_value) <= 1e-9 * max(1.0, abs(true_value)):
            correct += 1

    calibration = fit_calibration(readings)
    value_range = ground_truth.y_limits[1] - ground_truth.y_limits[0]
    calibration_right = calibration is not None and all(
        abs(calibration.value_at(row) - value) <= CALIBRATION_TOLERANCE * value_range
        for row, value in zip(true_rows, ground_truth.y_ticks)
    )
    return {"ticks": len(true_rows), "correct": correct, "unread": unread,
            "calibrated": calibration is not None, "calibration_right": calibration_right}


def main():
    """Score every setting on the chosen train charts and write the tables."""
    arguments = parse_arguments()
    thread_count = limit_cpu_usage(arguments.threads)

    import numpy as np
    from PIL import Image

    from chart_digitizer.cv_path.axis_text import AxisTextReader, OcrSettings
    from chart_digitizer.synth.dataset import read_index
    from chart_digitizer.synth.ground_truth import ChartGroundTruth

    rows = [row for row in read_index(DATA_DIR / "index.csv") if row["split"] == "train"][::arguments.every]
    charts = []
    for row in rows:
        with Image.open(DATA_DIR / row["image_file"]) as image:
            charts.append((np.asarray(image.convert("RGB")), ChartGroundTruth.load_json(DATA_DIR / row["json_file"])))
    print(f"{len(charts)} train charts, {thread_count} threads", flush=True)

    shared_reader = AxisTextReader().reader
    table = []
    # The starting point: the reader's settings with EasyOCR's own detection thresholds.
    for name, settings in setting_variants(OcrSettings(text_threshold=0.7, low_text=0.4)).items():
        text_reader = AxisTextReader(settings, reader=shared_reader)
        start_time = time.perf_counter()
        scores = [score_chart(text_reader, rgb, ground_truth) for rgb, ground_truth in charts]
        seconds = (time.perf_counter() - start_time) / len(charts)
        tick_total = sum(score["ticks"] for score in scores)
        table.append({
            "setting": name,
            "ticks_read_right_pct": round(100 * sum(score["correct"] for score in scores) / tick_total, 1),
            "ticks_unread_pct": round(100 * sum(score["unread"] for score in scores) / tick_total, 1),
            "charts_calibrated_pct": round(100 * np.mean([score["calibrated"] for score in scores]), 1),
            "calibration_right_pct": round(100 * np.mean([score["calibration_right"] for score in scores]), 1),
            "seconds_per_chart": round(seconds, 2),
            **{key: value for key, value in asdict(settings).items()},
        })
        print(table[-1], flush=True)

    # Tables: CSV with every field, markdown with the scores.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_DIR / "ocr_tuning_train.csv", "w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    lines = [
        "# OCR settings for the y tick labels (train split)",
        "",
        f"{len(charts)} train charts (every {arguments.every}th, bars and lines), "
        f"{sum(len(gt.y_ticks) for _, gt in charts)} ticks. A tick is read right when its label parses to "
        "the true tick value; a calibration is right when it puts every true tick within 0.5% of the "
        "y range of its value. Ground truth is used for scoring only.",
        "",
        "| Setting | Ticks read right | Ticks unread | Charts calibrated | Calibration right | s/chart |",
        "|---|---|---|---|---|---|",
    ]
    for entry in table:
        lines.append(f"| {entry['setting']} | {entry['ticks_read_right_pct']}% | {entry['ticks_unread_pct']}% | "
                     f"{entry['charts_calibrated_pct']}% | {entry['calibration_right_pct']}% | "
                     f"{entry['seconds_per_chart']} |")
    (OUTPUT_DIR / "ocr_tuning_train.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", OUTPUT_DIR / "ocr_tuning_train.md")


if __name__ == "__main__":
    main()
