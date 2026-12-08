"""Run the CV path on generated charts and score it stage by stage (ground truth for scoring only).

Writes, for the chart type and split given (default: bar charts of the train split):
    results/cv_path/<type>s_<split>_eval.md       stage table with PASS/FAIL against the targets
    results/cv_path/<type>s_<split>_charts.csv    one row per chart (every stage)
    results/cv_path/<type>s_<split>_values.csv    one row per true value
    results/cv_path/review_<type>s.png            24 random charts with what the CV path found
    outputs/cv/<split>_<type>_readings.jsonl      the readings, for the cross-check

The test split is refused: the CV path is developed on train and its thresholds are
chosen on val; test is kept for the final evaluation. EasyOCR results are cached in
outputs/cv/ocr_cache_<type>.json (keyed by the exact pixels read and the OCR settings), so
a re-run after a change in the later stages takes seconds per chart, not OCR time.

Usage (from the repository root):
    python scripts/evaluate_cv.py --chart-type bar --split train
"""

import argparse
import csv
import hashlib
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

# Make the repository root importable when this file is run as a script.
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from chart_digitizer.runtime import limit_cpu_usage  # noqa: E402

DATA_DIR = REPO_ROOT / "data" / "generated"
RESULTS_DIR = REPO_ROOT / "results" / "cv_path"
CACHE_DIR = REPO_ROOT / "outputs" / "cv"
REVIEW_COUNT = 24
REVIEW_SEED = 2039
TARGETS = {"bar": {"single": 90.0, "grouped": 80.0}, "line": {"all": 80.0}}


def plain_json(value):
    """json.dumps fallback: numpy numbers as Python numbers."""
    return value.item() if hasattr(value, "item") else str(value)


def parse_arguments():
    """Read the command-line options."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--chart-type", choices=("bar", "line"), default="bar")
    parser.add_argument("--split", choices=("train", "val"), default="train",
                        help="train (development) or val; test is never used here")
    parser.add_argument("--threads", type=int, default=None, help="CPU threads (default: half the cores)")
    parser.add_argument("--limit", type=int, default=None, help="only the first N charts (for a quick look)")
    return parser.parse_args()


# --- Cached OCR -----------------------------------------------------------------------------

def cached_text_reader(cache_path):
    """An AxisTextReader whose EasyOCR calls are cached on disk by pixels and settings."""
    from chart_digitizer.cv_path.axis_text import AxisTextReader, TextBox

    class CachedTextReader(AxisTextReader):
        def __init__(self):
            super().__init__()
            self.cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
            self.new_entries = 0

        def key(self, kind, rgb, box, *options):
            left, top, right, bottom = (int(value) for value in box)
            pixels = rgb[max(top, 0):max(bottom, 0), max(left, 0):max(right, 0)]
            text = repr((kind, box, options, sorted(asdict(self.settings).items())))
            return hashlib.sha1(text.encode("utf-8") + pixels.tobytes()).hexdigest()

        def read_region(self, rgb, left, top, right, bottom, scale, allowlist=None):
            key = self.key("region", rgb, (left, top, right, bottom), scale, allowlist)
            if key not in self.cache:
                boxes = super().read_region(rgb, left, top, right, bottom, scale, allowlist)
                self.cache[key] = [asdict(box) for box in boxes]
                self.new_entries += 1
            return [TextBox(**{**entry, "corners": tuple(tuple(point) for point in entry["corners"])})
                    for entry in self.cache[key]]

        def recognize_box(self, rgb, left, top, right, bottom, scale, allowlist=None):
            key = self.key("box", rgb, (left, top, right, bottom), scale, allowlist)
            if key not in self.cache:
                self.cache[key] = list(super().recognize_box(rgb, left, top, right, bottom, scale, allowlist))
                self.new_entries += 1
            return tuple(self.cache[key])

        def save(self):
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(self.cache, default=plain_json), encoding="utf-8")

    return CachedTextReader()


# --- Report ---------------------------------------------------------------------------------

def share(numerator, denominator):
    """Percentage, rounded to one decimal (0 if the denominator is 0)."""
    return round(100.0 * numerator / denominator, 1) if denominator else 0.0


def stage_summary(chart_rows, value_rows):
    """The stage numbers of one group of charts."""
    import numpy as np

    charts = len(chart_rows)
    values = list(value_rows)
    calibration_errors = [row["calibration_error_pct"] for row in values if row["calibration_error_pct"] is not None]
    errors = [row["error_pct"] if row["error_pct"] is not None else 100.0 for row in values]
    return {
        "charts": charts,
        "values": len(values),
        "plot_iou_mean": round(float(np.mean([row["plot_iou"] for row in chart_rows])), 4),
        "plot_iou_95": share(sum(row["plot_iou"] >= 0.95 for row in chart_rows), charts),
        "ticks_read_right": share(sum(row["ticks_read_right"] for row in chart_rows),
                                  sum(row["ticks_true"] for row in chart_rows)),
        "calibrated": share(sum(row["calibrated"] for row in chart_rows), charts),
        "calibration_right": share(sum(row["calibration_right"] for row in chart_rows), charts),
        "calibration_error_median": round(float(np.median(calibration_errors)), 3) if calibration_errors else None,
        "calibration_within_1": share(sum(error <= 1.0 for error in calibration_errors), len(values)),
        "mark_count_right": share(sum(row["mark_count_match"] for row in chart_rows), charts),
        "x_labels_right": share(sum(row["x_labels_right"] for row in chart_rows),
                                sum(row["n_points"] for row in chart_rows)),
        "within_2": share(sum(row["within_2_pct"] for row in values), len(values)),
        "mean_error": round(float(np.mean(errors)), 2) if errors else None,
        "seconds": round(float(np.mean([row["seconds"] for row in chart_rows])), 2),
    }


def write_report(path, chart_type, split, groups, chart_rows, value_rows, settings, ocr_seconds_note):
    """The markdown stage table with PASS/FAIL, the failure types and the charts with misses."""
    from chart_digitizer.eval.cv_stages import failure_type

    mark = "bar tops" if chart_type == "bar" else "line vertices"
    marks = "Bars" if chart_type == "bar" else "Line points"
    summaries = {name: stage_summary(rows, [value for value in value_rows if value["chart_id"] in ids])
                 for name, (rows, ids) in groups.items()}
    targets = TARGETS[chart_type]
    names = list(groups)
    lines = [
        f"# CV path on the {split} {chart_type} charts",
        "",
        f"{len(chart_rows)} {split} {chart_type} charts, read by `python scripts/evaluate_cv.py --chart-type "
        f"{chart_type} --split {split}`. The CV path never reads the ground truth; here it is used for scoring "
        "only: series are paired by color and categories by position, so a misread x label does not hide a "
        "right value. A value that was not read counts as an error of 100% of the y range.",
        "",
        f"OCR settings: {settings} (compared on train in [ocr_tuning_train.md](ocr_tuning_train.md)). "
        f"{ocr_seconds_note}",
        "",
        "## Stages",
        "",
        "| Stage | " + " | ".join(names) + " |",
        "|---|" + "---|" * len(names),
        "| Charts (values) | " + " | ".join(f"{summaries[n]['charts']} ({summaries[n]['values']})" for n in names) + " |",
        "| Plot area: mean IoU with the true axes box | " + " | ".join(f"{summaries[n]['plot_iou_mean']:.3f}" for n in names) + " |",
        "| Plot area: IoU >= 0.95 | " + " | ".join(f"{summaries[n]['plot_iou_95']}%" for n in names) + " |",
        "| Tick labels read as the true value | " + " | ".join(f"{summaries[n]['ticks_read_right']}%" for n in names) + " |",
        "| Charts calibrated (>= 2 tick labels agree) | " + " | ".join(f"{summaries[n]['calibrated']}%" for n in names) + " |",
        "| Calibration right (every tick within 0.5% of the range) | " + " | ".join(f"{summaries[n]['calibration_right']}%" for n in names) + " |",
        f"| Calibration error at the true {mark}: median | " + " | ".join("n/a" if summaries[n]["calibration_error_median"] is None
                   else f"{summaries[n]['calibration_error_median']}%" for n in names) + " |",
        f"| Calibration error at the true {mark}: within 1% | " + " | ".join(f"{summaries[n]['calibration_within_1']}%" for n in names) + " |",
        f"| {marks} count right (charts) | " + " | ".join(f"{summaries[n]['mark_count_right']}%" for n in names) + " |",
        "| x labels read right | " + " | ".join(f"{summaries[n]['x_labels_right']}%" for n in names) + " |",
        "| **Values within 2% of the y range** | " + " | ".join(f"**{summaries[n]['within_2']}%**" for n in names) + " |",
        "| Target | " + " | ".join(f">= {targets[n]:.0f}%" if n in targets else "" for n in names) + " |",
        "| Result | " + " | ".join(("**PASS**" if summaries[n]["within_2"] >= targets[n] else "**FAIL**") if n in targets else "" for n in names) + " |",
        "| Mean error (not read = 100%) | " + " | ".join(f"{summaries[n]['mean_error']}%" for n in names) + " |",
        "| Seconds per chart | " + " | ".join(f"{summaries[n]['seconds']}" for n in names) + " |",
        "",
        "## Failure types",
        "",
        "The first stage at which a chart with at least one value off by more than 2% went wrong:",
        "",
        "| First stage that went wrong | Charts | Values off |",
        "|---|---|---|",
    ]
    failures = {}
    for row in chart_rows:
        kind = failure_type(row)
        if kind:
            entry = failures.setdefault(kind, [0, 0, []])
            entry[0] += 1
            entry[1] += row["marks_true"] - row["values_within_2_pct"]
            entry[2].append(row)
    for kind, (count, values_off, _) in sorted(failures.items(), key=lambda item: -item[1][0]):
        lines.append(f"| {kind} | {count} | {values_off} |")
    if not failures:
        lines.append("| (none) | 0 | 0 |")
    lines += ["", "## Charts with values off", "",
              "| Chart | Series | First stage that went wrong | Within 2% | Notes |", "|---|---|---|---|---|"]
    for kind, (_, _, rows) in sorted(failures.items(), key=lambda item: -item[1][0]):
        for row in rows:
            lines.append(f"| {row['chart_id']} | {row['n_series']} | {kind} | {row['values_within_2_pct']}/"
                         f"{row['marks_true']} | {row['notes']} |")
    lines += ["", f"Review grid: [review_{chart_type}s.png](review_{chart_type}s.png) ({REVIEW_COUNT} random "
              f"{split} charts: plot area dashed blue, tick labels used green, rejected orange, detected marks "
              "black with their values, misses red with the true value)."]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summaries


def write_review_grid(path, entries, chart_type):
    """REVIEW_COUNT charts with the overlay; misses (not read or off by more than 2%) in red."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from chart_digitizer.cv_path.overlay import MISS_COLOR, draw_reading

    columns = 6
    rows = (len(entries) + columns - 1) // columns
    figure, axes = plt.subplots(rows, columns, figsize=(4 * columns, 3.1 * rows), dpi=110)
    for ax in axes.ravel():
        ax.set_axis_off()
    for ax, (rgb, reading, ground_truth, value_rows) in zip(axes.ravel(), entries):
        markers = []
        for row in value_rows:
            if row["within_2_pct"]:
                continue
            x, y = ground_truth.mark_pixels[row["series"]][row["point_index"]]
            markers.append((x, y, f"{row['true_value']:.3g}", MISS_COLOR))
        draw_reading(ax, rgb, reading, markers=markers, font_size=6)
        within = sum(row["within_2_pct"] for row in value_rows)
        ax.set_title(f"{ground_truth.chart_id}: {within}/{len(value_rows)} within 2%",
                     fontsize=8, color="black" if within == len(value_rows) else MISS_COLOR)
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


# --- Main -------------------------------------------------------------------------------------

def main():
    """Read, score and report the chosen charts."""
    arguments = parse_arguments()
    thread_count = limit_cpu_usage(arguments.threads)

    import numpy as np

    from chart_digitizer.cv_path.pipeline import load_rgb, read_bar_chart, read_line_chart
    from chart_digitizer.eval.cv_stages import score_chart
    from chart_digitizer.synth.dataset import read_index
    from chart_digitizer.synth.ground_truth import ChartGroundTruth

    read_chart = {"bar": read_bar_chart, "line": read_line_chart}[arguments.chart_type]
    index_rows = [row for row in read_index(DATA_DIR / "index.csv")
                  if row["split"] == arguments.split and row["chart_type"] == arguments.chart_type]
    index_rows = index_rows[:arguments.limit] if arguments.limit else index_rows
    text_reader = cached_text_reader(CACHE_DIR / f"ocr_cache_{arguments.chart_type}.json")
    print(f"{len(index_rows)} {arguments.split} {arguments.chart_type} charts, {thread_count} threads", flush=True)

    # Read and score every chart; keep the readings for the cross-check.
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    readings_path = CACHE_DIR / f"{arguments.split}_{arguments.chart_type}_readings.jsonl"
    chart_rows, value_rows, entries = [], [], {}
    start_time = time.perf_counter()
    with open(readings_path, "w", encoding="utf-8") as readings_file:
        for number, index_row in enumerate(index_rows, start=1):
            ground_truth = ChartGroundTruth.load_json(DATA_DIR / index_row["json_file"])
            rgb = load_rgb(DATA_DIR / index_row["image_file"])
            reading = read_chart(rgb, text_reader)
            chart_row, chart_values = score_chart(reading, ground_truth, reading.category_centers)
            chart_rows.append(chart_row)
            value_rows.extend(chart_values)
            entries[ground_truth.chart_id] = (rgb, reading, ground_truth, chart_values)
            readings_file.write(json.dumps({"chart_id": ground_truth.chart_id, **reading.to_dict()}, default=plain_json) + "\n")
            if number % 20 == 0 or number == len(index_rows):
                text_reader.save()
                print(f"{number}/{len(index_rows)} charts, {time.perf_counter() - start_time:.0f} s", flush=True)

    # Tables.
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"{arguments.chart_type}s_{arguments.split}"
    for name, rows in ((f"{stem}_charts.csv", chart_rows), (f"{stem}_values.csv", value_rows)):
        with open(RESULTS_DIR / name, "w", encoding="utf-8", newline="") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    # Report: single-series and grouped charts for bars, all charts for lines.
    if arguments.chart_type == "bar":
        groups = {"single": [row for row in chart_rows if row["n_series"] == 1],
                  "grouped": [row for row in chart_rows if row["n_series"] > 1]}
    else:
        groups = {}
    groups["all"] = chart_rows
    groups = {name: (rows, {row["chart_id"] for row in rows}) for name, rows in groups.items()}
    settings = ", ".join(f"{key}={value}" for key, value in asdict(text_reader.settings).items())
    note = (f"This run: {np.mean([row['seconds'] for row in chart_rows]):.2f} s per chart on {thread_count} "
            "CPU threads (cached OCR results take no time).")
    summaries = write_report(RESULTS_DIR / f"{stem}_eval.md", arguments.chart_type, arguments.split, groups,
                             chart_rows, value_rows, settings, note)
    for name, summary in summaries.items():
        print(name, summary)

    # Review grid of random charts.
    rng = np.random.default_rng(REVIEW_SEED)
    chosen = sorted(rng.choice(len(chart_rows), size=min(REVIEW_COUNT, len(chart_rows)), replace=False))
    write_review_grid(RESULTS_DIR / f"review_{arguments.chart_type}s.png",
                      [entries[chart_rows[index]["chart_id"]] for index in chosen], arguments.chart_type)
    print("wrote", RESULTS_DIR / f"{stem}_eval.md")


if __name__ == "__main__":
    main()
