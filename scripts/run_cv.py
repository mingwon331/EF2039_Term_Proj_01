"""Read every chart of a split with the CV path, its type found in the image, and save the readings.

Writes outputs/cv/<split>_readings.jsonl: one line per chart, the CvReading in its JSON form
plus the chart id. The chart type is not given: a chart is read as bars if bars stand on its
baseline, else as lines (pipeline.read_chart). The index gives the chart list and, after
reading, the true type to count how often the detected type is right. EasyOCR results are
cached in outputs/cv/ocr_cache_<split>.json; the caches of scripts/evaluate_cv.py are read
too. Use the test split only for the final evaluation of the frozen rule.

Usage (from the repository root):
    python scripts/run_cv.py --split val
    python scripts/run_cv.py --split altair --data data/generated/altair   # another chart folder
"""

import argparse
import json
import sys
import time
from pathlib import Path

# Make the repository root importable when this file is run as a script.
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from chart_digitizer.runtime import limit_cpu_usage  # noqa: E402

DATA_DIR = REPO_ROOT / "data" / "generated"
CV_DIR = REPO_ROOT / "outputs" / "cv"
SAVE_EVERY = 20


def parse_arguments(argv=None):
    """Read the command-line options (argv: a list for tests, else the command line)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=("train", "val", "test", "fresh", "altair"), required=True,
                        help="split to read (test and fresh are reserved for the final evaluations; "
                             "altair: the charts of scripts/make_altair_charts.py)")
    parser.add_argument("--data", type=Path, default=DATA_DIR,
                        help="folder holding the split's index.csv (default: data/generated)")
    parser.add_argument("--threads", type=int, default=None, help="CPU threads (default: half the cores)")
    parser.add_argument("--limit", type=int, default=None, help="only the first N charts (for a quick look)")
    return parser.parse_args(argv)


def main():
    """Read the charts, save the readings and report the chart-type detection."""
    arguments = parse_arguments()
    thread_count = limit_cpu_usage(arguments.threads)

    from chart_digitizer.cv_path.ocr_cache import CachedTextReader, plain_json
    from chart_digitizer.cv_path.pipeline import load_rgb, read_chart
    from chart_digitizer.synth.dataset import read_index

    index_rows = [row for row in read_index(arguments.data / "index.csv") if row["split"] == arguments.split]
    index_rows = index_rows[:arguments.limit] if arguments.limit else index_rows
    # Stop before the saved readings of the split are opened for writing (and emptied).
    if not index_rows:
        sys.exit(f"No '{arguments.split}' charts in {arguments.data / 'index.csv'}; generate them first, "
                 "or give the folder that holds them with --data.")
    text_reader = CachedTextReader(CV_DIR / f"ocr_cache_{arguments.split}.json",
                                   extra_cache_paths=sorted(CV_DIR.glob("ocr_cache_*.json")))
    print(f"{len(index_rows)} {arguments.split} charts, {thread_count} threads", flush=True)

    readings_path = CV_DIR / f"{arguments.split}_readings.jsonl"
    detected_right, start_time = 0, time.perf_counter()
    CV_DIR.mkdir(parents=True, exist_ok=True)
    with open(readings_path, "w", encoding="utf-8") as readings_file:
        for number, index_row in enumerate(index_rows, start=1):
            reading = read_chart(load_rgb(arguments.data / index_row["image_file"]), text_reader)
            readings_file.write(json.dumps({"chart_id": index_row["chart_id"], **reading.to_dict()},
                                           default=plain_json) + "\n")
            detected_right += reading.chart_type == index_row["chart_type"]
            if number % SAVE_EVERY == 0 or number == len(index_rows):
                text_reader.save()
                print(f"{number}/{len(index_rows)} charts, {time.perf_counter() - start_time:.0f} s", flush=True)
    print(f"chart type detected right: {detected_right}/{len(index_rows)}; wrote {readings_path}")


if __name__ == "__main__":
    main()
