"""Run EasyOCR on the committed sample charts and print what it reads.

For each chart the script lists every detected text with its confidence and box, and
reports which of the true y-axis tick labels were read exactly. The CV path will rely
on those tick labels.

Usage (from the repository root):
    python scripts/run_easyocr_samples.py [--samples data/samples] [--threads 4]
"""

import argparse
import sys
from pathlib import Path

# Make the repository root importable when this file is run as a script.
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from chart_digitizer.runtime import limit_cpu_usage  # noqa: E402
from chart_digitizer.synth.ground_truth import ChartGroundTruth  # noqa: E402


def parse_arguments():
    """Read the command-line options."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--samples", type=Path, default=REPO_ROOT / "data" / "samples",
                        help="folder with sample PNG + JSON files (default: data/samples)")
    parser.add_argument("--threads", type=int, default=None,
                        help="torch threads (default: half the physical cores)")
    return parser.parse_args()


def main():
    """Read every sample chart and print the detections next to the true tick labels."""
    arguments = parse_arguments()
    thread_count = limit_cpu_usage(arguments.threads)
    from chart_digitizer.ai_path.easyocr_runner import EasyOcrRunner

    runner = EasyOcrRunner()
    total_ticks = found_ticks = 0
    total_seconds = 0.0
    for json_path in sorted(arguments.samples.glob("*.json")):
        ground_truth = ChartGroundTruth.load_json(json_path)
        reading = runner.run(json_path.with_suffix(".png"))
        total_seconds += reading.seconds

        # Every detection: text, confidence and the box's top-left / bottom-right corners.
        print(f"\n{ground_truth.chart_id} ({ground_truth.chart_type}, {len(ground_truth.series_names)} series) "
              f"- {len(reading.detections)} texts in {reading.seconds:.2f} s")
        for detection in reading.detections:
            (left, top), (right, bottom) = detection.box[0], detection.box[2]
            print(f"  {detection.text!r:<24} conf {detection.confidence:.2f}  "
                  f"box ({left:.0f},{top:.0f})-({right:.0f},{bottom:.0f})")

        # Which true y tick labels were read exactly (ignoring surrounding spaces)?
        read_texts = {detection.text.strip() for detection in reading.detections}
        found = [label for label in ground_truth.y_tick_labels if label in read_texts]
        total_ticks += len(ground_truth.y_tick_labels)
        found_ticks += len(found)
        print(f"  y tick labels read exactly: {len(found)}/{len(ground_truth.y_tick_labels)} "
              f"{ground_truth.y_tick_labels}")

    print(f"\nAll samples: {found_ticks}/{total_ticks} y tick labels read exactly; "
          f"{total_seconds:.1f} s in total with {thread_count} threads")


if __name__ == "__main__":
    main()
