"""Import OneChart results from the Colab notebook into the model-selection raw outputs.

notebooks/onechart_val_colab.ipynb downloads onechart_val_raw.json. This script checks
every result against the locally generated validation chart (data-table fingerprint),
parses the OneChart output and its reliability check, and writes
outputs/raw/onechart_val.jsonl in the same format as scripts/run_chart_model.py, so
scripts/evaluate_models.py includes OneChart in the comparison.

Usage (from the repository root, after generating the dataset):
    python scripts/import_onechart_results.py --input path/to/onechart_val_raw.json
"""

import argparse
import json
import sys
from pathlib import Path

# Make the repository root importable when this file is run as a script.
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from chart_digitizer.ai_path.onechart import readings_from_colab_results  # noqa: E402
from chart_digitizer.ai_path.reading import save_records  # noqa: E402
from chart_digitizer.synth.ground_truth import ChartGroundTruth  # noqa: E402


def parse_arguments():
    """Read the command-line options."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, required=True, help="onechart_val_raw.json from the Colab notebook")
    parser.add_argument("--data", type=Path, default=REPO_ROOT / "data" / "generated",
                        help="generated dataset root (default: data/generated)")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "outputs" / "raw" / "onechart_val.jsonl",
                        help="raw-output file to write (default: outputs/raw/onechart_val.jsonl)")
    return parser.parse_args()


def main():
    """Convert, check and save the Colab results; print a short summary."""
    arguments = parse_arguments()
    colab_results = json.loads(arguments.input.read_text(encoding="utf-8"))

    # Local ground truth of every chart that Colab reported on.
    ground_truths = {}
    for record in colab_results["records"]:
        json_path = arguments.data / Path(record["image_file"]).with_suffix(".json")
        if json_path.exists():
            ground_truths[record["chart_id"]] = ChartGroundTruth.load_json(json_path)

    readings, mismatched_ids = readings_from_colab_results(colab_results, ground_truths)
    if not readings:
        # Nothing usable: do not write an empty file that would look like a finished run.
        sys.exit(f"No OneChart result matches a local chart in {arguments.data} "
                 f"({len(mismatched_ids)} differ or are missing). Generate the dataset with "
                 f"'python scripts/generate_charts.py --seed 2039' and check that Colab used the same seed.")
    save_records(arguments.output, [reading.to_record(chart_id) for chart_id, reading in sorted(readings.items())])

    # Summary: how many results were usable, and OneChart's own reliability verdicts.
    parsed_count = sum(reading.parsed for reading in readings.values())
    reliable_count = sum(reading.extra.get("reliable") is True for reading in readings.values())
    mean_seconds = sum(reading.seconds for reading in readings.values()) / max(len(readings), 1)
    print(f"OneChart ({colab_results.get('gpu', 'unknown GPU')}, transformers {colab_results.get('transformers')}): "
          f"{len(readings)} charts imported, {parsed_count} parsed, {reliable_count} marked reliable, "
          f"{mean_seconds:.2f} s per chart")
    if mismatched_ids:
        print(f"WARNING: {len(mismatched_ids)} charts differ from the local charts and were skipped: "
              f"{', '.join(mismatched_ids[:10])}{' ...' if len(mismatched_ids) > 10 else ''}")
    print(f"Saved {arguments.output}")


if __name__ == "__main__":
    main()
