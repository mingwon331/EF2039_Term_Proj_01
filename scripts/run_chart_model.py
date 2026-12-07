"""Run DePlot or UniChart on the generated charts and save their raw outputs.

Every reading (raw text, parsed table, seconds per chart) is appended to
outputs/raw/<model>_<split>.jsonl right after its chart is read, so an interrupted run
resumes where it stopped. Inference uses half of the physical CPU cores at below-normal
priority, so the computer stays usable during long runs.

Usage (from the repository root, after generating the dataset):
    python scripts/run_chart_model.py --model deplot --split val              # all 120 validation charts
    python scripts/run_chart_model.py --model unichart --split val --limit 60 # first 60: 30 bars, 30 lines
    python scripts/run_chart_model.py --model deplot --samples                # the 12 committed samples
"""

import argparse
import sys
from pathlib import Path

# Make the repository root importable when this file is run as a script.
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from chart_digitizer.ai_path.batch_run import run_model_on_charts, select_charts  # noqa: E402
from chart_digitizer.ai_path.reading import load_records  # noqa: E402
from chart_digitizer.runtime import limit_cpu_usage  # noqa: E402
from chart_digitizer.synth.dataset import read_index  # noqa: E402

MODEL_NAMES = ("deplot", "unichart")


def parse_arguments():
    """Read the command-line options."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=MODEL_NAMES, required=True)
    parser.add_argument("--split", default="val", help="dataset split to read (default: val)")
    parser.add_argument("--limit", type=int, default=None,
                        help="read only the first N charts of the split (the first 2k are k bars and k lines)")
    parser.add_argument("--samples", action="store_true", help="read the committed samples in data/samples instead")
    parser.add_argument("--data", type=Path, default=REPO_ROOT / "data" / "generated",
                        help="generated dataset root (default: data/generated)")
    parser.add_argument("--output", type=Path, default=None,
                        help="raw-output file (default: outputs/raw/<model>_<split>.jsonl)")
    parser.add_argument("--threads", type=int, default=None, help="CPU threads (default: half the physical cores)")
    return parser.parse_args()


def load_runner(model_name):
    """Load the model (imported here because loading transformers takes a while)."""
    if model_name == "deplot":
        from chart_digitizer.ai_path.deplot import DeplotRunner
        return DeplotRunner()
    from chart_digitizer.ai_path.unichart import UnichartRunner
    return UnichartRunner()


def main():
    """Select the charts, read them with the model and print a short summary."""
    arguments = parse_arguments()
    data_dir = REPO_ROOT / "data" / "samples" if arguments.samples else arguments.data
    split = "sample" if arguments.samples else arguments.split
    output_path = arguments.output or REPO_ROOT / "outputs" / "raw" / f"{arguments.model}_{split}.jsonl"

    # Charts to read, in chart-id order.
    chart_rows = select_charts(read_index(data_dir / "index.csv"), split, arguments.limit)
    if not chart_rows:
        sys.exit(f"No '{split}' charts in {data_dir / 'index.csv'}; generate the dataset first.")

    # Half the cores, low priority; then load the model and read the charts.
    thread_count = limit_cpu_usage(arguments.threads)
    print(f"{arguments.model}: {len(chart_rows)} {split} charts, {thread_count} threads -> {output_path}", flush=True)
    runner = load_runner(arguments.model)
    run_model_on_charts(runner, chart_rows, data_dir, output_path, log=lambda message: print(message, flush=True))

    # Summary over all selected charts in the output file (this run and earlier ones).
    selected_ids = {row["chart_id"] for row in chart_rows}
    records = [record for record in load_records(output_path) if record["chart_id"] in selected_ids]
    parsed_count = sum(record["parse_error"] is None and any(record["table"].values()) for record in records)
    mean_seconds = sum(record["seconds"] for record in records) / max(len(records), 1)
    print(f"{arguments.model}: {len(records)}/{len(chart_rows)} charts read, {parsed_count} parsed, "
          f"{mean_seconds:.1f} s per chart on average")


if __name__ == "__main__":
    main()
