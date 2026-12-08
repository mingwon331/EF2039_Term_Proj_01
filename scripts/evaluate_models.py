"""Compare the chart-to-table models on the validation charts and pick one for the AI path.

Reads the raw model outputs in outputs/raw/<model>_val.jsonl (DePlot, UniChart and, once
imported from Colab, OneChart), parses them again with the current parsers, matches them
to the ground truth and writes results/model_selection/:

    summary.csv          metrics per model and chart type (charts every model read / all)
    chart_results.csv    one row per model and chart
    value_errors.csv     one row per model and true value, with the paired prediction
    mean_error_by_model.png, README.md (tables, chart, decision)

Usage (from the repository root, after the model runs):
    python scripts/evaluate_models.py
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

# Make the repository root importable when this file is run as a script.
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from chart_digitizer.ai_path.deplot import (  # noqa: E402
    deplot_output_truncated, load_deplot_tokenizer, parse_deplot_output)
from chart_digitizer.ai_path.onechart import parse_onechart_output  # noqa: E402
from chart_digitizer.ai_path.reading import load_model_records  # noqa: E402
from chart_digitizer.ai_path.table_parsing import TableParseError  # noqa: E402
from chart_digitizer.ai_path.unichart import parse_unichart_output, unichart_output_truncated  # noqa: E402
from chart_digitizer.eval.metrics import (  # noqa: E402
    error_concentration, evaluate_chart, robustness_check, select_model, summarize)
from chart_digitizer.eval.report import display_name, plot_mean_errors, write_readme  # noqa: E402
from chart_digitizer.synth.dataset import read_index  # noqa: E402
from chart_digitizer.synth.ground_truth import ChartGroundTruth  # noqa: E402

# Parsers of every candidate model, in the order the results list them.
PARSERS = {"deplot": parse_deplot_output, "unichart": parse_unichart_output, "onechart": parse_onechart_output}
SLOW_MODEL_SECONDS = 30.0  # models slower than this per chart were run on 60 charts only
IMAGE_NAME = "capped_mean_error_by_model.png"


def parse_arguments():
    """Read the command-line options."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", default="val", help="dataset split (default: val)")
    parser.add_argument("--data", type=Path, default=REPO_ROOT / "data" / "generated",
                        help="generated dataset root (default: data/generated)")
    parser.add_argument("--raw", type=Path, default=REPO_ROOT / "outputs" / "raw",
                        help="folder with <model>_<split>.jsonl raw outputs (default: outputs/raw)")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "results" / "model_selection",
                        help="results folder (default: results/model_selection)")
    return parser.parse_args()


def output_truncated(model_name, record, deplot_tokenizer):
    """Whether a saved output stopped at its model's length limit (not known for OneChart)."""
    if model_name == "deplot":
        return deplot_output_truncated(record["raw_output"], deplot_tokenizer, extra=record.get("extra"))
    if model_name == "unichart":
        return unichart_output_truncated(record["raw_output"])
    return False


def parse_again(model_name, raw_output, truncated=False):
    """Parse a saved raw output with the model's current parser; return (table, parsed).

    A truncated DePlot output loses its last row, which may be cut (UniChart's parser
    already drops it itself).
    """
    try:
        if model_name == "deplot":
            return parse_deplot_output(raw_output, truncated=truncated), True
        return PARSERS[model_name](raw_output), True
    except TableParseError:
        return {}, False


def describe_charts(chart_ids, ground_truths):
    """Describe a set of charts, e.g. "60 charts (val_0000 to val_0059; 30 bar, 30 line)"."""
    sorted_ids = sorted(chart_ids)
    bar_count = sum(ground_truths[chart_id].chart_type == "bar" for chart_id in sorted_ids)
    return (f"{len(sorted_ids)} charts ({sorted_ids[0]} to {sorted_ids[-1]}; "
            f"{bar_count} bar, {len(sorted_ids) - bar_count} line)")


def main():
    """Evaluate every model with raw outputs, write the results and print the decision."""
    arguments = parse_arguments()

    # Ground truth of every chart in the split.
    index_rows = [row for row in read_index(arguments.data / "index.csv") if row["split"] == arguments.split]
    ground_truths = {row["chart_id"]: ChartGroundTruth.load_json(arguments.data / row["json_file"])
                     for row in index_rows}

    # Raw outputs of each model (models without any record count as not run).
    records_by_model = load_model_records(arguments.raw, PARSERS, arguments.split, chart_ids=set(ground_truths))
    if not records_by_model:
        sys.exit(f"No raw outputs in {arguments.raw}; run scripts/run_chart_model.py first.")

    # Evaluate every reading against its chart (DePlot's tokenizer counts the tokens of old outputs).
    deplot_tokenizer = load_deplot_tokenizer() if "deplot" in records_by_model else None
    chart_rows, value_rows = [], []
    for model_name, records in records_by_model.items():
        for chart_id in sorted(records):
            record = records[chart_id]
            truncated = output_truncated(model_name, record, deplot_tokenizer)
            table, parsed = parse_again(model_name, record["raw_output"], truncated)
            device = (record.get("extra") or {}).get("device", "CPU")  # local runs are on the CPU
            chart_values, chart_row = evaluate_chart(model_name, ground_truths[chart_id], table, parsed,
                                                     record["seconds"], device=device, truncated=truncated)
            value_rows += chart_values
            chart_rows.append(chart_row)

    # Summaries on the charts every model read (used for the decision) and on all charts.
    common_ids = set.intersection(*(set(records) for records in records_by_model.values()))
    common_summary = summarize([row for row in chart_rows if row["chart_id"] in common_ids],
                               [row for row in value_rows if row["chart_id"] in common_ids])
    full_summary = summarize(chart_rows, value_rows)
    chosen_model, reason = select_model(common_summary, display_name=display_name)
    robustness_lines = robustness_check(common_summary, display_name=display_name)
    concentration_lines = error_concentration([row for row in value_rows if row["chart_id"] in common_ids],
                                              display_name=display_name)

    # Notes on which charts each model read, and why some read fewer.
    subset_notes = [f"Charts every model read: {describe_charts(common_ids, ground_truths)}."]
    for model_name, records in records_by_model.items():
        mean_seconds = sum(record["seconds"] for record in records.values()) / len(records)
        truncated_count = sum(row["truncated"] for row in chart_rows if row["model"] == model_name)
        note = (f"{display_name(model_name)}: {describe_charts(records, ground_truths)}, {mean_seconds:.1f} s per chart; "
                f"{truncated_count} outputs stopped at the length limit.")
        if len(records) < len(ground_truths) and mean_seconds > SLOW_MODEL_SECONDS:
            note += (f" It needs more than {SLOW_MODEL_SECONDS:.0f} s per chart on the CPU, so it was run on "
                     f"the first {len(records)} validation charts only (half bar, half line charts).")
        subset_notes.append(note)
    missing_models = [model_name for model_name in PARSERS if model_name not in records_by_model]

    # Write the tables, the chart and the README.
    output_dir = arguments.output
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = pd.concat([common_summary.assign(subset="common"), full_summary.assign(subset="all")])
    summary = summary[["subset"] + [column for column in summary.columns if column != "subset"]]
    summary.round(3).to_csv(output_dir / "summary.csv", index=False)
    pd.DataFrame(chart_rows).round(3).to_csv(output_dir / "chart_results.csv", index=False)
    pd.DataFrame(value_rows).round(6).to_csv(output_dir / "value_errors.csv", index=False)
    plot_mean_errors(common_summary, output_dir / IMAGE_NAME,
                     subtitle=f"{describe_charts(common_ids, ground_truths)}.")
    write_readme(output_dir, common_summary, full_summary, chosen_model, reason, subset_notes,
                 missing_models, IMAGE_NAME, robustness_lines=robustness_lines,
                 concentration_lines=concentration_lines)

    # Short report on the console.
    print("\n".join(subset_notes))
    print(common_summary.round(2).to_string(index=False))
    print(f"Decision: {display_name(chosen_model) if chosen_model else 'none'}. {reason}")
    print("Other criteria: " + "; ".join(robustness_lines))
    print("What decides the plain mean: " + "; ".join(concentration_lines))
    print(f"Saved results to {output_dir}")


if __name__ == "__main__":
    main()
