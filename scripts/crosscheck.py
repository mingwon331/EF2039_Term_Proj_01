"""Cross-check DePlot with the CV path on val and train, choose the flag threshold tau on val, write the records.

For every chart of a split it takes DePlot's saved output (outputs/raw/deplot_<split>.jsonl,
parsed again; truncation judged with DePlot's tokenizer) and the CV reading with the chart
type detected from the image (outputs/cv/<split>_readings.jsonl from scripts/run_cv.py),
runs the cross-check and labels every row with the ground truth (wrong: the reported
value misses the truth by more than 2% of the y range; see chart_digitizer/eval/flags.py).

DePlot's output is parsed again with its original row labels, as the app does, so a label
DePlot repeated and that is aligned with a different OCR tick gets the reason
"duplicate_label_mismatch" in the records too.

On val, tau is swept from 0.5% to 10% and the tau with the highest F1 of flagged against
wrong values is chosen: results/crosscheck/val_tau_sweep.md and .csv. The sweep is run
again without "duplicate_label_mismatch", to show what that reason adds (it is kept only
if the val F1 does not drop). Train is never used to choose tau. Both splits then get
their per-value records at the chosen tau, with the features for a learned flag
classifier: results/crosscheck/<split>_values.csv. The test split is not read.

Usage (from the repository root, after scripts/run_cv.py --split val and --split train):
    python scripts/crosscheck.py
"""

import argparse
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path

# Make the repository root importable when this file is run as a script.
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from chart_digitizer.ai_path.deplot import (  # noqa: E402
    deplot_output_truncated, load_deplot_tokenizer, parse_deplot_output)
from chart_digitizer.ai_path.reading import load_model_records  # noqa: E402
from chart_digitizer.ai_path.table_parsing import TableParseError  # noqa: E402
from chart_digitizer.crosscheck.compare import REASONS, TAU_PCT, cross_check, cv_table  # noqa: E402
from chart_digitizer.crosscheck.features import chart_features  # noqa: E402
from chart_digitizer.eval.flags import (  # noqa: E402
    WRONG_PCT, choose_tau, flagged_at, label_values, reasons_at, sweep, without_reasons)
from chart_digitizer.eval.metrics import evaluate_chart, ground_truth_table  # noqa: E402
from chart_digitizer.synth.dataset import read_index  # noqa: E402
from chart_digitizer.synth.ground_truth import ChartGroundTruth  # noqa: E402

DATA_DIR = REPO_ROOT / "data" / "generated"
RAW_DIR = REPO_ROOT / "outputs" / "raw"
CV_DIR = REPO_ROOT / "outputs" / "cv"
RESULTS_DIR = REPO_ROOT / "results" / "crosscheck"
TAUS = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0)
DEMO_CHART = "val_0092"
DUPLICATE_REASON = "duplicate_label_mismatch"


def parse_arguments():
    """Read the command-line options."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--splits", nargs="+", choices=("val", "train"), default=("val", "train"),
                        help="splits to check; tau is always chosen on val")
    return parser.parse_args()


def load_readings(split):
    """{chart id: CV reading in its JSON form} of a split, as scripts/run_cv.py saved them."""
    path = CV_DIR / f"{split}_readings.jsonl"
    if not path.exists():
        sys.exit(f"No CV readings in {path}; run scripts/run_cv.py --split {split} first.")
    with open(path, encoding="utf-8") as readings_file:
        return {entry["chart_id"]: entry for entry in map(json.loads, readings_file) if entry}


def check_chart(raw_output, reading, tokenizer):
    """Cross-check one chart as the app does: (CheckedValues, DePlot table, parsed, truncated).

    The stored DePlot text is parsed again with its original row labels kept (source_labels),
    so the records get "duplicate_label_mismatch" exactly where the app would.
    """
    truncated = deplot_output_truncated(raw_output, tokenizer)
    source_labels = {}
    try:
        deplot_table, parsed = parse_deplot_output(raw_output, truncated=truncated,
                                                   source_labels=source_labels), True
    except TableParseError:
        deplot_table, parsed = {}, False
    checked = cross_check(deplot_table, parsed and not truncated, reading, source_labels=source_labels)
    return checked, deplot_table, parsed, truncated


def check_split(split, tokenizer, data_dir=DATA_DIR):
    """Cross-check every chart of a split; return (rows, checked values, chart summaries).

    A row holds the CheckedValue, its TruthLabel, the chart's features and the true chart type.
    A chart summary also holds the CV path's error per true value (cv_path_errors). data_dir
    is the folder of the split's index.csv (another one for the Altair charts).
    """
    index_rows = [row for row in read_index(data_dir / "index.csv") if row["split"] == split]
    records = load_model_records(RAW_DIR, ["deplot"], split).get("deplot", {})
    readings = load_readings(split)
    missing = [row["chart_id"] for row in index_rows if row["chart_id"] not in records or row["chart_id"] not in readings]
    if missing:
        sys.exit(f"{len(missing)} {split} charts lack a DePlot output or a CV reading, e.g. {missing[:3]}")

    rows, charts = [], []
    for index_row in index_rows:
        chart_id = index_row["chart_id"]
        record, reading = records[chart_id], readings[chart_id]
        ground_truth = ChartGroundTruth.load_json(data_dir / index_row["json_file"])

        # Cross-check as the app would (inference only), then the truth for scoring.
        checked, deplot_table, parsed, truncated = check_chart(record["raw_output"], reading, tokenizer)
        y_bottom, y_top = ground_truth.y_limits
        labels, uncovered = label_values(checked, deplot_table, reading, ground_truth_table(ground_truth),
                                         y_top - y_bottom)
        features = chart_features(reading, deplot_table, truncated)
        for value, label in zip(checked, labels):
            rows.append({"chart_id": chart_id, "value": value, "label": label, "features": features,
                         "parsed": parsed, "true_chart_type": index_row["chart_type"]})
        charts.append({"chart_id": chart_id, "true_chart_type": index_row["chart_type"],
                       "detected_chart_type": reading.get("chart_type"), "truncated": truncated,
                       "parsed": parsed, "uncovered": uncovered,
                       "cv_errors": cv_path_errors(ground_truth, read_values(reading))})
    return rows, charts


def read_values(reading):
    """The values a CV reading gives: {series: {x label: value}}, without the points it could not read."""
    values = {name: {label: value for label, value in points.items() if value is not None}
              for name, points in cv_table(reading).items()}
    return {name: points for name, points in values.items() if points}


def cv_path_errors(ground_truth, table):
    """The CV path's error per true value (% of the y range; NaN where it gave none), scored on its own.

    The table ({series: {x label: value}}) is matched to the truth as a chart-to-table
    model's table is in the model selection (chart_digitizer.eval.metrics), not through the
    rows the cross-check aligned with DePlot's values.
    """
    value_rows, _ = evaluate_chart("CV path", ground_truth, table, parsed=True, seconds=0.0)
    return [math.nan if row["norm_error_pct"] is None else float(row["norm_error_pct"]) for row in value_rows]


def number(value, digits=4):
    """A CSV-ready number: rounded, empty for None or NaN."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return round(float(value), digits)


def write_values(path, rows, tau_pct):
    """The per-value records of a split at threshold tau (features and labels included)."""
    fieldnames = (["chart_id", "chart_type", "true_chart_type", "series", "cv_series", "x_label", "cv_x_label",
                   "deplot_value", "cv_value", "disagreement_pct", "flagged", "reasons"]
                  + [f"reason_{reason}" for reason in REASONS]
                  + ["r_squared", "ticks_used", "min_ocr_confidence", "count_mismatch", "truncated", "deplot_parsed",
                     "deplot_series_count", "cv_series_count", "deplot_repeated_labels", "cv_labels_read",
                     "true_value", "error_pct", "wrong"])
    with open(path, "w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            value, label, features = row["value"], row["label"], row["features"]
            reasons = reasons_at(value, tau_pct)
            writer.writerow({
                "chart_id": row["chart_id"], "chart_type": features["chart_type"] or "",
                "true_chart_type": row["true_chart_type"], "series": value.series, "cv_series": value.cv_series or "",
                "x_label": value.x_label, "cv_x_label": value.cv_x_label or "",
                "deplot_value": number(value.deplot_value),
                "cv_value": number(value.cv_value), "disagreement_pct": number(value.disagreement_pct, 3),
                "flagged": int(bool(reasons)), "reasons": ";".join(reasons),
                **{f"reason_{reason}": int(reason in reasons) for reason in REASONS},
                "r_squared": number(features["r_squared"], 6), "ticks_used": features["ticks_used"],
                "min_ocr_confidence": number(features["min_ocr_confidence"], 3),
                "count_mismatch": features["count_mismatch"], "truncated": int(features["truncated"]),
                "deplot_parsed": int(row["parsed"]), "deplot_series_count": features["deplot_series_count"],
                "cv_series_count": features["cv_series_count"],
                "deplot_repeated_labels": features["deplot_repeated_labels"],
                "cv_labels_read": number(features["cv_labels_read"], 3), "true_value": number(label.true_value),
                "error_pct": number(label.error_pct, 3), "wrong": int(label.wrong)})


def percent(part, whole):
    """'12.3%' or '-' for an empty whole."""
    return f"{100.0 * part / whole:.1f}%" if whole else "-"


def ratio(value):
    """A precision/recall/F1 as '0.123', '-' when undefined."""
    return "-" if math.isnan(value) else f"{value:.3f}"


def sweep_table(sweep_rows, chosen):
    """Markdown lines: one row per tau, the chosen one marked."""
    lines = ["| tau (% of y range) | flagged | TP | FP | FN | TN | precision | recall | F1 |",
             "|---|---|---|---|---|---|---|---|---|"]
    for row in sweep_rows:
        mark = " **(chosen)**" if row is chosen else ""
        lines.append(f"| {row.tau_pct:g}{mark} | {row.flagged} | {row.true_positives} | {row.false_positives} | "
                     f"{row.false_negatives} | {row.true_negatives} | {ratio(row.precision)} | "
                     f"{ratio(row.recall)} | {ratio(row.f1)} |")
    return lines


def write_sweep(rows, charts, sweep_rows, chosen, sweep_without, chosen_without):
    """results/crosscheck/val_tau_sweep.md and .csv (both variants: with and without the duplicate-label reason)."""
    with open(RESULTS_DIR / "val_tau_sweep.csv", "w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=["reasons"] + list(vars(sweep_rows[0])))
        writer.writeheader()
        writer.writerows({"reasons": "all", **vars(row)} for row in sweep_rows)
        writer.writerows({"reasons": f"without {DUPLICATE_REASON}", **vars(row)} for row in sweep_without)

    values = [row["value"] for row in rows]
    wrong = [row["label"].wrong for row in rows]
    flags = [flagged_at(value, chosen.tau_pct) for value in values]
    type_counts = Counter(chart["true_chart_type"] for chart in charts)
    detected_right = sum(chart["detected_chart_type"] == chart["true_chart_type"] for chart in charts)
    deplot_rows = sum(value.deplot_value is not None for value in values)

    lines = [
        "# Cross-check flags on val: choice of tau",
        "",
        f"Data: the val split, {len(charts)} charts ({type_counts['bar']} bar, {type_counts['line']} line). "
        f"DePlot outputs from outputs/raw/deplot_val.jsonl ({sum(chart['truncated'] for chart in charts)} stopped at "
        f"the token limit, {sum(not chart['parsed'] for chart in charts)} not parsed). CV readings by "
        f"scripts/run_cv.py with the chart type found in the image (right for {detected_right}/{len(charts)} charts).",
        "",
        f"A row is a DePlot value (with the CV value aligned to it, if any) or a value only the CV path "
        f"found. It is **wrong** when the reported (DePlot) value misses the truth by more than {WRONG_PCT:g}% of "
        "the y range, when it has no true value, or when it is a true value DePlot missed and only the CV path "
        "has. It is **flagged** at tau when the two paths differ by more than tau % of the calibrated y range "
        "(reason a) or by any other reason: DePlot value outside the calibrated axis range (b), value found by "
        "one path only (c), DePlot output truncated or not parsed (d), weak calibration (e), a label DePlot "
        "repeated that is aligned with an OCR tick reading differently (duplicate_label_mismatch).",
        "",
        f"Rows: {len(rows)} ({deplot_rows} DePlot values, {len(rows) - deplot_rows} found by the CV path only); "
        f"wrong: {sum(wrong)} ({percent(sum(wrong), len(rows))}). True values missing from both paths (no row, "
        f"cannot be flagged): {sum(chart['uncovered'] for chart in charts)}.",
        "",
        "## Sweep",
        "",
        *sweep_table(sweep_rows, chosen),
    ]
    lines += [
        "",
        f"## Chosen: tau = {chosen.tau_pct:g}%",
        "",
        "The highest F1 on val (the larger tau on a tie). Confusion matrix:",
        "",
        "| | wrong | right |",
        "|---|---|---|",
        f"| flagged | {chosen.true_positives} | {chosen.false_positives} |",
        f"| not flagged | {chosen.false_negatives} | {chosen.true_negatives} |",
        "",
        f"Unflagged values that are wrong: {percent(chosen.false_negatives, chosen.false_negatives + chosen.true_negatives)}"
        f" (all values: {percent(sum(wrong), len(rows))}).",
        "",
        "Rows by reason (a row may have several):",
        "",
        "| reason | rows | of them wrong |",
        "|---|---|---|",
    ]
    reasons_of_rows = [reasons_at(value, chosen.tau_pct) for value in values]
    for reason in REASONS:
        has_reason = [reason in reasons for reasons in reasons_of_rows]
        count = sum(has_reason)
        wrong_count = sum(flag and is_wrong for flag, is_wrong in zip(has_reason, wrong))
        lines.append(f"| {reason} | {count} | {wrong_count} ({percent(wrong_count, count)}) |")
    lines += ["", "By chart type (true type):", "", "| chart type | rows | wrong | flagged | precision | recall |",
              "|---|---|---|---|---|---|"]
    for chart_type in ("bar", "line"):
        members = [index for index, row in enumerate(rows) if row["true_chart_type"] == chart_type]
        true_positives = sum(flags[index] and wrong[index] for index in members)
        flagged = sum(flags[index] for index in members)
        wrong_count = sum(wrong[index] for index in members)
        lines.append(f"| {chart_type} | {len(members)} | {wrong_count} | {flagged} | "
                     f"{ratio(true_positives / flagged if flagged else math.nan)} | "
                     f"{ratio(true_positives / wrong_count if wrong_count else math.nan)} |")

    # The demo chart, value by value.
    demo_rows = [row for row in rows if row["chart_id"] == DEMO_CHART]
    if demo_rows:
        lines += ["", f"## {DEMO_CHART}", "", "| series | x label | DePlot | CV | true | flagged | reasons |",
                  "|---|---|---|---|---|---|---|"]
        for row in demo_rows:
            value, label = row["value"], row["label"]
            reasons = reasons_at(value, chosen.tau_pct)
            lines.append(f"| {value.series} | {value.x_label} | {number(value.deplot_value)} | "
                         f"{number(value.cv_value)} | {number(label.true_value)} | "
                         f"{'yes' if reasons else 'no'} | {', '.join(reasons)} |")

    # What the duplicate-label reason adds: the same sweep without it.
    with_count = sum(DUPLICATE_REASON in value.reasons for value in values)
    bare_values = without_reasons(values, (DUPLICATE_REASON,))
    only_flags = [flagged_at(value, chosen.tau_pct) and not flagged_at(bare, chosen.tau_pct)
                  for value, bare in zip(values, bare_values)]
    only_wrong = sum(flag and is_wrong for flag, is_wrong in zip(only_flags, wrong))
    keep = chosen.f1 >= chosen_without.f1
    lines += ["", f"## With and without {DUPLICATE_REASON}", "",
              f"{with_count} val rows have the reason; at the chosen tau {sum(only_flags)} are flagged for it alone "
              f"({only_wrong} of them wrong). The sweep without it:",
              "", *sweep_table(sweep_without, chosen_without), "",
              "| reasons | chosen tau | flagged | precision | recall | F1 |", "|---|---|---|---|---|---|"]
    for name, row in (("all", chosen), (f"without {DUPLICATE_REASON}", chosen_without)):
        lines.append(f"| {name} | {row.tau_pct:g}% | {row.flagged} | {ratio(row.precision)} | "
                     f"{ratio(row.recall)} | {ratio(row.f1)} |")
    lines += ["", f"Rule: the reason is kept only if the val F1 does not drop with it: "
              f"{ratio(chosen.f1)} with it, {ratio(chosen_without.f1)} without it, so it is "
              f"**{'kept' if keep else 'dropped'}**."]
    lines += ["", "Per-value records with the classifier features: results/crosscheck/val_values.csv and "
              "train_values.csv (train is not used to choose tau)."]
    (RESULTS_DIR / "val_tau_sweep.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    """Check val (choose tau) and train, and write the records."""
    arguments = parse_arguments()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    tokenizer = load_deplot_tokenizer()

    # Val first: tau is chosen there.
    val_rows, val_charts = check_split("val", tokenizer)
    val_values, val_wrong = [row["value"] for row in val_rows], [row["label"].wrong for row in val_rows]
    sweep_rows = sweep(val_values, val_wrong, TAUS)
    chosen = choose_tau(sweep_rows)
    sweep_without = sweep(without_reasons(val_values, (DUPLICATE_REASON,)), val_wrong, TAUS)
    chosen_without = choose_tau(sweep_without)
    write_sweep(val_rows, val_charts, sweep_rows, chosen, sweep_without, chosen_without)
    print(f"val without {DUPLICATE_REASON}: chosen tau {chosen_without.tau_pct:g}% "
          f"(F1 {ratio(chosen_without.f1)})")
    print(f"val: {len(val_rows)} rows; chosen tau {chosen.tau_pct:g}% (precision {ratio(chosen.precision)}, "
          f"recall {ratio(chosen.recall)}, F1 {ratio(chosen.f1)})")
    if chosen.tau_pct != TAU_PCT:
        print(f"note: chart_digitizer/crosscheck/compare.py has TAU_PCT = {TAU_PCT:g}; set it to {chosen.tau_pct:g}")

    # Per-value records of every split at the chosen tau.
    for split in arguments.splits:
        rows = val_rows if split == "val" else check_split(split, tokenizer)[0]
        write_values(RESULTS_DIR / f"{split}_values.csv", rows, chosen.tau_pct)
        print(f"{split}: wrote {len(rows)} rows to {RESULTS_DIR / f'{split}_values.csv'}")


if __name__ == "__main__":
    main()
