"""Score the frozen two-percent cross-check on the complete synthetic test split.

Run generate_charts.py, run_chart_model.py and run_cv.py on test first. This script
reads their saved outputs, scores the app's flags and writes a per-row CSV and report.

It scores the frozen rule of the first held-out evaluation (the reasons a-e at 2%): the
reason duplicate_label_mismatch, added to the app after it, is taken out. It writes to
outputs/test_flags/ unless --out says otherwise, so that the committed first held-out
evaluation (results/crosscheck/test_flags.md, test_values.csv) is not overwritten.
"""

import argparse
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from chart_digitizer.crosscheck.compare import TAU_PCT
from chart_digitizer.eval.flags import WRONG_PCT, sweep, without_reasons
from chart_digitizer.synth.dataset import SPLIT_SIZES, chart_id_for
from scripts.crosscheck import RESULTS_DIR, check_split, load_deplot_tokenizer, percent, write_values

OUT_DIR = REPO_ROOT / "outputs" / "test_flags"
# Reasons the app gained after the first held-out evaluation: not part of its frozen rule.
LATER_REASONS = ("duplicate_label_mismatch",)


def parse_arguments(argv=None):
    """--out: where to write the report and the per-row CSV."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=OUT_DIR,
                        help="output folder (default outputs/test_flags; the committed results are not overwritten)")
    return parser.parse_args(argv)


def frozen_rows(rows):
    """The rows with the reasons added after the first held-out evaluation taken out (its frozen rule)."""
    return [{**row, "value": without_reasons([row["value"]], LATER_REASONS)[0]} for row in rows]


def verify_test_charts(charts):
    """Require every planned test chart exactly once, including charts with empty output."""
    expected = {chart_id_for("test", index) for index in range(SPLIT_SIZES["test"])}
    actual = {chart["chart_id"] for chart in charts}
    if actual != expected or len(charts) != len(expected):
        raise ValueError(f"Expected exactly {len(expected)} distinct test charts; "
                         f"got {len(charts)} entries, {len(expected - actual)} missing, "
                         f"{len(actual - expected)} unexpected.")


def render_report(rows, charts, cases_link="test_cases/README.md"):
    """Count errors on emitted rows and separately account for missing values with no row."""
    lines = [
        "# Held-out flag evaluation",
        "",
        f"The app used its validation-selected threshold of {TAU_PCT:g}% of the calibrated y-axis range. "
        f"A numeric DePlot estimate is wrong when its error exceeds {WRONG_PCT:g}% of the true y-axis range. "
        "Extra and missing entries follow the same matching rules as validation. "
        "Ground truth is used only for scoring. Counts are pooled by row.",
        "",
        "| Chart type | Charts | Rows | Errors caught (TP) | False alarms (FP) | Missed errors (FN) | Correct, no flag (TN) | Precision | Recall | Unrepresented truth values | Recall incl. unrepresented |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    false_alarm_rates = []
    for kind in ("All", "bar", "line"):
        selected = [row for row in rows if kind == "All" or row["true_chart_type"] == kind]
        group = [chart for chart in charts if kind == "All" or chart["true_chart_type"] == kind]
        values = [row["value"] for row in selected]
        wrong = [row["label"].wrong for row in selected]
        score, = sweep(values, wrong, [TAU_PCT])
        tp, fp = score.true_positives, score.false_positives
        fn, tn = score.false_negatives, score.true_negatives
        correct = fp + tn
        alarm_rate = percent(fp, correct) if correct else "undefined"
        false_alarm_rates.append(f"{kind}: {alarm_rate} ({fp}/{correct})")
        missing = sum(chart["uncovered"] for chart in group)
        lines.append(f"| {kind} | {len(group)} | {len(selected)} | {tp} | {fp} | {fn} | {tn} | "
                     f"{percent(tp, tp + fp)} | {percent(tp, tp + fn)} | {missing} | "
                     f"{percent(tp, tp + fn + missing)} |")
    lines.extend([
        "",
        "Precision is the fraction of flagged rows that are wrong. Recall is the fraction "
        "of wrong rows that are flagged. The last column also counts ground-truth values "
        "with no output row as missed errors. Chart types are ground-truth types for reporting.",
        "",
        "False-positive rate among correct rows (FP divided by FP + TN): " + ", ".join(false_alarm_rates) + ".",
        "",
        f"[Per-row results](test_values.csv) · [Reviewed failure cases]({cases_link})",
    ])
    return "\n".join(lines) + "\n"


def main():
    """Evaluate only the test set without fitting a threshold or changing the extraction rules."""
    arguments = parse_arguments()
    if (TAU_PCT, WRONG_PCT) != (2.0, 2.0):
        sys.exit("This frozen evaluation requires both the app threshold and the truth tolerance to be 2%.")
    rows, charts = check_split("test", load_deplot_tokenizer())
    verify_test_charts(charts)
    rows = frozen_rows(rows)
    out = arguments.out
    cases_link = Path(os.path.relpath(RESULTS_DIR / "test_cases" / "README.md", out)).as_posix()
    report = render_report(rows, charts, cases_link)
    out.mkdir(parents=True, exist_ok=True)
    write_values(out / "test_values.csv", rows, TAU_PCT)
    (out / "test_flags.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
