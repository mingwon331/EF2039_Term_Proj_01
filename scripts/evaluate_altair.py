"""Score the frozen pipeline once on the charts drawn with Vega-Altair (scripts/make_altair_charts.py).

The rules were chosen on charts of the project's matplotlib generator, and the fresh split
comes from it too. These 40 charts come from another plotting library, within the same
scope. Nothing is chosen on them: the CV path, the tau rules, the classifiers with their
thresholds and the final rule are the frozen ones of the final evaluation. Like that
evaluation, the script reads saved outputs only:
    outputs/raw/deplot_altair.jsonl    scripts/run_chart_model.py --model deplot --split altair
                                       --data data/generated/altair
    outputs/cv/altair_readings.jsonl   scripts/run_cv.py --split altair --data data/generated/altair
It refuses to run with uncommitted changes, records the commit it ran at, and writes
results/altair/: README.md (the report), altair_values.csv (the per-value records),
confusion_matrix.png and value_errors.png. The scoring is the final evaluation's
(scripts/evaluate_final.py): errors as % of the true y range, a value wrong when DePlot
misses the truth by more than 2% of it.

Usage (from the repository root, after the two runs above):
    python scripts/evaluate_altair.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Make the repository root importable when this file is run as a script.
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from chart_digitizer.crosscheck.classifier import RULES, load_final_rule, record_features  # noqa: E402
from chart_digitizer.crosscheck.compare import TAU_PCT  # noqa: E402
from scripts.evaluate_final import (  # noqa: E402
    KINDS, error_table, git, headline, percent, plot_confusion, plot_value_errors, ratio, rule_flags,
    rule_metrics, rule_table, timings, value_errors,
)

SPLIT = "altair"
DATA_DIR = REPO_ROOT / "data" / "generated" / SPLIT
OUT_DIR = REPO_ROOT / "results" / SPLIT


def altair_records(rows, index, out_dir):
    """Write the per-value records of the checked rows; read them back with each chart's true y range."""
    from scripts.crosscheck import write_values

    path = out_dir / f"{SPLIT}_values.csv"
    write_values(path, rows, TAU_PCT)
    y_ranges = dict(zip(index["chart_id"], index["y_max"] - index["y_min"]))
    records = pd.read_csv(path)
    return records.assign(true_y_range=records["chart_id"].map(y_ranges))


def main():
    """Cross-check the Altair charts as the app does, score every rule and write the report."""
    import matplotlib

    matplotlib.use("Agg")
    from scripts.crosscheck import check_split, load_deplot_tokenizer

    commit = git("rev-parse", "--short", "HEAD").strip()
    if git("status", "--porcelain", "--untracked-files=no").strip():
        sys.exit("Commit every change first: the evaluation records the commit it ran at.")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # The records of the Altair charts, scored as the fresh split was.
    index = pd.read_csv(DATA_DIR / "index.csv")
    rows, charts = check_split(SPLIT, load_deplot_tokenizer(), data_dir=DATA_DIR)
    if sorted(chart["chart_id"] for chart in charts) != sorted(index["chart_id"]):
        sys.exit(f"Expected the {len(index)} charts of {DATA_DIR / 'index.csv'} once each.")
    records = altair_records(rows, index, OUT_DIR)
    final_rule = load_final_rule().name
    flags, _, _, thresholds = rule_flags(records, record_features(records), final_rule)
    wrong = records["wrong"].to_numpy(dtype=bool)
    metrics = {rule: rule_metrics(flags[rule], wrong) for rule in RULES}
    by_kind = {kind: rule_metrics(flags[final_rule][(records["true_chart_type"] == kind).to_numpy()],
                                  wrong[(records["true_chart_type"] == kind).to_numpy()]) for kind in ("bar", "line")}
    uncovered = {kind: sum(chart["uncovered"] for chart in charts if kind == "All" or chart["true_chart_type"] == kind)
                 for kind in KINDS}
    cv_errors = {kind: np.array([error for chart in charts if kind == "All" or chart["true_chart_type"] == kind
                                 for error in chart["cv_errors"]], dtype=float) for kind in KINDS}
    summaries, errors = value_errors(records, flags[final_rule], uncovered, cv_errors)
    deplot_seconds, cv_seconds = timings(SPLIT)
    plot_confusion(metrics[final_rule], final_rule, SPLIT, OUT_DIR / "confusion_matrix.png")
    plot_value_errors(errors, SPLIT, OUT_DIR / "value_errors.png")

    bar_count = sum(chart["true_chart_type"] == "bar" for chart in charts)
    detected = sum(chart["detected_chart_type"] == chart["true_chart_type"] for chart in charts)
    lines = [
        "# The frozen pipeline on charts drawn with Vega-Altair",
        "",
        f"Run once, at commit `{commit}`, by `python scripts/evaluate_altair.py`. The {len(charts)} charts "
        f"({bar_count} bar, {len(charts) - bar_count} line) were drawn by `scripts/make_altair_charts.py` "
        "(Vega-Altair, rendered by vl-convert, seed 2041) after every rule had been frozen, within the same "
        "scope as the matplotlib charts; nothing was chosen on them. The rules are the final evaluation's "
        f"([../final_eval/README.md](../final_eval/README.md)). The CV path found the chart type of {detected} "
        f"of the {len(charts)} charts.",
        "",
        f"**Headline ({final_rule}): {headline(metrics[final_rule])}.** Of the values it leaves unflagged, "
        f"{percent(metrics[final_rule]['wrong_unflagged'])} are wrong, against "
        f"{percent(metrics[final_rule]['wrong_all'])} of all values.",
        "",
        "A value is **wrong** when DePlot's value misses the truth by more than 2% of the true y range (also "
        "when DePlot has no value for a true value, or a value with no true value). "
        f"{uncovered['All']} true values have no row at all (DePlot and the CV path both missed them).",
        "",
        "## Values: DePlot, the CV path and the fused table",
        "",
        f"Scored as in the final evaluation: the fused table takes the CV path's value where the final rule "
        f"flags a value and the CV path has one, else DePlot's.",
        "",
        *error_table(summaries),
        "",
        "![Value errors](value_errors.png)",
        "",
        "## Flag rules",
        "",
        f"Every rule on the {len(records)} values (thresholds as chosen on val):",
        "",
        *rule_table(metrics, final_rule, thresholds),
        "",
        "The final rule by chart type: "
        + "; ".join(f"{kind}: P {ratio(row['precision'])}, R {ratio(row['recall'])}, F1 {ratio(row['f1'])}, "
                    f"{headline(row)}" for kind, row in by_kind.items()) + ".",
        "",
        "![Confusion matrix](confusion_matrix.png)",
        "",
        "## Time per chart",
        "",
        f"DePlot median {np.median(deplot_seconds):.1f} s (2 CPU threads); CV path median "
        f"{np.median(cv_seconds):.1f} s (1 thread, OCR included), both at below-normal priority, side by side.",
    ]
    (OUT_DIR / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{headline(metrics[final_rule])}; wrote {OUT_DIR}")


if __name__ == "__main__":
    main()
