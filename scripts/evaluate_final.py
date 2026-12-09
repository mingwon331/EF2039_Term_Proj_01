"""The final evaluation: the frozen rules on the fresh split, once; and the frozen tau rule again on the test split.

Every rule was chosen on train and val before this runs (scripts/crosscheck.py,
scripts/train_flag_classifier.py). The fresh split (seed 2040) was drawn after them and
nothing was scored on it before. The script reads saved model outputs only:
outputs/raw/deplot_<split>.jsonl (scripts/run_chart_model.py) and
outputs/cv/<split>_readings.jsonl (scripts/run_cv.py). It writes results/final_eval/:
    README.md             the report: value errors of DePlot, the CV path and the fused
                          table; every flag rule; the headline; timings; the figures
    fresh_values.csv      the per-value records of the fresh split (as for train and val)
    confusion_matrix.png, precision_recall.png, value_errors.png
    test_rerun.md         the frozen tau rule (reasons a-e at 2%) on the original test split,
                          against the first held-out evaluation (results/crosscheck/test_flags.md,
                          scripts/evaluate_test_flags.py, whose table this reuses)
    test_rerun_values.csv

Errors are % of the true y range. A true value a method did not give counts as missing:
as 100% in the capped mean and outside both tolerances (2% and 5%). The script refuses to
run with uncommitted changes, or when the CV code changed after the CV readings were made
(--readings-commit), and records the commit it ran at. --dry-run val runs the same code on
val into another folder, to try the script without scoring fresh or test.

Usage (from the repository root):
    python scripts/evaluate_final.py --readings-commit b409d0a
"""

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Make the repository root importable when this file is run as a script.
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from chart_digitizer.crosscheck.classifier import (  # noqa: E402
    MODELS_DIR, RULE_MODELS, RULE_REASONS, RULES, FlagClassifier, fused_values, load_final_rule, record_features,
    record_reason_flags, record_rule_flags)
from chart_digitizer.crosscheck.compare import TAU_PCT  # noqa: E402
from chart_digitizer.eval.flags import WRONG_PCT, scored_once, without_reasons  # noqa: E402
from chart_digitizer.synth.dataset import FRESH_SIZE, SPLIT_SIZES, chart_id_for  # noqa: E402

OUT_DIR = REPO_ROOT / "results" / "final_eval"
TEAMMATE_TEST_REPORT = REPO_ROOT / "results" / "crosscheck" / "test_flags.md"
INDEX_PATH = REPO_ROOT / "data" / "generated" / "index.csv"
RAW_DIR = REPO_ROOT / "outputs" / "raw"
CV_DIR = REPO_ROOT / "outputs" / "cv"
# The code the CV readings come from: the CV path, the number parser it uses and the script.
CV_CODE = ("chart_digitizer/cv_path", "chart_digitizer/ai_path/table_parsing.py", "scripts/run_cv.py")
ERROR_CAP_PCT = 100.0
TOLERANCES = (2.0, 5.0)
KINDS = ("All", "bar", "line")
# Categorical slots 1-3 of the dataviz reference palette (checked with its validator).
SERIES_COLORS = {"DePlot": "#257de0", "CV path": "#f47230", "fused": "#00b894"}
BLUES = ("#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e")
TEXT, MUTED, GRID = "#222222", "#666666", "#e3e3e3"


def parse_arguments():
    """Read the command-line options."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--readings-commit", required=True,
                        help="the commit scripts/run_cv.py made the fresh and test readings at")
    parser.add_argument("--dry-run", choices=("val",), default=None,
                        help="evaluate this split instead (no test re-run, uncommitted changes allowed)")
    parser.add_argument("--out", type=Path, default=OUT_DIR, help="output folder")
    return parser.parse_args()


def git(*arguments):
    """The output of a git command in the repository."""
    return subprocess.run(["git", *arguments], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout


def error_summary(errors, missing_extra=0):
    """Mean and median of the errors given, the capped mean and the shares within 2% and 5%.

    errors: % of the true y range, NaN where the method gave no value; missing_extra: true
    values that no row stands for (missing for every method).
    """
    errors = np.asarray(errors, dtype=float)
    present = errors[~np.isnan(errors)]
    capped = np.concatenate([np.minimum(np.nan_to_num(errors, nan=ERROR_CAP_PCT), ERROR_CAP_PCT),
                             np.full(missing_extra, ERROR_CAP_PCT)])
    summary = {"values": int(capped.size), "missing": int(np.isnan(errors).sum()) + missing_extra,
               "mean": float(present.mean()) if present.size else math.nan,
               "median": float(np.median(present)) if present.size else math.nan,
               "capped_mean": float(capped.mean()) if capped.size else math.nan}
    for tolerance in TOLERANCES:
        summary[f"within_{tolerance:g}"] = float(np.mean(capped <= tolerance)) if capped.size else math.nan
    return summary


def parse_flag_table(markdown):
    """{chart type: (charts, rows, TP, FP, FN, TN)} from the table of a held-out flag report."""
    counts = {}
    for line in markdown.splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if cells and cells[0] in KINDS:
            counts[cells[0]] = tuple(int(cell) for cell in cells[1:7])
    return counts


def confusion(flags, wrong):
    """(TP, FP, FN, TN) of flags against wrong labels."""
    flags, wrong = np.asarray(flags, dtype=bool), np.asarray(wrong, dtype=bool)
    return (int(np.sum(flags & wrong)), int(np.sum(flags & ~wrong)), int(np.sum(~flags & wrong)),
            int(np.sum(~flags & ~wrong)))


def rule_metrics(flags, wrong):
    """Precision, recall, F1, share flagged and the wrong rates (unflagged, all) of one rule's flags."""
    true_positives, false_positives, false_negatives, true_negatives = confusion(flags, wrong)
    flagged, wrong_count = true_positives + false_positives, true_positives + false_negatives
    unflagged = false_negatives + true_negatives
    return {"values": len(flags), "TP": true_positives, "FP": false_positives, "FN": false_negatives,
            "TN": true_negatives, "precision": true_positives / flagged if flagged else math.nan,
            "recall": true_positives / wrong_count if wrong_count else math.nan,
            "f1": 2 * true_positives / (flagged + wrong_count) if flagged + wrong_count else math.nan,
            "share_flagged": flagged / len(flags) if len(flags) else math.nan,
            "wrong_unflagged": false_negatives / unflagged if unflagged else math.nan,
            "wrong_all": wrong_count / len(flags) if len(flags) else math.nan}


def percent(value, digits=1):
    """'12.3%' or '-'."""
    return "-" if value is None or math.isnan(value) else f"{100.0 * value:.{digits}f}%"


def ratio(value):
    """'0.123' or '-'."""
    return "-" if value is None or math.isnan(value) else f"{value:.3f}"


def headline(metrics):
    """'checking X% of the values catches Y% of the wrong ones' for one rule."""
    return (f"checking {percent(metrics['share_flagged'])} of the values catches {percent(metrics['recall'])} "
            "of the wrong ones")


def verify_charts(charts, split):
    """Require every chart of the split exactly once."""
    size = FRESH_SIZE if split == "fresh" else SPLIT_SIZES[split]
    expected = {chart_id_for(split, index) for index in range(size)}
    actual = [chart["chart_id"] for chart in charts]
    if set(actual) != expected or len(actual) != len(expected):
        sys.exit(f"Expected the {len(expected)} {split} charts once each; got {len(actual)} entries.")


def split_records(split, rows, out_dir, name):
    """Write the per-value records of the checked rows and read them back with each chart's true y range."""
    from scripts.crosscheck import write_values

    path = out_dir / f"{name}.csv"
    write_values(path, rows, TAU_PCT)
    records = pd.read_csv(path)
    index = pd.read_csv(INDEX_PATH)
    y_ranges = dict(zip(index["chart_id"], index["y_max"] - index["y_min"]))
    return records.assign(true_y_range=records["chart_id"].map(y_ranges))


def rule_flags(records, features, final_name):
    """({rule: flags}, {learned rule: scores}, {rule: hard-reason flags}, {learned rule: threshold}) on the records.

    The thresholds are the ones chosen on val, as models/flag_classifier/flag_classifier.json keeps them.
    """
    saved = json.loads((MODELS_DIR / "flag_classifier.json").read_text(encoding="utf-8"))
    thresholds = saved["thresholds"]
    model_scores = {kind: FlagClassifier.load(MODELS_DIR / kind).scores(features) for kind in set(RULE_MODELS.values())}
    scores = {rule: model_scores[kind] for rule, kind in RULE_MODELS.items()}
    hard = {rule: record_reason_flags(records, RULE_REASONS[rule]) for rule in RULES}
    flags = {rule: record_rule_flags(records, rule, scores.get(rule), thresholds.get(rule)) for rule in RULES}
    if final_name not in flags:
        sys.exit(f"Unknown final rule {final_name!r}")
    return flags, scores, hard, thresholds


def value_errors(records, final_flags, uncovered, cv_errors):
    """({chart type: {method: error_summary}}, {method: every error}) of DePlot, the CV path and the fused table.

    DePlot and the fused table are scored through the per-value records, each true value
    once (scored_once), the true values no row stands for (uncovered) counted as missing.
    The CV path is scored against the truth on its own (cv_errors: {chart type: its error
    per true value, NaN where it gave none}, from check_split).
    """
    scored = scored_once(records["deplot_value"], records["true_value"], records["wrong"])
    truth = records["true_value"].to_numpy(dtype=float)
    y_range = records["true_y_range"].to_numpy(dtype=float)
    deplot, cv = records["deplot_value"].to_numpy(dtype=float), records["cv_value"].to_numpy(dtype=float)
    reported = {"DePlot": deplot, "fused": fused_values(deplot, cv, final_flags)}
    summaries, errors = {}, {}
    for kind in KINDS:
        chosen = scored & ((records["true_chart_type"] == kind).to_numpy() if kind != "All" else True)
        row_errors = {method: 100.0 * np.abs(values[chosen] - truth[chosen]) / y_range[chosen]
                      for method, values in reported.items()}
        summaries[kind] = {"DePlot": error_summary(row_errors["DePlot"], uncovered[kind]),
                           "CV path": error_summary(cv_errors[kind]),
                           "fused": error_summary(row_errors["fused"], uncovered[kind])}
        if kind == "All":
            errors = {method: np.concatenate([row_errors[method], np.full(uncovered[kind], np.nan)])
                      for method in reported}
            errors = {"DePlot": errors["DePlot"], "CV path": np.asarray(cv_errors[kind], dtype=float),
                      "fused": errors["fused"]}
    return summaries, errors


def timings(split):
    """(DePlot seconds per chart, CV seconds per chart) as the saved outputs recorded them."""
    def seconds(path):
        with open(path, encoding="utf-8") as lines:
            return np.array([float(json.loads(line)["seconds"]) for line in lines if line.strip()])

    return seconds(RAW_DIR / f"deplot_{split}.jsonl"), seconds(CV_DIR / f"{split}_readings.jsonl")


def style_axes(axes):
    """Recessive grid and spines."""
    axes.grid(color=GRID, linewidth=0.6)
    axes.set_axisbelow(True)
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axes.spines[side].set_color("#999999")
    axes.tick_params(colors=MUTED, labelsize=8)


def plot_confusion(metrics, rule, split, path):
    """The final rule's confusion matrix: counts and shares of all values, darker for more."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    cells = np.array([[metrics["TP"], metrics["FN"]], [metrics["FP"], metrics["TN"]]])
    colormap = LinearSegmentedColormap.from_list("blues", BLUES)
    figure, axes = plt.subplots(figsize=(5.2, 4.2), dpi=130)
    shades = np.log10(cells + 1)
    axes.imshow(shades, cmap=colormap, vmin=shades.min(), vmax=shades.max())
    names = [["wrong, flagged (TP)", "wrong, not flagged (FN)"], ["right, flagged (FP)", "right, not flagged (TN)"]]
    for row in range(2):
        for column in range(2):
            dark = shades[row, column] > shades.min() + 0.6 * (shades.max() - shades.min())
            axes.text(column, row, f"{cells[row, column]}\n{percent(cells[row, column] / cells.sum())}\n"
                      f"{names[row][column]}", ha="center", va="center", fontsize=9,
                      color="white" if dark else TEXT)
    axes.set_xticks([0, 1], ["flagged", "not flagged"])
    axes.set_yticks([0, 1], ["DePlot wrong", "DePlot right"])
    axes.tick_params(length=0, colors=TEXT, labelsize=9)
    for spine in axes.spines.values():
        spine.set_visible(False)
    axes.set_title(f"{split.capitalize()} split: the final rule ({rule})", fontsize=10, color=TEXT)
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def plot_precision_recall(curves, wrong, thresholds, split, path):
    """Precision and recall against the threshold, one panel per learned rule, its val threshold marked.

    curves: {rule: (scores, hard)}; a value is flagged when its score reaches the threshold
    or hard marks it (the rule's hard reasons).
    """
    import matplotlib.pyplot as plt

    figure, panels = plt.subplots(1, len(curves), figsize=(9.5, 3.8), dpi=130, sharey=True)
    for axes, (rule, (rule_scores, hard)) in zip(panels, curves.items()):
        levels = np.unique(np.append(rule_scores, 1.0))
        precision = [rule_metrics((rule_scores >= level) | hard, wrong)["precision"] for level in levels]
        recall = [rule_metrics((rule_scores >= level) | hard, wrong)["recall"] for level in levels]
        axes.step(levels, precision, where="post", color=SERIES_COLORS["DePlot"], linewidth=2, label="precision")
        axes.step(levels, recall, where="post", color=SERIES_COLORS["CV path"], linewidth=2, label="recall")
        chosen = thresholds[rule]
        axes.axvline(chosen, color=MUTED, linewidth=1, linestyle=(0, (3, 3)))
        axes.text(chosen, 1.02, f"threshold {chosen:.3f} (chosen on val)", ha="right", va="bottom",
                  fontsize=8, color=MUTED)
        axes.set_title(rule, fontsize=10, color=TEXT, loc="left")
        axes.set_xlabel("score threshold", fontsize=9, color=MUTED)
        axes.set_xlim(0, 1)
        axes.set_ylim(0, 1.1)
        style_axes(axes)
    panels[0].set_ylabel(f"precision, recall ({split} split)", fontsize=9, color=MUTED)
    handles, labels = panels[0].get_legend_handles_labels()
    figure.legend(handles, labels, frameon=False, fontsize=9, loc="upper center", ncol=2)
    figure.tight_layout(rect=(0, 0, 1, 0.93))
    figure.savefig(path)
    plt.close(figure)


def plot_value_errors(errors, split, path):
    """Cumulative share of true values within each error, per method; missing values sit at the cap."""
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(figsize=(7.5, 4.2), dpi=130)
    for method, method_errors in errors.items():
        capped = np.sort(np.minimum(np.nan_to_num(method_errors, nan=ERROR_CAP_PCT), ERROR_CAP_PCT))
        shares = np.arange(1, capped.size + 1) / capped.size
        within = float(np.mean(capped <= 2.0))
        axes.step(np.maximum(capped, 0.01), shares, where="post", color=SERIES_COLORS[method], linewidth=2,
                  label=f"{method}: {percent(within)} within 2%")
    for tolerance in TOLERANCES:
        axes.axvline(tolerance, color=MUTED, linewidth=1, linestyle=(0, (3, 3)))
        axes.text(tolerance * 1.06, 0.03, f"{tolerance:g}%", fontsize=8, color=MUTED)
    axes.set_xscale("log")
    axes.set_xlim(0.01, ERROR_CAP_PCT * 1.05)
    axes.set_ylim(0, 1.02)
    axes.set_xlabel("error, % of the true y range (log scale; exact values at 0.01%, missing ones at 100%)",
                    fontsize=9, color=MUTED)
    axes.set_ylabel("share of the true values", fontsize=9, color=MUTED)
    axes.set_title(f"{split.capitalize()} split: how close each table gets to the true values", fontsize=10,
                   color=TEXT, loc="left")
    style_axes(axes)
    axes.legend(frameon=False, fontsize=8, loc="upper left")
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def error_table(summaries):
    """Markdown rows of the value errors by chart type and method."""
    lines = ["| chart type | table | true values | missing | mean | median | capped mean | within 2% | within 5% |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for kind, methods in summaries.items():
        for method, summary in methods.items():
            lines.append(f"| {kind} | {method} | {summary['values']} | {summary['missing']} | "
                         f"{summary['mean']:.2f}% | {summary['median']:.2f}% | {summary['capped_mean']:.2f}% | "
                         f"{percent(summary['within_2'])} | {percent(summary['within_5'])} |")
    return lines


def rule_table(metrics, final_rule, thresholds):
    """Markdown rows of every rule's flags."""
    lines = ["| rule | threshold | flagged | TP | FP | FN | TN | precision | recall | F1 | share flagged "
             "| wrong among unflagged | wrong overall |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for rule, row in metrics.items():
        mark = " **(final)**" if rule == final_rule else ""
        threshold = f"{thresholds[rule]:.3f}" if rule in thresholds else "-"
        lines.append(f"| {rule}{mark} | {threshold} | {row['TP'] + row['FP']} | {row['TP']} | {row['FP']} | "
                     f"{row['FN']} | {row['TN']} | {ratio(row['precision'])} | {ratio(row['recall'])} | "
                     f"{ratio(row['f1'])} | {percent(row['share_flagged'])} | {percent(row['wrong_unflagged'])} | "
                     f"{percent(row['wrong_all'])} |")
    return lines


def test_rerun(tokenizer, out_dir):
    """Score the frozen tau rule on the original test split again; write test_rerun.md; return the verdict."""
    from scripts.crosscheck import check_split, write_values
    from scripts.evaluate_test_flags import render_report

    rows, charts = check_split("test", tokenizer)
    verify_charts(charts, "test")
    frozen = [{**row, "value": without_reasons([row["value"]], ("duplicate_label_mismatch",))[0]} for row in rows]
    write_values(out_dir / "test_rerun_values.csv", frozen, TAU_PCT)
    table = render_report(frozen, charts).split("\n", 1)[1]
    table = table.replace("(test_values.csv)", "(test_rerun_values.csv)").replace(
        "(test_cases/README.md)", "(../crosscheck/test_cases/README.md)")
    now = parse_flag_table(table)
    before = parse_flag_table(TEAMMATE_TEST_REPORT.read_text(encoding="utf-8"))
    names = ("charts", "rows", "TP", "FP", "FN", "TN")
    differences = [f"{kind} {name}: {before[kind][position]} then, {now[kind][position]} now"
                   for kind in KINDS for position, name in enumerate(names)
                   if before.get(kind) and before[kind][position] != now[kind][position]]
    verdict = "reproduced exactly" if not differences else "not reproduced exactly"
    lines = [
        "# The frozen tau rule on the original test split, again",
        "",
        "The first held-out evaluation (`results/crosscheck/test_flags.md`, by `scripts/evaluate_test_flags.py`) "
        "scored the tau rule (reasons a-e, tau = 2%) on the test split. Here the same rule (the reason "
        "`duplicate_label_mismatch`, added after it, taken out) scores the test split again with the code of "
        "this evaluation, from the saved DePlot outputs and new CV readings. Its table comes from the same "
        "function. No rule was changed because of it.",
        "",
        table.strip(),
        "",
        f"## Against the first held-out evaluation: {verdict}",
        "",
    ]
    lines += ([f"- {difference}" for difference in differences] if differences
              else ["Every count of the first held-out evaluation comes out the same."])
    (out_dir / "test_rerun.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return verdict, differences, now, before


def main():
    """Evaluate the frozen rules once on fresh, re-run the tau rule on test, write the report."""
    import matplotlib

    matplotlib.use("Agg")
    from scripts.crosscheck import check_split, load_deplot_tokenizer

    arguments = parse_arguments()
    split = arguments.dry_run or "fresh"
    commit = git("rev-parse", "--short", "HEAD").strip()
    if not arguments.dry_run and git("status", "--porcelain", "--untracked-files=no").strip():
        sys.exit("Commit every change first: the final evaluation records the commit it ran at.")
    if git("diff", "--stat", arguments.readings_commit, "HEAD", "--", *CV_CODE).strip():
        sys.exit(f"The CV code changed after {arguments.readings_commit}: make the readings again.")
    out_dir = arguments.out
    out_dir.mkdir(parents=True, exist_ok=True)

    # The records of the split, as for train and val, and the rules on them.
    tokenizer = load_deplot_tokenizer()
    rows, charts = check_split(split, tokenizer)
    verify_charts(charts, split)
    records = split_records(split, rows, out_dir, f"{split}_values")
    final_rule = load_final_rule().name
    flags, scores, hard, thresholds = rule_flags(records, record_features(records), final_rule)
    wrong = records["wrong"].to_numpy(dtype=bool)
    metrics = {rule: rule_metrics(flags[rule], wrong) for rule in RULES}
    by_kind = {kind: rule_metrics(flags[final_rule][(records["true_chart_type"] == kind).to_numpy()],
                                  wrong[(records["true_chart_type"] == kind).to_numpy()]) for kind in ("bar", "line")}
    uncovered = {kind: sum(chart["uncovered"] for chart in charts if kind == "All" or chart["true_chart_type"] == kind)
                 for kind in KINDS}
    cv_errors = {kind: np.array([error for chart in charts if kind == "All" or chart["true_chart_type"] == kind
                                 for error in chart["cv_errors"]], dtype=float) for kind in KINDS}
    summaries, errors = value_errors(records, flags[final_rule], uncovered, cv_errors)
    deplot_seconds, cv_seconds = timings(split)

    plot_confusion(metrics[final_rule], final_rule, split, out_dir / "confusion_matrix.png")
    # The two classifiers in the variant of the final rule (alone, or with the hard reason).
    variant = " + duplicate" if final_rule.endswith(" + duplicate") and final_rule in RULE_MODELS else ""
    plotted = (f"logistic regression{variant}", f"decision tree{variant}")
    plot_precision_recall({rule: (scores[rule], hard[rule]) for rule in plotted}, wrong, thresholds, split,
                          out_dir / "precision_recall.png")
    plot_value_errors(errors, split, out_dir / "value_errors.png")
    rerun = None if arguments.dry_run else test_rerun(tokenizer, out_dir)

    provenance = ("was drawn with seed 2040 after the rules were chosen; nothing was scored on it before this run"
                  if split == "fresh" else "is the split the rules were chosen on (a dry run of this script)")
    lines = [
        f"# Final evaluation on the {split} split",
        "",
        f"Run once, at commit `{commit}`, by `python scripts/evaluate_final.py --readings-commit "
        f"{arguments.readings_commit}`, after every rule had been frozen: the CV path at "
        f"`{arguments.readings_commit}` (unchanged since), the tau rules on val, the classifiers fitted on train "
        "with their thresholds and the final rule chosen on val (`results/flag_classifier/README.md`). The "
        f"{split} split ({len(charts)} charts, {sum(chart['true_chart_type'] == 'bar' for chart in charts)} bar and "
        f"{sum(chart['true_chart_type'] == 'line' for chart in charts)} line) {provenance}.",
        "",
        f"**Headline ({final_rule}): {headline(metrics[final_rule])}.** Of the values it leaves unflagged, "
        f"{percent(metrics[final_rule]['wrong_unflagged'])} are wrong, against "
        f"{percent(metrics[final_rule]['wrong_all'])} of all values.",
        "",
        f"A value is **wrong** when DePlot's value misses the truth by more than {WRONG_PCT:g}% of the true y range "
        "(also when DePlot has no value for a true value, or a value with no true value). "
        f"{uncovered['All']} true values have no row at all (DePlot and the CV path both missed them); "
        "they are missing values below but not flag-rule rows.",
        "",
        "## Values: DePlot, the CV path and the fused table",
        "",
        f"The fused table takes the CV path's value where the final rule ({final_rule}) flags a value and the CV "
        "path has one, else DePlot's. DePlot's and the fused values are scored through the per-value records, "
        "each true value once (a row only the CV path found that stands for a true value DePlot reads in another "
        "row is not counted again); the CV path is scored against the truth on its own, as a chart-to-table "
        "model is in the model selection. Errors are % of the true y range; mean and median over the values a "
        f"table gives, the capped mean with errors capped at {ERROR_CAP_PCT:g}% and a missing value counted "
        "at the cap, the shares within 2% and 5% over all true values.",
        "",
        *error_table(summaries),
        "",
        "![Value errors](value_errors.png)",
        "",
        "## Flag rules",
        "",
        f"Every rule on the {len(records)} values of the {split} split (thresholds as chosen on val; "
        "\"+ duplicate\": the classifier with `duplicate_label_mismatch` as a hard reason):",
        "",
        *rule_table(metrics, final_rule, thresholds),
        "",
        f"The final rule by chart type: "
        + "; ".join(f"{kind}: P {ratio(row['precision'])}, R {ratio(row['recall'])}, F1 {ratio(row['f1'])}, "
                    f"{headline(row)}" for kind, row in by_kind.items()) + ".",
        "",
        "![Confusion matrix](confusion_matrix.png)",
        "",
        "![Precision and recall against the threshold](precision_recall.png)",
        "",
        "## Time per chart",
        "",
        f"As the runs recorded them: DePlot median {np.median(deplot_seconds):.1f} s, mean "
        f"{deplot_seconds.mean():.1f} s (2 CPU threads); CV path median {np.median(cv_seconds):.1f} s, mean "
        f"{cv_seconds.mean():.1f} s (1 thread, OCR included unless its cache already held the chart, as for "
        "the splits read before). Both at below-normal priority, next to another job.",
    ]
    if rerun is not None:
        verdict, differences, now, before = rerun
        lines += [
            "",
            "## The tau rule again on the original test split",
            "",
            f"The first held-out evaluation (tau rule, `results/crosscheck/test_flags.md`): **{verdict}** "
            f"([test_rerun.md](test_rerun.md)). Then: TP {before['All'][2]}, FP {before['All'][3]}, "
            f"FN {before['All'][4]}, TN {before['All'][5]}; now: TP {now['All'][2]}, FP {now['All'][3]}, "
            f"FN {now['All'][4]}, TN {now['All'][5]}.",
        ]
    (out_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
