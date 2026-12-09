"""Fit the learned flag rules on train, choose their thresholds on val and pick the final flag rule on val.

Reads the per-value records of scripts/crosscheck.py (results/crosscheck/train_values.csv
and val_values.csv) and, for the fused-value errors only, the true y range of every chart
(data/generated/index.csv). Six rules are compared on val (classifier.RULES):
    tau                  the reasons a-e at tau = 2% (the rule the test split was scored with)
    tau + duplicate      the same and duplicate_label_mismatch (the app's rule since A3)
    logistic regression  features of chart_digitizer/crosscheck/classifier.py, fitted on train
    decision tree        the same features, depth at most 4, fitted on train
and each classifier with duplicate_label_mismatch as a hard reason ("... + duplicate"): a
value with it is flagged whatever its score, as under the tau rule. Each learned rule's
threshold is the one with the highest val F1 (ties: the higher threshold), its hard reasons
flagged at every threshold. The final rule is the one with the highest val F1; a rule must
beat every rule before it in that order to be chosen. Writes:
    models/flag_classifier/logistic.joblib|.json, tree.joblib|.json   the fitted models
    models/flag_classifier/flag_classifier.json                       the final rule
    results/flag_classifier/README.md, val_comparison.csv, coefficients.png
Ground truth gives the labels and the scores only; the features are the allowlist
classifier.FEATURES. The fresh split is not read.

Usage (from the repository root, after scripts/crosscheck.py):
    python scripts/train_flag_classifier.py
"""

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
    FEATURES, GROUND_TRUTH_COLUMNS, RULE_MODELS, RULE_REASONS, RULES, TREE_MAX_DEPTH, choose_threshold,
    fit_classifier, fused_values, record_features, record_reason_flags, record_rule_flags)
from chart_digitizer.crosscheck.compare import TAU_PCT  # noqa: E402
from chart_digitizer.eval.flags import WRONG_PCT, scored_once  # noqa: E402

RECORDS_DIR = REPO_ROOT / "results" / "crosscheck"
MODELS_DIR = REPO_ROOT / "models" / "flag_classifier"
RESULTS_DIR = REPO_ROOT / "results" / "flag_classifier"
INDEX_PATH = REPO_ROOT / "data" / "generated" / "index.csv"
ERROR_CAP_PCT = 100.0


def load_records(split):
    """The per-value records of a split, with the chart's true y range (for scoring only)."""
    records = pd.read_csv(RECORDS_DIR / f"{split}_values.csv", keep_default_na=True)
    if not records["chart_id"].str.startswith(f"{split}_").all():
        sys.exit(f"{split}_values.csv holds charts of another split")
    index = pd.read_csv(INDEX_PATH)
    y_ranges = dict(zip(index["chart_id"], index["y_max"] - index["y_min"]))
    return records.assign(true_y_range=records["chart_id"].map(y_ranges))


def confusion(flags, wrong):
    """(TP, FP, FN, TN) of flags against wrong labels."""
    flags, wrong = np.asarray(flags, dtype=bool), np.asarray(wrong, dtype=bool)
    return (int(np.sum(flags & wrong)), int(np.sum(flags & ~wrong)), int(np.sum(~flags & wrong)),
            int(np.sum(~flags & ~wrong)))


def rule_metrics(flags, wrong):
    """Precision, recall, F1, share flagged and the wrong rates of one rule's flags."""
    true_positives, false_positives, false_negatives, true_negatives = confusion(flags, wrong)
    flagged, wrong_count = true_positives + false_positives, true_positives + false_negatives
    unflagged = false_negatives + true_negatives
    return {
        "TP": true_positives, "FP": false_positives, "FN": false_negatives, "TN": true_negatives,
        "precision": true_positives / flagged if flagged else math.nan,
        "recall": true_positives / wrong_count if wrong_count else math.nan,
        "f1": 2 * true_positives / (flagged + wrong_count) if flagged + wrong_count else 0.0,
        "share_flagged": flagged / len(flags),
        "wrong_rate_unflagged": false_negatives / unflagged if unflagged else math.nan,
        "wrong_rate_all": wrong_count / len(flags),
    }


def precision_at_recall(scores, wrong, recall):
    """The precision of a scored rule at the highest threshold that reaches the given recall."""
    scores, wrong = np.asarray(scores, dtype=float), np.asarray(wrong, dtype=bool)
    for threshold in np.unique(scores)[::-1]:
        flags = scores >= threshold
        if np.sum(flags & wrong) >= recall * np.sum(wrong) - 1e-9:
            return float(np.sum(flags & wrong) / np.sum(flags))
    return math.nan


def fused_errors(records, flags):
    """Errors (% of the true y range) of DePlot's values and of the fused values, each true value once."""
    scored = scored_once(records["deplot_value"], records["true_value"], records["wrong"])
    deplot = records["deplot_value"].to_numpy(dtype=float)
    fused = fused_values(deplot, records["cv_value"].to_numpy(dtype=float), flags)
    truth, y_range = records["true_value"].to_numpy(dtype=float), records["true_y_range"].to_numpy(dtype=float)
    summary = {}
    for name, reported in (("DePlot", deplot), ("fused", fused)):
        errors = (100.0 * np.abs(reported - truth) / y_range)[scored]
        capped = np.where(np.isnan(errors), ERROR_CAP_PCT, np.minimum(errors, ERROR_CAP_PCT))
        summary[name] = {"values": int(scored.sum()), "missing": int(np.isnan(errors).sum()),
                         "median": float(np.nanmedian(errors)), "capped_mean": float(capped.mean()),
                         "within_2": float(np.mean(capped <= 2.0)), "within_5": float(np.mean(capped <= 5.0))}
    return summary


def percent(value):
    """'12.3%' or '-'."""
    return "-" if value is None or (isinstance(value, float) and math.isnan(value)) else f"{100.0 * value:.1f}%"


def ratio(value):
    """'0.123' or '-'."""
    return "-" if isinstance(value, float) and math.isnan(value) else f"{value:.3f}"


def plot_coefficients(coefficients, path):
    """Horizontal bars of the standardized logistic-regression coefficients, largest effect on top."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = sorted(coefficients, key=lambda name: abs(coefficients[name]))
    values = [coefficients[name] for name in names]
    figure, axes = plt.subplots(figsize=(7.5, 4.8), dpi=120)
    axes.barh(names, values, color=["#c0504d" if value > 0 else "#4f81bd" for value in values], height=0.6)
    axes.axvline(0.0, color="#444444", linewidth=0.8)
    for index, value in enumerate(values):
        axes.text(value + (0.03 if value >= 0 else -0.03), index, f"{value:+.2f}", va="center",
                  ha="left" if value >= 0 else "right", fontsize=8, color="#222222")
    axes.set_xlabel("coefficient on the standardized feature (red: more likely wrong, blue: less)")
    axes.set_title("Logistic regression flag classifier: what makes a value suspect", fontsize=11)
    axes.grid(axis="x", color="#dddddd", linewidth=0.6)
    axes.set_axisbelow(True)
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    span = max(abs(value) for value in values) * 1.25
    axes.set_xlim(-span, span)
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def git_commit():
    """The commit the models are fitted at (with '+changes' when the work tree differs), or 'unknown'."""
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, capture_output=True,
                                text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO_ROOT,
                               capture_output=True, text=True, check=True).stdout.strip()
        return commit + ("+changes" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main():
    """Fit, choose thresholds, compare on val, save the models and the report."""
    train, val = load_records("train"), load_records("val")
    train_features, val_features = record_features(train), record_features(val)
    train_wrong, val_wrong = train["wrong"].to_numpy(dtype=int), val["wrong"].to_numpy(dtype=int)

    # Models fitted on train; each learned rule's threshold chosen on val, its hard reasons
    # flagged at every threshold. The model files keep the threshold of the model alone.
    models = {kind: fit_classifier(kind, train_features, train_wrong) for kind in ("logistic", "tree")}
    hard = {rule: record_reason_flags(val, RULE_REASONS[rule]) for rule in RULES}
    scores = {rule: models[kind].scores(val_features) for rule, kind in RULE_MODELS.items()}
    thresholds = {rule: choose_threshold(scores[rule], val_wrong, always=hard[rule]) for rule in RULE_MODELS}
    models["logistic"].threshold = thresholds["logistic regression"]
    models["tree"].threshold = thresholds["decision tree"]

    # Every rule on val.
    flags = {rule: record_rule_flags(val, rule, scores.get(rule), thresholds.get(rule)) for rule in RULES}
    metrics = {rule: rule_metrics(flags[rule], val_wrong) for rule in RULES}
    tau_recall = metrics["tau"]["recall"]
    for rule in RULES:
        metrics[rule]["precision_at_tau_recall"] = (
            precision_at_recall(np.where(hard[rule], np.inf, scores[rule]), val_wrong, tau_recall)
            if rule in scores else metrics[rule]["precision"] if rule == "tau" else math.nan)
        metrics[rule]["threshold"] = thresholds.get(rule, math.nan)
        metrics[rule]["fused"] = fused_errors(val, flags[rule])

    # The final rule: the highest val F1; a later rule in RULES must beat the earlier ones.
    final_rule = RULES[0]
    for rule in RULES[1:]:
        if metrics[rule]["f1"] > metrics[final_rule]["f1"]:
            final_rule = rule
    print("val F1: " + ", ".join(f"{rule} {metrics[rule]['f1']:.3f}" for rule in RULES) + f"; final rule: {final_rule}")

    # Models, the final rule and the report.
    commit = git_commit()
    for kind, model in models.items():
        model.save(MODELS_DIR / kind)
    final = {"final_rule": final_rule, "tau_pct": TAU_PCT, "wrong_pct": WRONG_PCT,
             "model": RULE_MODELS.get(final_rule), "threshold": thresholds.get(final_rule),
             "hard_reasons": list(RULE_REASONS[final_rule]), "thresholds": thresholds,
             "chosen_on": "val", "fitted_on": "train", "fitted_at_commit": commit,
             "features": [name for name, _, _ in FEATURES], "forbidden_columns": list(GROUND_TRUTH_COLUMNS),
             "val": {rule: {key: value for key, value in metrics[rule].items() if key != "fused"} for rule in RULES}}
    (MODELS_DIR / "flag_classifier.json").write_text(json.dumps(final, indent=2, default=float) + "\n",
                                                      encoding="utf-8")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"rule": rule, **{key: value for key, value in metrics[rule].items() if key != "fused"}}
                  for rule in RULES]).to_csv(RESULTS_DIR / "val_comparison.csv", index=False)
    coefficients = models["logistic"].describe()["coefficients"]
    plot_coefficients(coefficients, RESULTS_DIR / "coefficients.png")
    write_report(train, val, metrics, final_rule, models, coefficients, commit)
    print(f"wrote {MODELS_DIR} and {RESULTS_DIR}")


def write_report(train, val, metrics, final_rule, models, coefficients, commit):
    """results/flag_classifier/README.md: features, the val comparison, the decision and the fused values."""
    lines = [
        "# Learned flag rule: logistic regression and a decision tree against the tau rule",
        "",
        f"Generated by `python scripts/train_flag_classifier.py` (models fitted at commit `{commit}`). "
        f"Fitted on the train records ({len(train)} values of {train['chart_id'].nunique()} charts, "
        f"{int(train['wrong'].sum())} wrong); thresholds and the final rule chosen on the val records "
        f"({len(val)} values of {val['chart_id'].nunique()} charts, {int(val['wrong'].sum())} wrong). "
        "The fresh split is not read here.",
        "",
        f"Label: **wrong** when DePlot's value misses the truth by more than {WRONG_PCT:g}% of the true y range "
        "(also when it has no true value, or when it is a true value DePlot missed and only the CV path has).",
        "",
        "## Features (the allowlist)",
        "",
        "| feature | record column | meaning |",
        "|---|---|---|",
        *[f"| `{name}` | `{column}` | {meaning} |" for name, column, meaning in FEATURES],
        "",
        "Never features (ground truth, for labels and scoring only): "
        + ", ".join(f"`{column}`" for column in GROUND_TRUTH_COLUMNS)
        + ". `chart_digitizer/crosscheck/classifier.feature_matrix` refuses them and "
        "`tests/test_flag_classifier.py` checks it.",
        "",
        "Logistic regression: missing values imputed with the train median, standardized, "
        "`class_weight=\"balanced\"`. Decision tree: the same imputation, depth at most "
        f"{TREE_MAX_DEPTH}, `class_weight=\"balanced\"`. Each classifier is tried alone and with "
        "`duplicate_label_mismatch` as a hard reason (\"+ duplicate\": a value with it is flagged whatever its "
        "score, as under the tau rule). Each threshold has the highest val F1 (ties: the higher), the hard "
        "reasons flagged at every threshold.",
        "",
        "## The rules on val",
        "",
        "| rule | threshold | flagged | TP | FP | FN | TN | precision | recall | F1 | share flagged "
        "| wrong among unflagged | precision at the tau rule's recall |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for rule in RULES:
        row = metrics[rule]
        mark = " **(final)**" if rule == final_rule else ""
        threshold = "-" if math.isnan(row["threshold"]) else f"{row['threshold']:.3f}"
        lines.append(f"| {rule}{mark} | {threshold} | {row['TP'] + row['FP']} | {row['TP']} | {row['FP']} | "
                     f"{row['FN']} | {row['TN']} | {ratio(row['precision'])} | {ratio(row['recall'])} | "
                     f"{ratio(row['f1'])} | {percent(row['share_flagged'])} | {percent(row['wrong_rate_unflagged'])} "
                     f"| {ratio(row['precision_at_tau_recall'])} |")
    lines += [
        "",
        f"All val values: {percent(metrics['tau']['wrong_rate_all'])} wrong. The precision at the tau rule's recall "
        f"({ratio(metrics['tau']['recall'])}) is that of the highest threshold that catches at least as many wrong "
        "values as the tau rule (a reason rule has no threshold to move: -).",
        "",
        f"**Final rule: {final_rule}** (the highest val F1; a rule had to beat every rule above it).",
        "",
        "## Fused values on val",
        "",
        "The value to report: the CV path's where the rule flags a value and the CV path has one, else DePlot's. "
        "Errors are % of the true y range over the val true values, each once (a row only the CV path found "
        "that stands for a true value DePlot reads in another row is not counted again); a missing one counts "
        f"as {ERROR_CAP_PCT:g}% in the capped mean.",
        "",
        "| rule | values | DePlot missing | DePlot median | DePlot capped mean | DePlot within 2% | fused missing "
        "| fused median | fused capped mean | fused within 2% |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for rule in RULES:
        deplot, fused = metrics[rule]["fused"]["DePlot"], metrics[rule]["fused"]["fused"]
        lines.append(f"| {rule} | {deplot['values']} | {deplot['missing']} | {deplot['median']:.2f}% | "
                     f"{deplot['capped_mean']:.2f}% | {percent(deplot['within_2'])} | {fused['missing']} | "
                     f"{fused['median']:.2f}% | {fused['capped_mean']:.2f}% | {percent(fused['within_2'])} |")
    lines += [
        "",
        "## What the models learned",
        "",
        "![Logistic regression coefficients](coefficients.png)",
        "",
        "Logistic regression coefficients (standardized features; positive: more likely wrong):",
        "",
        "| feature | coefficient |",
        "|---|---|",
        *[f"| `{name}` | {value:+.3f} |"
          for name, value in sorted(coefficients.items(), key=lambda item: -abs(item[1]))],
        "",
        "Decision tree (depth "
        f"{models['tree'].pipeline.named_steps['model'].get_depth()}), rules with the class weights of "
        "each leaf:",
        "",
        "```text",
        models["tree"].describe()["rules"].rstrip(),
        "```",
        "",
        "The models are saved in `models/flag_classifier/` (`logistic.joblib`, `tree.joblib`, each with a JSON "
        "description: features, imputed medians, coefficients or rules, the threshold of the model alone); "
        "`flag_classifier.json` names the final rule and keeps every learned rule's threshold and the val "
        "numbers above.",
    ]
    (RESULTS_DIR / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
