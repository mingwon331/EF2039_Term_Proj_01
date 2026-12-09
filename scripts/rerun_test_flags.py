"""The frozen tau rule on the original test split again: my teammate's code here, and the current code.

The first held-out evaluation (results/crosscheck/test_flags.md and test_values.csv) scored
the tau rule (the reasons a-e at 2%) on the test split. It was made on Linux with other
package versions (Python 3.12, EasyOCR from PyPI) and charts drawn there. Two runs in this
pinned environment, from this machine's test charts and saved DePlot outputs, answer two
questions; no rule is changed because of either.

1. Do those numbers reproduce here? My teammate's code (the commit of that evaluation)
   runs in a separate worktree; its report is compared with the published one count by
   count, and its per-value records column by column.
2. What does the same rule give with the current code? The code around the rule changed
   since (CODE_CHANGES), so this is a new result, not a reproduction.

Make the first run in a worktree of that commit, with the charts and saved outputs copied
(not linked, so that nothing in this checkout is overwritten). From the repository root:
    git worktree add --detach <dir> 3607215
    copy data/generated/index.csv, data/generated/test/, outputs/raw/deplot_test.jsonl and
    outputs/cv/ocr_cache_test.json to the same places under <dir>
    (in <dir>) python scripts/run_cv.py --split test --threads 1
    (in <dir>) python scripts/evaluate_test_flags.py
Then here, with outputs/cv/test_readings.jsonl made by the current CV code:
    python scripts/rerun_test_flags.py --teammate-run <dir>
It writes results/final_eval/test_rerun.md and test_rerun_values.csv (the per-value records
of the current code).
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Make the repository root importable when this file is run as a script.
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from chart_digitizer.crosscheck.compare import TAU_PCT  # noqa: E402

OUT_DIR = REPO_ROOT / "results" / "final_eval"
PUBLISHED_DIR = REPO_ROOT / "results" / "crosscheck"
TEAMMATE_COMMIT = "3607215"
KEY_COLUMNS = ["chart_id", "series", "x_label"]
COUNT_NAMES = ("charts", "rows", "TP", "FP", "FN", "TN")
KINDS = ("All", "bar", "line")
# What changed around the frozen rule since my teammate's evaluation (Day 3, PR A).
CODE_CHANGES = (
    "numeric x labels pair only with the same number (2001 never with 2004), in the cross-check and in the "
    "scoring against the truth",
    "a DePlot output counts as cut at its token limit by one rule everywhere (its tokens counted again)",
    "the CV path reads a y tick label again when keeping it would change the axis scale by a factor of 10",
    "large images are scaled down before both paths; 16-bit, one-channel and float images load correctly",
)


def parse_arguments():
    """--teammate-run: the worktree where my teammate's code ran; --out: where to write."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--teammate-run", type=Path, required=True,
                        help="the worktree of commit 3607215 where run_cv.py and evaluate_test_flags.py ran on test")
    parser.add_argument("--out", type=Path, default=OUT_DIR, help="output folder (default results/final_eval)")
    return parser.parse_args()


def git(*arguments, cwd=REPO_ROOT):
    """The output of a git command."""
    return subprocess.run(["git", *arguments], cwd=cwd, capture_output=True, text=True, check=True).stdout


def compare_records(before, after):
    """[(column, rows that differ, largest difference or None)] of two runs' per-value records.

    The rows must be the same values in the same order (chart, series, x label); otherwise
    the answer is [("rows", rows before, rows after)].
    """
    if len(before) != len(after) or not np.array_equal(before[KEY_COLUMNS].astype(str).to_numpy(),
                                                       after[KEY_COLUMNS].astype(str).to_numpy()):
        return [("rows", len(before), len(after))]
    differences = []
    for column in before.columns:
        first, second = before[column], after[column]
        if pd.api.types.is_numeric_dtype(first) and pd.api.types.is_numeric_dtype(second):
            first, second = first.to_numpy(dtype=float), second.to_numpy(dtype=float)
            differ = ~np.isclose(first, second, rtol=0.0, atol=1e-9, equal_nan=True)
            if differ.any():
                gaps = np.abs(first[differ] - second[differ])
                largest = round(float(np.nanmax(gaps)), 6) if not np.isnan(gaps).all() else None
                differences.append((column, int(differ.sum()), largest))
        else:
            differ = first.fillna("").astype(str).to_numpy() != second.fillna("").astype(str).to_numpy()
            if differ.any():
                differences.append((column, int(differ.sum()), None))
    return differences


def count_rows(label, counts):
    """Markdown rows of one run's counts by chart type."""
    return [f"| {kind} | {label} | " + " | ".join(str(value) for value in counts[kind]) + " |"
            for kind in KINDS if kind in counts]


def count_differences(before, after):
    """'kind name: before -> after' for every count that differs."""
    return [f"{kind} {name}: {before[kind][position]} -> {after[kind][position]}"
            for kind in KINDS for position, name in enumerate(COUNT_NAMES)
            if kind in before and kind in after and before[kind][position] != after[kind][position]]


def describe_records(differences, rows):
    """A sentence on how two runs' per-value records differ."""
    if not differences:
        return "The per-value records are the same in every column."
    if differences[0][0] == "rows":
        return f"The per-value records hold other rows ({differences[0][1]} published, {differences[0][2]} here)."
    parts = [f"`{column}` ({count} of {rows} rows" + (f", up to {largest:g} apart)" if largest is not None else ")")
             for column, count, largest in differences]
    return "The per-value records are the same in every column except " + ", ".join(parts) + "."


def main():
    """Compare my teammate's run here with the published one, score the current code, write test_rerun.md."""
    from scripts.crosscheck import check_split, load_deplot_tokenizer, write_values
    from scripts.evaluate_final import parse_flag_table, verify_charts
    from scripts.evaluate_test_flags import frozen_rows, render_report

    arguments = parse_arguments()
    teammate = arguments.teammate_run.resolve()
    teammate_commit = git("rev-parse", "HEAD", cwd=teammate).strip()
    if not teammate_commit.startswith(TEAMMATE_COMMIT):
        sys.exit(f"{teammate} is at {teammate_commit[:7]}, not at my teammate's commit {TEAMMATE_COMMIT}.")
    commit = git("rev-parse", "--short", "HEAD").strip()

    # 1. My teammate's code here against the published run.
    published_report = (PUBLISHED_DIR / "test_flags.md").read_text(encoding="utf-8")
    teammate_report = (teammate / "results" / "crosscheck" / "test_flags.md").read_text(encoding="utf-8")
    published, here = parse_flag_table(published_report), parse_flag_table(teammate_report)
    published_records = pd.read_csv(PUBLISHED_DIR / "test_values.csv")
    record_differences = compare_records(published_records,
                                         pd.read_csv(teammate / "results" / "crosscheck" / "test_values.csv"))
    differences = count_differences(published, here)
    verdict = "reproduced exactly" if not differences else "not reproduced exactly"

    # 2. The same rule with the current code (the reasons added since taken out).
    rows, charts = check_split("test", load_deplot_tokenizer())
    verify_charts(charts, "test")
    rows = frozen_rows(rows)
    out = arguments.out
    out.mkdir(parents=True, exist_ok=True)
    write_values(out / "test_rerun_values.csv", rows, TAU_PCT)
    cases_link = Path(os.path.relpath(PUBLISHED_DIR / "test_cases" / "README.md", out)).as_posix()
    table = render_report(rows, charts, cases_link).split("\n", 1)[1]
    table = table.replace("(test_values.csv)", "(test_rerun_values.csv)")
    current = parse_flag_table(table)

    lines = [
        "# The frozen tau rule on the original test split, again",
        "",
        "The first held-out evaluation ([test_flags.md](../crosscheck/test_flags.md), by my teammate, made on "
        "Linux with Python 3.12 and EasyOCR from PyPI) scored the tau rule (the reasons a-e at 2%) on the test "
        "split. Here the rule runs twice more in this repository's pinned environment (Windows 11, Python "
        "3.10.22, EasyOCR 1.7.2 from its GitHub tag), from this machine's test charts and saved DePlot outputs, "
        f"by `python scripts/rerun_test_flags.py` at commit `{commit}`. No rule was changed because of either "
        "run.",
        "",
        f"## 1. My teammate's code here: {verdict}",
        "",
        f"Their code (commit `{TEAMMATE_COMMIT}`) ran in a separate worktree: `scripts/run_cv.py --split test` "
        "(the OCR read from this machine's cache) and `scripts/evaluate_test_flags.py`.",
        "",
        "| chart type | run | charts | rows | TP | FP | FN | TN |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *count_rows("published (Linux)", published),
        *count_rows("my teammate's code here", here),
        "",
        ("Every count is the same"
         + (", and the report is the same byte for byte." if teammate_report == published_report else ".")
         if not differences else "Counts that differ: " + "; ".join(differences) + "."),
        describe_records(record_differences, len(published_records)),
    ]
    if any(column == "min_ocr_confidence" for column, _, _ in record_differences):
        lines += ["The lowest OCR confidence of a chart's ticks is not part of the tau rule; it is one of the "
                  "learned flag rule's features."]
    lines += [
        "",
        "## 2. The current code: a new result, not a reproduction",
        "",
        "The same rule (the reason `duplicate_label_mismatch`, added later, taken out) with the code of this "
        "commit, on the same charts and DePlot outputs and on test CV readings made with the current CV code. "
        "The code around the rule changed since the first held-out evaluation:",
        "",
        *[f"- {change}" for change in CODE_CHANGES],
        "",
        table.strip(),
        "",
        "Against the published counts: " + ("; ".join(count_differences(published, current)) or "the same") + ".",
    ]
    (out / "test_rerun.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{verdict}; wrote {out / 'test_rerun.md'}")


if __name__ == "__main__":
    main()
