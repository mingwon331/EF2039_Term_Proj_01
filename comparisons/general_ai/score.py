"""Score the filled general-AI template against the ground truth of its fresh charts.

Reads comparisons/general_ai/template.csv (the AI answers to PROMPT.md, see README.md) and the
ground truth from data/generated/fresh (generate it first: python scripts/generate_charts.py
--splits fresh); the kit itself holds none. Prints the errors by chart type as a Markdown
table (same metrics as the model selection) and, with --out, writes the table to a file.

Usage (from the repository root):
    python comparisons/general_ai/score.py [--template FILE] [--out FILE]
"""

import argparse
import csv
import sys
from pathlib import Path

# Make the repository root importable when this file is run as a script.
KIT_DIR = Path(__file__).resolve().parent
REPO_ROOT = KIT_DIR.parents[1]
sys.path.insert(0, str(REPO_ROOT))

from chart_digitizer.eval.comparison import markdown_table, score_template  # noqa: E402

METHOD = "General-purpose AI (PROMPT.md)"


def main():
    """Score the template and print (and optionally save) the table."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--template", type=Path, default=KIT_DIR / "template.csv")
    parser.add_argument("--out", type=Path, default=None, help="also write the Markdown table here")
    arguments = parser.parse_args()

    with open(KIT_DIR / "charts.csv", encoding="utf-8", newline="") as charts_file:
        chart_ids = [row["chart_id"] for row in csv.DictReader(charts_file)]
    try:
        summary = score_template(arguments.template, chart_ids, REPO_ROOT / "data" / "generated", METHOD)
    except ValueError as error:
        sys.exit(str(error))
    table = f"{METHOD}, {len(chart_ids)} fresh charts:\n\n{markdown_table(summary)}\n"
    print(table)
    if arguments.out:
        arguments.out.write_text(table, encoding="utf-8")


if __name__ == "__main__":
    main()
