"""Build the comparison kits in comparisons/ from the fresh split: chart list, images, empty template.

Two kits, for the final comparison of the app with other ways to get a chart's table:
    comparisons/webplotdigitizer/   5 charts (2 bar, 3 line) to digitize by hand
    comparisons/general_ai/         20 charts (10 bar, 10 line) to give a general-purpose AI
The charts are the first bar and line charts of the fresh split in id order (the fresh
split is random, so these are a random sample), and the charts done by hand are among
those given to the AI, so that the three ways can be compared on the same charts. Each kit
gets charts.csv (chart_id, chart_type, image), the images and template.csv (the columns
only). The kits hold no ground truth: the scoring scripts read it from data/generated.
Running this again rewrites the same files.

Usage (from the repository root, after python scripts/generate_charts.py --splits fresh):
    python scripts/make_comparison_kits.py
"""

import csv
import shutil
import sys
from pathlib import Path

# Make the repository root importable when this file is run as a script.
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from chart_digitizer.eval.comparison import TEMPLATE_COLUMNS  # noqa: E402
from chart_digitizer.synth.dataset import read_index  # noqa: E402

DATA_DIR = REPO_ROOT / "data" / "generated"
KITS_DIR = REPO_ROOT / "comparisons"
KIT_SIZES = {"webplotdigitizer": {"bar": 2, "line": 3}, "general_ai": {"bar": 10, "line": 10}}


def kit_charts(index_rows, sizes):
    """The index rows of a kit: the first sizes[type] fresh charts of each type, in id order."""
    fresh = sorted((row for row in index_rows if row["split"] == "fresh"), key=lambda row: row["chart_id"])
    chosen = []
    for chart_type, count in sizes.items():
        of_type = [row for row in fresh if row["chart_type"] == chart_type]
        if len(of_type) < count:
            sys.exit(f"only {len(of_type)} fresh {chart_type} charts; run scripts/generate_charts.py --splits fresh")
        chosen += of_type[:count]
    return sorted(chosen, key=lambda row: row["chart_id"])


def write_kit(kit, rows):
    """charts.csv, the images and the empty template of one kit."""
    kit_dir = KITS_DIR / kit
    (kit_dir / "images").mkdir(parents=True, exist_ok=True)
    with open(kit_dir / "charts.csv", "w", encoding="utf-8", newline="") as charts_file:
        writer = csv.writer(charts_file)
        writer.writerow(["chart_id", "chart_type", "image"])
        for row in rows:
            image = f"images/{row['chart_id']}.png"
            shutil.copyfile(DATA_DIR / row["image_file"], kit_dir / image)
            writer.writerow([row["chart_id"], row["chart_type"], image])
    with open(kit_dir / "template.csv", "w", encoding="utf-8", newline="") as template:
        csv.writer(template).writerow(TEMPLATE_COLUMNS)


def main():
    """Write both kits."""
    index_rows = read_index(DATA_DIR / "index.csv")
    for kit, sizes in KIT_SIZES.items():
        rows = kit_charts(index_rows, sizes)
        write_kit(kit, rows)
        print(f"{kit}: {len(rows)} charts -> {KITS_DIR / kit}")


if __name__ == "__main__":
    main()
