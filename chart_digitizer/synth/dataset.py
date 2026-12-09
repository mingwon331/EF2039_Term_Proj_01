"""Generate the synthetic chart dataset: split plan, per-chart seeding and index files.

Every chart gets its own random generator derived from (seed, split, index). A chart can
therefore be regenerated on its own and comes out identical, which is how the OneChart
Colab notebook rebuilds only the validation split.

Layout of a generated dataset (default root: data/generated/):
    index.csv                    one row per chart, file paths relative to the root
    train/train_0000.png|json|csv
    val/val_0000.png|json|csv
    test/test_0000.png|json|csv
    fresh/fresh_0000.png|json|csv  (the fresh held-out split, seed 2040)
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from tqdm import tqdm

from chart_digitizer.synth.render import render_chart
from chart_digitizer.synth.sampling import sample_chart_spec

# 6:2:2 split, as in the lecture. Split codes make each split's random streams distinct.
SPLIT_SIZES = {"train": 360, "val": 120, "test": 120}
# The fresh held-out split of the final evaluation: drawn after every rule had been chosen
# on train and val, with a seed no earlier split used (the test split had been looked at).
FRESH_SIZE = 120
SPLIT_SEEDS = {"train": 2039, "val": 2039, "test": 2039, "fresh": 2040}
SPLIT_CODES = {"train": 0, "val": 1, "test": 2, "sample": 3, "fresh": 4}
SPLIT_ORDER = ("train", "val", "test", "sample", "fresh")
SAMPLE_COUNT = 12
INDEX_COLUMNS = (
    "chart_id", "split", "chart_type", "n_series", "n_points", "image_file", "json_file",
    "csv_file", "width", "height", "dpi", "y_min", "y_max",
)


def chart_plan(index):
    """Return (chart type, number of series) for the index-th chart of a split.

    Chart types alternate bar/line and the series count cycles 1, 2, 3 over each pair,
    so every split is half bars and half lines, and any prefix of the split stays
    balanced (the first 60 charts are 30 bars and 30 lines).
    """
    chart_type = "bar" if index % 2 == 0 else "line"
    n_series = 1 + (index // 2) % 3
    return chart_type, n_series


def chart_id_for(split, index):
    """Return the chart id, e.g. ('val', 7) -> 'val_0007'."""
    return f"{split}_{index:04d}"


def chart_rng(seed, split, index):
    """Return the independent random generator of one chart."""
    return np.random.default_rng(np.random.SeedSequence([seed, SPLIT_CODES[split], index]))


def generate_chart(seed, split, index, output_dir):
    """Generate one chart into output_dir (PNG + JSON + CSV) and return its ground truth."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    chart_type, n_series = chart_plan(index)
    chart_id = chart_id_for(split, index)

    spec = sample_chart_spec(chart_rng(seed, split, index), chart_id, split, seed, chart_type, n_series)
    ground_truth = render_chart(spec, output_dir / f"{chart_id}.png")
    ground_truth.save_json(output_dir / f"{chart_id}.json")
    ground_truth.save_csv(output_dir / f"{chart_id}.csv")
    return ground_truth


# --- Index files ---------------------------------------------------------------------

def index_row(ground_truth, folder_prefix=""):
    """Return the index.csv row of one chart; folder_prefix is its folder relative to the index."""
    chart_id = ground_truth.chart_id
    return {
        "chart_id": chart_id,
        "split": ground_truth.split,
        "chart_type": ground_truth.chart_type,
        "n_series": len(ground_truth.series_names),
        "n_points": len(ground_truth.x_labels),
        "image_file": f"{folder_prefix}{chart_id}.png",
        "json_file": f"{folder_prefix}{chart_id}.json",
        "csv_file": f"{folder_prefix}{chart_id}.csv",
        "width": ground_truth.image_size[0],
        "height": ground_truth.image_size[1],
        "dpi": ground_truth.style["dpi"],
        "y_min": ground_truth.y_limits[0],
        "y_max": ground_truth.y_limits[1],
    }


def write_index(rows, index_path):
    """Write index rows to a CSV file."""
    with open(index_path, "w", encoding="utf-8", newline="") as index_file:
        writer = csv.DictWriter(index_file, fieldnames=INDEX_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def read_index(index_path):
    """Read an index CSV into a list of dictionaries (all values as strings)."""
    with open(index_path, encoding="utf-8", newline="") as index_file:
        return list(csv.DictReader(index_file))


# --- Whole splits and the sample set -------------------------------------------------

def generate_splits(seed, output_root, splits=SPLIT_ORDER[:3], sizes=None, show_progress=False):
    """Generate the given splits under output_root and update output_root/index.csv.

    Index rows of splits that are not regenerated are kept, so rebuilding only the
    validation split leaves the train and test entries in place. With seed None every
    split is drawn with its own seed (SPLIT_SEEDS); the fresh split exists with seed 2040 only.
    """
    output_root = Path(output_root)
    sizes = {**SPLIT_SIZES, "fresh": FRESH_SIZE} if sizes is None else sizes
    new_rows = []
    for split in splits:
        split_seed = SPLIT_SEEDS[split] if seed is None else seed
        if split == "fresh" and split_seed != SPLIT_SEEDS["fresh"]:
            raise ValueError(f"the fresh split is drawn with seed {SPLIT_SEEDS['fresh']} only, "
                             f"not {split_seed}")
        chart_indices = range(sizes[split])
        if show_progress:
            chart_indices = tqdm(chart_indices, desc=f"{split} charts")
        for index in chart_indices:
            ground_truth = generate_chart(split_seed, split, index, output_root / split)
            new_rows.append(index_row(ground_truth, folder_prefix=f"{split}/"))

    # Merge with the existing index and keep a stable order: split, then chart id.
    index_path = output_root / "index.csv"
    kept_rows = [row for row in read_index(index_path) if row["split"] not in splits] if index_path.exists() else []
    all_rows = sorted(kept_rows + new_rows, key=lambda row: (SPLIT_ORDER.index(row["split"]), row["chart_id"]))
    write_index(all_rows, index_path)
    return all_rows


def generate_samples(seed, output_dir, count=SAMPLE_COUNT):
    """Generate the small committed sample set (every chart type and series count twice)."""
    output_dir = Path(output_dir)
    rows = [index_row(generate_chart(seed, "sample", index, output_dir)) for index in range(count)]
    write_index(rows, output_dir / "index.csv")
    return rows
