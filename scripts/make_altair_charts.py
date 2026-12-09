"""Draw charts with Vega-Altair, a second plotting library, with exact ground truth.

Every chart of the project's splits is drawn by matplotlib (chart_digitizer/synth). This
script draws a small set with Vega-Altair, rendered to PNG by vl-convert, within the same
scope: vertical bars (grouped up to 3 series) and lines (1-3 series), a linear y axis with
numeric tick labels, no value labels. It shows whether the frozen pipeline carries over to
charts another library draws. Nothing is chosen on these charts: they are scored once with
the frozen rule by scripts/evaluate_altair.py.

Altair is not in the project environment, so run this script in an environment of its own:
    conda create -n ef2039-altair python=3.10 pip
    conda activate ef2039-altair
    pip install altair==6.2.2 vl-convert-python==1.9.0.post1 pandas==2.3.3
    python scripts/make_altair_charts.py          # 40 charts -> data/generated/altair/

The charts get their own seed (2041). Each one is seeded from (seed, index), so the same
command rebuilds the same charts. The ground truth uses the project's record
(ChartGroundTruth, standard library only); the plot-area box and the mark pixels are not
measured for these charts and stay empty. Tick values stay below 1,000, so no tick label
has a thousands separator (outside the scope).
"""

import argparse
import csv
import random
import struct
import sys
from pathlib import Path

import altair as alt
import pandas as pd

# Make the repository root importable when this file is run as a script.
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from chart_digitizer.synth.ground_truth import ChartGroundTruth  # noqa: E402

SEED = 2041                    # 2039 is train/val/test, 2040 the fresh split
CHART_COUNT = 40
SPLIT = "altair"
OUT_DIR = REPO_ROOT / "data" / "generated" / SPLIT
# The columns of chart_digitizer.synth.dataset.index_row (that module needs matplotlib).
INDEX_COLUMNS = ("chart_id", "split", "chart_type", "n_series", "n_points", "image_file", "json_file",
                 "csv_file", "width", "height", "dpi", "y_min", "y_max")

# --- What a chart can look like ----------------------------------------------------------

WORD_LABELS = (
    [f"Product {letter}" for letter in "ABCDEFGHIJKL"],
    ["North", "South", "East", "West", "Central", "Coast", "Valley", "Hills", "Lakes", "Plains",
     "Delta", "Ridge"],
    ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"],
)
SERIES_NAMES = (["Online", "Retail", "Wholesale"], ["Team A", "Team B", "Team C"],
                ["Plan", "Actual", "Forecast"])
PALETTES = (["#4c78a8", "#f58518", "#e45756"],    # Vega's default (tableau10)
            ["#1f77b4", "#ff7f0e", "#2ca02c"],    # category10
            ["#1b9e77", "#d95f02", "#7570b3"],    # dark2
            ["#4c78a8", "#72b7b2", "#54a24b"])    # similar hues
TICK_STEPS = (0.2, 0.25, 0.5, 1, 2, 2.5, 5, 10, 20, 25, 50, 100)
TITLES = ("Sales by quarter", "Monthly visitors", "Survey results", "Index", None, None)


def decimals_of(step):
    """Decimal places a tick step needs (0.25 -> 2, 2.5 -> 1, 50 -> 0)."""
    text = f"{step:g}"
    return len(text.split(".")[1]) if "." in text else 0


def sample_spec(index):
    """Draw the random choices of one chart from its own seed: a dict of everything rendered."""
    rng = random.Random(SEED * 1000 + index)
    chart_type = "bar" if index % 2 == 0 else "line"
    series_count = 1 + (index // 2) % 3
    point_count = rng.randint(3, 10) if chart_type == "bar" else rng.randint(5, 12)
    if rng.random() < 0.4:
        first_year = rng.randint(1990, 2012)
        x_labels = [str(first_year + offset) for offset in range(point_count)]
    else:
        x_labels = rng.choice(WORD_LABELS)[:point_count]
    series_names = rng.choice(SERIES_NAMES)[:series_count] if series_count > 1 else ["Value"]

    # A linear y axis: ticks every `step` from `bottom` (0 for bars), at most 6 steps.
    step = rng.choice(TICK_STEPS)
    step_count = rng.randint(4, 6)
    bottom = 0.0 if chart_type == "bar" or rng.random() < 0.5 else step * rng.randint(1, 3)
    top = bottom + step * step_count
    decimals = decimals_of(step)
    span = top - bottom
    values = {}
    for name in series_names:
        if chart_type == "bar":
            series_values = [bottom + rng.uniform(0.08, 0.95) * span for _ in x_labels]
        else:   # a random walk that stays inside the axis
            level, series_values = rng.uniform(0.2, 0.8), []
            for _ in x_labels:
                level = min(0.95, max(0.08, level + rng.uniform(-0.2, 0.2)))
                series_values.append(bottom + level * span)
        values[name] = [round(value, decimals + 2) for value in series_values]

    longest = max(len(label) for label in x_labels)
    width = rng.randint(360, 640)
    return {
        "chart_type": chart_type, "x_labels": x_labels, "series_names": series_names, "values": values,
        "bottom": bottom, "top": top, "step": step, "decimals": decimals,
        "ticks": [round(bottom + step * number, decimals) for number in range(step_count + 1)],
        "colors": rng.choice(PALETTES)[:series_count],
        "width": width, "height": rng.randint(240, 420),
        "scale_factor": rng.choice((1.0, 1.5, 2.0)),
        "label_angle": 0 if point_count * (longest * 7 + 8) < width else 270,
        "font_size": rng.choice((10, 11, 12, 13)),
        "grid": rng.random() < 0.7,
        "markers": chart_type == "line" and rng.random() < 0.5,
        "legend": rng.choice(("right", "top", "bottom")) if series_count > 1 else None,
        "title": rng.choice(TITLES),
        "y_title": rng.choice(("Value", "Sales", "Share", "Count", "")),
    }


def build_chart(spec):
    """The Altair chart of one spec (grouped bars by x offset, lines by color)."""
    frame = pd.DataFrame([{"x": label, "series": name, "value": value}
                          for name in spec["series_names"]
                          for label, value in zip(spec["x_labels"], spec["values"][name])])
    color_scale = alt.Scale(domain=spec["series_names"], range=spec["colors"])
    legend = alt.Legend(title=None, orient=spec["legend"]) if spec["legend"] else None
    y_axis = alt.Axis(values=spec["ticks"], format=f".{spec['decimals']}f", grid=spec["grid"],
                      labelFontSize=spec["font_size"])
    encoding = {
        "x": alt.X("x:N" if spec["chart_type"] == "bar" else "x:O", sort=spec["x_labels"], title=None,
                   axis=alt.Axis(labelAngle=spec["label_angle"], labelFontSize=spec["font_size"],
                                 labelOverlap=False)),
        "y": alt.Y("value:Q", title=spec["y_title"] or None, axis=y_axis,
                   scale=alt.Scale(domain=[spec["bottom"], spec["top"]], nice=False,
                                   zero=spec["bottom"] == 0)),
        "color": alt.Color("series:N", sort=spec["series_names"], scale=color_scale, legend=legend),
    }
    if spec["chart_type"] == "bar":
        mark = alt.Chart(frame).mark_bar()
        if len(spec["series_names"]) > 1:
            encoding["xOffset"] = alt.XOffset("series:N", sort=spec["series_names"])
    else:
        mark = alt.Chart(frame).mark_line(strokeWidth=2, point=spec["markers"])
    chart = mark.encode(**encoding).properties(width=spec["width"], height=spec["height"])
    return chart.properties(title=spec["title"]) if spec["title"] else chart


def png_size(path):
    """(width, height) of a PNG file, from its header."""
    with open(path, "rb") as image_file:
        return struct.unpack(">II", image_file.read(24)[16:24])


def make_chart(index, output_dir):
    """Render one chart and write its PNG, JSON and CSV; return its index row."""
    spec = sample_spec(index)
    chart_id = f"{SPLIT}_{index:04d}"
    image_path = output_dir / f"{chart_id}.png"
    build_chart(spec).save(str(image_path), scale_factor=spec["scale_factor"])
    style = {key: spec[key] for key in ("scale_factor", "label_angle", "font_size", "grid", "markers",
                                        "legend", "title", "y_title")}
    ground_truth = ChartGroundTruth(
        chart_id=chart_id, split=SPLIT, seed=SEED, chart_type=spec["chart_type"],
        series_names=spec["series_names"], x_labels=spec["x_labels"], values=spec["values"],
        y_limits=(spec["bottom"], spec["top"]), y_ticks=spec["ticks"],
        y_tick_labels=[f"{tick:.{spec['decimals']}f}" for tick in spec["ticks"]],
        series_colors=dict(zip(spec["series_names"], spec["colors"])),
        image_size=png_size(image_path), plot_bbox=(0.0, 0.0, 0.0, 0.0),
        mark_pixels={name: [] for name in spec["series_names"]},
        style={"library": f"vega-altair {alt.__version__}", "dpi": round(72 * spec["scale_factor"]), **style})
    ground_truth.save_json(output_dir / f"{chart_id}.json")
    ground_truth.save_csv(output_dir / f"{chart_id}.csv")
    return {"chart_id": chart_id, "split": SPLIT, "chart_type": spec["chart_type"],
            "n_series": len(spec["series_names"]), "n_points": len(spec["x_labels"]),
            "image_file": f"{chart_id}.png", "json_file": f"{chart_id}.json", "csv_file": f"{chart_id}.csv",
            "width": ground_truth.image_size[0], "height": ground_truth.image_size[1],
            "dpi": ground_truth.style["dpi"], "y_min": spec["bottom"], "y_max": spec["top"]}


def main():
    """Draw the charts and write their index (index.csv in the output folder)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--count", type=int, default=CHART_COUNT, help=f"charts to draw (default {CHART_COUNT})")
    parser.add_argument("--output", type=Path, default=OUT_DIR, help="output folder")
    arguments = parser.parse_args()

    arguments.output.mkdir(parents=True, exist_ok=True)
    rows = [make_chart(index, arguments.output) for index in range(arguments.count)]
    with open(arguments.output / "index.csv", "w", encoding="utf-8", newline="") as index_file:
        writer = csv.DictWriter(index_file, fieldnames=INDEX_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} charts in {arguments.output} "
          f"({sum(row['chart_type'] == 'bar' for row in rows)} bar, "
          f"{sum(row['chart_type'] == 'line' for row in rows)} line)")


if __name__ == "__main__":
    main()
