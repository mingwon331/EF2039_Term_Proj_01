"""Tests for the synthetic chart generator (chart_digitizer.synth).

The most important property is the pixel round trip: every stored mark position, mapped
through the stored plot-area box and y-axis limits, must give back the stored value.
The other tests check that the stored ground truth agrees with the saved files, that the
split plan is balanced, and that a chart can be regenerated on its own (the OneChart
Colab notebook relies on this to rebuild only the validation split).
"""

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from dataclasses import replace

from chart_digitizer.synth.dataset import (
    FRESH_SIZE,
    SPLIT_SEEDS,
    SPLIT_SIZES,
    chart_id_for,
    chart_plan,
    chart_rng,
    generate_chart,
    generate_samples,
    generate_splits,
    read_index,
)
from chart_digitizer.synth.ground_truth import (
    ChartGroundTruth,
    pixel_y_to_value,
    value_to_pixel_y,
)
from chart_digitizer.synth.render import build_figure, figure_inches
from chart_digitizer.synth.sampling import sample_chart_spec

TEST_SEED = 2039
SAMPLES_DIR = Path(__file__).resolve().parents[1] / "data" / "samples"


def load_committed_samples():
    """Load the ground truth of every generated sample chart (sample_*.json, not the demo chart)."""
    return [ChartGroundTruth.load_json(path) for path in sorted(SAMPLES_DIR.glob("sample_*.json"))]


def sample_spec(split, index):
    """Sample the specification of one chart without drawing it."""
    chart_type, n_series = chart_plan(index)
    return sample_chart_spec(
        chart_rng(TEST_SEED, split, index), chart_id_for(split, index), split, TEST_SEED, chart_type, n_series
    )


def longest_run_of_equal_values(values):
    """Length of the longest run of identical consecutive values."""
    longest = run = 1
    for before, after in zip(values, values[1:]):
        run = run + 1 if before == after else 1
        longest = max(longest, run)
    return longest


@pytest.fixture(scope="module")
def generated_charts(tmp_path_factory):
    """Generate one validation chart per (chart type, series count) combination."""
    output_dir = tmp_path_factory.mktemp("val")
    return [
        (generate_chart(seed=TEST_SEED, split="val", index=index, output_dir=output_dir), output_dir)
        for index in range(6)
    ]


def assert_pixels_round_trip(ground_truth):
    """Map each stored mark pixel back to a value and compare with the stored value.

    The mapping is written out here on purpose (instead of calling the package helper)
    so the test checks the stored numbers, not the generator's own conversion code.
    """
    left, top, right, bottom = ground_truth.plot_bbox
    y_min, y_max = ground_truth.y_limits
    tolerance = 1e-4 * (y_max - y_min)
    for series_name in ground_truth.series_names:
        pixels = ground_truth.mark_pixels[series_name]
        values = ground_truth.values[series_name]
        assert len(pixels) == len(values) == len(ground_truth.x_labels)
        for (pixel_x, pixel_y), value in zip(pixels, values):
            assert left <= pixel_x <= right
            recovered = y_min + (bottom - pixel_y) / (bottom - top) * (y_max - y_min)
            assert recovered == pytest.approx(value, abs=tolerance)


# --- Pixel round trip -------------------------------------------------------------

def test_generated_mark_pixels_map_back_to_values(generated_charts):
    for ground_truth, _ in generated_charts:
        assert_pixels_round_trip(ground_truth)


def test_committed_sample_pixels_map_back_to_values():
    samples = load_committed_samples()
    assert len(samples) == 12
    for ground_truth in samples:
        assert_pixels_round_trip(ground_truth)


def test_committed_samples_cover_each_type_and_series_count():
    combinations = Counter((gt.chart_type, len(gt.series_names)) for gt in load_committed_samples())
    expected = {(chart_type, n_series) for chart_type in ("bar", "line") for n_series in (1, 2, 3)}
    assert set(combinations) == expected


def test_committed_samples_match_the_current_generator(tmp_path):
    """The committed samples must be exactly what the generator produces today."""
    regenerated = generate_chart(seed=TEST_SEED, split="sample", index=5, output_dir=tmp_path)
    committed = ChartGroundTruth.load_json(SAMPLES_DIR / "sample_0005.json")
    assert regenerated == committed


def test_the_demo_chart_is_validation_chart_92(tmp_path):
    """data/samples/val_0092 is a copy of the validation chart, exactly as the generator makes it."""
    regenerated = generate_chart(seed=TEST_SEED, split="val", index=92, output_dir=tmp_path)
    assert regenerated == ChartGroundTruth.load_json(SAMPLES_DIR / "val_0092.json")
    assert (tmp_path / "val_0092.png").read_bytes() == (SAMPLES_DIR / "val_0092.png").read_bytes()


def test_figure_inches_give_the_requested_whole_pixels():
    # 343 px at 77 dpi has no float inch value with an exact product; truncation must still give 343.
    for pixels, dpi in [(343, 77), (640, 96), (1000, 150), (361, 72), (777, 111)]:
        assert int(figure_inches(pixels, dpi) * dpi) == pixels


def test_pixel_value_helpers_are_inverse():
    plot_bbox = (50.0, 20.0, 450.0, 320.0)  # left, top, right, bottom
    y_limits = (10.0, 70.0)
    assert value_to_pixel_y(10.0, plot_bbox, y_limits) == pytest.approx(320.0)
    assert value_to_pixel_y(70.0, plot_bbox, y_limits) == pytest.approx(20.0)
    assert pixel_y_to_value(170.0, plot_bbox, y_limits) == pytest.approx(40.0)


# --- Ground truth agrees with the saved files --------------------------------------

def test_ground_truth_json_loads_back_unchanged(generated_charts):
    for ground_truth, output_dir in generated_charts:
        assert ChartGroundTruth.load_json(output_dir / f"{ground_truth.chart_id}.json") == ground_truth


def test_table_fingerprint_identifies_the_data_table(generated_charts):
    ground_truth = generated_charts[0][0]
    same_table = replace(ground_truth, mark_pixels={}, style={})  # pixels and style do not count
    changed_value = replace(
        ground_truth,
        values={**ground_truth.values, ground_truth.series_names[0]: [0.0] * len(ground_truth.x_labels)},
    )
    assert len(ground_truth.table_fingerprint()) == 40  # SHA-1 hex digest
    assert same_table.table_fingerprint() == ground_truth.table_fingerprint()
    assert changed_value.table_fingerprint() != ground_truth.table_fingerprint()


def test_saved_image_size_matches_ground_truth(generated_charts):
    for ground_truth, output_dir in generated_charts:
        with Image.open(output_dir / f"{ground_truth.chart_id}.png") as image:
            assert image.size == tuple(ground_truth.image_size)


def test_csv_table_matches_ground_truth_values(generated_charts):
    for ground_truth, output_dir in generated_charts:
        with open(output_dir / f"{ground_truth.chart_id}.csv", encoding="utf-8", newline="") as csv_file:
            rows = list(csv.reader(csv_file))
        assert rows[0][1:] == ground_truth.series_names
        assert [row[0] for row in rows[1:]] == ground_truth.x_labels
        for column, series_name in enumerate(ground_truth.series_names, start=1):
            column_values = [float(row[column]) for row in rows[1:]]
            assert column_values == pytest.approx(ground_truth.values[series_name])


def test_bar_tops_have_the_series_color_in_the_image(generated_charts):
    """A few pixels below each bar top center the image must show the bar color."""
    checked = matched = 0
    for ground_truth, output_dir in generated_charts:
        if ground_truth.chart_type != "bar":
            continue
        image = np.asarray(Image.open(output_dir / f"{ground_truth.chart_id}.png").convert("RGB"), dtype=float)
        for series_name in ground_truth.series_names:
            series_rgb = np.array([int(ground_truth.series_colors[series_name][i:i + 2], 16) for i in (1, 3, 5)])
            for pixel_x, pixel_y in ground_truth.mark_pixels[series_name]:
                row, column = int(pixel_y) + 3, int(pixel_x)
                if row >= int(ground_truth.plot_bbox[3]):
                    continue  # bar too short to sample inside it
                checked += 1
                matched += np.abs(image[row, column] - series_rgb).max() <= 40
    assert checked > 0
    # A legend may cover a few bars; nearly all others must match.
    assert matched / checked >= 0.85


# --- Split plan and reproducibility ------------------------------------------------

def test_split_sizes_follow_6_2_2():
    assert SPLIT_SIZES == {"train": 360, "val": 120, "test": 120}


def test_the_fresh_split_has_its_own_unseen_seed_and_is_half_bars_half_lines():
    # The fresh held-out split is drawn with seed 2040, which no earlier split used.
    assert SPLIT_SEEDS == {"train": 2039, "val": 2039, "test": 2039, "fresh": 2040}
    assert FRESH_SIZE == 120
    type_counts = Counter(chart_plan(index)[0] for index in range(FRESH_SIZE))
    assert type_counts == {"bar": 60, "line": 60}


def test_splits_use_their_own_seed_unless_one_is_given(tmp_path):
    rows = generate_splits(seed=None, output_root=tmp_path, splits=["fresh"], sizes={"fresh": 2})
    assert [row["chart_id"] for row in rows] == ["fresh_0000", "fresh_0001"]
    fresh = ChartGroundTruth.load_json(tmp_path / "fresh" / "fresh_0000.json")
    assert fresh.seed == 2040 and fresh.split == "fresh"
    # The same index of another split, drawn with its own seed, is a different chart.
    test_chart = generate_chart(seed=2039, split="test", index=0, output_dir=tmp_path / "test")
    assert test_chart.table_fingerprint() != fresh.table_fingerprint()


def test_the_fresh_split_cannot_be_drawn_with_another_seed(tmp_path):
    with pytest.raises(ValueError, match="2040"):
        generate_splits(seed=2039, output_root=tmp_path, splits=["fresh"], sizes={"fresh": 1})


def test_each_split_is_half_bars_half_lines_with_balanced_series_counts():
    for split, size in SPLIT_SIZES.items():
        plans = [chart_plan(index) for index in range(size)]
        type_counts = Counter(chart_type for chart_type, _ in plans)
        assert type_counts["bar"] == type_counts["line"] == size // 2
        series_counts = Counter(n_series for _, n_series in plans)
        assert set(series_counts) == {1, 2, 3}
        assert max(series_counts.values()) - min(series_counts.values()) <= 1


def test_first_60_validation_charts_are_30_bars_and_30_lines():
    type_counts = Counter(chart_plan(index)[0] for index in range(60))
    assert type_counts == {"bar": 30, "line": 30}


def test_a_chart_regenerates_identically_on_its_own(tmp_path):
    first = generate_chart(seed=TEST_SEED, split="val", index=7, output_dir=tmp_path / "a")
    second = generate_chart(seed=TEST_SEED, split="val", index=7, output_dir=tmp_path / "b")
    assert first.to_dict() == second.to_dict()
    first_json = json.loads((tmp_path / "a" / "val_0007.json").read_text(encoding="utf-8"))
    second_json = json.loads((tmp_path / "b" / "val_0007.json").read_text(encoding="utf-8"))
    assert first_json == second_json


def test_line_series_rarely_contain_flat_runs():
    """Random walks are squeezed into their value band; clipping them made flat runs at the edges."""
    line_series = [
        values
        for index in range(1, SPLIT_SIZES["train"], 2)  # odd indices are line charts
        for values in sample_spec("train", index).values.values()
    ]
    series_with_flat_runs = sum(longest_run_of_equal_values(values) >= 3 for values in line_series)
    assert series_with_flat_runs / len(line_series) < 0.03


def test_text_is_at_least_nine_pixels_high():
    for index in range(SPLIT_SIZES["train"]):
        spec = sample_spec("train", index)
        assert spec.font_size * spec.dpi / 72 >= 9, spec.chart_id


def test_best_is_the_preferred_legend_location():
    """'best' lets matplotlib avoid the data; fixed inside corners often cover bars."""
    locations = [
        sample_spec("train", index).legend_location
        for index in range(SPLIT_SIZES["train"])
        if chart_plan(index)[1] > 1
    ]
    assert locations.count("best") / len(locations) >= 0.3


def test_title_sits_above_a_legend_placed_above_the_plot():
    spec = replace(sample_spec("val", 2), legend_location="above", title="Quarterly overview")
    figure, axes, _ = build_figure(spec)
    renderer = figure.canvas.get_renderer()
    title_box = axes.title.get_window_extent(renderer)
    legend_box = axes.get_legend().get_window_extent(renderer)
    assert title_box.y0 >= legend_box.y1


def test_different_splits_give_different_charts(tmp_path):
    val_chart = generate_chart(seed=TEST_SEED, split="val", index=0, output_dir=tmp_path)
    test_chart = generate_chart(seed=TEST_SEED, split="test", index=0, output_dir=tmp_path)
    assert val_chart.values != test_chart.values


# --- Dataset folders and index files ------------------------------------------------

def test_generate_splits_writes_files_and_keeps_other_splits_in_the_index(tmp_path):
    small_sizes = {"val": 2, "test": 2}
    generate_splits(seed=TEST_SEED, output_root=tmp_path, splits=["val"], sizes=small_sizes)
    generate_splits(seed=TEST_SEED, output_root=tmp_path, splits=["test"], sizes=small_sizes)
    # Regenerating one split (as the Colab notebook does) must not drop the others.
    generate_splits(seed=TEST_SEED, output_root=tmp_path, splits=["val"], sizes=small_sizes)

    rows = read_index(tmp_path / "index.csv")
    assert [row["chart_id"] for row in rows] == ["val_0000", "val_0001", "test_0000", "test_0001"]
    for row in rows:
        for file_column in ("image_file", "json_file", "csv_file"):
            assert (tmp_path / row[file_column]).is_file()
    assert (tmp_path / "val" / "val_0001.png").is_file()


def test_generate_samples_writes_twelve_charts_and_an_index(tmp_path):
    generate_samples(seed=TEST_SEED, output_dir=tmp_path)
    rows = read_index(tmp_path / "index.csv")
    assert len(rows) == 12
    assert all((tmp_path / row["image_file"]).is_file() for row in rows)
    assert {row["split"] for row in rows} == {"sample"}
