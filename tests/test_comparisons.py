"""Comparison kits: the charts they hold, that they hold no ground truth, and how a filled template is scored."""

import csv
from collections import Counter
from pathlib import Path

import pytest

from chart_digitizer.synth.dataset import generate_chart

REPO_ROOT = Path(__file__).resolve().parents[1]
KITS = {"webplotdigitizer": {"bar": 2, "line": 3}, "general_ai": {"bar": 10, "line": 10}}


def write_template(path, rows):
    """A filled template: one row per value read."""
    with open(path, "w", encoding="utf-8", newline="") as template:
        writer = csv.writer(template)
        writer.writerow(["chart_id", "series", "x_label", "value", "seconds"])
        writer.writerows(rows)


def kit_charts(kit):
    """The rows of a kit's charts.csv."""
    with open(REPO_ROOT / "comparisons" / kit / "charts.csv", encoding="utf-8", newline="") as charts_file:
        return list(csv.DictReader(charts_file))


def test_a_template_filled_with_the_true_values_scores_no_error(tmp_path):
    from chart_digitizer.eval.comparison import score_template

    truth = generate_chart(2039, "sample", 0, tmp_path / "sample")
    rows = [[truth.chart_id, name, label, value, 42 if index == 0 else ""]
            for name in truth.series_names
            for index, (label, value) in enumerate(zip(truth.x_labels, truth.values[name]))]
    write_template(tmp_path / "template.csv", rows)
    summary = score_template(tmp_path / "template.csv", [truth.chart_id], tmp_path, method="by hand")
    every_chart = summary[summary["chart_type"] == "all"].iloc[0]
    assert every_chart["coverage_pct"] == 100.0
    assert every_chart["capped_mean_error_pct"] == pytest.approx(0.0)
    assert every_chart["seconds_per_chart"] == 42


def test_a_chart_left_out_of_the_template_counts_as_unread(tmp_path):
    from chart_digitizer.eval.comparison import score_template

    first = generate_chart(2039, "sample", 0, tmp_path / "sample")
    second = generate_chart(2039, "sample", 1, tmp_path / "sample")
    # Excel saves CSV with a byte order mark; numbers may carry thousands separators.
    rows = [[first.chart_id, name, label, f"{value:,}", 30]
            for name in first.series_names for label, value in zip(first.x_labels, first.values[name])]
    write_template(tmp_path / "template.csv", rows)
    (tmp_path / "template.csv").write_bytes(b"\xef\xbb\xbf" + (tmp_path / "template.csv").read_bytes())
    summary = score_template(tmp_path / "template.csv", [first.chart_id, second.chart_id], tmp_path, method="by hand")
    every_chart = summary[summary["chart_type"] == "all"].iloc[0]
    first_values = sum(len(values) for values in first.values.values())
    second_values = sum(len(values) for values in second.values.values())
    assert every_chart["charts"] == 2
    assert every_chart["coverage_pct"] == pytest.approx(100.0 * first_values / (first_values + second_values))
    assert every_chart["capped_mean_error_pct"] == pytest.approx(100.0 * second_values / (first_values + second_values))


def test_an_empty_template_is_not_scored(tmp_path):
    from chart_digitizer.eval.comparison import score_template

    write_template(tmp_path / "template.csv", [])
    with pytest.raises(ValueError, match="no values"):
        score_template(tmp_path / "template.csv", ["fresh_0000"], tmp_path, method="by hand")


@pytest.mark.parametrize("kit", KITS)
def test_each_kit_lists_its_fresh_charts_with_their_images_and_an_empty_template(kit):
    from chart_digitizer.eval.comparison import TEMPLATE_COLUMNS

    kit_dir = REPO_ROOT / "comparisons" / kit
    charts = kit_charts(kit)
    assert list(charts[0]) == ["chart_id", "chart_type", "image"]
    assert Counter(chart["chart_type"] for chart in charts) == KITS[kit]
    assert all(chart["chart_id"].startswith("fresh_") and (kit_dir / chart["image"]).is_file() for chart in charts)
    with open(kit_dir / "template.csv", encoding="utf-8", newline="") as template:
        assert list(csv.reader(template)) == [list(TEMPLATE_COLUMNS)]
    assert (kit_dir / "score.py").is_file() and (kit_dir / "README.md").is_file()


def test_the_charts_digitized_by_hand_are_among_those_given_to_a_general_ai():
    by_hand = {chart["chart_id"] for chart in kit_charts("webplotdigitizer")}
    assert by_hand <= {chart["chart_id"] for chart in kit_charts("general_ai")}
    assert "series,x_label,value" in (REPO_ROOT / "comparisons" / "general_ai" / "PROMPT.md").read_text(encoding="utf-8")


def test_the_kits_hold_no_ground_truth():
    files = [path for path in (REPO_ROOT / "comparisons").rglob("*") if path.is_file()]
    assert not [path for path in files if path.suffix == ".json"]
    assert sorted({path.name for path in files if path.suffix == ".csv"}) == ["charts.csv", "template.csv"]
    # The images are the fresh charts as generated (checked where the dataset has been generated).
    for kit in KITS:
        for chart in kit_charts(kit):
            generated = REPO_ROOT / "data" / "generated" / "fresh" / f"{chart['chart_id']}.png"
            if generated.exists():
                assert (REPO_ROOT / "comparisons" / kit / chart["image"]).read_bytes() == generated.read_bytes()
