"""Tests for the model-selection report: markdown table, mean-error chart and README."""

import pandas as pd
from PIL import Image

from chart_digitizer.eval.report import markdown_summary_table, plot_mean_errors, write_readme


def example_summary():
    """Summary rows of two models on bar, line and all charts."""
    rows = []
    for model_name, error, seconds in (("deplot", 4.0, 90.0), ("unichart", 2.0, 15.0)):
        for chart_type, offset in (("bar", -0.5), ("line", 0.5), ("all", 0.0)):
            rows.append({
                "model": model_name, "chart_type": chart_type, "charts": 30 if chart_type != "all" else 60,
                "parse_success_pct": 100.0, "count_match_pct": 80.0, "coverage_pct": 95.0,
                "mean_error_pct": error + offset, "median_error_pct": error / 2, "within_2_pct": 50.0,
                "within_5_pct": 75.0, "seconds_per_chart": seconds, "capped_mean_error_pct": 10.0 + error,
                "device": "CPU",
            })
    return pd.DataFrame(rows)


def test_markdown_table_has_one_row_per_model_and_chart_type():
    table = markdown_summary_table(example_summary())
    lines = table.splitlines()
    assert lines[0].startswith("| Model | Charts |")
    assert "| Capped mean |" in lines[0] and lines[0].endswith("| Device |")
    assert len(lines) == 2 + 6
    assert "| UniChart | 60 | all | 100.0% | 80.0% | 95.0% | 2.00% | 1.00% | 12.00% | 50.0% | 75.0% | 15.0 | CPU |" in lines


def test_mean_error_chart_is_written(tmp_path):
    image_path = tmp_path / "mean_error_by_model.png"
    plot_mean_errors(example_summary(), image_path, subtitle="60 validation charts")
    with Image.open(image_path) as image:
        assert image.width >= 1200 and image.height >= 600


def test_value_labels_cover_no_column_and_no_other_label(tmp_path):
    # In the "all" group DePlot's column (4.00%) is taller than UniChart's (2.00%). A label
    # is wider than its 24 px column, so centered on UniChart's cap it reaches over DePlot's.
    figure = plot_mean_errors(example_summary(), tmp_path / "mean_error_by_model.png", subtitle="60 charts",
                              column="mean_error_pct")

    renderer = figure.canvas.get_renderer()
    ax = figure.axes[0]
    assert [text.get_text() for text in ax.texts] == ["4.00%", "2.00%"]
    label_boxes = [text.get_window_extent(renderer) for text in ax.texts]
    column_boxes = [patch.get_window_extent(renderer) for patch in ax.patches]
    for label_box in label_boxes:
        assert not any(label_box.overlaps(column_box) for column_box in column_boxes)
    assert not label_boxes[0].overlaps(label_boxes[1])


def test_the_chart_shows_the_capped_mean_that_decides_by_default(tmp_path):
    figure = plot_mean_errors(example_summary(), tmp_path / "capped_mean_error_by_model.png", subtitle="60 charts")
    assert [text.get_text() for text in figure.axes[0].texts] == ["14.00%", "12.00%"]
    assert figure.texts[0].get_text().startswith("Capped mean error")


def test_readme_states_the_decision_and_links_the_files(tmp_path):
    write_readme(
        tmp_path, example_summary(), example_summary(), chosen_model="unichart",
        reason="UniChart has the lowest mean error.", subset_notes=["Common subset: 60 charts."],
        missing_models=["onechart"], image_name="mean_error_by_model.png",
        robustness_lines=["Lowest median error: UniChart (1.00%)", "Highest coverage: DePlot (99.0%)"],
        concentration_lines=["DePlot: val_0092 holds 89.8% of the summed error"],
    )
    readme = (tmp_path / "README.md").read_text(encoding="utf-8")
    assert "**UniChart**" in readme
    assert "UniChart has the lowest mean error." in readme
    assert "the lowest capped mean error wins" in readme
    assert "## Rule change after the validation results" in readme
    assert "1.07 as 107" in readme and "The test split has not been used" in readme
    assert "Common subset: 60 charts." in readme
    assert "- Lowest median error: UniChart (1.00%)" in readme and "- Highest coverage: DePlot (99.0%)" in readme
    assert "What decides the plain mean error" in readme
    assert "- DePlot: val_0092 holds 89.8% of the summed error" in readme
    assert "![" in readme and "mean_error_by_model.png" in readme
    assert "OneChart" in readme and "onechart_val_colab.ipynb" in readme
