"""End-to-end CV reading of bar charts (EasyOCR included), against the ground truth."""

from pathlib import Path

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PIL import Image

from chart_digitizer.cv_path.axis_text import AxisTextReader
from chart_digitizer.cv_path.colors import color_distance
from chart_digitizer.cv_path.pipeline import read_bar_chart, read_chart, read_line_chart
from chart_digitizer.cv_path.plot_area import find_plot_area
from chart_digitizer.synth.ground_truth import ChartGroundTruth

SAMPLES_DIR = Path(__file__).resolve().parents[1] / "data" / "samples"


@pytest.fixture(scope="module")
def text_reader():
    """One EasyOCR reader for the whole module (loading it takes a few seconds)."""
    return AxisTextReader()


def chart_without_axis_lines():
    """A bar chart with hidden axis lines and no tick marks; values 3, 7, 5, 9 on a 0-10 axis."""
    figure = Figure(figsize=(5, 3.5), dpi=100, facecolor="#ffffff")
    canvas = FigureCanvasAgg(figure)
    ax = figure.add_subplot()
    ax.bar(range(4), [3, 7, 5, 9], color="#1f77b4", width=0.6)
    ax.set_ylim(0, 10)
    ax.set_yticks([0, 2, 4, 6, 8, 10])
    ax.set_xticks(range(4), labels=["A", "B", "C", "D"])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)
    canvas.draw()
    return np.asarray(canvas.buffer_rgba())[..., :3].copy()


def chart_with_vertical_labels():
    """A bar chart whose x labels are rotated by 90 degrees, as the generator draws long labels."""
    figure = Figure(figsize=(6, 4), dpi=100, facecolor="#ffffff")
    canvas = FigureCanvasAgg(figure)
    ax = figure.add_subplot()
    ax.bar(range(5), [3, 7, 5, 9, 4], color="#2ca02c", width=0.8)
    ax.set_ylim(0, 10)
    ax.set_xticks(range(5), labels=VERTICAL_LABELS, rotation=90)
    figure.tight_layout()
    canvas.draw()
    return np.asarray(canvas.buffer_rgba())[..., :3].copy()


VERTICAL_LABELS = ["Admin", "Legal", "Support", "Finance", "Research"]


def true_series_index(reading, ground_truth, series_name):
    """The reading's series whose color is closest to the true series color (scoring only)."""
    true_color = tuple(int(ground_truth.series_colors[series_name][index:index + 2], 16) for index in (1, 3, 5))
    return min(range(len(reading.mark_colors)),
               key=lambda index: color_distance(reading.mark_colors[index].rgb, true_color))


SMALL_SERIF_DIGITS = pytest.mark.xfail(
    strict=True,
    reason="known limitation: EasyOCR drops the first digit of four of the six small serif tick labels "
           "(50, 40, 30, 20 are read as 30, 4, 2, 0); the misreadings 0, 2, 4 lie on one line, so RANSAC "
           "takes them and the calibration is wrong",
)


@pytest.mark.parametrize("chart_id", ["sample_0000", pytest.param("sample_0004", marks=SMALL_SERIF_DIGITS),
                                      "val_0092"])
def test_the_bar_values_of_a_chart_are_read_within_two_percent(text_reader, chart_id):
    ground_truth = ChartGroundTruth.load_json(SAMPLES_DIR / f"{chart_id}.json")
    reading = read_bar_chart(SAMPLES_DIR / f"{chart_id}.png", text_reader)

    assert reading.plot_area.method == "axis lines" and reading.calibration is not None
    assert len(reading.series_names) == len(ground_truth.series_names)
    assert len(reading.categories) == len(ground_truth.x_labels)
    value_range = ground_truth.y_limits[1] - ground_truth.y_limits[0]
    for series_name in ground_truth.series_names:
        read_values = reading.values[reading.series_names[true_series_index(reading, ground_truth, series_name)]]
        for read_value, true_value in zip(read_values, ground_truth.values[series_name]):
            assert abs(read_value - true_value) <= 0.02 * value_range


def test_series_are_ordered_left_to_right_within_the_groups(text_reader):
    # val_0092: Online is drawn left of Retail in every group.
    ground_truth = ChartGroundTruth.load_json(SAMPLES_DIR / "val_0092.json")
    reading = read_bar_chart(SAMPLES_DIR / "val_0092.png", text_reader)
    for series_index, series_name in enumerate(ground_truth.series_names):
        assert true_series_index(reading, ground_truth, series_name) == series_index
    assert reading.series_names == ["Series 1", "Series 2"]


def test_the_table_rows_list_every_series_and_category(text_reader):
    reading = read_bar_chart(SAMPLES_DIR / "val_0092.png", text_reader)
    rows = reading.table_rows()
    assert len(rows) == len(reading.series_names) * len(reading.categories)
    assert set(rows[0]) == {"series", "x_label", "value"}


def test_without_axis_lines_there_is_no_plot_area_from_lines():
    assert find_plot_area(chart_without_axis_lines()) is None


def test_without_axis_lines_the_plot_area_comes_from_the_tick_labels(text_reader):
    reading = read_bar_chart(chart_without_axis_lines(), text_reader)
    assert reading.plot_area.method == "tick labels"
    assert len(reading.categories) == 4
    values = reading.values[reading.series_names[0]]
    assert values == pytest.approx([3, 7, 5, 9], abs=0.3)


def test_a_blank_image_gives_an_empty_reading_with_a_note(text_reader):
    reading = read_bar_chart(np.full((200, 300, 3), 255, dtype=np.uint8), text_reader)
    assert reading.plot_area is None and reading.values == {}
    assert reading.notes


def test_x_labels_rotated_by_90_degrees_are_read(text_reader):
    reading = read_bar_chart(chart_with_vertical_labels(), text_reader)
    assert reading.categories == VERTICAL_LABELS


HIDDEN_BY_LEGEND = {"sample_0011": 1}   # Team A at Kenya runs under the legend: not read


@pytest.mark.parametrize("chart_id", ["sample_0001", "sample_0003", "sample_0005", "sample_0007", "sample_0009",
                                      "sample_0011"])
def test_the_line_values_of_a_chart_are_read_within_two_percent(text_reader, chart_id):
    ground_truth = ChartGroundTruth.load_json(SAMPLES_DIR / f"{chart_id}.json")
    reading = read_line_chart(SAMPLES_DIR / f"{chart_id}.png", text_reader)

    assert reading.calibration is not None
    assert len(reading.series_names) == len(ground_truth.series_names)
    assert len(reading.categories) == len(ground_truth.x_labels)
    value_range = ground_truth.y_limits[1] - ground_truth.y_limits[0]
    unread = 0
    for series_name in ground_truth.series_names:
        read_values = reading.values[reading.series_names[true_series_index(reading, ground_truth, series_name)]]
        for read, true in zip(read_values, ground_truth.values[series_name]):
            if read is None:
                unread += 1
            else:
                assert abs(read - true) <= 0.02 * value_range
    assert unread == HIDDEN_BY_LEGEND.get(chart_id, 0)


def test_the_words_inside_the_plot_area_are_the_legend_labels(text_reader):
    rgb = np.asarray(Image.open(SAMPLES_DIR / "sample_0011.png").convert("RGB"))
    words = [box.text for box in text_reader.read_plot_text(rgb, find_plot_area(rgb))]
    assert len(words) == 3 and all(word.startswith("Team") for word in words)   # the last letters vary in OCR


@pytest.mark.parametrize("chart_id, chart_type", [("sample_0002", "bar"), ("sample_0003", "line")])
def test_a_chart_of_unknown_type_is_read_as_bars_if_bars_stand_on_the_baseline(text_reader, chart_id, chart_type):
    reading = read_chart(SAMPLES_DIR / f"{chart_id}.png", text_reader)
    assert reading.chart_type == chart_type
    assert all(value is not None for values in reading.values.values() for value in values)


def test_a_single_bar_on_the_baseline_does_not_make_a_bar_chart(monkeypatch):
    # train_0137: a line touching the baseline was read as one bar. A bar chart has several bars.
    from chart_digitizer.cv_path import pipeline
    from chart_digitizer.cv_path.bars import DetectedBar

    bars = [DetectedBar(0, index, 10 + 20 * index, 20 + 20 * index, 5.0, 50.0, 1.0, 100) for index in range(2)]
    monkeypatch.setattr(pipeline, "read_line_chart", lambda rgb, text_reader: pipeline.CvReading("line"))
    image = np.zeros((10, 10, 3), dtype=np.uint8)
    for bar_count, expected_type in ((1, "line"), (2, "bar")):
        bar_reading = pipeline.CvReading("bar", calibration=object(), bars=bars[:bar_count])
        monkeypatch.setattr(pipeline, "read_bar_chart", lambda rgb, text_reader, reading=bar_reading: reading)
        assert pipeline.read_chart(image, None).chart_type == expected_type


@pytest.mark.parametrize("mode", ["RGBA", "LA", "P"])
def test_a_transparent_background_is_read_as_white(tmp_path, mode):
    from chart_digitizer.cv_path.pipeline import load_rgb

    # A chart saved with a transparent background: a dark mark on fully transparent black pixels.
    rgba = np.zeros((20, 20, 4), dtype=np.uint8)
    rgba[5:15, 5:15] = (30, 30, 30, 255)
    if mode == "P":
        image = Image.new("P", (20, 20), 0)
        image.putpalette([0, 0, 0, 30, 30, 30] + [0] * 762)
        image.paste(1, (5, 5, 15, 15))
        image.info["transparency"] = 0
    else:
        image = Image.fromarray(rgba, "RGBA").convert(mode)
    image.save(tmp_path / "chart.png")
    inputs = [tmp_path / "chart.png", Image.open(tmp_path / "chart.png")] + ([rgba] if mode == "RGBA" else [])
    for source in inputs:
        rgb = load_rgb(source)
        assert rgb.shape == (20, 20, 3)
        assert tuple(rgb[0, 0]) == (255, 255, 255) and tuple(rgb[10, 10]) == (30, 30, 30)


def test_16_bit_one_channel_and_float_images_keep_their_gray_levels(tmp_path):
    from chart_digitizer.cv_path.pipeline import load_rgb

    # A 16-bit grayscale PNG used to load as all white; one-channel and float arrays passed through.
    Image.fromarray(np.array([[0, 32768, 65535]], dtype=np.uint16)).save(tmp_path / "gray16.png")
    assert load_rgb(tmp_path / "gray16.png").tolist() == [[[0, 0, 0], [128, 128, 128], [255, 255, 255]]]
    assert load_rgb(np.array([[0, 32768, 65535]], dtype=np.uint16))[0, :, 0].tolist() == [0, 128, 255]
    one_channel = load_rgb(np.array([[[0], [255]]], dtype=np.uint8))
    assert one_channel.shape == (1, 2, 3) and one_channel.dtype == np.uint8
    gray_floats = load_rgb(np.array([[0.0, 0.5, 1.0]], dtype=np.float32))
    assert gray_floats.dtype == np.uint8 and gray_floats[0, :, 0].tolist() == [0, 128, 255]


def bar_chart_on_a_0_to_200_axis():
    """A bar chart with axis lines and y ticks 0, 50, 100, 150, 200."""
    figure = Figure(figsize=(5, 3.5), dpi=100, facecolor="#ffffff")
    canvas = FigureCanvasAgg(figure)
    ax = figure.add_subplot()
    ax.bar(range(3), [120, 60, 180], color="#1f77b4", width=0.6)
    ax.set_ylim(0, 200)
    ax.set_yticks([0, 50, 100, 150, 200])
    canvas.draw()
    return np.asarray(canvas.buffer_rgba())[..., :3].copy()


def test_a_y_tick_label_read_again_on_its_own_gives_its_text(text_reader):
    from chart_digitizer.cv_path.plot_area import find_y_tick_marks

    rgb = bar_chart_on_a_0_to_200_axis()
    plot_area = find_plot_area(rgb)
    rows = find_y_tick_marks(rgb, plot_area)
    rereads = text_reader.reread_y_tick_labels(rgb, plot_area, rows)
    # One reading per zoom for every tick, each the label's text.
    assert [[text for text, _ in candidates] for candidates in rereads] == [
        [label] * 2 for label in ["200", "150", "100", "50", "0"]]
    assert all(confidence > 0.5 for candidates in rereads for _, confidence in candidates)


def test_a_scale_conflict_is_settled_by_reading_the_conflicting_label_again():
    from chart_digitizer.cv_path.axis_text import assign_y_tick_labels
    from chart_digitizer.cv_path.calibration import fit_calibration
    from chart_digitizer.cv_path.pipeline import recheck_scale
    from chart_digitizer.cv_path.plot_area import PlotArea

    class Box:
        def __init__(self, text, row):
            self.text, self.confidence, self.center_y, self.height, self.right = text, 0.99, row, 10.0, 50.0

    class Rereader:
        """Reads every label it is asked to read again as one text, and remembers the rows."""

        def __init__(self, text):
            self.text, self.rows = text, None

        def reread_y_tick_labels(self, rgb, plot_area, rows):
            self.rows = list(rows)
            return [[(self.text, 0.97)] for _ in rows]

    rows = [10.0 + 40.0 * index for index in range(6)]
    plot_area = PlotArea(60.0, 0.0, 300.0, 220.0, "axis lines", 60, 220)
    rgb = np.full((240, 320, 3), 255, dtype=np.uint8)
    misread = assign_y_tick_labels([Box(text, row) for text, row in zip(["500", "400", "300", "20", "100", "0"], rows)], rows)
    reader = Rereader("200")
    ticks, calibration, note = recheck_scale(rgb, reader, plot_area, misread, fit_calibration(misread))
    assert reader.rows == [130.0] and calibration.value_at(10.0) == pytest.approx(500.0)
    assert ticks[3].text == "200" and "20" in note and "200" in note
    # Labels read right: nothing to read again, nothing changes.
    right = assign_y_tick_labels([Box(text, row) for text, row in zip(["500", "400", "300", "200", "100", "0"], rows)], rows)
    reader = Rereader("999")
    fit = fit_calibration(right)
    assert recheck_scale(rgb, reader, plot_area, right, fit) == (right, fit, None) and reader.rows is None
