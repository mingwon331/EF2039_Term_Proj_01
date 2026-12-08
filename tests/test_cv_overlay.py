"""The review overlay draws what the CV path found where it found it."""

import numpy as np
from matplotlib.figure import Figure

from chart_digitizer.cv_path.bars import DetectedBar
from chart_digitizer.cv_path.lines import DetectedPoint
from chart_digitizer.cv_path.overlay import MISS_COLOR, draw_reading
from chart_digitizer.cv_path.pipeline import CvReading

IMAGE = np.full((100, 120, 3), 255, dtype=np.uint8)


def drawn_points(ax):
    """(x, y, color) of every single-point marker on the axes."""
    return [(float(line.get_xdata()[0]), float(line.get_ydata()[0]), line.get_color())
            for line in ax.lines if len(line.get_xdata()) == 1]


def test_line_points_are_drawn_where_they_were_read():
    ax = Figure().add_subplot()
    reading = CvReading(chart_type="line", points=[DetectedPoint(0, 0, 40.0, 60.0, 12.0)])
    draw_reading(ax, IMAGE, reading)
    assert [(x, y) for x, y, _ in drawn_points(ax)] == [(40.0, 60.0)]


def test_bars_are_outlined_and_misses_are_marked_in_the_given_color():
    ax = Figure().add_subplot()
    bar = DetectedBar(series_index=0, category_index=0, left=10, right=20, top=30.0, bottom=90.0, value=5.0, area=600)
    draw_reading(ax, IMAGE, CvReading(chart_type="bar", bars=[bar]), markers=[(70.0, 25.0, "7", MISS_COLOR)])
    outlines = [patch for patch in ax.patches if patch.get_height() == 60.0]
    assert len(outlines) == 1
    assert drawn_points(ax) == [(70.0, 25.0, MISS_COLOR)]


def test_a_marker_label_near_the_right_edge_is_drawn_on_the_left_of_its_marker():
    # IMAGE is 120 pixels wide: a label right of x = 115 would run off the image.
    ax = Figure().add_subplot()
    draw_reading(ax, IMAGE, CvReading(chart_type="bar"),
                 markers=[(115.0, 40.0, "DePlot 168", MISS_COLOR), (30.0, 40.0, "DePlot 150", MISS_COLOR)])
    labels = {text.get_text(): text for text in ax.texts}
    near_edge, inside = labels["DePlot 168"], labels["DePlot 150"]
    assert near_edge.get_ha() == "right" and near_edge.get_position()[0] < 115.0
    assert inside.get_ha() == "left" and inside.get_position()[0] > 30.0
