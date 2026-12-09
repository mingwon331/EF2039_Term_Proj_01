"""Regression checks for complete splits and the denominators in the held-out report."""

from dataclasses import replace

import pytest

from chart_digitizer.crosscheck.compare import CheckedValue
from chart_digitizer.eval.flags import TruthLabel
from chart_digitizer.synth.dataset import SPLIT_SIZES, chart_id_for
from scripts.evaluate_test_flags import render_report, verify_test_charts


def test_duplicate_chart_cannot_replace_a_missing_test_chart():
    charts = [{"chart_id": chart_id_for("test", index)} for index in range(SPLIT_SIZES["test"])]
    verify_test_charts(charts)
    charts[-1] = charts[0]
    with pytest.raises(ValueError, match="1 missing"):
        verify_test_charts(charts)


def test_row_recall_and_recall_including_absent_values_are_separate():
    # The first chart yields two wrong rows. The second chart yields no rows at all.
    value = CheckedValue("Sales", "Series 1", "A", 7.0, 5.0, 4.0, ("disagreement",))
    label = TruthLabel(5.0, 4.0, True)
    rows = [{"true_chart_type": "bar", "value": value, "label": label},
            {"true_chart_type": "bar", "value": replace(value, disagreement_pct=2.0, reasons=()), "label": label}]
    charts = [{"true_chart_type": "bar", "uncovered": 0}, {"true_chart_type": "line", "uncovered": 1}]
    report = render_report(rows, charts)
    assert "| All | 2 | 2 | 1 | 0 | 1 | 0 | 100.0% | 50.0% | 1 | 33.3% |" in report
    assert "All: undefined (0/0)" in report
    assert "| line | 1 | 0 | 0 | 0 | 0 | 0 | - | - | 1 | 0.0% |" in report


def test_the_held_out_script_keeps_scoring_the_frozen_tau_rule():
    from chart_digitizer.crosscheck.compare import CheckedValue
    from scripts.evaluate_test_flags import frozen_rows

    # duplicate_label_mismatch came after the first held-out evaluation: it is not part of its rule.
    value = CheckedValue("S", "Series 1", "A", 1.0, 1.0, 0.0, ("duplicate_label_mismatch", "one_path"))
    assert frozen_rows([{"value": value, "label": None}])[0]["value"].reasons == ("one_path",)


def test_the_held_out_script_writes_outside_the_committed_results_by_default():
    from scripts.crosscheck import RESULTS_DIR
    from scripts.evaluate_test_flags import parse_arguments

    out = parse_arguments([]).out
    assert out.resolve() != RESULTS_DIR.resolve() and "outputs" in out.parts
