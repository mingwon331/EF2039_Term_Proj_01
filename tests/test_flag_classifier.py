"""The learned flag rule: its feature allowlist (no ground truth), its features, thresholds and fused values."""

import math

import numpy as np
import pandas as pd
import pytest

from chart_digitizer.crosscheck.compare import CheckedValue
from chart_digitizer.eval.flags import TruthLabel

CHART_FEATURES = {"r_squared": 0.9999876, "ticks_used": 6, "min_ocr_confidence": 0.71234, "count_mismatch": 2,
                  "truncated": False, "chart_type": "line", "deplot_series_count": 2, "cv_series_count": 2,
                  "deplot_repeated_labels": 1, "cv_labels_read": 0.8333333}


def test_the_features_are_an_allowlist_that_refuses_ground_truth_columns():
    from chart_digitizer.crosscheck.classifier import FEATURE_NAMES, GROUND_TRUTH_COLUMNS, feature_matrix

    assert not set(FEATURE_NAMES) & set(GROUND_TRUTH_COLUMNS)
    assert {"true_value", "error_pct", "wrong", "true_chart_type"} <= set(GROUND_TRUTH_COLUMNS)
    records = pd.DataFrame({"error_pct": [1.0], "wrong": [0], "disagreement_pct": [0.5]})
    for column in ("error_pct", "wrong"):
        with pytest.raises(ValueError, match="ground truth"):
            feature_matrix(records, columns=(column,))


def test_a_value_gets_the_same_features_in_the_app_as_in_the_training_records(tmp_path):
    from chart_digitizer.crosscheck.classifier import FEATURE_NAMES, record_features, value_features
    from scripts.crosscheck import write_values

    values = [CheckedValue("Plan", "Series 1", "A #2", 10.0, 12.5, 4.16667,
                           ("disagreement", "duplicate_label_mismatch"), cv_x_label="B"),
              CheckedValue("Plan", None, "C", 99.0, None, None, ("outside_axis", "one_path"))]
    rows = [{"chart_id": "val_0001", "value": value, "label": TruthLabel(10.0, 0.0, False), "features": CHART_FEATURES,
             "parsed": True, "true_chart_type": "line"} for value in values]
    write_values(tmp_path / "values.csv", rows, 2.0)
    from_records = record_features(pd.read_csv(tmp_path / "values.csv"))
    in_app = np.array([[value_features(value, CHART_FEATURES)[name] for name in FEATURE_NAMES] for value in values],
                      dtype=float)
    np.testing.assert_allclose(from_records, in_app, equal_nan=True)
    assert math.isnan(in_app[1, FEATURE_NAMES.index("disagreement_pct")])


def test_the_threshold_has_the_highest_f1_and_ties_go_to_the_higher_threshold():
    from chart_digitizer.crosscheck.classifier import choose_threshold

    assert choose_threshold(np.array([0.9, 0.8, 0.7, 0.2]), np.array([1, 1, 0, 0])) == 0.8
    # 0.9 (1 of 2 wrong found, no false alarm) and 0.6 (both found, 2 false alarms) tie at F1 2/3.
    assert choose_threshold(np.array([0.9, 0.8, 0.7, 0.6]), np.array([1, 0, 0, 1])) == 0.9


def test_the_fused_value_is_the_cv_value_where_a_flagged_value_has_one():
    from chart_digitizer.crosscheck.classifier import fused_values

    deplot = np.array([150.0, 1.2, np.nan, 3.0])
    cv = np.array([1.5, 1.25, 0.8, np.nan])
    flagged = np.array([True, False, True, True])
    np.testing.assert_allclose(fused_values(deplot, cv, flagged), [1.5, 1.2, 0.8, 3.0])


def test_a_saved_classifier_gives_the_scores_and_flags_it_was_saved_with(tmp_path):
    from chart_digitizer.crosscheck.classifier import FEATURE_NAMES, FlagClassifier, fit_classifier

    generator = np.random.default_rng(0)
    features = generator.normal(size=(200, len(FEATURE_NAMES)))
    features[::7, 0] = np.nan                       # disagreement missing for one-path values
    wrong = (features[:, 1] + 0.3 * generator.normal(size=200) > 0.8).astype(int)
    for kind in ("logistic", "tree"):
        classifier = fit_classifier(kind, features, wrong)
        classifier.threshold = 0.5
        classifier.save(tmp_path / kind)
        loaded = FlagClassifier.load(tmp_path / kind)
        np.testing.assert_allclose(loaded.scores(features), classifier.scores(features))
        assert loaded.kind == kind and loaded.threshold == 0.5
        assert list(loaded.flags(features)) == list(classifier.scores(features) >= 0.5)


class SameScore:
    """A stand-in classifier that gives every value the same score (threshold 0.5)."""

    threshold = 0.5

    def __init__(self, score):
        self.score = score

    def scores(self, features):
        from chart_digitizer.crosscheck.classifier import FEATURE_NAMES

        assert features.shape[1] == len(FEATURE_NAMES)
        return np.full(len(features), self.score)


def test_the_final_rule_flags_by_the_classifier_score_and_keeps_the_reasons():
    from chart_digitizer.crosscheck.classifier import FinalFlagRule

    values = [CheckedValue("S", "Series 1", "A", 1.0, 1.0, 0.0, ()),
              CheckedValue("S", "Series 1", "B", 9.0, 1.0, 40.0, ("disagreement",))]
    suspect = FinalFlagRule("decision tree", SameScore(0.7)).apply(values, CHART_FEATURES)
    assert [(value.flagged, value.score, value.reasons) for value in suspect] == [
        (True, 0.7, ()), (True, 0.7, ("disagreement",))]
    trusted = FinalFlagRule("decision tree", SameScore(0.2)).apply(values, CHART_FEATURES)
    assert [value.flagged for value in trusted] == [False, False]


def test_a_reason_rule_flags_by_its_reasons_and_gives_no_score():
    from chart_digitizer.crosscheck.classifier import FinalFlagRule

    values = [CheckedValue("S", "Series 1", "A", 1.0, 1.0, 0.0, ("duplicate_label_mismatch",)),
              CheckedValue("S", "Series 1", "B", 9.0, 1.0, 40.0, ("disagreement",))]
    with_duplicate = FinalFlagRule("tau + duplicate", None).apply(values, CHART_FEATURES)
    assert [(value.flagged, value.score) for value in with_duplicate] == [(True, None), (True, None)]
    tau_only = FinalFlagRule("tau", None).apply(values, CHART_FEATURES)
    assert [(value.flagged, value.reasons) for value in tau_only] == [
        (False, ("duplicate_label_mismatch",)), (True, ("disagreement",))]


def test_the_app_loads_the_final_rule_saved_with_the_models():
    import json

    from chart_digitizer.crosscheck.classifier import MODELS_DIR, load_final_rule

    saved = json.loads((MODELS_DIR / "flag_classifier.json").read_text(encoding="utf-8"))
    rule = load_final_rule()
    assert rule.name == saved["final_rule"]
    if saved["model"] is not None:
        assert rule.classifier.kind == saved["model"] and rule.classifier.threshold == saved["threshold"]


def test_the_val_report_scores_every_true_value_once():
    from scripts.train_flag_classifier import fused_errors

    records = pd.DataFrame({"deplot_value": [10.5, np.nan, np.nan, 20.4], "cv_value": [10.0, 20.0, 31.0, np.nan],
                            "true_value": [10.0, 20.0, 30.0, 20.0], "true_y_range": [100.0] * 4,
                            "wrong": [0, 0, 1, 0]})
    summary = fused_errors(records, np.array([False, True, True, False]))
    assert summary["DePlot"]["values"] == 3 and summary["DePlot"]["missing"] == 1
    assert summary["fused"]["missing"] == 0 and summary["fused"]["within_2"] == 1.0


def test_the_cv_path_is_scored_against_the_truth_on_its_own():
    from chart_digitizer.synth.ground_truth import ChartGroundTruth
    from scripts.crosscheck import REPO_ROOT, cv_path_errors

    truth = ChartGroundTruth.load_json(REPO_ROOT / "data" / "samples" / "sample_0000.json")
    table = {name: dict(zip(truth.x_labels, truth.values[name])) for name in truth.series_names}
    first, y_range = truth.series_names[0], truth.y_limits[1] - truth.y_limits[0]
    table[first][truth.x_labels[1]] += 0.1 * y_range        # 10% of the y range off
    del table[first][truth.x_labels[0]]                     # not read
    errors = cv_path_errors(truth, table)
    assert len(errors) == sum(len(truth.values[name]) for name in truth.series_names)
    assert int(np.isnan(errors).sum()) == 1 and math.isclose(np.nanmax(errors), 10.0)


def test_a_hard_reason_is_flagged_at_every_threshold_when_the_threshold_is_chosen():
    from chart_digitizer.crosscheck.classifier import choose_threshold

    scores, wrong = np.array([0.9, 0.8, 0.3, 0.2]), np.array([1, 0, 1, 0])
    assert choose_threshold(scores, wrong) == 0.3
    # The third value is always flagged: 0.9 now finds both wrong values without a false alarm.
    assert choose_threshold(scores, wrong, always=np.array([False, False, True, False])) == 0.9


def test_a_learned_rule_with_the_duplicate_reason_flags_those_values_whatever_their_score():
    from chart_digitizer.crosscheck.classifier import FinalFlagRule

    values = [CheckedValue("S", "Series 1", "A", 1.0, 1.0, 0.0, ("duplicate_label_mismatch",)),
              CheckedValue("S", "Series 1", "B", 9.0, 1.0, 40.0, ("disagreement",))]
    flagged = FinalFlagRule("decision tree + duplicate", SameScore(0.2)).apply(values, CHART_FEATURES)
    assert [(value.flagged, value.score) for value in flagged] == [(True, 0.2), (False, 0.2)]
    alone = FinalFlagRule("decision tree", SameScore(0.2)).apply(values, CHART_FEATURES)
    assert [value.flagged for value in alone] == [False, False]


def test_every_rule_flags_the_records_by_its_score_or_its_reasons():
    from chart_digitizer.crosscheck.classifier import RULES, record_rule_flags
    from chart_digitizer.crosscheck.compare import REASONS

    records = pd.DataFrame({f"reason_{reason}": [0, 0, 0] for reason in REASONS})
    records.loc[0, "reason_disagreement"] = 1
    records.loc[1, "reason_duplicate_label_mismatch"] = 1
    scores = np.array([0.1, 0.1, 0.9])
    expected = {"tau": [True, False, False], "tau + duplicate": [True, True, False],
                "logistic regression": [False, False, True], "logistic regression + duplicate": [False, True, True],
                "decision tree": [False, False, True], "decision tree + duplicate": [False, True, True]}
    assert tuple(expected) == RULES
    for rule, flags in expected.items():
        assert list(record_rule_flags(records, rule, scores, 0.5)) == flags, rule


def test_the_final_rule_is_loaded_with_its_own_threshold(tmp_path):
    import json

    from chart_digitizer.crosscheck.classifier import FEATURE_NAMES, fit_classifier, load_final_rule

    generator = np.random.default_rng(1)
    features = generator.normal(size=(60, len(FEATURE_NAMES)))
    classifier = fit_classifier("tree", features, (features[:, 0] > 0).astype(int))
    classifier.threshold = 0.5
    classifier.save(tmp_path / "tree")
    (tmp_path / "flag_classifier.json").write_text(json.dumps(
        {"final_rule": "decision tree + duplicate", "model": "tree", "threshold": 0.8}), encoding="utf-8")
    rule = load_final_rule(tmp_path)
    assert rule.name == "decision tree + duplicate" and rule.classifier.threshold == 0.8
