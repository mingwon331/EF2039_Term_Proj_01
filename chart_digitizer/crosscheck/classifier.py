"""A learned flag rule: logistic regression or a shallow decision tree over the cross-check features.

The tau rule (compare.py) flags a value for fixed reasons. A classifier weighs the same
evidence: it gives every value a score, higher the more DePlot's value looks wrong (more
than 2% of the y range off), and flags the values scored at least its threshold. The models
are fitted with the classes balanced, so a score orders the values but is not the chance
that a value is wrong (on train, a score of 0.74 meant about 25% wrong).

It sees only inference-time features, listed in FEATURES (the allowlist): the
disagreement, how solid the calibration is, the size mismatch of the two tables, three of
the reasons, the share of x labels read, the chart type and the series counts. The records
it learns from (results/crosscheck/<split>_values.csv) also hold the truth used to label
them; those columns (GROUND_TRUTH_COLUMNS) are refused as features (feature_matrix).

A value's features come from value_features in the app and from record_features in the
training script; the records are written with the same rounding, so that the two give the
same numbers (tests/test_flag_classifier.py checks this).

Two models, as in the course: logistic regression (missing values imputed with the train
median, standardized, classes balanced) and a decision tree of depth at most 4 (same
imputation). Both are fitted on train; each threshold is chosen on val by the highest F1
(choose_threshold). The fused value of a flagged value is the CV path's, when it has one.

A rule (RULES) flags a value when its classifier's score reaches the rule's threshold or
the value has one of the rule's hard reasons (RULE_REASONS): the reason rules have no
classifier, and each classifier is tried alone and with duplicate_label_mismatch as a hard
reason, as the tau rule has it. A rule's threshold is chosen with its hard reasons flagged.
scripts/train_flag_classifier.py compares the rules on val and names the final rule in
models/flag_classifier/flag_classifier.json; the app and the command line load it
(load_final_rule) and flag with it, the reasons kept as the evidence (FinalFlagRule).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd

from chart_digitizer.crosscheck.compare import REASONS

# The allowlist: (feature, record column, what it says). Nothing else is ever a feature.
FEATURES = (
    ("disagreement_pct", "disagreement_pct",
     "difference of the two paths, % of the calibrated y range (none: one path)"),
    ("r_squared", "r_squared", "R^2 of the calibration"),
    ("ticks_used", "ticks_used", "tick labels the calibration rests on"),
    ("min_ocr_confidence", "min_ocr_confidence", "lowest OCR confidence among those ticks"),
    ("count_mismatch", "count_mismatch", "difference in the number of values of the two tables"),
    ("truncated", "truncated", "DePlot stopped at its token limit"),
    ("outside_axis", "reason_outside_axis", "DePlot's value lies outside the calibrated axis range"),
    ("one_path", "reason_one_path", "only one path found the value"),
    ("duplicate_label_mismatch", "reason_duplicate_label_mismatch",
     "a label DePlot repeated is aligned with an OCR tick that reads differently"),
    ("cv_labels_read", "cv_labels_read", "share of x labels the CV path read"),
    ("is_bar_chart", "chart_type", "the CV path found bars (1) or lines (0)"),
    ("deplot_series_count", "deplot_series_count", "series in DePlot's table"),
    ("cv_series_count", "cv_series_count", "series the CV path found"),
)
FEATURE_NAMES = tuple(name for name, _, _ in FEATURES)
RECORD_COLUMNS = {name: column for name, column, _ in FEATURES}
# Columns of the records that hold the truth (labels and scoring only, never features).
GROUND_TRUTH_COLUMNS = ("true_value", "error_pct", "wrong", "true_chart_type", "true_y_range")
TREE_MAX_DEPTH = 4
MODELS_DIR = Path(__file__).resolve().parents[2] / "models" / "flag_classifier"
# The flag rules compared on val, in this order (a later rule is chosen only when it beats
# every earlier one): the reason rules, and each classifier alone or with the reason
# duplicate_label_mismatch as a hard reason, as the tau rule has it (kept on val in A3).
RULES = ("tau", "tau + duplicate", "logistic regression", "logistic regression + duplicate",
         "decision tree", "decision tree + duplicate")
# The model file of each learned rule.
RULE_MODELS = {"logistic regression": "logistic", "logistic regression + duplicate": "logistic",
               "decision tree": "tree", "decision tree + duplicate": "tree"}
# The hard reasons of each rule: a value with one of them is flagged whatever its score
# (the disagreement judged at tau = 2%).
TAU_REASONS = tuple(reason for reason in REASONS if reason != "duplicate_label_mismatch")
RULE_REASONS = {"tau": TAU_REASONS, "tau + duplicate": REASONS,
                "logistic regression": (), "logistic regression + duplicate": ("duplicate_label_mismatch",),
                "decision tree": (), "decision tree + duplicate": ("duplicate_label_mismatch",)}


def rounded(value, digits):
    """A number rounded as the records store it (scripts/crosscheck.number); NaN for none."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return math.nan
    return round(float(value), digits)


def value_features(value, chart_features):
    """{feature: number} of one CheckedValue of a chart with the given features.chart_features."""
    return {
        "disagreement_pct": rounded(value.disagreement_pct, 3),
        "r_squared": rounded(chart_features["r_squared"], 6),
        "ticks_used": float(chart_features["ticks_used"]),
        "min_ocr_confidence": rounded(chart_features["min_ocr_confidence"], 3),
        "count_mismatch": float(chart_features["count_mismatch"]),
        "truncated": float(bool(chart_features["truncated"])),
        "outside_axis": float("outside_axis" in value.reasons),
        "one_path": float("one_path" in value.reasons),
        "duplicate_label_mismatch": float("duplicate_label_mismatch" in value.reasons),
        "cv_labels_read": rounded(chart_features["cv_labels_read"], 3),
        "is_bar_chart": float(chart_features["chart_type"] == "bar"),
        "deplot_series_count": float(chart_features["deplot_series_count"]),
        "cv_series_count": float(chart_features["cv_series_count"]),
    }


def feature_matrix(records, columns):
    """The given columns of the records as a float matrix (NaN for empty cells); refuses ground truth."""
    forbidden = [column for column in columns if column in GROUND_TRUTH_COLUMNS]
    if forbidden:
        raise ValueError(f"{', '.join(forbidden)}: ground truth, never a feature")
    return np.column_stack([pd.to_numeric(records[column], errors="coerce").to_numpy(dtype=float)
                            for column in columns])


def record_features(records):
    """The features of every row of a per-value records table, in FEATURE_NAMES order."""
    records = records.assign(chart_type=(records["chart_type"] == "bar").astype(float))
    return feature_matrix(records, [RECORD_COLUMNS[name] for name in FEATURE_NAMES])


def record_reason_flags(records, reasons):
    """Whether each per-value record has one of the reasons (its reason_<name> columns)."""
    if not reasons:
        return np.zeros(len(records), dtype=bool)
    return records[[f"reason_{reason}" for reason in reasons]].astype(bool).any(axis=1).to_numpy()


def record_rule_flags(records, rule, scores=None, threshold=None):
    """A rule's flags on per-value records: one of its hard reasons, or (a learned rule) a score at its threshold."""
    flags = record_reason_flags(records, RULE_REASONS[rule])
    if rule in RULE_MODELS:
        flags = flags | (np.asarray(scores, dtype=float) >= threshold)
    return flags


def choose_threshold(scores, wrong, always=None):
    """The score threshold with the highest F1 of the flags against wrong; ties: the higher one.

    A value is flagged when its score is at least the threshold, or when always marks it (a
    rule's hard reasons flag it whatever the threshold).
    """
    scores, wrong = np.asarray(scores, dtype=float), np.asarray(wrong, dtype=bool)
    always = np.zeros(len(scores), dtype=bool) if always is None else np.asarray(always, dtype=bool)
    best = None
    for threshold in np.unique(scores):
        flags = (scores >= threshold) | always
        true_positives = int(np.sum(flags & wrong))
        denominator = int(np.sum(flags)) + int(np.sum(wrong))
        f1 = 2 * true_positives / denominator if denominator else 0.0
        if best is None or (f1, threshold) > best:
            best = (f1, float(threshold))
    return best[1]


def fused_values(deplot, cv, flagged):
    """The value to report: the CV path's where a value is flagged and the CV path has one, else DePlot's."""
    deplot, cv = np.asarray(deplot, dtype=float), np.asarray(cv, dtype=float)
    return np.where(np.asarray(flagged, dtype=bool) & ~np.isnan(cv), cv, deplot)


def make_pipeline(kind):
    """The untrained model: median imputation, then standardization and logistic regression, or a tree."""
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.tree import DecisionTreeClassifier

    impute = ("impute", SimpleImputer(strategy="median", keep_empty_features=True))
    if kind == "logistic":
        return Pipeline([impute, ("scale", StandardScaler()),
                         ("model", LogisticRegression(class_weight="balanced", max_iter=1000))])
    if kind == "tree":
        return Pipeline([impute, ("model", DecisionTreeClassifier(max_depth=TREE_MAX_DEPTH, class_weight="balanced",
                                                                   random_state=0))])
    raise ValueError(f"unknown classifier kind {kind!r}")


def fit_classifier(kind, features, wrong):
    """A FlagClassifier of the given kind fitted on a feature matrix and its wrong labels (threshold 0.5)."""
    pipeline = make_pipeline(kind)
    pipeline.fit(np.asarray(features, dtype=float), np.asarray(wrong, dtype=int))
    return FlagClassifier(kind=kind, pipeline=pipeline)


@dataclass
class FlagClassifier:
    """A fitted model, its decision threshold and the features it takes (in FEATURE_NAMES order)."""

    kind: str                       # "logistic" or "tree"
    pipeline: object                # the fitted scikit-learn Pipeline
    threshold: float = 0.5
    features: tuple = field(default=FEATURE_NAMES)

    def scores(self, features):
        """Each value's score: higher the more it looks wrong (classes balanced: not a probability)."""
        return self.pipeline.predict_proba(np.asarray(features, dtype=float))[:, 1]

    def flags(self, features):
        """Whether each value is flagged: its score is at least the threshold."""
        return self.scores(features) >= self.threshold

    def describe(self):
        """The model as plain JSON: features, threshold, imputed medians and coefficients or tree rules."""
        steps = self.pipeline.named_steps
        description = {"kind": self.kind, "threshold": self.threshold, "features": list(self.features),
                       "imputed_medians": dict(zip(self.features, steps["impute"].statistics_.tolist()))}
        model = steps["model"]
        if self.kind == "logistic":
            description.update({
                "standardization_means": dict(zip(self.features, steps["scale"].mean_.tolist())),
                "standardization_scales": dict(zip(self.features, steps["scale"].scale_.tolist())),
                "coefficients": dict(zip(self.features, model.coef_[0].tolist())),
                "intercept": float(model.intercept_[0]),
            })
        else:
            from sklearn.tree import export_text

            description.update({
                "max_depth": int(model.get_depth()),
                "feature_importances": dict(zip(self.features, model.feature_importances_.tolist())),
                "rules": export_text(model, feature_names=list(self.features), show_weights=True),
            })
        return description

    def save(self, path):
        """Write <path>.joblib (the model) and <path>.json (describe())."""
        import joblib

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"kind": self.kind, "pipeline": self.pipeline, "threshold": self.threshold,
                     "features": list(self.features)}, path.with_suffix(".joblib"))
        path.with_suffix(".json").write_text(json.dumps(self.describe(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path):
        """The classifier saved at <path>.joblib (a file of this project: joblib runs code when loading)."""
        import joblib

        saved = joblib.load(Path(path).with_suffix(".joblib"))
        if tuple(saved["features"]) != FEATURE_NAMES:
            raise ValueError(f"{path} was trained on other features than FEATURE_NAMES")
        return cls(kind=saved["kind"], pipeline=saved["pipeline"], threshold=float(saved["threshold"]),
                   features=tuple(saved["features"]))


@dataclass
class FinalFlagRule:
    """The flag rule the app uses: a reason rule, or a classifier's score against its threshold and the hard reasons."""

    name: str                       # one of RULES
    classifier: object = None       # the FlagClassifier of a learned rule (None: a reason rule)

    def apply(self, checked, chart_features):
        """The CheckedValues with this rule's decision (and score, for a classifier); the reasons stay."""
        hard_reasons = RULE_REASONS[self.name]

        def has_hard_reason(value):
            return any(reason in hard_reasons for reason in value.reasons)

        if self.classifier is None:
            return [replace(value, decision=has_hard_reason(value)) for value in checked]
        if not checked:
            return []
        features = np.array([[value_features(value, chart_features)[name] for name in FEATURE_NAMES]
                             for value in checked], dtype=float)
        scores = self.classifier.scores(features)
        return [replace(value, score=float(score),
                        decision=bool(score >= self.classifier.threshold or has_hard_reason(value)))
                for value, score in zip(checked, scores)]


def load_final_rule(models_dir=MODELS_DIR):
    """The flag rule chosen on val, as scripts/train_flag_classifier.py saved it in models_dir."""
    saved_path = Path(models_dir) / "flag_classifier.json"
    if not saved_path.exists():
        raise FileNotFoundError(f"No flag rule in {models_dir}; run scripts/train_flag_classifier.py first.")
    saved = json.loads(saved_path.read_text(encoding="utf-8"))
    if saved["model"] is None:
        return FinalFlagRule(saved["final_rule"])
    classifier = FlagClassifier.load(Path(models_dir) / saved["model"])
    # The final rule's own threshold: chosen with its hard reasons flagged (the model file
    # keeps the threshold of the model alone).
    classifier.threshold = float(saved["threshold"])
    return FinalFlagRule(saved["final_rule"], classifier)
