# Results

Only summary tables and figures are committed here. Raw model outputs (inference
dumps) are written to `outputs/`, which is ignored by git.

The per-value records of the cross-check (`crosscheck/<split>_values.csv`) are
committed too. The train split supplies classifier training records, val supports model
and threshold selection, and test is reserved for final evaluation.

## Learned flag rule: features and forbidden columns

`scripts/train_flag_classifier.py` fits the learned flag rules on the train records and
chooses among them on val (`flag_classifier/README.md`). Its features are an allowlist
(`chart_digitizer/crosscheck/classifier.FEATURES`): the disagreement, R^2, ticks used,
lowest OCR confidence, count mismatch, truncation, outside the axis, found by one path,
duplicate label mismatch, share of x labels read, chart type and series counts.

These record columns hold the ground truth and are never features (labels and scoring
only; `classifier.feature_matrix` refuses them and `tests/test_flag_classifier.py` checks it):

| column | what it holds |
|---|---|
| `true_value` | the true value behind the row |
| `error_pct` | DePlot's error, % of the true y range |
| `wrong` | the label: DePlot's value misses the truth by more than 2% of the y range |
| `true_chart_type` | the chart type the generator drew |
| `true_y_range` | the true y range (added when the fused values are scored) |

The test split was used once, for the first held-out evaluation of the tau rule
(`crosscheck/test_flags.md`); the rules chosen after it are evaluated on the fresh split.
