# Held-out flag evaluation

The app used its validation-selected threshold of 2% of the calibrated y-axis range. A numeric DePlot estimate is wrong when its error exceeds 2% of the true y-axis range. Extra and missing entries follow the same matching rules as validation. Ground truth is used only for scoring. Counts are pooled by row.

| Chart type | Charts | Rows | Errors caught (TP) | False alarms (FP) | Missed errors (FN) | Correct, no flag (TN) | Precision | Recall | Unrepresented truth values | Recall incl. unrepresented |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| All | 120 | 2093 | 74 | 87 | 3 | 1929 | 46.0% | 96.1% | 1 | 94.9% |
| bar | 60 | 870 | 26 | 44 | 0 | 800 | 37.1% | 100.0% | 0 | 100.0% |
| line | 60 | 1223 | 48 | 43 | 3 | 1129 | 52.7% | 94.1% | 1 | 92.3% |

Precision is the fraction of flagged rows that are wrong. Recall is the fraction of wrong rows that are flagged. The last column also counts ground-truth values with no output row as missed errors. Chart types are ground-truth types for reporting.

False-positive rate among correct rows (FP divided by FP + TN): All: 4.3% (87/2016), bar: 5.2% (44/844), line: 3.7% (43/1172).

[Per-row results](test_values.csv) · [Reviewed failure cases](test_cases/README.md)
