# Final evaluation on the fresh split

Run once, at commit `e341844`, by `python scripts/evaluate_final.py --readings-commit b409d0a`, after every rule had been frozen: the CV path at `b409d0a` (unchanged since), the tau rules on val, the classifiers fitted on train with their thresholds and the final rule chosen on val (`results/flag_classifier/README.md`). The fresh split (120 charts, 60 bar and 60 line) was drawn with seed 2040 after the rules were chosen; nothing was scored on it before this run.

**Headline (decision tree + duplicate): checking 13.0% of the values catches 97.3% of the wrong ones.** Of the values it leaves unflagged, 0.3% are wrong, against 8.5% of all values.

A value is **wrong** when DePlot's value misses the truth by more than 2% of the true y range (also when DePlot has no value for a true value, or a value with no true value). 1 true values have no row at all (DePlot and the CV path both missed them); they are missing values below but not flag-rule rows.

## Values: DePlot, the CV path and the fused table

The fused table takes the CV path's value where the final rule (decision tree + duplicate) flags a value and the CV path has one, else DePlot's. DePlot's and the fused values are scored through the per-value records, each true value once (a row only the CV path found that stands for a true value DePlot reads in another row is not counted again); the CV path is scored against the truth on its own, as a chart-to-table model is in the model selection. Errors are % of the true y range; mean and median over the values a table gives, the capped mean with errors capped at 100% and a missing value counted at the cap, the shares within 2% and 5% over all true values.

| chart type | table | true values | missing | mean | median | capped mean | within 2% | within 5% |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| All | DePlot | 2082 | 16 | 40.59% | 0.17% | 4.82% | 93.4% | 93.8% |
| All | CV path | 2082 | 49 | 9.70% | 0.12% | 5.62% | 94.1% | 94.1% |
| All | fused | 2082 | 1 | 10.01% | 0.17% | 3.51% | 95.6% | 96.0% |
| bar | DePlot | 878 | 9 | 3.38% | 0.17% | 2.08% | 97.7% | 97.7% |
| bar | CV path | 878 | 26 | 15.98% | 0.11% | 6.65% | 92.5% | 92.6% |
| bar | fused | 878 | 0 | 15.30% | 0.17% | 3.48% | 96.4% | 96.5% |
| line | DePlot | 1204 | 7 | 67.61% | 0.18% | 6.81% | 90.2% | 90.9% |
| line | CV path | 1204 | 23 | 5.17% | 0.12% | 4.86% | 95.3% | 95.3% |
| line | fused | 1204 | 1 | 6.14% | 0.16% | 3.52% | 95.1% | 95.7% |

![Value errors](value_errors.png)

## Flag rules

Every rule on the 2138 values of the fresh split (thresholds as chosen on val; "+ duplicate": the classifier with `duplicate_label_mismatch` as a hard reason):

| rule | threshold | flagged | TP | FP | FN | TN | precision | recall | F1 | share flagged | wrong among unflagged | wrong overall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| tau | - | 302 | 180 | 122 | 2 | 1834 | 0.596 | 0.989 | 0.744 | 14.1% | 0.1% | 8.5% |
| tau + duplicate | - | 311 | 182 | 129 | 0 | 1827 | 0.585 | 1.000 | 0.738 | 14.5% | 0.0% | 8.5% |
| logistic regression | 0.973 | 105 | 53 | 52 | 129 | 1904 | 0.505 | 0.291 | 0.369 | 4.9% | 6.3% | 8.5% |
| logistic regression + duplicate | 0.973 | 115 | 56 | 59 | 126 | 1897 | 0.487 | 0.308 | 0.377 | 5.4% | 6.2% | 8.5% |
| decision tree | 0.973 | 269 | 175 | 94 | 7 | 1862 | 0.651 | 0.962 | 0.776 | 12.6% | 0.4% | 8.5% |
| decision tree + duplicate **(final)** | 0.973 | 278 | 177 | 101 | 5 | 1855 | 0.637 | 0.973 | 0.770 | 13.0% | 0.3% | 8.5% |

The final rule by chart type: bar: P 0.352, R 1.000, F1 0.520, checking 10.2% of the values catches 100.0% of the wrong ones; line: P 0.775, R 0.967, F1 0.861, checking 15.1% of the values catches 96.7% of the wrong ones.

![Confusion matrix](confusion_matrix.png)

![Precision and recall against the threshold](precision_recall.png)

## Time per chart

As the runs recorded them: DePlot median 11.8 s, mean 12.5 s (2 CPU threads); CV path median 11.8 s, mean 13.8 s (1 thread, OCR included unless its cache already held the chart, as for the splits read before). Both at below-normal priority, next to another job.

## The tau rule again on the original test split

Run before this evaluation and apart from it: [test_rerun.md](test_rerun.md) (`scripts/rerun_test_flags.py`).
