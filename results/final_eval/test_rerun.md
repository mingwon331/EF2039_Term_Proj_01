# The frozen tau rule on the original test split, again

The first held-out evaluation ([test_flags.md](../crosscheck/test_flags.md), by my teammate, made on Linux with Python 3.12 and EasyOCR from PyPI) scored the tau rule (the reasons a-e at 2%) on the test split. Here the rule runs twice more in this repository's pinned environment (Windows 11, Python 3.10.22, EasyOCR 1.7.2 from its GitHub tag), from this machine's test charts and saved DePlot outputs, by `python scripts/rerun_test_flags.py` at commit `6cd0b9b`. No rule was changed because of either run.

## 1. My teammate's code here: reproduced exactly

Their code (commit `3607215`) ran in a separate worktree: `scripts/run_cv.py --split test` (the OCR read from this machine's cache) and `scripts/evaluate_test_flags.py`.

| chart type | run | charts | rows | TP | FP | FN | TN |
|---|---|---:|---:|---:|---:|---:|---:|
| All | published (Linux) | 120 | 2093 | 74 | 87 | 3 | 1929 |
| bar | published (Linux) | 60 | 870 | 26 | 44 | 0 | 800 |
| line | published (Linux) | 60 | 1223 | 48 | 43 | 3 | 1129 |
| All | my teammate's code here | 120 | 2093 | 74 | 87 | 3 | 1929 |
| bar | my teammate's code here | 60 | 870 | 26 | 44 | 0 | 800 |
| line | my teammate's code here | 60 | 1223 | 48 | 43 | 3 | 1129 |

Every count is the same, and the report is the same byte for byte.
The per-value records are the same in every column except `min_ocr_confidence` (298 of 2093 rows, up to 0.606 apart).
The lowest OCR confidence of a chart's ticks is not part of the tau rule; it is one of the learned flag rule's features.

## 2. The current code: a new result, not a reproduction

The same rule (the reason `duplicate_label_mismatch`, added later, taken out) with the code of this commit, on the same charts and DePlot outputs and on test CV readings made with the current CV code. The code around the rule changed since the first held-out evaluation:

- numeric x labels pair only with the same number (2001 never with 2004), in the cross-check and in the scoring against the truth
- a DePlot output counts as cut at its token limit by one rule everywhere (its tokens counted again)
- the CV path reads a y tick label again when keeping it would change the axis scale by a factor of 10
- large images are scaled down before both paths; 16-bit, one-channel and float images load correctly

The app used its validation-selected threshold of 2% of the calibrated y-axis range. A numeric DePlot estimate is wrong when its error exceeds 2% of the true y-axis range. Extra and missing entries follow the same matching rules as validation. Ground truth is used only for scoring. Counts are pooled by row.

| Chart type | Charts | Rows | Errors caught (TP) | False alarms (FP) | Missed errors (FN) | Correct, no flag (TN) | Precision | Recall | Unrepresented truth values | Recall incl. unrepresented |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| All | 120 | 2107 | 74 | 99 | 3 | 1931 | 42.8% | 96.1% | 1 | 94.9% |
| bar | 60 | 879 | 26 | 55 | 0 | 798 | 32.1% | 100.0% | 0 | 100.0% |
| line | 60 | 1228 | 48 | 44 | 3 | 1133 | 52.2% | 94.1% | 1 | 92.3% |

Precision is the fraction of flagged rows that are wrong. Recall is the fraction of wrong rows that are flagged. The last column also counts ground-truth values with no output row as missed errors. Chart types are ground-truth types for reporting.

False-positive rate among correct rows (FP divided by FP + TN): All: 4.9% (99/2030), bar: 6.4% (55/853), line: 3.7% (44/1177).

[Per-row results](test_rerun_values.csv) · [Reviewed failure cases](../crosscheck/test_cases/README.md)

Against the published counts: All rows: 2093 -> 2107; All FP: 87 -> 99; All TN: 1929 -> 1931; bar rows: 870 -> 879; bar FP: 44 -> 55; bar TN: 800 -> 798; line rows: 1223 -> 1228; line FP: 43 -> 44; line TN: 1129 -> 1133.
