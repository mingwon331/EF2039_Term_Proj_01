# Cross-check flags on val: choice of tau

Data: the val split, 120 charts (60 bar, 60 line). DePlot outputs from outputs/raw/deplot_val.jsonl (0 stopped at the token limit, 0 not parsed). CV readings by scripts/run_cv.py with the chart type found in the image (right for 120/120 charts).

A row is a DePlot value (with the CV value aligned to it, if any) or a value only the CV path found. It is **wrong** when the reported (DePlot) value misses the truth by more than 2% of the y range, when it has no true value, or when it is a true value DePlot missed and only the CV path has. It is **flagged** at tau when the two paths differ by more than tau % of the calibrated y range (reason a) or by any other reason: DePlot value outside the calibrated axis range (b), value found by one path only (c), DePlot output truncated or not parsed (d), weak calibration (e), a label DePlot repeated that is aligned with an OCR tick reading differently (duplicate_label_mismatch).

Rows: 2302 (2176 DePlot values, 126 found by the CV path only); wrong: 193 (8.4%). True values missing from both paths (no row, cannot be flagged): 0.

## Sweep

| tau (% of y range) | flagged | TP | FP | FN | TN | precision | recall | F1 |
|---|---|---|---|---|---|---|---|---|
| 0.5 | 636 | 182 | 454 | 11 | 1655 | 0.286 | 0.943 | 0.439 |
| 1 | 465 | 181 | 284 | 12 | 1825 | 0.389 | 0.938 | 0.550 |
| 1.5 | 431 | 180 | 251 | 13 | 1858 | 0.418 | 0.933 | 0.577 |
| 2 **(chosen)** | 394 | 177 | 217 | 16 | 1892 | 0.449 | 0.917 | 0.603 |
| 2.5 | 387 | 174 | 213 | 19 | 1896 | 0.450 | 0.902 | 0.600 |
| 3 | 384 | 171 | 213 | 22 | 1896 | 0.445 | 0.886 | 0.593 |
| 4 | 382 | 169 | 213 | 24 | 1896 | 0.442 | 0.876 | 0.588 |
| 5 | 382 | 169 | 213 | 24 | 1896 | 0.442 | 0.876 | 0.588 |
| 6 | 382 | 169 | 213 | 24 | 1896 | 0.442 | 0.876 | 0.588 |
| 7 | 382 | 169 | 213 | 24 | 1896 | 0.442 | 0.876 | 0.588 |
| 8 | 381 | 168 | 213 | 25 | 1896 | 0.441 | 0.870 | 0.585 |
| 10 | 378 | 167 | 211 | 26 | 1898 | 0.442 | 0.865 | 0.585 |

## Chosen: tau = 2%

The highest F1 on val (the larger tau on a tie). Confusion matrix:

| | wrong | right |
|---|---|---|
| flagged | 177 | 217 |
| not flagged | 16 | 1892 |

Unflagged values that are wrong: 0.8% (all values: 8.4%).

Rows by reason (a row may have several):

| reason | rows | of them wrong |
|---|---|---|
| disagreement | 114 | 55 (48.2%) |
| outside_axis | 73 | 23 (31.5%) |
| one_path | 262 | 112 (42.7%) |
| deplot_unparsed | 0 | 0 (-) |
| weak_calibration | 0 | 0 (-) |
| duplicate_label_mismatch | 20 | 12 (60.0%) |

By chart type (true type):

| chart type | rows | wrong | flagged | precision | recall |
|---|---|---|---|---|---|
| bar | 926 | 37 | 91 | 0.308 | 0.757 |
| line | 1376 | 156 | 303 | 0.492 | 0.955 |

## val_0092

| series | x label | DePlot | CV | true | flagged | reasons |
|---|---|---|---|---|---|---|
| Online | 1997 | 150.0 | 1.5056 | 1.5 | yes | disagreement, outside_axis |
| Online | 1998 | 0.42 | 0.4152 | 0.41 | no |  |
| Online | 1999 | 1.33 | 1.3326 | 1.33 | no |  |
| Online | 2000 | 107.0 | 1.0757 | 1.07 | yes | disagreement, outside_axis |
| Online | 2001 | 0.2 |  | 0.2 | yes | one_path |
| Online | 2002 | 1.45 |  | 1.45 | yes | one_path |
| Online | 2003 | 0.6 |  | 0.59 | yes | one_path |
| Online | 2004 | 0.52 | 0.5253 | 0.52 | no |  |
| Online | 2005 | 1.32 | 1.3221 | 1.32 | no |  |
| Retail | 1997 | 121.0 | 1.212 | 1.21 | yes | disagreement, outside_axis |
| Retail | 1998 | 168.0 | 1.4322 | 1.43 | yes | disagreement, outside_axis |
| Retail | 1999 | 164.0 | 1.6419 | 1.64 | yes | disagreement, outside_axis |
| Retail | 2000 | 0.45 | 0.4519 | 0.45 | no |  |
| Retail | 2001 | 0.94 |  | 0.94 | yes | one_path |
| Retail | 2002 | 151.0 |  | 1.52 | yes | outside_axis, one_path |
| Retail | 2003 | 130.0 |  | 1.3 | yes | outside_axis, one_path |
| Retail | 2004 | 109.0 | 1.0915 | 1.09 | yes | disagreement, outside_axis |
| Retail | 2005 | 168.0 | 1.6838 | 1.68 | yes | disagreement, outside_axis |
| Series 1 | 301 |  | 0.2003 |  | yes | one_path |
| Series 1 | 302 |  | 1.4532 |  | yes | one_path |
| Series 1 | 303 |  | 0.5935 |  | yes | one_path |
| Series 2 | 301 |  | 0.9447 |  | yes | one_path |
| Series 2 | 302 |  | 1.5213 |  | yes | one_path |
| Series 2 | 303 |  | 1.3011 |  | yes | one_path |

## With and without duplicate_label_mismatch

20 val rows have the reason; at the chosen tau 18 are flagged for it alone (10 of them wrong). The sweep without it:

| tau (% of y range) | flagged | TP | FP | FN | TN | precision | recall | F1 |
|---|---|---|---|---|---|---|---|---|
| 0.5 | 620 | 173 | 447 | 20 | 1662 | 0.279 | 0.896 | 0.426 |
| 1 | 447 | 171 | 276 | 22 | 1833 | 0.383 | 0.886 | 0.534 |
| 1.5 | 413 | 170 | 243 | 23 | 1866 | 0.412 | 0.881 | 0.561 |
| 2 **(chosen)** | 376 | 167 | 209 | 26 | 1900 | 0.444 | 0.865 | 0.587 |
| 2.5 | 369 | 164 | 205 | 29 | 1904 | 0.444 | 0.850 | 0.584 |
| 3 | 366 | 161 | 205 | 32 | 1904 | 0.440 | 0.834 | 0.576 |
| 4 | 364 | 159 | 205 | 34 | 1904 | 0.437 | 0.824 | 0.571 |
| 5 | 364 | 159 | 205 | 34 | 1904 | 0.437 | 0.824 | 0.571 |
| 6 | 364 | 159 | 205 | 34 | 1904 | 0.437 | 0.824 | 0.571 |
| 7 | 364 | 159 | 205 | 34 | 1904 | 0.437 | 0.824 | 0.571 |
| 8 | 363 | 158 | 205 | 35 | 1904 | 0.435 | 0.819 | 0.568 |
| 10 | 360 | 157 | 203 | 36 | 1906 | 0.436 | 0.813 | 0.568 |

| reasons | chosen tau | flagged | precision | recall | F1 |
|---|---|---|---|---|---|
| all | 2% | 394 | 0.449 | 0.917 | 0.603 |
| without duplicate_label_mismatch | 2% | 376 | 0.444 | 0.865 | 0.587 |

Rule: the reason is kept only if the val F1 does not drop with it: 0.603 with it, 0.587 without it, so it is **kept**.

Per-value records with the classifier features: results/crosscheck/val_values.csv and train_values.csv (train is not used to choose tau).
