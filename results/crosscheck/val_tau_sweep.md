# Cross-check flags on val: choice of tau

Data: the val split, 120 charts (60 bar, 60 line). DePlot outputs from outputs/raw/deplot_val.jsonl (0 stopped at the token limit, 0 not parsed). CV readings by scripts/run_cv.py with the chart type found in the image (right for 120/120 charts).

A row is a DePlot value (with the CV value aligned to it, if any) or a value only the CV path found. It is **wrong** when the reported (DePlot) value misses the truth by more than 2% of the y range, when it has no true value, or when it is a true value DePlot missed and only the CV path has. It is **flagged** at tau when the two paths differ by more than tau % of the calibrated y range (reason a) or by any other reason: DePlot value outside the calibrated axis range (b), value found by one path only (c), DePlot output truncated or not parsed (d), weak calibration (e).

Rows: 2277 (2176 DePlot values, 101 found by the CV path only); wrong: 189 (8.3%). True values missing from both paths (no row, cannot be flagged): 0.

## Sweep

| tau (% of y range) | flagged | TP | FP | FN | TN | precision | recall | F1 |
|---|---|---|---|---|---|---|---|---|
| 0.5 | 576 | 169 | 407 | 20 | 1681 | 0.293 | 0.894 | 0.442 |
| 1 | 403 | 167 | 236 | 22 | 1852 | 0.414 | 0.884 | 0.564 |
| 1.5 | 369 | 166 | 203 | 23 | 1885 | 0.450 | 0.878 | 0.595 |
| 2 **(chosen)** | 332 | 163 | 169 | 26 | 1919 | 0.491 | 0.862 | 0.626 |
| 2.5 | 325 | 160 | 165 | 29 | 1923 | 0.492 | 0.847 | 0.623 |
| 3 | 322 | 157 | 165 | 32 | 1923 | 0.488 | 0.831 | 0.614 |
| 4 | 320 | 155 | 165 | 34 | 1923 | 0.484 | 0.820 | 0.609 |
| 5 | 320 | 155 | 165 | 34 | 1923 | 0.484 | 0.820 | 0.609 |
| 6 | 320 | 155 | 165 | 34 | 1923 | 0.484 | 0.820 | 0.609 |
| 7 | 320 | 155 | 165 | 34 | 1923 | 0.484 | 0.820 | 0.609 |
| 8 | 319 | 154 | 165 | 35 | 1923 | 0.483 | 0.815 | 0.606 |
| 10 | 316 | 153 | 163 | 36 | 1925 | 0.484 | 0.810 | 0.606 |

## Chosen: tau = 2%

The highest F1 on val (the larger tau on a tie). Confusion matrix:

| | wrong | right |
|---|---|---|
| flagged | 163 | 169 |
| not flagged | 26 | 1919 |

Unflagged values that are wrong: 1.3% (all values: 8.3%).

Rows by reason (a row may have several):

| reason | rows | of them wrong |
|---|---|---|
| disagreement | 120 | 58 (48.3%) |
| outside_axis | 73 | 23 (31.5%) |
| one_path | 212 | 105 (49.5%) |
| deplot_unparsed | 0 | 0 (-) |
| weak_calibration | 0 | 0 (-) |

By chart type (true type):

| chart type | rows | wrong | flagged | precision | recall |
|---|---|---|---|---|---|
| bar | 907 | 37 | 49 | 0.449 | 0.595 |
| line | 1370 | 152 | 283 | 0.498 | 0.928 |

## val_0092

| series | x label | DePlot | CV | true | flagged | reasons |
|---|---|---|---|---|---|---|
| Online | 1997 | 150.0 | 1.5056 | 1.5 | yes | disagreement, outside_axis |
| Online | 1998 | 0.42 | 0.4152 | 0.41 | no |  |
| Online | 1999 | 1.33 | 1.3326 | 1.33 | no |  |
| Online | 2000 | 107.0 | 1.0757 | 1.07 | yes | disagreement, outside_axis |
| Online | 2001 | 0.2 | 0.2003 | 0.2 | no |  |
| Online | 2002 | 1.45 | 1.4532 | 1.45 | no |  |
| Online | 2003 | 0.6 | 0.5935 | 0.59 | no |  |
| Online | 2004 | 0.52 | 0.5253 | 0.52 | no |  |
| Online | 2005 | 1.32 | 1.3221 | 1.32 | no |  |
| Retail | 1997 | 121.0 | 1.212 | 1.21 | yes | disagreement, outside_axis |
| Retail | 1998 | 168.0 | 1.4322 | 1.43 | yes | disagreement, outside_axis |
| Retail | 1999 | 164.0 | 1.6419 | 1.64 | yes | disagreement, outside_axis |
| Retail | 2000 | 0.45 | 0.4519 | 0.45 | no |  |
| Retail | 2001 | 0.94 | 0.9447 | 0.94 | no |  |
| Retail | 2002 | 151.0 | 1.5213 | 1.52 | yes | disagreement, outside_axis |
| Retail | 2003 | 130.0 | 1.3011 | 1.3 | yes | disagreement, outside_axis |
| Retail | 2004 | 109.0 | 1.0915 | 1.09 | yes | disagreement, outside_axis |
| Retail | 2005 | 168.0 | 1.6838 | 1.68 | yes | disagreement, outside_axis |

Per-value records with the classifier features: results/crosscheck/val_values.csv and train_values.csv (train is not used to choose tau).
