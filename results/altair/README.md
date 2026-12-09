# The frozen pipeline on charts drawn with Vega-Altair

Run once, at commit `fc51987`, by `python scripts/evaluate_altair.py`. The 40 charts (20 bar, 20 line) were drawn by `scripts/make_altair_charts.py` (Vega-Altair, rendered by vl-convert, seed 2041) after every rule had been frozen, within the same scope as the matplotlib charts; nothing was chosen on them. The rules are the final evaluation's ([../final_eval/README.md](../final_eval/README.md)). The CV path found the chart type of 40 of the 40 charts.

**Headline (decision tree + duplicate): checking 69.3% of the values catches 100.0% of the wrong ones.** Of the values it leaves unflagged, 0.0% are wrong, against 0.2% of all values.

A value is **wrong** when DePlot's value misses the truth by more than 2% of the true y range (also when DePlot has no value for a true value, or a value with no true value). 0 true values have no row at all (DePlot and the CV path both missed them).

## Values: DePlot, the CV path and the fused table

Scored as in the final evaluation: the fused table takes the CV path's value where the final rule flags a value and the CV path has one, else DePlot's.

| chart type | table | true values | missing | mean | median | capped mean | within 2% | within 5% |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| All | DePlot | 559 | 0 | 0.24% | 0.16% | 0.24% | 99.8% | 100.0% |
| All | CV path | 559 | 406 | 0.56% | 0.13% | 72.78% | 26.1% | 26.3% |
| All | fused | 559 | 0 | 0.36% | 0.17% | 0.36% | 98.6% | 98.9% |
| bar | DePlot | 240 | 0 | 0.24% | 0.20% | 0.24% | 100.0% | 100.0% |
| bar | CV path | 240 | 87 | 0.56% | 0.13% | 36.61% | 60.8% | 61.3% |
| bar | fused | 240 | 0 | 0.50% | 0.20% | 0.50% | 97.1% | 97.5% |
| line | DePlot | 319 | 0 | 0.25% | 0.15% | 0.25% | 99.7% | 100.0% |
| line | CV path | 319 | 319 | nan% | nan% | 100.00% | 0.0% | 0.0% |
| line | fused | 319 | 0 | 0.25% | 0.15% | 0.25% | 99.7% | 100.0% |

![Value errors](value_errors.png)

## Flag rules

Every rule on the 622 values (thresholds as chosen on val):

| rule | threshold | flagged | TP | FP | FN | TN | precision | recall | F1 | share flagged | wrong among unflagged | wrong overall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| tau | - | 479 | 1 | 478 | 0 | 143 | 0.002 | 1.000 | 0.004 | 77.0% | 0.0% | 0.2% |
| tau + duplicate | - | 479 | 1 | 478 | 0 | 143 | 0.002 | 1.000 | 0.004 | 77.0% | 0.0% | 0.2% |
| logistic regression | 0.973 | 368 | 1 | 367 | 0 | 254 | 0.003 | 1.000 | 0.005 | 59.2% | 0.0% | 0.2% |
| logistic regression + duplicate | 0.973 | 368 | 1 | 367 | 0 | 254 | 0.003 | 1.000 | 0.005 | 59.2% | 0.0% | 0.2% |
| decision tree | 0.973 | 431 | 1 | 430 | 0 | 191 | 0.002 | 1.000 | 0.005 | 69.3% | 0.0% | 0.2% |
| decision tree + duplicate **(final)** | 0.973 | 431 | 1 | 430 | 0 | 191 | 0.002 | 1.000 | 0.005 | 69.3% | 0.0% | 0.2% |

The final rule by chart type: bar: P 0.000, R -, F1 0.000, checking 37.0% of the values catches - of the wrong ones; line: P 0.003, R 1.000, F1 0.006, checking 100.0% of the values catches 100.0% of the wrong ones.

![Confusion matrix](confusion_matrix.png)

## Time per chart

DePlot median 14.9 s (2 CPU threads); CV path median 4.7 s (1 thread, OCR included), both at below-normal priority, side by side.
