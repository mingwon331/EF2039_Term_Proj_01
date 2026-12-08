# CV path on the train line charts

180 train line charts, read by `python scripts/evaluate_cv.py --chart-type line --split train`. The CV path never reads the ground truth; here it is used for scoring only: series are paired by color and categories by position, so a misread x label does not hide a right value. A value that was not read counts as an error of 100% of the y range.

OCR settings: y_scale=3.0, x_scale=2.0, padding_px=10, text_threshold=0.5, low_text=0.3, link_threshold=0.4, decoder=greedy (compared on train in [ocr_tuning_train.md](ocr_tuning_train.md)). This run: 20.04 s per chart on 2 CPU threads (cached OCR results take no time).

## Stages

| Stage | all |
|---|---|
| Charts (values) | 180 (3400) |
| Plot area: mean IoU with the true axes box | 0.995 |
| Plot area: IoU >= 0.95 | 100.0% |
| Tick labels read as the true value | 93.1% |
| Charts calibrated (>= 2 tick labels agree) | 100.0% |
| Calibration right (every tick within 0.5% of the range) | 95.6% |
| Calibration error at the true line vertices: median | 0.105% |
| Calibration error at the true line vertices: within 1% | 97.4% |
| Line points count right (charts) | 96.7% |
| x labels read right | 76.5% |
| **Values within 2% of the y range** | **96.5%** |
| Target | >= 80% |
| Result | **PASS** |
| Mean error (not read = 100%) | 4.02% |
| Seconds per chart | 20.04 |

## Failure types

The first stage at which a chart with at least one value off by more than 2% went wrong:

| First stage that went wrong | Charts | Values off |
|---|---|---|
| wrong calibration (tick labels misread) | 5 | 87 |
| marks missing or extra | 5 | 16 |
| mark position misread | 2 | 16 |

## Charts with values off

| Chart | Series | First stage that went wrong | Within 2% | Notes |
|---|---|---|---|---|
| train_0029 | 3 | wrong calibration (tick labels misread) | 0/27 |  |
| train_0223 | 1 | wrong calibration (tick labels misread) | 0/8 |  |
| train_0253 | 1 | wrong calibration (tick labels misread) | 0/9 |  |
| train_0295 | 1 | wrong calibration (tick labels misread) | 0/10 |  |
| train_0311 | 3 | wrong calibration (tick labels misread) | 0/33 |  |
| train_0081 | 2 | marks missing or extra | 20/22 |  |
| train_0107 | 3 | marks missing or extra | 20/24 |  |
| train_0125 | 3 | marks missing or extra | 10/15 |  |
| train_0219 | 2 | marks missing or extra | 18/20 |  |
| train_0263 | 3 | marks missing or extra | 36/39 |  |
| train_0063 | 2 | mark position misread | 13/26 |  |
| train_0189 | 2 | mark position misread | 13/16 |  |

Review grid: [review_lines.png](review_lines.png) (24 random train charts: plot area dashed blue, tick labels used green, rejected orange, detected marks black with their values, misses red with the true value).
