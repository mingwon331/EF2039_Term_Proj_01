# CV path on the train bar charts

180 train bar charts, read by `python scripts/evaluate_cv.py --chart-type bar --split train`. The CV path never reads the ground truth; here it is used for scoring only: series are paired by color and categories by position, so a misread x label does not hide a right value. A value that was not read counts as an error of 100% of the y range.

OCR settings: y_scale=3.0, x_scale=2.0, padding_px=10, text_threshold=0.5, low_text=0.3, link_threshold=0.4, decoder=greedy (compared on train in [ocr_tuning_train.md](ocr_tuning_train.md)). This run: 0.26 s per chart on 1 CPU threads (cached OCR results take no time).

## Stages

| Stage | single | grouped | all |
|---|---|---|---|
| Charts (values) | 60 (481) | 120 (2231) | 180 (2712) |
| Plot area: mean IoU with the true axes box | 0.995 | 0.995 | 0.995 |
| Plot area: IoU >= 0.95 | 100.0% | 100.0% | 100.0% |
| Tick labels read as the true value | 94.9% | 95.3% | 95.2% |
| Charts calibrated (>= 2 tick labels agree) | 100.0% | 100.0% | 100.0% |
| Calibration right (every tick within 0.5% of the range) | 95.0% | 98.3% | 97.2% |
| Calibration error at the true bar tops: median | 0.117% | 0.108% | 0.11% |
| Calibration error at the true bar tops: within 1% | 95.4% | 100.0% | 99.2% |
| Bars count right (charts) | 100.0% | 97.5% | 98.3% |
| x labels read right | 79.8% | 82.6% | 81.6% |
| **Values within 2% of the y range** | **95.4%** | **99.7%** | **99.0%** |
| Target | >= 90% | >= 80% |  |
| Result | **PASS** | **PASS** |  |
| Mean error (not read = 100%) | 2.62% | 0.21% | 0.64% |
| Seconds per chart | 0.3 | 0.24 | 0.26 |

## Failure types

The first stage at which a chart with at least one value off by more than 2% went wrong:

| First stage that went wrong | Charts | Values off |
|---|---|---|
| mark position misread | 3 | 4 |
| wrong calibration (tick labels misread) | 2 | 22 |
| marks missing or extra | 2 | 2 |

## Charts with values off

| Chart | Series | First stage that went wrong | Within 2% | Notes |
|---|---|---|---|---|
| train_0040 | 3 | mark position misread | 17/18 |  |
| train_0166 | 3 | mark position misread | 32/33 |  |
| train_0176 | 2 | mark position misread | 8/10 |  |
| train_0048 | 1 | wrong calibration (tick labels misread) | 0/12 |  |
| train_0348 | 1 | wrong calibration (tick labels misread) | 0/10 |  |
| train_0056 | 2 | marks missing or extra | 19/20 |  |
| train_0148 | 3 | marks missing or extra | 11/12 |  |

Review grid: [review_bars.png](review_bars.png) (24 random train charts: plot area dashed blue, tick labels used green, rejected orange, detected marks black with their values, misses red with the true value).
