# OCR settings for the y tick labels (train split)

60 train charts (every 6th, bars and lines), 369 ticks. A tick is read right when its label parses to the true tick value; a calibration is right when it puts every true tick within 0.5% of the y range of its value. Ground truth is used for scoring only.

| Setting | Ticks read right | Ticks unread | Charts calibrated | Calibration right | s/chart |
|---|---|---|---|---|---|
| default (y x3, pad 10, text 0.7, low 0.4) | 87.0% | 10.3% | 100.0% | 96.7% | 4.83 |
| y x2 | 82.1% | 15.4% | 96.7% | 93.3% | 2.42 |
| y x4 | 87.3% | 10.0% | 100.0% | 96.7% | 7.64 |
| no padding | 82.9% | 14.6% | 100.0% | 95.0% | 3.86 |
| text 0.5, low 0.3 | 91.3% | 5.1% | 100.0% | 96.7% | 4.78 |
| beam search | 87.0% | 10.3% | 100.0% | 96.7% | 4.85 |

## Choice

Lower detection thresholds (text 0.5, low 0.3) became the default in `OcrSettings`: they leave half as many ticks unread (5.1% against 10.3%) and read 91.3% of the ticks right against 87.0%, at the same calibration accuracy and speed. Upscaling by 4 is no better than by 3 and 60% slower; beam search changes nothing. The run used the tick-label reader from before the decimal-point alternatives (commit 7677ed6), so the absolute numbers are below those of the current reader; the comparison between settings stands.
