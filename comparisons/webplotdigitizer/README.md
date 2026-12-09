# Comparison kit: WebPlotDigitizer by hand

Five charts of the fresh split (2 bar, 3 line, listed in `charts.csv`, images in
`images/`) to digitize by hand with [WebPlotDigitizer](https://automeris.io/), the usual
manual tool. It measures what the app saves: the time a person needs per chart and the
accuracy they reach. The kit holds no ground truth.

## How to fill it

For each chart in `charts.csv`:

1. Start a timer, then load `images/<chart_id>.png` into WebPlotDigitizer.
2. Choose the plot type ("2D Bar Plot" for bar charts, "2D (X-Y) Plot" for line charts)
   and calibrate the y axis on two labelled ticks far apart.
3. Read every value of every series (automatic extraction or clicks, as you prefer).
4. Write one row per value into `template.csv`: `chart_id,series,x_label,value,seconds`,
   with the series name from the legend ("Series 1" without a legend) and the x label as
   printed. Stop the timer when the chart's last value is written, and put the seconds on
   the chart's first row.

A chart you give up on gets no rows: it counts as unread.

## How to score it

The scoring reads the ground truth from `data/generated/fresh` (generate it first with
`python scripts/generate_charts.py --splits fresh`), pairs the values with the same rules
as the model selection and prints the errors by chart type with the seconds per chart:

```bash
python comparisons/webplotdigitizer/score.py
```

The errors are % of each chart's y range: the capped mean counts a missing value as 100%,
and the coverage is the share of true values that got a value.
