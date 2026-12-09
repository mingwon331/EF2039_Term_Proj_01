# Comparison kit: a general-purpose AI

Twenty charts of the fresh split (10 bar, 10 line, listed in `charts.csv`, images in
`images/`) to give a general-purpose AI (a chat assistant that accepts images). The five
charts of the WebPlotDigitizer kit are among them, so the app, the AI and a person with
WebPlotDigitizer can be compared on the same charts. The kit holds no ground truth.

## How to fill it

1. For each chart in `charts.csv`, open a new conversation, attach `images/<chart_id>.png`
   and send the prompt in [PROMPT.md](PROMPT.md), word for word.
2. Copy the CSV rows of the answer into `template.csv`, adding the chart id as the first
   column: `chart_id,series,x_label,value,seconds`. Put the seconds the answer took on the
   chart's first row (optional; leave it empty if you did not time it).
3. If the AI refuses or answers without a table, add no rows for that chart: it counts as
   unread.
4. Write down below which AI and version you used, and when.

| AI and version | date | notes |
|---|---|---|
| | | |

## How to score it

The scoring reads the ground truth from `data/generated/fresh` (generate it first with
`python scripts/generate_charts.py --splits fresh`), pairs the values with the same rules
as the model selection and prints the errors by chart type:

```bash
python comparisons/general_ai/score.py
```

The errors are % of each chart's y range: the capped mean counts a missing value as 100%,
and the coverage is the share of true values that got a value.
