# Committed sample charts

Small chart set kept in the repository for tests, examples and the app's gallery. Every
chart has its image (`.png`), its ground truth (`.json`: series, x labels, values, axis
limits and ticks, plot area, mark pixels) and its data table (`.csv`).

- `sample_0000` to `sample_0011`: generated with
  `python scripts/generate_charts.py --seed 2039 --samples`, which also writes `index.csv`.
- `val_0092`: the demo chart, copied from the validation split. It is a grouped bar chart
  (two series) on a 0–2 axis on which DePlot drops decimal points (it reads 1.5 as 150 and
  1.07 as 107). The cross-check is meant to flag exactly these values. It is not listed in
  `index.csv`, so regenerating the samples does not remove it.
