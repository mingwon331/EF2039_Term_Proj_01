# Comparison kits

Two kits for comparing the app with other ways to get a chart's table, on charts of the
fresh split (drawn with seed 2040 after every rule had been chosen; see
[results/final_eval/README.md](../results/final_eval/README.md)):

- [webplotdigitizer/](webplotdigitizer/README.md): 5 charts (2 bar, 3 line) to digitize
  by hand with WebPlotDigitizer: time per chart and accuracy;
- [general_ai/](general_ai/README.md): 20 charts (10 bar, 10 line) to give a
  general-purpose AI with a fixed prompt ([PROMPT.md](general_ai/PROMPT.md)).

The five charts done by hand are among the twenty given to the AI. Each kit has the chart
list (`charts.csv`), the images, an empty template (`template.csv`: `chart_id, series,
x_label, value, seconds`) and a scoring script (`score.py`). The kits hold no ground truth:
the scoring scripts read it from `data/generated/fresh`, which
`python scripts/generate_charts.py --splits fresh` rebuilds. The kits themselves are
rebuilt, byte for byte, with `python scripts/make_comparison_kits.py`.
