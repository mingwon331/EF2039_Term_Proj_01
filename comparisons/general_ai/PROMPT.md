# The prompt for a general-purpose AI

Give the AI one chart image and the text below, word for word. Use a new conversation for
every chart, so that no answer depends on an earlier chart.

```text
This image is a chart. Read its underlying data table: every series and every x-axis
label, with the value of each data point read on the y axis.

Answer with CSV only, no other text, with exactly these columns:
series,x_label,value

- series: the series name as the legend shows it ("Series 1" if there is no legend)
- x_label: the category or x-axis label exactly as printed under the axis
- value: the number read on the y axis, as a plain number (no units, no thousands
  separators)

Write one row per data point.
```
