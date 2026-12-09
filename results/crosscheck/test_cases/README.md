# Why a flag can be wrong in either direction

Each example below comes from the final test run. The generator saved the plotted table before rendering the image. The app saw only the image. The comparisons use the frozen 2% rule. The proposed changes are ideas to test on development data.

## False alarm on a grouped bar chart

![Six product categories with three bars per category, with the Asia bar for Product L just below 200 on a 0 to 500 axis](test_0010.png)

In the second category, Product L, the light-orange Asia bar ends just below 200. The source table gives **197**, and DePlot reports **197.58**. The difference is 0.58 units, or 0.116% of the true 500-unit range. The scorer aligns DePlot's misspelled category label `Prodier L` with Product L. This case concerns the numeric estimate.

The visible ticks read 500, 400, 300, 200, 100, 0. The literal OCR output was `500, 400, 300, 20, 100, 0`. Only the 200 tick lost a zero. During calibration, the candidate scale `50, 40, 30, 20, 10, 0` accommodated all six ticks by changing four literal readings. The true scale accommodated five literal readings. The consensus code ranks the total number of agreeing ticks first and uses the number of literal matches as a tie-breaker. The six-tick fit therefore won, with R² above 0.9999. The reader then measured the Asia bar as **19.70**. The app raised both disagreement and outside-axis warnings.

**Proposed change.** Compare the winning scale against a fit to the literal OCR readings. When the winning fit overrides several confident ticks and changes the scale by a factor of ten, re-read the conflicting tick using a wider crop. If there is still ambiguity, show the tick strip and request one axis confirmation for the chart. Validate the change on development charts with both integer and decimal ticks, then check whether it reduces false alarms without introducing new scale errors.

## Missed error on a line chart

![Three lines on a 6500 to 10500 axis. Product J is the third tick and Product I is the sixth.](test_0083.png)

The light-orange Plan line is at **8,569 for Product J** (third tick) and **8,025 for Product I** (sixth tick). DePlot gave both ticks the label Product I. The parser kept them as `Product I` and `Product I #2`. The first row therefore tells the user that Product I is **8,536**, an error of 511 units, or **12.775%** of the true 4,000-unit axis range.

The checker paired that first Product I row with the CV reading for **Product J, 8,556.49**. The difference was only **0.510%** of the calibrated axis range, so the row received no warning. At the actual Product I position, the CV path read **8,036.25**, under the OCR label `Product [`. The two numerical readings agreed at the third tick while the label on the reported table pointed to the sixth.

All three missed errors among emitted rows came from this one column. In addition to Plan, the unflagged Actual and Forecast entries for Product I were off by 2.225% and 5.975% of the true axis range, respectively.

**Proposed change.** Preserve the tick position and match method alongside each reported category. When a repeated AI label is paired with a different OCR label, flag the category and show the two tick crops. Let the user correct the label once for every series in that column. Evaluate duplicate-label detection on development charts, including charts with intentionally repeated labels, before testing the revised rule on fresh images.

## How to interpret the extra missing value in the report

On a different chart (`test_0067`), the evaluator could not assign a row to the true category Banana. Its numerical value, 0.60, does appear under DePlot's label `B`; the CV reader measured 0.59 under `Ranuna`. The extra miss in the last recall column counts a missing **category–value association** under the fixed matching rules. It does not imply that 0.60 was absent from the raw output.
