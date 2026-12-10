# EF2039 Term Project 01 — Chart Digitizer

**Extract a table from a chart image and flag values that need a second look.**

**[Try the Chart Digitizer in Google Colab](https://colab.research.google.com/github/mingwon331/EF2039_Term_Proj_01/blob/main/notebooks/try_chart_digitizer.ipynb)**

Run the single code cell to open the Gradio app in your browser. Pick the first example or upload a chart, then select **Read chart**. Colab installs the dependencies in its own session. The first analysis downloads the models.

Select **Read chart** to run DePlot and an independent computer-vision reading.
The app automatically marks suspect values on the chart and explains each flag in the table.

![Gradio reads a grouped bar chart, marks suspect values, and filters the table to 7 flagged rows out of 24.](results/flagged-review.gif)

*Recorded with the final flag rule on `val_0092`. For Online in 1997, DePlot reads 150 on a 0–2 axis and the CV path measures 1.5056. The final view zooms in on that row. Two other decimal-point errors remain unflagged ([Limitations](#8-limitations)).*

**Contents:** [Idea](#1-idea) · [Model selection](#2-model-selection) ·
[Environment](#3-environment) · [Model analysis](#4-model-analysis) ·
[Development](#5-development) · [Distribution](#6-distribution) · [Results](#7-results) ·
[Limitations](#8-limitations) · [Course connections](#9-course-connections) ·
[Team and contributions](#10-team-and-contributions) · [Licenses](#11-licenses)

## 1. Idea

Charts in reports and papers often come without their data. A chart-to-table model such as
DePlot reads them well most of the time, but when it is wrong nothing says so: it can read
1.5 as 150 and write that into the table with the same confidence. This project reads every
chart twice, with two independent methods, and points at the values that need a second look:

1. **AI path**: a pretrained chart-to-table model (DePlot) writes the chart's table.
2. **CV path**: classical computer vision reads the same image on its own. EasyOCR reads
   the axis labels, least squares maps pixel rows to values, K-means separates the mark
   colors, and bar tops or line traces become values.
3. **Cross-check**: the two tables are aligned value by value, and every value gets its
   reasons to doubt it. A learned flag rule (a decision tree, with the duplicate-label
   reason as a hard reason) decides which values to flag.

On 120 fresh charts drawn after every rule was frozen, **checking 13.0% of the values
catches 97.3% of the wrong ones** (a value is wrong when DePlot is more than 2% of the y
range off). Of the values left unflagged, 0.3% are wrong, against 8.5% of all values
([Results](#7-results)). On 40 charts drawn with another library (Vega-Altair) DePlot stays
accurate, but the CV path does not, and most values get flagged
([Results](#charts-from-another-library-vega-altair)).

Scope:

- Vertical bar charts (single series or grouped, up to 3 series) and line charts (1–3 series)
- No value labels on the marks
- Digital chart images (not photos of screens or paper)
- Linear y axis with numeric tick labels

## 2. Model selection

Three pretrained chart-to-table models were candidates for the AI path; EasyOCR reads
the tick labels of the CV path. Licenses were checked on each model card
([Licenses](#11-licenses)).

| Model | Role | Source |
|---|---|---|
| DePlot | chart-to-table candidate (**chosen**) | [google/deplot](https://huggingface.co/google/deplot) |
| UniChart (base, 960 px) | chart-to-table candidate | [ahmed-masry/unichart-base-960](https://huggingface.co/ahmed-masry/unichart-base-960) |
| OneChart | chart-to-table candidate; its code needs a CUDA GPU, so it runs on Colab | [kppkkp/OneChart](https://huggingface.co/kppkkp/OneChart) |
| EasyOCR | reads axis tick labels (CV path) | [JaidedAI/EasyOCR](https://github.com/JaidedAI/EasyOCR) |

Model revisions are pinned: DePlot `6e76d62`, UniChart `e145bd5`, OneChart `79212de`
(Hugging Face commits).

DePlot and UniChart were scored on all 120 validation charts (60 bar, 60 line, CPU). The
error of a value is |predicted − true| as a percentage of the chart's y-axis range. Full
tables, per-value errors and the chart:
[results/model_selection/README.md](results/model_selection/README.md).

| Model | Parse success | Coverage | Capped mean | Mean error | Median error | Within 2% | Within 5% | Seconds per chart |
|---|---|---|---|---|---|---|---|---|
| DePlot | 100.0% | 97.6% | 4.53% | 32.86% | 0.17% | 93.0% | 93.7% | 13.5 |
| UniChart | 99.2% | 94.7% | 11.48% | 24.72% | 0.25% | 72.4% | 78.7% | 17.3 |

**Decision: DePlot is the AI path.** The selection rule ranks by the capped mean error
(each error capped at 100% of the y range, a missing value counted as 100%) among the
models that parse at least 90% of the charts; within 0.5 percentage points the faster model
wins. UniChart stays in the report as the comparison. The plain mean, the median and the
within-2% / 5% shares are reported as other criteria.

**Rule change:** the rule first ranked by the plain mean, which chose UniChart. It was
changed after the validation results had been seen: on `val_0092` (a 0–2 axis) DePlot
dropped decimal points (1.5 read as 150, 1.07 as 107), and that one chart held about 90%
of DePlot's summed error. Model selection used validation data. The later held-out evaluation used the
frozen DePlot and cross-check settings. `val_0092` is kept in `data/samples/` as the demo chart. Any later OneChart comparison should use validation data; the test results below
belong to this frozen DePlot configuration.

OneChart needs a CUDA GPU: open `notebooks/onechart_val_colab.ipynb` in Colab
([Open in Colab](https://colab.research.google.com/github/mingwon331/EF2039_Term_Proj_01/blob/main/notebooks/onechart_val_colab.ipynb)) with a GPU runtime. It downloads the exact validation charts
from the `v0.1` release (`val_charts_v0.1.zip`), checks every file against
`data/val_charts_v0.1.sha256`, runs OneChart with its reliability check on all 120 charts
and downloads `onechart_val_raw.json`. Then, locally:

```bash
python scripts/import_onechart_results.py --input path/to/onechart_val_raw.json
python scripts/evaluate_models.py
```

The zip and its list are made with `python scripts/make_split_release.py --split val --tag v0.1`
and the zip is attached to the release with `gh release upload`.

## 3. Environment

Conda (recommended; CPU only):

```bash
conda env create -f environment.yml
conda activate ef2039-chart
pytest
```

Two environment files:

- `environment.yml` — the short file to create the environment from: Python 3.10 and the
  pinned pip packages (the same list as `requirements.txt`).
- `environment.lock.yml` — the full environment as tested, every conda and pip package
  with its exact version, made with `conda env export --no-builds` (the local `prefix:`
  line removed, the PyTorch CPU wheel index added, EasyOCR from its GitHub tag as in
  `requirements.txt`). `conda env create -f environment.lock.yml` rebuilds exactly that
  environment.

Without conda, a virtual environment with the same pip packages also works:

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

EasyOCR is installed from its GitHub source at the latest release tag **v1.7.2**
(`git+https://github.com/JaidedAI/EasyOCR.git@v1.7.2`, commit `c4f3cd7`), not from PyPI,
so that the model is reproduced from source. Model weights are downloaded on first use to
the default caches (`~/.cache/huggingface`, `~/.EasyOCR`).

A fresh clone was checked the way a newcomer starts (commit `cb97e9d`):
`conda env create -f environment.yml` under a new name, then `pytest` (403 passed, 1
expected failure), the command line on `data/samples/val_0092.png` (24 values, 7 flagged,
as in [Distribution](#6-distribution)) and the generator for the 12 samples (byte-identical
to the committed ones). Nothing had to be fixed. The command line prints four harmless
warnings: the Hugging Face Hub about unauthenticated requests, transformers about
`max_length`, PyTorch about quantized tensors inside EasyOCR, and PyTorch's data loader
about `pin_memory` without a GPU. The model weights were already in the caches, so the first download (DePlot about 1.1 GB) was
not part of the check.

Tested on Windows 11, CPU only:

| Package | Version |
|---|---|
| Python | 3.10.22 |
| torch | 2.14.1+cpu |
| transformers | 5.20.2 |
| easyocr | 1.7.2 (GitHub tag v1.7.2) |
| scikit-learn | 1.7.2 |

Every model runs on the CPU with half of the physical cores at below-normal priority.

**DePlot is very slow on the CPU.** DePlot's configuration on the Hugging Face Hub
switches the key/value cache off (`text_config.use_cache: false`), so every new token
recomputes attention over all earlier tokens and image patches. The runner passes
`use_cache=True` to `generate()`: the output is the same, and inference went from
21–298 s per chart on the samples (mean 102 s) to 13.5 s per chart on the 120 validation
charts (CPU, 4 threads).

## 4. Model analysis

[docs/model_analysis.md](docs/model_analysis.md) describes every model in the course
template (input, output, model, key functionality, architecture, with a diagram each),
checked against the installed source code. `python scripts/count_parameters.py` measures
the parameter counts it quotes from the weight files.

| Model | What it does here | Parameters |
|---|---|---:|
| DePlot (Pix2Struct encoder-decoder Transformer) | chart image to text table | 282,285,696 |
| EasyOCR CRAFT detector (VGG16-BN + U-Net) | finds the words of the axis labels | 20,770,466 |
| EasyOCR recognizer (CNN + BiLSTM + CTC) | reads them | 3,781,345 |
| Least squares with RANSAC (ours) | pixel row to value | 2 per chart |
| K-means (ours) | mark colors | one center per color |
| Decision tree, depth 4 (ours) | which values to flag | 31 nodes |

## 5. Development

```mermaid
flowchart LR
    IMG[Chart image] --> AI["AI path<br/>DePlot: chart to table"]
    IMG --> CV["CV path<br/>EasyOCR tick labels → least squares (RANSAC)<br/>K-means mark colors → bar heights / line traces"]
    AI --> CHECK{"Cross-check<br/>reasons to doubt each value"}
    CV --> CHECK
    CHECK --> RULE["Flag rule<br/>decision tree on the cross-check features<br/>+ the duplicate-label reason"]
    RULE --> OUT["Data table<br/>each value flagged / not flagged, with its score"]
```

![The pipeline on val_0092: input, plot area and ticks, calibration, marks, DePlot's table, flags](docs/assets/pipeline_val_0092.gif)

### Synthetic dataset

Charts with exactly known values are generated with matplotlib, so every reader can be
scored against the truth.

- **600 charts** from seed 2039: train 360 / val 120 / test 120 (6:2:2). Each split is half
  bar charts and half line charts, with 1, 2 and 3 series equally often.
- **A fresh split** of 120 charts (60 bar, 60 line) from its own seed 2040, drawn after the
  test split had been looked at, for the final evaluation. The generator refuses any other
  seed for it.
- **Randomized**: number of categories (bars 3–12) or points (lines 5–15), series count
  (grouped bars when > 1), value range (0–1 up to 0–50,000; line charts may start above
  zero), tick spacing, figure size and aspect, dpi 72–150, font family and size, color
  palettes (sometimes similar hues), grid, legend position, title and axis labels, word or
  year x labels, rotated x labels. Never value labels; linear y axis; vertical bars.
- **Ground truth** per chart (`.json` + `.csv`): chart type, series names, x labels, values,
  y-axis limits and ticks, series colors, image size, the plot-area box in image pixels and
  the pixel position of every mark (bar top centers, line vertices).

Each chart is seeded from (seed, split, index), so any split can be rebuilt on its own and
comes out identical. Rules were chosen on train and val only. Test was scored for the
first held-out evaluation (and later re-run, with no rule changed, to check that it
reproduces), and fresh once, for the final evaluation.

**Altair charts.** 40 more charts (20 bar, 20 line) come from a second plotting library,
Vega-Altair: `scripts/make_altair_charts.py` draws them (seed 2041, in an environment of
their own) within the same scope, after every rule was frozen. The generator above does
not draw them, and its ranges do not hold for them: bars have 3–10 categories and lines
5–12 points, tick values stay below 1,000, and their ground truth has no plot-area box or
mark pixels.

### CV path

The classical path reads a chart without any learned table model, only EasyOCR for the
tick-label text (`chart_digitizer/cv_path/`):

1. **Plot area** from the axis lines (the tick labels when there are none), and the tick
   marks on both axes.
2. **y tick labels** read by EasyOCR (digits only; a label that lost its decimal point
   also gets decimal alternatives), then a **calibration** value = slope × row + intercept
   by least squares with RANSAC over the labels that agree (R², residuals and the ticks
   used are kept).
3. **Mark colors** by K-means on the plot area. Bars: the colors of runs standing on the
   baseline. Lines: grid lines, anti-aliasing blends, light gray furniture and the edge
   pixels of darker lines are dropped.
4. **Values**. Bars: each bar's top edge through the calibration, grouped bars ordered by
   color. Lines: each series' color mask (legend entries cut out, found from the words
   EasyOCR reads in the plot area) is fitted with a straight line between neighbouring x
   positions (RANSAC), and the value at an x position is where the two fits meet.
5. **x labels** read by EasyOCR below each tick mark (or each bar group), also when they
   are rotated by 90 degrees.

`read_chart` reads a chart whose type is not given: as bars if at least two bars stand on
the baseline (a single one can be a line touching it), else as lines. It never reads the
ground truth.

When one label that lost a digit lets the decimal points put back on the others win with a
scale ten times too small, the conflicting labels are read again on their own
(`calibration.scale_conflict`).

### Cross-check and flag rule

Every value of DePlot's table is checked against the CV reading of the same image
(`chart_digitizer/crosscheck/`). The two tables are aligned first: series by the pairing
with the lowest total disagreement (the CV path only knows "Series 1", "Series 2", ...),
points by x label, then similar label, then by order when as many points are left on both
sides; two different numbers never pair (2001 is not 2004, however similar). A value gets
a **reason** to doubt it when

- a) DePlot and the CV path differ by more than **τ** (% of the calibrated y range),
- b) DePlot's value lies outside the calibrated axis range (2% margin) — this catches
  `val_0092`, where DePlot reads 1.5 as 150,
- c) only one of the two paths found it,
- d) DePlot's output stopped at its token limit or could not be parsed,
- e) the calibration is weak (fewer than 2 ticks, or R² below 0.999). The R² is taken
  over the ticks the calibration kept, which lie within 1.5 px of its line, so it is about
  1 by construction: in practice (e) fires only when there is no calibration. A wrong
  calibration whose misread ticks agree with each other is caught by a) and b) only; the
  number of ticks used is a feature for the learned classifier.
- f) a label DePlot repeated is aligned with an OCR tick that reads differently
  (`duplicate_label_mismatch`, see [Distribution](#6-distribution)).

The **flag rule** decides which values to flag. Two rules of reasons were compared on val
with four learned ones:

- the tau rule (reasons a–e) and tau + duplicate (a–f);
- a logistic regression and a decision tree of depth 4, each alone and with
  `duplicate_label_mismatch` as a hard reason ("+ duplicate": a value with it is flagged
  whatever its score, as under the tau rule).

The classifiers see an explicit allowlist of cross-check features: the disagreement, R²,
ticks used, the lowest OCR confidence, the size mismatch of the two tables, truncation,
outside the axis, found by one path, the repeated-label reason, the share of x labels read,
the chart type and the series counts. The ground-truth columns are refused, and a test
checks it. Both were fitted on train with balanced classes; each threshold was chosen on
val by F1; the rule with the highest val F1 is the app's: **decision tree + duplicate**
([Results](#flag-rules-chosen-on-val)). The app shows its **score** beside the reasons:
higher means more suspect, but with balanced classes it is not a probability.

### Git history

Work went through feature branches and pull requests into `main`, merged with merge
commits; tags mark the milestones.

| Pull request | Branch | What | Tag |
|---|---|---|---|
| [#1](https://github.com/mingwon331/EF2039_Term_Proj_01/pull/1) | `feat/env-skeleton` | project skeleton and pinned CPU environment | |
| [#2](https://github.com/mingwon331/EF2039_Term_Proj_01/pull/2) | `feat/synthetic-charts` | synthetic chart generator with exact ground truth | |
| [#3](https://github.com/mingwon331/EF2039_Term_Proj_01/pull/3) | `feat/model-runners` | model runners: EasyOCR, DePlot, UniChart, OneChart (Colab) | |
| [#4](https://github.com/mingwon331/EF2039_Term_Proj_01/pull/4) | `exp/model-selection` | model selection for the AI path | `v0.1` |
| [#5](https://github.com/mingwon331/EF2039_Term_Proj_01/pull/5) | `fix/day1-followups` | number parsing, truncation, fuzzy matching, capped-mean selection | |
| [#6](https://github.com/mingwon331/EF2039_Term_Proj_01/pull/6) | `feat/cv-bars` | CV path for bar charts, evaluated on train | `v0.2` |
| [#7](https://github.com/mingwon331/EF2039_Term_Proj_01/pull/7) | `feat/cv-lines` | CV path for line charts, evaluated on train | |
| [#8](https://github.com/mingwon331/EF2039_Term_Proj_01/pull/8) | `feat/crosscheck` | cross-check of DePlot with the CV path, τ chosen on val | `v0.3` |
| [#9](https://github.com/mingwon331/EF2039_Term_Proj_01/pull/9) | `feat/app` | Gradio app and command line | `v0.4` |
| [#10](https://github.com/mingwon331/EF2039_Term_Proj_01/pull/10) | `feat/flagged-review` | flagged-only review in the app | |
| [#11](https://github.com/mingwon331/EF2039_Term_Proj_01/pull/11) | `eval/held-out-flags` | the frozen flag rule on the 120 held-out test charts | |
| commit `3607215` | `main` | the duplicate-label warning (`duplicate_label_mismatch`) | |
| [#12](https://github.com/mingwon331/EF2039_Term_Proj_01/pull/12) | `final/rules-and-evaluation` | frozen rules, learned flag rule, final evaluation on the fresh split | `v0.5` |
| [#13](https://github.com/mingwon331/EF2039_Term_Proj_01/pull/13) | `docs/release` | model analysis, pipeline GIF, this README, reproducibility check, release | `v1.0` |

### Repository layout

```
app.py             Gradio app (python app.py)
chart_digitizer/   Python package
  synth/           synthetic chart generator with exact ground truth
  ai_path/         runners for pretrained chart-to-table models
  eval/            matching predictions to ground truth, error metrics, flag scoring
  cv_path/         classical computer-vision path: plot area, OCR, calibration, bars, lines
  crosscheck/      cross-check of the two paths: alignment, flag reasons, features, flag rule
  digitize.py      one chart through both paths and the cross-check (used by app.py and cli.py)
  cli.py           command line: python -m chart_digitizer.cli chart.png --out table.csv
scripts/           command-line entry points
models/            the learned flag rule (models/flag_classifier; other weights stay in caches)
notebooks/         Colab notebook for OneChart (needs a CUDA GPU)
tests/             pytest tests
comparisons/       kits to compare the app with WebPlotDigitizer and a general-purpose AI
docs/              the model analysis and the pipeline GIF
data/samples/      small committed sample set and the demo chart val_0092 (see its README)
data/*.sha256      SHA-256 lists of released chart zips (checked by the Colab notebook)
results/           committed summary tables and figures (raw dumps stay out of git)
```

## 6. Distribution

Install the environment ([Environment](#3-environment)), then, from the repository root:

```bash
python app.py                                             # Gradio app on http://127.0.0.1:7860 (open it yourself)
python -m chart_digitizer.cli chart.png --out table.csv   # command line; --overlay overlay.png also saves the overlay
```

The [v1.0 release](https://github.com/mingwon331/EF2039_Term_Proj_01/releases/tag/v1.0)
also has the charts of every split with their ground truth (one zip) and the flag-rule
files.

The app and the command line run both paths on one chart and cross-check them. The models
load on first use (DePlot from the Hugging Face cache, EasyOCR from its model folder) and
run on half the CPU cores at below-normal priority. On a laptop CPU the first chart takes
about 40 s (the models load) and every further one about 18 s, most of it DePlot.

The app takes an uploaded chart (or one of the examples from `data/samples/`, `val_0092`
first) and shows:

- the **overlay**: the plot area (dashed blue), the y ticks used for the calibration
  (green), what the CV path read (black bar outlines or line points with their values) and
  every **flagged value as a red x**, labelled with the value DePlot gave;
- the **table**: series, the AI and OCR category labels side by side, the unique row key,
  DePlot value, CV value, difference (% of the calibrated
  y range), flagged, reasons, and the flag rule's score;
- the table as a **CSV download**.

Select **Show flagged values only** to inspect the rows that need a second look.
Compare the DePlot and CV readings against the original chart and check the reason
in each row. Clear the checkbox to see all values again. Both views use the same
analysis, and **Download full table (CSV)** includes every extracted row.

To reproduce the duplicate-label warning, upload [the Product I/J chart](results/crosscheck/test_cases/test_0083.png)
and select **Read chart**, then **Show flagged values only**. Look for `Product I` under
`ai_label` beside `Product J` under `ocr_label`. DePlot repeated Product I in two
different chart positions. The app adds `duplicate_label_mismatch` to an aligned row when
its repeated AI text conflicts with the OCR tick, even when the numeric difference is below
2%. Capitalization and whitespace alone do not cause a warning. A missing OCR tick stays
blank. The `x_label` column retains the unique key (for example, `Product I #2`).

On the sample `val_0092`, DePlot reports 150 for Online in 1997. The bar height and
axis ticks give approximately 1.51 on a 0–2 axis. The cross-check flags this row for
disagreement and for a value outside the axis range. Seven of the twenty-four rows receive
flags before the review filter is switched on.

The command line writes the same table as CSV and prints the flagged values with their
reasons and score. Both say what went wrong, if anything (DePlot's output not readable or
cut at its token limit, what the CV path could not find); the command line exits with
code 1 when neither path read a value.

### Commands that reproduce every result

From the repository root, in the `ef2039-chart` environment. Raw outputs go to `outputs/`
(not committed); each script writes the committed files named beside it.

```bash
python scripts/generate_charts.py --seed 2039              # train/val/test -> data/generated/
python scripts/generate_charts.py --splits fresh           # the fresh split (its seed 2040 is fixed)
python scripts/generate_charts.py --seed 2039 --samples    # the committed samples in data/samples/
python scripts/run_chart_model.py --model deplot --split val      # also --split train, test, fresh
python scripts/run_chart_model.py --model unichart --split val
python scripts/evaluate_models.py                          # results/model_selection/
python scripts/tune_cv_ocr.py --every 6                    # results/cv_path/ocr_tuning_train.md (OCR settings, train)
python scripts/evaluate_cv.py --chart-type bar --split train      # results/cv_path/bars_train_eval.md
python scripts/evaluate_cv.py --chart-type line --split train     # results/cv_path/lines_train_eval.md
python scripts/run_cv.py --split val                       # CV readings -> outputs/cv/ (also train, test, fresh)
python scripts/crosscheck.py                               # results/crosscheck/ (tau on val; train and val records)
python scripts/train_flag_classifier.py                    # models/flag_classifier/, results/flag_classifier/
python scripts/evaluate_test_flags.py                      # the first held-out evaluation -> outputs/test_flags/
python scripts/rerun_test_flags.py --teammate-run <dir>    # results/final_eval/test_rerun.md (see its docstring)
python scripts/evaluate_final.py --readings-commit <commit> # results/final_eval/ (the one fresh run; below)
python scripts/make_altair_charts.py                       # 40 Vega-Altair charts, in their own environment (see the script)
python scripts/run_chart_model.py --model deplot --split altair --data data/generated/altair
python scripts/run_cv.py --split altair --data data/generated/altair
python scripts/evaluate_altair.py                          # results/altair/ (the one Altair run)
python scripts/make_comparison_kits.py                     # comparisons/
python scripts/count_parameters.py                         # parameter counts of docs/model_analysis.md
python scripts/make_pipeline_gif.py                        # docs/assets/pipeline_val_0092.gif
```

`evaluate_final.py` scores the CV readings only if the CV code, `scripts/run_cv.py`
included, has not changed since the commit they were made at: give `--readings-commit` the
commit you ran `run_cv.py --split fresh` at. The committed run used readings made at
`b409d0a`. v1.0 added the `--data` option to `run_cv.py`, so readings made before it are
scored again only from a checkout of `v0.5`.

`--limit N` reads only the first N charts of a split (the first 2k are k bar and k line
charts). Every chart-to-table runner returns the raw model text, the parsed table
(series → x label → value) and the inference time; runs append one JSON record per chart
to `outputs/raw/<model>_<split>.jsonl`, so they can be resumed. DePlot writes at most 512
tokens; an output that stops there instead of at its end token is marked truncated, and its
last row, which may be cut, is dropped.

## 7. Results

All errors are |reported − true| as a percentage of the chart's true y range; a value is
**wrong** when it is more than 2% off, has no true value, or is a true value DePlot missed.

### Model selection (val)

DePlot: 93.0% of the values within 2%, capped mean error 4.53%, 13.5 s per chart. UniChart:
72.4%, 11.48% and 17.3 s ([Model selection](#2-model-selection)).

### CV path stages (train)

Stage-by-stage evaluation on the train split (ground truth used for scoring only; a value
not read counts as 100% off):

| Values within 2% of the y range | Charts (values) | Result | Target |
|---|---|---|---|
| Bars, single series | 60 (481) | **95.4%** | >= 90% **PASS** |
| Bars, grouped | 120 (2231) | **99.7%** | >= 80% **PASS** |
| Lines | 180 (3400) | **97.6%** | >= 80% **PASS** |

Full stage tables, failure types and review grids:
[bars](results/cv_path/bars_train_eval.md) ([grid](results/cv_path/review_bars.png)),
[lines](results/cv_path/lines_train_eval.md) ([grid](results/cv_path/review_lines.png)).
Main failures: tick labels misread by OCR (often small serif digits that lose a digit) give a
wrong calibration whose misreadings still lie on one line (2 train bar and 3 line charts),
and a legend that covers a mark hides it. The scale re-read fixed 3 of 5 train charts whose
labels lost a digit and changed no val chart.

### Cross-check: τ on val

τ was chosen on the validation split. Flagged against wrong over τ = 0.5–10%
([results/crosscheck/val_tau_sweep.md](results/crosscheck/val_tau_sweep.md)):
τ = **2%** has the highest F1: precision **0.449**, recall **0.917**, F1 **0.603**
(177 of the 193 wrong values flagged, and 217 of the 2109 right ones). A value left
unflagged is wrong 0.8% of the time, against 8.4% over all values. The reason f)
(`duplicate_label_mismatch`) raises F1 from 0.587 to 0.603, so it is kept. Most false
alarms come from charts the CV path itself misreads (a tick label misread by a factor of
10 scales its calibration, or a mark or x label it did not find).

### Flag rules chosen on val

Fitted on the 6,434 train values (656 wrong); thresholds and the final rule chosen on the
2,302 val values (193 wrong, 8.4%). Full report with the tree's rules and the
logistic-regression coefficients: [results/flag_classifier/README.md](results/flag_classifier/README.md).

| Rule | Threshold | Precision | Recall | F1 | Share flagged | Wrong among unflagged |
|---|---:|---:|---:|---:|---:|---:|
| tau | – | 0.444 | 0.865 | 0.587 | 16.3% | 1.3% |
| tau + duplicate | – | 0.449 | 0.917 | 0.603 | 17.1% | 0.8% |
| logistic regression | 0.973 | 0.697 | 0.513 | 0.591 | 6.2% | 4.4% |
| logistic regression + duplicate | 0.973 | 0.681 | 0.565 | 0.618 | 7.0% | 3.9% |
| decision tree | 0.973 | 0.617 | 0.767 | 0.684 | 10.4% | 2.2% |
| **decision tree + duplicate (final)** | 0.973 | 0.612 | 0.819 | **0.701** | 11.2% | 1.7% |

The two "+ duplicate" rules joined the comparison after the review of
[#12](https://github.com/mingwon331/EF2039_Term_Proj_01/pull/12) had found that the tree
flagged only 2 of the 20 val values with `duplicate_label_mismatch`. They were still
chosen on val, before the fresh split was scored. With the final rule, the fused value
(the CV value where a value is flagged and the CV path has one, else DePlot's) is within
2% for 95.7% of the val values, against 93.0% for DePlot alone.

### Held-out evaluation

[Final test results](results/crosscheck/test_flags.md) evaluate the frozen rules before the
duplicate-label warning was added. They report caught errors, false alarms
and missed errors for bar and line charts. [Two failure cases](results/crosscheck/test_cases/README.md)
compare the original images with ground truth and both readings. The fraction of errors caught
is reported both for visible table rows and for all errors including omissions without a row.

To reproduce from the repository root with the project environment, run:

```bash
python scripts/generate_charts.py --seed 2039 --splits test
python scripts/run_chart_model.py --model deplot --split test --threads 2
python scripts/run_cv.py --split test --threads 1
python scripts/evaluate_test_flags.py
```

Use a clean checkout when regenerating images with a different rendering environment because
the model runner resumes by chart ID. Keep test records out of training and threshold selection.
The frozen rule uses 2% of the calibrated y range for disagreement; the independent scoring
tolerance is 2% of the true y range.

The published test run used Linux, Python 3.12, CPU PyTorch 2.14.1, Transformers 5.20.2,
Matplotlib 3.10.9 and EasyOCR 1.7.2 (PyPI release). For this run the images were processed in batches through
the same DePlot runner and CV reader as the serial commands above. Rendering and OCR can vary across
platforms. The two failure-case images in the report are the actual evaluated PNGs.

**Reproduced in the pinned environment.** With the code of that evaluation (commit
`3607215`) on this repository's environment (Windows 11, Python 3.10, EasyOCR from its
GitHub tag), the report comes out the same byte for byte. The per-value records differ only
in the lowest OCR confidence (298 of 2,093 rows), which the tau rule does not use
([test_rerun.md](results/final_eval/test_rerun.md), `scripts/rerun_test_flags.py`). Since
v0.5, `scripts/evaluate_test_flags.py` writes to `outputs/test_flags/`, so the committed
results above are not overwritten. With the current code (numeric labels, truncation, the
scale re-read), the same rule gives TP 74, FP 99, FN 3 and TN 1,931 on test: a new result,
not a reproduction.

### Final evaluation on the fresh split

Every rule was frozen on train and val before the fresh split (seed 2040) was scored, once,
at commit `e341844` ([results/final_eval/README.md](results/final_eval/README.md), with the
confusion matrix, precision and recall against the threshold, and the error distributions).

**Checking 13.0% of the values catches 97.3% of the wrong ones** (decision tree +
duplicate): 177 of 182 wrong values flagged, with 101 false alarms among 1,956 right ones.
Of the values left unflagged, 0.3% are wrong, against 8.5% of all values.

| Rule | Precision | Recall | F1 | Share flagged | Wrong among unflagged |
|---|---:|---:|---:|---:|---:|
| tau | 0.596 | 0.989 | 0.744 | 14.1% | 0.1% |
| tau + duplicate | 0.585 | 1.000 | 0.738 | 14.5% | 0.0% |
| logistic regression | 0.505 | 0.291 | 0.369 | 4.9% | 6.3% |
| logistic regression + duplicate | 0.487 | 0.308 | 0.377 | 5.4% | 6.2% |
| decision tree | 0.651 | 0.962 | 0.776 | 12.6% | 0.4% |
| **decision tree + duplicate (final)** | 0.637 | 0.973 | 0.770 | 13.0% | 0.3% |

By chart type, the final rule checks 10.2% of the bar values and catches all of their wrong
ones (precision 0.352), and checks 15.1% of the line values and catches 96.7% (precision
0.775). On fresh the duplicate reason added 2 caught errors and 7 false alarms. The plain
tree and the plain tau rule therefore did slightly better than their "+ duplicate" versions.
Logistic regression's threshold did not carry over (recall 0.291).

Values within 2% of the true y range:

| Chart type | DePlot | CV path | Fused (final rule) |
|---|---:|---:|---:|
| All (2,082 true values) | 93.4% | 94.1% | 95.6% |
| Bar (878) | 97.7% | 92.5% | 96.4% |
| Line (1,204) | 90.2% | 95.3% | 95.1% |

Time per chart on the fresh split: DePlot median 11.8 s (2 CPU threads). The CV path took
about 19 s per chart end to end: 2,312 s for the 120 charts by the run's log, on 1 thread
at below-normal priority, next to another job. The 11.8 s median that its readings record
(and [results/final_eval](results/final_eval/README.md) reports) is too low. A chart is
read as bars first, and when it is then read as lines, the recorded time covers only the
line pass, not the bar pass and its OCR before it. The Altair report's CV median (4.7 s)
has the same gap: that run took 1,166 s for its 40 charts, about 29 s each.

### Charts from another library (Vega-Altair)

The 40 Altair charts were scored once, at commit `fc51987`, with the frozen rules; nothing
was changed for them ([results/altair/README.md](results/altair/README.md)).

| Chart type | DePlot | CV path | Fused (final rule) |
|---|---:|---:|---:|
| All (559 true values) | 99.8% | 26.1% | 98.6% |
| Bar (240) | 100.0% | 60.8% | 97.1% |
| Line (319) | 99.7% | 0.0% | 99.7% |

*Values within 2% of the true y range.*

- **DePlot carries over.** One of the 622 values is wrong.
- **The CV path does not.** Its calibration is right on all 40 charts: every tick it used
  is a true tick. But it looks for dark axis lines (luminance below 110), and Vega draws
  its axis lines and tick marks gray (#888, luminance 136). On all 40 charts the plot
  area falls back to the tick-label positions, and on the 20 line charts it finds no x
  positions, so it reads no line value. On 9 of the 20 bar charts it misses some values.
- **The flags are therefore almost all false alarms.** The final rule flags 69.3% of the
  values (every line value, 37.0% of the bar values) to catch the one wrong value; every
  rule flags 59–77%. The fused table is worse than DePlot alone.

The cross-check is only as general as the CV path. On charts styled unlike the ones it was
built on, it raises false alarms rather than missing errors.

### Comparisons

Two kits compare the app with other ways to get a chart's table, on charts of the fresh
split ([comparisons/README.md](comparisons/README.md)):

- [WebPlotDigitizer by hand](comparisons/webplotdigitizer/README.md): 5 charts, time per
  chart and accuracy. **Not run before the submission.**
- [a general-purpose AI](comparisons/general_ai/README.md): 20 charts with a fixed prompt.
  **Not run before the submission.**

Their templates are still empty, so anyone can still run them: fill `template.csv` as each
kit's README says, then score with `python comparisons/webplotdigitizer/score.py` and
`python comparisons/general_ai/score.py`.

## 8. Limitations

- **Synthetic charts, and a CV path built on one generator.** Every rule was chosen on
  charts of this repository's matplotlib generator, and the fresh split comes from it too.
  On 40 Vega-Altair charts, the CV path read no line value (it found no x positions next
  to Vega's gray axes), and the flag rule flagged 69% of the values, almost all of them
  false alarms ([Results](#charts-from-another-library-vega-altair)). Charts from
  other tools, real reports or scans were not evaluated.
- **The fused value can be worse than DePlot's on bars.** On fresh bar charts, it is within
  2% for 96.4% of the values, against 97.7% for DePlot alone. A false alarm swaps a right
  DePlot value for the CV path's value, and the CV path misreads some bar charts: a tick
  label misread by a factor of 10 scales the whole calibration.
- **The flag rule is coarse.** Its threshold 0.973 keeps the tree's three most certain
  leaves, and the score is not a probability. The tree never splits on `outside_axis`: on
  `val_0092`, DePlot's 151 and 130 (Retail, 2002 and 2003) stay unflagged. The OCR read the
  x labels 2001–2003 as 301–303, and two different numbers never pair, so those values
  count as found by one path only, and the tree scores them low.
- **Small differences between the rules.** The val F1 gap between the tree and the tree +
  duplicate rests on 18 values (10 more wrong ones caught, 8 more false alarms), and on
  fresh the order of the two flipped. The "+ duplicate" rules were added after the val
  results were known.
- **Charts the CV path cannot calibrate never occurred in train or val.** On fresh, the 20
  values of the two such charts scored 0.988 and were flagged. The tree never learned this
  case, though: such a chart can as well land in a leaf below the threshold (0.741), and
  then none of its values is flagged.
- **A DePlot output cut at its token limit is not flagged as such.** No output of train,
  val, test, fresh or the Altair charts was cut, so the decision tree never saw reason d)
  vary. The app notes the cut and every value carries `deplot_unparsed`, but the final rule
  flags them only by their scores (the tau rules flag them all).
- **Number labels.** "1,000", "10%" or "FY2001" are not read as numbers, so they pair as
  text.
- **The app does not show the fused value.** The evaluations' fused table takes the CV
  value of a flagged row when the CV path has one; the app shows DePlot's and the CV path's
  values side by side and leaves the choice to the reader.
- **CPU only.** DePlot takes about 12 s per chart on two threads. OneChart needs a CUDA GPU
  (Colab). The model weights (DePlot about 1.1 GB) are downloaded on first use.

## 9. Course connections

| Course topic | Where it is used here |
|---|---|
| Transformer encoder-decoder, self- and cross-attention | DePlot (Pix2Struct), the AI path |
| Vision Transformer patches and position embeddings | DePlot's 16 × 16 patches with row and column embeddings |
| Autoregressive decoding, key/value cache | DePlot's greedy decoding with the cache switched on ([Environment](#3-environment)) |
| Convolutional networks (VGG, U-Net) | EasyOCR's CRAFT text detector and the recognizer's features |
| Recurrent networks (bidirectional LSTM), CTC | EasyOCR's recognizer |
| Linear regression, least squares, robust fitting (RANSAC) | axis calibration and line fits in the CV path |
| K-means clustering | mark colors in the CV path |
| Logistic regression, decision tree | the learned flag rule |
| Train / validation / test splits, model selection | DePlot chosen on val; rules chosen on train and val; nothing chosen on test (scored for the first held-out evaluation, then re-run only to check that it reproduces) or on fresh (scored once) |
| Precision, recall, F1, confusion matrix | the flag rules ([results/flag_classifier](results/flag_classifier/README.md), [results/final_eval](results/final_eval/README.md)) |
| Data leakage | the feature allowlist that refuses ground-truth columns; the fresh split drawn after the rules were frozen |
| Version control | branches, pull requests and tags ([Git history](#git-history)) |

Each model's inputs, outputs and architecture: [docs/model_analysis.md](docs/model_analysis.md).

## 10. Team and contributions

- cksgus
- mingwon331

| Member | Contributions |
|---|---|
| cksgus | Synthetic chart generator, model selection, CV path, cross-check and learned flag rule, fresh-split and Altair evaluations, model analysis, Gradio app and CLI, README and release. |
| mingwon331 | Flagged-value review workflow, regression tests, demo, held-out flag evaluation and failure-case analysis, with Codex assistance. |

## 11. Licenses

Licenses were checked on each model card.

| Model | License | Used for |
|---|---|---|
| DePlot | Apache-2.0 | the AI path of the app |
| EasyOCR | Apache-2.0 | the CV path of the app |
| UniChart (base, 960 px) | GPL-3.0 | the model-selection comparison only |
| OneChart | Apache-2.0 on the model card; the authors' GitHub README adds a research-use-only notice | the model-selection comparison only (Colab) |

The Python packages keep their own licenses (`requirements.txt`). The charts and their
ground truth are generated by this repository. This repository has no license file for its
own code yet.
