# EF2039 Term Project 01 — Chart Digitizer

**Extract a table from a chart image and flag values that need a second look.**

Select **Read chart** to run DePlot and an independent computer-vision reading.
The app automatically marks suspect values on the chart and explains each flag in the table.

![Automatic chart digitization from image upload to nine flagged readings, with a close-up of a misplaced decimal point](results/flagged-review.gif)

## Pipeline

```mermaid
flowchart LR
    IMG[Chart image] --> AI["AI path<br/>pretrained chart-to-table model"]
    IMG --> CV["CV path<br/>EasyOCR tick labels → linear regression<br/>K-means mark colors → bar heights / line traces"]
    AI --> CHECK{"Cross-check<br/>(do the two paths agree?)"}
    CV --> CHECK
    CHECK --> OUT["Data table<br/>each value flagged / not flagged"]
```

1. **AI path** — a pretrained chart-to-table model reads the chart directly. The model is
   chosen by measurement on synthetic charts with known values (DePlot vs UniChart vs
   OneChart).
2. **CV path** — EasyOCR reads the y-axis tick labels, linear regression maps pixel rows
   to values, K-means separates the mark colors, and bar heights or line traces are
   converted to values (see [CV path](#cv-path)).
3. **Cross-check** — the two tables are aligned value by value, and a value is flagged when
   the paths disagree by more than τ, when DePlot's value lies outside the axis range, when
   only one path found it, or when DePlot's output or the calibration is unreliable (see
   [Cross-check](#cross-check)); later a logistic-regression classifier learns the flag rule.

## Scope

- Vertical bar charts (single series or grouped, up to 3 series) and line charts (1–3 series)
- No value labels on the marks
- Digital chart images (not photos of screens or paper)
- Linear y axis with numeric tick labels

## Repository layout

```
app.py             Gradio app (python app.py)
chart_digitizer/   Python package
  synth/           synthetic chart generator with exact ground truth
  ai_path/         runners for pretrained chart-to-table models
  eval/            matching predictions to ground truth, error metrics, flag scoring
  cv_path/         classical computer-vision path: plot area, OCR, calibration, bars, lines
  crosscheck/      cross-check of the two paths: alignment, flag reasons, classifier features
  digitize.py      one chart through both paths and the cross-check (used by app.py and cli.py)
  cli.py           command line: python -m chart_digitizer.cli chart.png --out table.csv
scripts/           command-line entry points
notebooks/         Colab notebook for OneChart (needs a CUDA GPU)
tests/             pytest tests
data/samples/      small committed sample set and the demo chart val_0092 (see its README)
data/*.sha256      SHA-256 lists of released chart zips (checked by the Colab notebook)
results/           committed summary tables and figures (raw dumps stay out of git)
```

## Setup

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

### Installed versions

Tested on Windows 11, CPU only:

| Package | Version |
|---|---|
| Python | 3.10.22 |
| torch | 2.14.1+cpu |
| transformers | 5.20.2 |
| easyocr | 1.7.2 (GitHub tag v1.7.2) |

## Using the digitizer

The app and the command line run both paths on one chart and cross-check them. The models
load on first use (DePlot from the Hugging Face cache, EasyOCR from its model folder) and
run on half the CPU cores at below-normal priority. On a laptop CPU the first chart takes
about 40 s (the models load) and every further one about 18 s, most of it DePlot.

```bash
python app.py                                             # Gradio app on http://127.0.0.1:7860 (open it yourself)
python -m chart_digitizer.cli chart.png --out table.csv   # command line; --overlay overlay.png also saves the overlay
```

The app takes an uploaded chart (or one of the examples from `data/samples/`, `val_0092`
first) and shows:

- the **overlay**: the plot area (dashed blue), the y ticks used for the calibration
  (green), what the CV path read (black bar outlines or line points with their values) and
  every **flagged value as a red x**, labelled with the value DePlot gave;
- the **table**: series, the AI and OCR category labels side by side, the unique row key,
  DePlot value, CV value, difference (% of the calibrated
  y range), flagged, reasons;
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
disagreement and for a value outside the axis range. Nine of the eighteen rows receive
flags before the review filter is switched on.

The command line writes the same table as CSV and prints the flagged values. Both say what
went wrong, if anything (DePlot's output not readable or cut at its token limit, what the
CV path could not find); the command line exits with code 1 when neither path read a value.

## Synthetic dataset

Charts with exactly known values are generated with matplotlib, so every reader can be
scored against the truth.

- **600 charts** from seed 2039: train 360 / val 120 / test 120 (6:2:2). Each split is half
  bar charts and half line charts, with 1, 2 and 3 series equally often.
- **Randomized**: number of categories (bars 3–12) or points (lines 5–15), series count
  (grouped bars when > 1), value range (0–1 up to 0–50,000; line charts may start above
  zero), tick spacing, figure size and aspect, dpi 72–150, font family and size, color
  palettes (sometimes similar hues), grid, legend position, title and axis labels, word or
  year x labels, rotated x labels. Never value labels; linear y axis; vertical bars.
- **Ground truth** per chart (`.json` + `.csv`): chart type, series names, x labels, values,
  y-axis limits and ticks, series colors, image size, the plot-area box in image pixels and
  the pixel position of every mark (bar top centers, line vertices).

```bash
python scripts/generate_charts.py --seed 2039              # all splits -> data/generated/ (not committed)
python scripts/generate_charts.py --seed 2039 --splits val # only the validation split
python scripts/generate_charts.py --seed 2039 --samples    # the 12 committed samples in data/samples/
```

Each chart is seeded from (seed, split, index), so any split can be rebuilt on its own and
comes out identical.

## Models

Licenses were checked on each model card.

| Model | Role | Source | License |
|---|---|---|---|
| EasyOCR | reads axis tick labels (CV path) | [JaidedAI/EasyOCR](https://github.com/JaidedAI/EasyOCR) | Apache-2.0 |
| DePlot | chart-to-table candidate | [google/deplot](https://huggingface.co/google/deplot) | Apache-2.0 |
| UniChart (base, 960 px) | chart-to-table candidate | [ahmed-masry/unichart-base-960](https://huggingface.co/ahmed-masry/unichart-base-960) | GPL-3.0 |
| OneChart | chart-to-table candidate; its code needs a CUDA GPU, so it runs on Colab | [kppkkp/OneChart](https://huggingface.co/kppkkp/OneChart) | Apache-2.0 on the model card; the authors' GitHub README adds a research-use-only notice |

Model revisions are pinned: DePlot `6e76d62`, UniChart `e145bd5`, OneChart `79212de`
(Hugging Face commits).

### Running the models

Every chart-to-table runner returns the raw model text, the parsed table
(series → x label → value) and the inference time. Runs append one JSON record per chart
to `outputs/raw/<model>_<split>.jsonl` (not committed), so they can be resumed. Inference
uses half of the physical CPU cores at below-normal priority.

```bash
python scripts/run_chart_model.py --model deplot --split val     # all 120 validation charts
python scripts/run_chart_model.py --model unichart --split val
python scripts/run_chart_model.py --model deplot --samples       # the 12 committed samples
python scripts/run_easyocr_samples.py                            # EasyOCR reads on the samples
```

`--limit N` reads only the first N charts of a split (the first 2k are k bar and k line
charts).

Speed on the validation charts (CPU, 4 threads): DePlot 13.5 s per chart, UniChart
17.3 s; EasyOCR about 5 s per sample with one thread. DePlot runs with the key/value cache
switched on (see Troubleshooting).

DePlot writes at most 512 tokens. An output that stops there instead of at its end token
is marked truncated (`stopped_at_limit` in new raw records; older records are checked by
counting their tokens again), and its last row, which may be cut, is dropped.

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

## Model selection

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

## CV path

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

Stage-by-stage evaluation on the train split (ground truth used for scoring only; a value
not read counts as 100% off):

| Values within 2% of the y range | Charts (values) | Result | Target |
|---|---|---|---|
| Bars, single series | 60 (481) | **95.4%** | >= 90% **PASS** |
| Bars, grouped | 120 (2231) | **99.7%** | >= 80% **PASS** |
| Lines | 180 (3400) | **97.6%** | >= 80% **PASS** |

```bash
python scripts/evaluate_cv.py --chart-type bar --split train    # -> results/cv_path/bars_train_eval.md
python scripts/evaluate_cv.py --chart-type line --split train   # -> results/cv_path/lines_train_eval.md
```

Full stage tables, failure types and review grids:
[bars](results/cv_path/bars_train_eval.md) ([grid](results/cv_path/review_bars.png)),
[lines](results/cv_path/lines_train_eval.md) ([grid](results/cv_path/review_lines.png)).
Main failures: tick labels misread by OCR (often small serif digits that lose a digit) give a
wrong calibration whose misreadings still lie on one line (2 train bar and 3 line charts),
and a legend that covers a mark hides it. When one label that lost a digit lets the decimal
points put back on the others win with a scale ten times too small, the conflicting labels
are read again on their own (`calibration.scale_conflict`); this fixed 3 of 5 such train
charts and changed no val chart.

## Cross-check

Every value of DePlot's table is checked against the CV reading of the same image
(`chart_digitizer/crosscheck/`). The two tables are aligned first: series by the pairing
with the lowest total disagreement (the CV path only knows "Series 1", "Series 2", ...),
points by x label, then similar label, then by order when as many points are left on both
sides; two different numbers never pair (2001 is not 2004, however similar). A value is
**flagged** when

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
  (`duplicate_label_mismatch`, described above). On val it raises F1 from 0.587 to 0.603,
  so it is kept.

τ was chosen on the validation split. A value is **wrong** when the reported (DePlot)
value misses the truth by more than 2% of the y range, has no true value, or is a true
value DePlot missed. Flagged against wrong over τ = 0.5–10%
([results/crosscheck/val_tau_sweep.md](results/crosscheck/val_tau_sweep.md)):
τ = **2%** has the highest F1: precision **0.449**, recall **0.917**, F1 **0.603**
(177 of the 193 wrong values flagged, and 217 of the 2109 right ones). A value left
unflagged is wrong 0.8% of the time, against 8.4% over all values. On `val_0092` the nine
values DePlot reads about 100 times too large are flagged (disagreement and outside the
axis range). Of the nine it reads right, five are not flagged and four are flagged as
found by one path only: the OCR read the ticks 2001–2003 as 301–303, and different
numbers never pair (`val_0092` is the demo chart the task named; its tick labels also
guided the calibration's decimal-point rule). Most false
alarms come from charts the CV path itself misreads (a tick label misread by a factor of
10 scales its calibration, or a mark or x label it did not find); the learned classifier
is meant to tell those apart.

The per-value records of train and val (`results/crosscheck/<split>_values.csv`) keep
every field, the flag reasons and the features for a learned flag classifier: the
disagreement, R², ticks used, the lowest OCR confidence of those ticks, the size mismatch
of the two tables, truncation, the detected chart type, the series counts, repeated DePlot
labels and the share of x labels the CV path read, with the label "wrong".

```bash
python scripts/run_cv.py --split val     # CV readings, chart type found in the image -> outputs/cv/
python scripts/run_cv.py --split train
python scripts/crosscheck.py             # tau sweep on val; per-value records of val and train
```

## Held-out evaluation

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

## Troubleshooting

- **DePlot is very slow on the CPU.** DePlot's configuration on the Hugging Face Hub
  switches the key/value cache off (`text_config.use_cache: false`), so every new token
  recomputes attention over all earlier tokens and image patches. The runner passes
  `use_cache=True` to `generate()`: the output is the same, and inference went from
  21–298 s per chart on the samples (mean 102 s) to 13.5 s per chart on the 120 validation
  charts (CPU, 4 threads).

## Status

- [x] Repository skeleton and pinned environment
- [x] Synthetic chart dataset with exact ground truth
- [x] Model runners (EasyOCR, DePlot, UniChart; OneChart through the Colab notebook)
- [x] Model-selection experiment for the AI path: DePlot, by the capped mean (OneChart after its Colab run)
- [x] CV path for bars and lines, evaluated stage by stage on train
- [x] Cross-check of the two paths with rule-based flags, tau chosen on val
- [ ] Learned flag classifier (logistic regression)
- [x] User application: Gradio app and command line

## Contributions

| Member | Contributions |
|---|---|
| cksgus | Synthetic chart generation, model comparison, CV extraction, cross-check rules, and the initial Gradio app and CLI. |
| mingwon331 | Flagged-value review workflow, regression tests, demo, held-out flag evaluation and failure-case analysis, with Codex assistance. |

## Team

- cksgus
- mingwon331
