# EF2039 Term Project 01 — Chart Digitizer

**A chart digitizer that tells you which values not to trust.**

Input: a chart image without value labels. Output: the data table behind the chart, with
every value marked *flagged* (do not trust) or *not flagged*.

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
2. **CV path** (planned) — EasyOCR reads the y-axis tick labels, linear regression maps
   pixel rows to values, K-means separates the mark colors, and bar heights or line traces
   are converted to values.
3. **Cross-check** (planned) — values where the two paths disagree are flagged; later a
   logistic-regression classifier learns the flag rule.

## Scope

- Vertical bar charts (single series or grouped, up to 3 series) and line charts (1–3 series)
- No value labels on the marks
- Digital chart images (not photos of screens or paper)
- Linear y axis with numeric tick labels

## Repository layout

```
chart_digitizer/   Python package
  synth/           synthetic chart generator with exact ground truth
  ai_path/         runners for pretrained chart-to-table models
  eval/            matching predictions to ground truth, error metrics
  cv_path/         classical computer-vision path (placeholder)
  crosscheck/      cross-check and flagging (placeholder)
scripts/           command-line entry points
notebooks/         Colab notebook for OneChart (needs a CUDA GPU)
tests/             pytest tests
data/samples/      small committed sample set
results/           committed summary tables and figures (raw dumps stay out of git)
```

## Setup

Conda (recommended; CPU only):

```bash
conda env create -f environment.yml
conda activate ef2039-chart
pytest
```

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
| OneChart | chart-to-table candidate (GPU only, run on Colab) | [kppkkp/OneChart](https://huggingface.co/kppkkp/OneChart) | Apache-2.0 on the model card; the authors' GitHub README adds a research-use-only notice |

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

Speed on the samples (CPU, 4 threads): DePlot 8–30 s per chart, UniChart 8–31 s, EasyOCR
about 5 s with one thread. DePlot's configuration switches the key/value cache off
(`use_cache: false`); the runner switches it on, which gives the same output 2.5–10x
faster.

OneChart needs a CUDA GPU: run `notebooks/onechart_val_colab.ipynb` on Google Colab (GPU
runtime). It regenerates the validation charts with the same generator and seed, runs
OneChart with its reliability check on all 120 charts and downloads
`onechart_val_raw.json`. Then, locally:

```bash
python scripts/import_onechart_results.py --input path/to/onechart_val_raw.json
```

## Model selection

DePlot and UniChart were scored on all 120 validation charts (60 bar, 60 line, CPU). The
error of a value is |predicted − true| as a percentage of the chart's y-axis range. Full
tables, per-value errors and the chart:
[results/model_selection/README.md](results/model_selection/README.md).

| Model | Parse success | Coverage | Mean error | Median error | Capped mean | Within 5% | Seconds per chart |
|---|---|---|---|---|---|---|---|
| DePlot | 100.0% | 97.6% | 32.71% | 0.16% | 4.39% | 94.2% | 13.5 |
| UniChart | 99.2% | 93.0% | 24.83% | 0.24% | 12.86% | 78.2% | 17.3 |

**Decision: UniChart**, by the selection rule: the lowest mean error among the models that
parse at least 90% of the charts (within 0.5 percentage points, the faster model wins).

**Caveat:** one chart decides the mean. On `val_0092` (a 0–2 axis) both models dropped
decimal points (150 for 1.50). That chart holds 90% of DePlot's summed error and 56% of
UniChart's; without it the means are 3.36% (DePlot) and 11.16% (UniChart). DePlot is
better on every other criterion: median, capped mean, share within 5%, coverage and
speed. Whether to keep the mean-based rule is still open. OneChart is added, and the
decision re-made, once its Colab results are imported
(`python scripts/evaluate_models.py`).

## Status

- [x] Repository skeleton and pinned environment
- [x] Synthetic chart dataset with exact ground truth
- [x] Model runners (EasyOCR, DePlot, UniChart; OneChart through the Colab notebook)
- [x] Model-selection experiment for the AI path (DePlot, UniChart; OneChart after its Colab run)
- [ ] CV path
- [ ] Cross-check and flag classifier
- [ ] User application

## Contributions

To be filled in as the project progresses.

| Member | Contributions |
|---|---|
| cksgus | |
| mingwon331 | |

## Team

- cksgus
- mingwon331
