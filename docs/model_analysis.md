# Model analysis

The digitizer runs two pretrained models, DePlot (the AI path) and EasyOCR (inside the CV
path), and four parts of our own: the axis calibration, the mark colors, the cross-check
and the flag classifier. Each section follows the course template: Input, Output, Model,
Key functionality, Architecture.

Everything below was checked against the installed source (transformers 5.20.2,
easyocr 1.7.2, scikit-learn 1.7.2, torch 2.14.1; `environment.yml`). The parameter counts
were measured from the weight files by `python scripts/count_parameters.py` (trainable
weights only, no batch-norm statistics).

| model | weights | parameters (measured) | where it runs |
|---|---|---:|---|
| DePlot (`google/deplot`, Pix2Struct) | `model.safetensors`, float32, 1.13 GB | 282,285,696 | `chart_digitizer/ai_path/deplot.py` |
| EasyOCR detector CRAFT | `craft_mlt_25k.pth` | 20,770,466 | `chart_digitizer/cv_path/axis_text.py` |
| EasyOCR recognizer (English, generation 2) | `english_g2.pth` | 3,781,345 | `chart_digitizer/cv_path/axis_text.py` |
| Flag classifier (decision tree, depth 4) | `models/flag_classifier/tree.joblib` | 31 nodes | `chart_digitizer/crosscheck/classifier.py` |

## 1. DePlot: chart image to data table

**Input.** An RGB chart image (8-bit; the app and the command line convert 16-bit, float
and one-channel images and scale a chart longer than 2000 px down) and the fixed prompt
`Generate underlying data table of the figure below:`. `Pix2StructProcessor`
(`transformers/models/pix2struct/image_processing_pix2struct.py`) turns them into patches:

1. `render_header` draws the prompt as a text header above the image (DePlot is a "VQA"
   Pix2Struct model: `is_vqa = true`, so the text enters through the image).
2. `extract_flattened_patches` rescales the image, keeping its aspect ratio, so that it
   holds as many 16 x 16 patches as fit in `max_patches = 2048`:
   `scale = sqrt(2048 * (16 / H) * (16 / W))`, `rows = floor(scale * H / 16)`,
   `columns = floor(scale * W / 16)` (bilinear, antialiased). The image is normalized with
   its own mean and standard deviation.
3. Each patch becomes 16 x 16 x 3 = 768 numbers, preceded by its row and column number
   (770 values); the sequence is padded to 2048 patches with an attention mask.

**Output.** Token ids of a 50,244-token vocabulary, decoded to text. Rows are separated by
the newline byte token `<0x0A>`, cells by ` | `, and a title row comes first:

```text
TITLE |  <0x0A> City | Revenue | Cost <0x0A> Tokyo | 103.8 | 576 <0x0A> Dublin | 556.8 | 828
```

`parse_deplot_output` (`chart_digitizer/ai_path/deplot.py`) drops the title row, reads the
header (x-axis name, series names) and returns `{series: {x label: value}}`
(`chart_digitizer/ai_path/table_parsing.py`).

**Model.** `Pix2StructForConditionalGeneration`, the Pix2Struct base model fine-tuned by
Google for plot-to-table translation (DePlot, Liu et al., 2023), at the pinned Hugging Face
revision `6e76d62430da16986be3426bae32301fb9115397`. An encoder-decoder Transformer:

| part | layers | width | heads | feed-forward | parameters |
|---|---:|---:|---:|---|---:|
| patch embedding: `Linear(768, 768)` + row and column embeddings (`Embedding(4096, 768)` each) | - | 768 | - | - | 6,882,048 |
| vision encoder | 12 | 768 | 12 (64 per head) | gated GELU, 2048 | 84,953,856 with its final norm |
| text decoder: token embeddings (`Embedding(50244, 768)`) | - | 768 | - | - | 38,587,392 |
| text decoder layers: self-attention, cross-attention, feed-forward | 12 | 768 | 12 (64 per head) | gated GELU, 2048 | 113,275,008 with its final norm |
| output projection `lm_head` (not tied to the token embeddings) | - | 768 to 50,244 | - | - | 38,587,392 |
| **total** | | | | | **282,285,696** |

The encoder has 91.8 M parameters, the decoder 190.4 M; 77 M of the decoder are the token
embeddings and the output projection. Layer norms are T5-style RMS norms
(`Pix2StructLayerNorm`, no bias, epsilon 1e-6); the feed-forward blocks are gated
(`wi_0`, `wi_1`: 768 to 2048, `wo`: 2048 to 768); the decoder's self-attention uses
T5 relative position buckets (32 buckets, maximum distance 128).

**Key functionality.** The encoder reads all patches once; the decoder then writes the
table one token at a time with greedy decoding (one beam, no sampling), at most
`max_new_tokens = 512` tokens (`DEPLOT_MAX_NEW_TOKENS`).

- *Key/value cache.* The checkpoint's configuration switches the cache off
  (`text_config.use_cache = false`). Without it every new token recomputes the
  attention over all earlier tokens, about ten times slower on our charts.
  `DeplotRunner.generate` passes `use_cache=True`: each decoder layer keeps the keys and
  values of the tokens written so far, and the cross-attention keys and values of the
  encoder output are computed once. The output is the same.
- *Truncation.* An output that reaches the token limit is cut: its last row may end
  inside a number. `deplot_output_truncated` encodes the text again and counts its tokens
  (at least 510 means cut), the same rule for the stored outputs, the training records
  and the app. The last row of a cut table is dropped, every value gets the reason
  `deplot_unparsed`, and the app notes the cut. No output of train, val, test, fresh or the
  Altair charts was cut, so the learned rule never saw this reason vary: unlike the tau
  rules, it does not flag a value for it.
- *Speed.* 11.8 s per chart (median; mean 12.5 s) on the fresh split, with two CPU threads at
  below-normal priority (results/final_eval).

Key inference code: `chart_digitizer/ai_path/deplot.py`: `DeplotRunner.__init__`
(`from_pretrained` with the pinned revision), `DeplotRunner.generate` (processor, then
`model.generate(max_new_tokens=512, use_cache=True)`, then `processor.decode`),
`deplot_output_truncated`, `parse_deplot_output`; in transformers,
`image_processing_pix2struct.py` (`render_header`, `extract_flattened_patches`) and
`modeling_pix2struct.py` (`Pix2StructVisionEmbeddings`, `Pix2StructVisionLayer`,
`Pix2StructTextModel`, `Pix2StructForConditionalGeneration`).

**Architecture.**

```mermaid
flowchart LR
    image["chart image<br/>+ prompt"] --> header["render_header:<br/>prompt drawn above the image"]
    header --> patches["extract_flattened_patches:<br/>at most 2048 patches of 16 x 16 x 3<br/>+ row and column numbers"]
    patches --> embed["patch projection 768 to 768<br/>+ row and column embeddings"]
    embed --> encoder["vision encoder<br/>12 layers: self-attention (12 heads)<br/>+ gated-GELU feed-forward"]
    encoder -- "keys and values,<br/>computed once" --> decoder
    start["decoder start token"] --> decoder["text decoder<br/>12 layers: self-attention (relative positions)<br/>+ cross-attention + feed-forward<br/>key/value cache"]
    decoder --> head["lm_head 768 to 50,244<br/>greedy: most likely token"]
    head -- "next token<br/>(at most 512)" --> decoder
    head --> text["TITLE | ... &lt;0x0A&gt; header &lt;0x0A&gt; rows"]
    text --> table["parse_deplot_output:<br/>{series: {x label: value}}"]
```

## 2. EasyOCR: the tick labels of the CV path

**Input.** A strip of the chart beside an axis: the y tick labels left of the y axis, or
the x labels below the x axis. `AxisTextReader.read_region` pads the strip with 10 white
pixels and enlarges it (3 times for y labels, 2 times for x labels; 4.5 and 6 times when a
label is read again, below). `readtext` gives CRAFT the color strip and the recognizer a
gray copy of it.

**Output.** Boxes (four corners), their text and a confidence from 0 to 1.
`AxisTextReader` (`chart_digitizer/cv_path/axis_text.py`) attaches each box to the tick it
sits beside and reads the number (thousands separators, decimal commas).

**Model.** `easyocr.Reader(["en"], gpu=False)` loads two networks:

| network | file | structure | parameters |
|---|---|---|---:|
| detector CRAFT | `craft_mlt_25k.pth` | VGG16 with batch norm (18,131,520) and a U-Net-style decoder of four double-convolution blocks (2,615,520) and a convolutional head (23,426) | 20,770,466 |
| recognizer (generation 2, English) | `english_g2.pth` | VGG-style convolutional feature extractor on a 1-channel image of height 64 (1,388,416), two bidirectional LSTM layers of 256 units (2,368,000), a linear layer to 97 classes: 96 characters and the CTC blank (24,929) | 3,781,345 |

**Key functionality.** `Reader.readtext` runs detection, then recognition:

- CRAFT predicts two maps at half resolution: a region score (how likely a pixel is the
  center of a character) and an affinity score (how likely it lies between two characters
  of one word). Thresholds turn them into word boxes (`text_threshold`, `low_text`,
  `link_threshold`), and boxes on one line are merged.
- The recognizer reads each box, resized to height 64, as a sequence of columns: the
  convolutional features go through the two BiLSTM layers, a character (or the blank) is
  predicted per column, and CTC greedy decoding merges repeats and removes blanks. With an
  allowlist, characters outside it are never output; a low-confidence box is read again
  with more contrast (`contrast_ths = 0.1`, `adjust_contrast = 0.5`).
- `AxisTextReader.recognize_box` calls `Reader.recognize` on a given box, without
  detection: a tick whose short label ("0") CRAFT did not find is read where its label
  must be.

Settings we tuned on train (`OcrSettings`, `scripts/tune_cv_ocr.py`): enlargement 3.0 for y
labels and 2.0 for x labels, 10 px of padding, `text_threshold = 0.5` and `low_text = 0.3`
(EasyOCR's defaults are 0.7 and 0.4; lower values find short labels such as "0"),
`link_threshold = 0.4` and the greedy decoder (the defaults), and the allowlist
`0123456789.,-` for y labels. A label that lost a digit is read again at 1.5 and 2 times the
y enlargement (`REREAD_ZOOMS`, chosen on train; section 3.1).

**Architecture.**

```mermaid
flowchart LR
    strip["axis strip<br/>padded, enlarged x3 (y) or x2 (x)"] --> vgg["CRAFT: VGG16-BN backbone<br/>(color strip)"]
    strip --> gray["gray copy"]
    vgg --> unet["U-Net-style upsampling<br/>4 double-conv blocks"]
    unet --> maps["region score + affinity score<br/>(half resolution)"]
    maps --> boxes["thresholds: text 0.5, low text 0.3, link 0.4<br/>word boxes, merged into lines"]
    boxes --> crop["crop each box from the gray copy, height 64"]
    gray --> crop
    crop --> cnn["recognizer: VGG-style features"]
    cnn --> lstm["2 x BiLSTM (256)"]
    lstm --> ctc["linear to 97 classes<br/>CTC greedy decoding, allowlist"]
    ctc --> out["text + confidence per box"]
```

## 3. Our own parts

### 3.1 Axis calibration: least squares with RANSAC (`cv_path/calibration.py`)

**Input.** The y tick marks (their pixel rows) and the labels OCR read beside them: a value,
its confidence, and alternative values where a decimal point may have been dropped ("200"
may be 2.00). **Output.** `value = slope * row + intercept`, its R^2, the ticks used and
rejected. **Model.** Linear regression by least squares, on the ticks that a RANSAC-style
screening keeps. **Key functionality.** Every pair of ticks (all pairs: there are at most a
dozen, so the result is deterministic) proposes a line; a tick agrees with it when its row
lies within 1.5 px of the line. The line most ticks agree with wins, among equals the one
that takes more labels as OCR read them; it is then refitted by least squares on its ticks.
At least 2 ticks must agree, and values must grow upwards. When the winner overrides
several confident labels and changes the scale by ten (one label that lost a zero lets the
others' decimal alternatives win), `scale_conflict` sends those labels to be read again,
and `resolve_scale_conflict` accepts a new reading only if it has more digits and lies on
the line of the labels as read.

```mermaid
flowchart LR
    ticks["tick rows + OCR labels<br/>(values, decimal alternatives)"] --> pairs["every pair of ticks<br/>proposes a line"]
    pairs --> votes["count ticks within 1.5 px"]
    votes --> best["most agreeing ticks;<br/>ties: more labels as read"]
    best --> fit["least squares on those ticks<br/>value = slope x row + intercept, R^2"]
    fit --> check{"scale changed x10<br/>against confident labels?"}
    check -- yes --> reread["read the labels again (x1.5, x2);<br/>accept more digits on the literal line"] --> pairs
    check -- no --> done["calibration"]
```

### 3.2 Mark colors: K-means (`cv_path/colors.py`)

**Input.** The pixels inside the plot area. **Output.** One color per series. **Model.**
K-means (`sklearn.cluster.KMeans`), with one cluster per color peak, started at the peaks
(`n_init = 1`) and weighted by pixel counts. **Key functionality.** For bars only flat pixels
count (same color in the 3 x 3 neighbourhood); the background, near-white and black are
removed; colors closer than a merge distance form one peak and small peaks are dropped as
noise; K-means then settles the series colors. For lines every pixel counts, and grid
lines, anti-aliased edges and light grays are left out first.

```mermaid
flowchart LR
    pixels["plot-area pixels"] --> flat["bars: flat pixels only"]
    flat --> remove["remove background,<br/>near-white, black"]
    remove --> peaks["color peaks<br/>(merge close colors, drop small peaks)"]
    peaks --> kmeans["K-means, k = number of peaks,<br/>started at the peaks"]
    kmeans --> colors["one color per series"]
```

### 3.3 Cross-check (`crosscheck/compare.py`, `eval/matching.py`)

**Input.** DePlot's table and the CV reading. **Output.** One `CheckedValue` per value: both
values, their difference as % of the calibrated y range, and the reasons to doubt it.
**Model.** Rules. **Key functionality.** Series and x labels are aligned in three passes:
equal labels, then close text labels (two different numbers never pair), then reading
order. A value gets a reason when the two paths differ by more than tau = 2% of the axis
range (tau chosen on val by F1), when DePlot's value lies outside the axis range, when only
one path found it, when DePlot's output was cut or unreadable, when the calibration is
weak, or when a label DePlot repeated is aligned with a tick that reads differently.

### 3.4 Flag classifier (`crosscheck/classifier.py`)

**Input.** 13 features of a value, an explicit allowlist: the disagreement, R^2, ticks used,
lowest OCR confidence, count mismatch, truncation, outside the axis, found by one path,
duplicate label mismatch, share of x labels read, chart type and the two series counts.
Ground-truth columns are refused. **Output.** A score, higher the more DePlot's value looks
wrong (more than 2% of the y range off), and a flag when the score reaches the threshold.
The classes are balanced in the fit, so the score orders the values but is not a
probability. **Model.** Logistic regression (median imputation, standardization, balanced
classes) and a decision tree of depth 4, both fitted on the 6,434 train values. Each is
also tried with `duplicate_label_mismatch` as a hard reason (a value with it is flagged
whatever its score), as tau + duplicate has it; each threshold has the highest val F1.
The tree with the hard reason won on val (F1 0.701, against 0.684 for the tree alone,
0.603 for tau + duplicate and 0.587 for the tau rule without the hard reason) and flags in
the app: its threshold 0.973 keeps its three most certain leaves. On the fresh split it
reached F1 0.770 (precision 0.637, recall 0.973).

```mermaid
flowchart LR
    deplot["DePlot table"] --> align["align series and labels<br/>(equal, close text, order)"]
    cv["CV reading"] --> align
    align --> reasons["difference vs tau = 2%,<br/>outside axis, one path, cut output,<br/>weak calibration, repeated label"]
    reasons --> features["13 allowed features"]
    features --> tree["decision tree, depth 4<br/>(fitted on train)"]
    tree --> score["score<br/>(higher: more suspect)"]
    score --> flag{"score >= 0.973 (chosen on val)<br/>or duplicate_label_mismatch"}
    flag -- yes --> flagged["flagged: marked in the app's table and overlay<br/>for a second look"]
    flag -- no --> kept["not flagged"]
```

The app shows DePlot's and the CV path's values side by side and replaces neither. Only
the fused table of the evaluations (`results/final_eval`) takes the CV value where a value
is flagged.

## Course connections

| course topic | where it is used here |
|---|---|
| Transformer encoder-decoder, self- and cross-attention | DePlot (section 1) |
| Vision Transformer patches and position embeddings | Pix2Struct's 16 x 16 patches with row and column embeddings |
| Autoregressive decoding, key/value cache | DePlot's greedy decoding with the cache switched on |
| Convolutional networks (VGG, U-Net) | EasyOCR's CRAFT detector and the recognizer's features |
| Recurrent networks (bidirectional LSTM), CTC | EasyOCR's recognizer |
| Linear regression, least squares, robust fitting (RANSAC) | axis calibration (section 3.1) |
| K-means clustering | mark colors (section 3.2) |
| Logistic regression, decision tree | flag classifier (section 3.4) |
| Train / validation / test splits, model selection | rules chosen on train and val, scored once on the fresh split |
| Precision, recall, F1, confusion matrix | flag rules (`results/flag_classifier`, `results/final_eval`) |
