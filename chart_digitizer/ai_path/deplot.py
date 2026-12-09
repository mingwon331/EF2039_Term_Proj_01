"""DePlot (google/deplot): a Pix2Struct model that translates a chart image into a table.

Pix2Struct cuts the image into patches (a ViT-style encoder) and a Transformer decoder
writes the table as text. The prompt is rendered as a header onto the image.

DePlot writes rows separated by the token "<0x0A>" (a newline) and cells separated by
" | ", starting with a title row, e.g. on data/samples/sample_0002.png:

    TITLE |  <0x0A> City | Revenue | Cost <0x0A> Tokyo | 103.8 | 576 <0x0A> Dublin | 556.8 | 828

DePlot writes at most max_new_tokens (512) tokens. An output that stops there instead of
at the end token is truncated: its table is incomplete and its last row may end inside a
number. Whether an output was cut is decided the same way everywhere (the stored readings
the training records come from, new runs and the app): deplot_output_truncated encodes the
text again and counts its tokens. New runs also record the exact stop (stopped_at_limit),
for information only, since the stored readings were made without it.
"""

import re

import torch

from chart_digitizer.ai_path.reading import read_chart_image
from chart_digitizer.ai_path.table_parsing import TableParseError, table_from_rows

DEPLOT_MODEL_ID = "google/deplot"
# Hugging Face commit used for the model-selection runs (pinned for reproducibility).
DEPLOT_REVISION = "6e76d62430da16986be3426bae32301fb9115397"
DEPLOT_PROMPT = "Generate underlying data table of the figure below:"
ROW_SEPARATOR = re.compile(r"<0x0A>|\n")
TITLE_ROW = re.compile(r"^TITLE\s*(\||$)")
DEPLOT_MAX_NEW_TOKENS = 512
# Encoding DePlot's decoded text again gives 0-1 tokens fewer than were generated
# (checked on two samples, cut at 40 tokens and complete), so a saved output within this
# many tokens of the limit is taken as cut off.
TOKEN_COUNT_MARGIN = 2


def parse_deplot_output(raw_output, truncated=False, *, source_labels=None):
    """Return {series: {x label: value}} from DePlot's text table.

    The title row is dropped, the next row is the header (x-axis name, series names) and
    every following row is an x label with one value per series. If the output was cut at
    the token limit (truncated), its last row is dropped too: it may end inside a number.
    """
    rows = [row.strip() for row in ROW_SEPARATOR.split(raw_output)]
    rows = [row for row in rows if row]
    if rows and TITLE_ROW.match(rows[0]):
        rows = rows[1:]
    if truncated:
        rows = rows[:-1]
    if len(rows) < 2:
        raise TableParseError("no header and data rows in the DePlot output")
    cell_rows = [row.split("|") for row in rows]
    return table_from_rows(cell_rows[0], cell_rows[1:], source_labels=source_labels)


def deplot_output_truncated(raw_output, tokenizer, max_new_tokens=DEPLOT_MAX_NEW_TOKENS):
    """True when DePlot stopped at the token limit instead of finishing its table.

    The text is encoded again with DePlot's tokenizer, which gives back 0-1 tokens fewer
    than were generated (hence TOKEN_COUNT_MARGIN). Every reading is judged this way, with
    or without a recorded stop, so that the app and the training records agree.
    """
    token_count = len(tokenizer(raw_output, add_special_tokens=False)["input_ids"])
    return token_count >= max_new_tokens - TOKEN_COUNT_MARGIN


def load_deplot_tokenizer(model_id=DEPLOT_MODEL_ID, revision=DEPLOT_REVISION):
    """DePlot's tokenizer alone, to check saved outputs with deplot_output_truncated."""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_id, revision=revision)


class DeplotRunner:
    """Loads DePlot once and reads chart images on the CPU."""

    model_name = "deplot"

    def __init__(self, model_id=DEPLOT_MODEL_ID, revision=DEPLOT_REVISION, max_new_tokens=DEPLOT_MAX_NEW_TOKENS):
        # Imported here so that parsing code can be used without loading transformers.
        from transformers import Pix2StructForConditionalGeneration, Pix2StructProcessor

        self.processor = Pix2StructProcessor.from_pretrained(model_id, revision=revision)
        self.model = Pix2StructForConditionalGeneration.from_pretrained(model_id, revision=revision).eval()
        self.max_new_tokens = max_new_tokens
        self.last_generation = {}   # token count and stop reason of the latest generate()

    def generate(self, image):
        """Return DePlot's decoded text for a PIL image (greedy decoding, as on the model card).

        DePlot's configuration switches the key/value cache off (text_config.use_cache =
        false), so it is switched on here: otherwise every new token recomputes attention
        over all earlier tokens and image patches, about ten times slower. The output is
        the same.

        Also records in last_generation how many tokens were generated and whether
        generation stopped at max_new_tokens without the end token (stopped_at_limit).
        """
        inputs = self.processor(images=image, text=DEPLOT_PROMPT, return_tensors="pt")
        with torch.inference_mode():
            token_ids = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, use_cache=True)[0]

        # Tokens after the decoder start token; no end token at the limit means a cut table.
        new_token_ids = token_ids[1:].tolist()
        end_token_ids = self.model.generation_config.eos_token_id
        end_token_ids = end_token_ids if isinstance(end_token_ids, list) else [end_token_ids]
        self.last_generation = {
            "generated_tokens": len(new_token_ids),
            "stopped_at_limit": len(new_token_ids) >= self.max_new_tokens and new_token_ids[-1] not in end_token_ids,
        }
        return self.processor.decode(token_ids, skip_special_tokens=True)

    def output_truncated(self, raw_output):
        """deplot_output_truncated with this runner's tokenizer and token limit (the app's rule)."""
        return deplot_output_truncated(raw_output, self.processor.tokenizer, self.max_new_tokens)

    def run(self, image_path):
        """Read one chart image file: raw output, parsed table, inference time, and token count."""
        def parse_output(raw_output):
            return parse_deplot_output(raw_output, truncated=self.output_truncated(raw_output))

        reading = read_chart_image(self.model_name, self.generate, parse_output, image_path)
        reading.extra.update(self.last_generation)
        return reading
