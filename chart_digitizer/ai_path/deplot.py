"""DePlot (google/deplot): a Pix2Struct model that translates a chart image into a table.

Pix2Struct cuts the image into patches (a ViT-style encoder) and a Transformer decoder
writes the table as text. The prompt is rendered as a header onto the image.

DePlot writes rows separated by the token "<0x0A>" (a newline) and cells separated by
" | ", starting with a title row, e.g. on data/samples/sample_0002.png:

    TITLE |  <0x0A> City | Revenue | Cost <0x0A> Tokyo | 103.8 | 576 <0x0A> Dublin | 556.8 | 828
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


def parse_deplot_output(raw_output):
    """Return {series: {x label: value}} from DePlot's text table.

    The title row is dropped, the next row is the header (x-axis name, series names) and
    every following row is an x label with one value per series.
    """
    rows = [row.strip() for row in ROW_SEPARATOR.split(raw_output)]
    rows = [row for row in rows if row]
    if rows and TITLE_ROW.match(rows[0]):
        rows = rows[1:]
    if len(rows) < 2:
        raise TableParseError("no header and data rows in the DePlot output")
    cell_rows = [row.split("|") for row in rows]
    return table_from_rows(cell_rows[0], cell_rows[1:])


class DeplotRunner:
    """Loads DePlot once and reads chart images on the CPU."""

    model_name = "deplot"

    def __init__(self, model_id=DEPLOT_MODEL_ID, revision=DEPLOT_REVISION, max_new_tokens=512):
        # Imported here so that parsing code can be used without loading transformers.
        from transformers import Pix2StructForConditionalGeneration, Pix2StructProcessor

        self.processor = Pix2StructProcessor.from_pretrained(model_id, revision=revision)
        self.model = Pix2StructForConditionalGeneration.from_pretrained(model_id, revision=revision).eval()
        self.max_new_tokens = max_new_tokens

    def generate(self, image):
        """Return DePlot's decoded text for a PIL image (greedy decoding, as on the model card).

        DePlot's configuration switches the key/value cache off (text_config.use_cache =
        false), so it is switched on here: otherwise every new token recomputes attention
        over all earlier tokens and image patches, about ten times slower. The output is
        the same.
        """
        inputs = self.processor(images=image, text=DEPLOT_PROMPT, return_tensors="pt")
        with torch.inference_mode():
            token_ids = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, use_cache=True)
        return self.processor.decode(token_ids[0], skip_special_tokens=True)

    def run(self, image_path):
        """Read one chart image file: raw output, parsed table and inference time."""
        return read_chart_image(self.model_name, self.generate, parse_deplot_output, image_path)
