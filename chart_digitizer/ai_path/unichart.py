"""UniChart (ahmed-masry/unichart-base-960): a Donut-style chart model.

A Swin Transformer encoder reads the 960x960 chart image and an mBART decoder writes the
answer to a task prompt; "<extract_data_table>" asks for the data table.

The decoded text repeats the prompt, separates rows with " & " and cells with " | ",
and ends with the end token "</s>", e.g. on data/samples/sample_0002.png:

    <extract_data_table><s_answer> Characteristic | Revenue | Cost & Tokyo | 100.0 | 570.0 & ...</s>

A single series is headed "Characteristic | Value"; years come out as "1997.0".
"""

import re

import torch

from chart_digitizer.ai_path.reading import read_chart_image
from chart_digitizer.ai_path.table_parsing import TableParseError, table_from_rows

UNICHART_MODEL_ID = "ahmed-masry/unichart-base-960"
# Hugging Face commit used for the model-selection runs (pinned for reproducibility).
UNICHART_REVISION = "e145bd54ec4efbb6f944df5aef605450887f9280"
UNICHART_PROMPT = "<extract_data_table> <s_answer>"
ANSWER_START = "<s_answer>"
END_TOKEN = "</s>"
PAD_TOKEN = "<pad>"
# Rows are separated by "&" with spaces around it, so "R&D" stays one label.
ROW_SEPARATOR = re.compile(r"\s+&\s+")


def unichart_output_truncated(raw_output):
    """True when UniChart's text was cut at the length limit (it has no end token)."""
    return ANSWER_START in raw_output and END_TOKEN not in raw_output


def parse_unichart_output(raw_output):
    """Return {series: {x label: value}} from UniChart's decoded text.

    The prompt and the special tokens are removed; the first row is the header
    ("Characteristic", series names). Without the end token the text was cut at the
    length limit, so its last row may be cut too and is dropped.
    """
    cut_at_length_limit = unichart_output_truncated(raw_output)
    answer = raw_output.split(ANSWER_START)[-1].split(END_TOKEN)[0].replace(PAD_TOKEN, "")
    rows = [row.strip() for row in ROW_SEPARATOR.split(answer) if row.strip()]
    if cut_at_length_limit:
        rows = rows[:-1]
    if len(rows) < 2:
        raise TableParseError("no header and data rows in the UniChart output")
    cell_rows = [row.split("|") for row in rows]
    return table_from_rows(cell_rows[0], cell_rows[1:])


class UnichartRunner:
    """Loads UniChart once and reads chart images on the CPU."""

    model_name = "unichart"

    def __init__(self, model_id=UNICHART_MODEL_ID, revision=UNICHART_REVISION, num_beams=4):
        # Imported here so that parsing code can be used without loading transformers.
        from transformers import DonutProcessor, VisionEncoderDecoderModel

        self.processor = DonutProcessor.from_pretrained(model_id, revision=revision)
        self.model = VisionEncoderDecoderModel.from_pretrained(model_id, revision=revision).eval()
        self.num_beams = num_beams
        self.prompt_ids = self.processor.tokenizer(
            UNICHART_PROMPT, add_special_tokens=False, return_tensors="pt"
        ).input_ids

    def generate(self, image):
        """Return UniChart's decoded text for a PIL image (settings from the model card)."""
        tokenizer = self.processor.tokenizer
        pixel_values = self.processor(image, return_tensors="pt").pixel_values
        with torch.inference_mode():
            outputs = self.model.generate(
                pixel_values,
                decoder_input_ids=self.prompt_ids,
                max_length=self.model.decoder.config.max_position_embeddings,
                early_stopping=True,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                use_cache=True,
                num_beams=self.num_beams,
                bad_words_ids=[[tokenizer.unk_token_id]],
                return_dict_in_generate=True,
            )
        return self.processor.batch_decode(outputs.sequences)[0]

    def run(self, image_path):
        """Read one chart image file: raw output, parsed table and inference time."""
        return read_chart_image(self.model_name, self.generate, parse_unichart_output, image_path)
