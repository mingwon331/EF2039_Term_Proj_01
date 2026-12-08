"""Tests for how the runners drive generation, using a tiny randomly initialized model.

The real DePlot takes tens of seconds per chart on the CPU. A one-layer Pix2Struct model
built from DePlot's own configuration (taken from the local Hugging Face cache) runs in
a moment and goes through the same runner code.
"""

from pathlib import Path

import pytest
import torch
from PIL import Image

transformers = pytest.importorskip("transformers")

from chart_digitizer.ai_path.deplot import DEPLOT_MODEL_ID, DEPLOT_REVISION, DeplotRunner  # noqa: E402

SAMPLE_IMAGE = Path(__file__).resolve().parents[1] / "data" / "samples" / "sample_0002.png"
TINY_GENERATION_STEPS = 4


@pytest.fixture(scope="module")
def tiny_deplot_dir(tmp_path_factory):
    """A one-layer DePlot (same configuration, incl. use_cache = false) with DePlot's processor."""
    try:
        config = transformers.Pix2StructConfig.from_pretrained(
            DEPLOT_MODEL_ID, revision=DEPLOT_REVISION, local_files_only=True)
        processor = transformers.Pix2StructProcessor.from_pretrained(
            DEPLOT_MODEL_ID, revision=DEPLOT_REVISION, local_files_only=True)
    except OSError:
        pytest.skip("DePlot is not in the local Hugging Face cache")

    # Shrink every layer; keep the vocabulary, the patch size and the cache setting.
    text_config, vision_config = config.text_config, config.vision_config
    text_config.hidden_size, text_config.d_kv, text_config.d_ff = 32, 8, 64
    text_config.num_layers, text_config.num_heads = 1, 4
    text_config.eos_token_id = text_config.vocab_size - 1  # an end token the random model will not pick
    vision_config.hidden_size, vision_config.d_kv, vision_config.d_ff = 32, 8, 64
    vision_config.num_hidden_layers, vision_config.num_attention_heads = 1, 4

    torch.manual_seed(0)
    model_dir = tmp_path_factory.mktemp("tiny_deplot")
    transformers.Pix2StructForConditionalGeneration(config).save_pretrained(model_dir)
    processor.save_pretrained(model_dir)
    return model_dir


def test_deplot_runner_generates_with_the_key_value_cache(tiny_deplot_dir):
    # DePlot's configuration switches the cache off. Without it, every new token recomputes
    # attention over all earlier tokens and all image patches (about 10x slower).
    runner = DeplotRunner(model_id=str(tiny_deplot_dir), revision=None, max_new_tokens=TINY_GENERATION_STEPS)
    decoder_input_lengths = []

    def record_decoder_input(module, args, kwargs):
        input_ids = kwargs.get("input_ids", args[0] if args else None)
        decoder_input_lengths.append(input_ids.shape[1])

    runner.model.decoder.register_forward_pre_hook(record_decoder_input, with_kwargs=True)
    runner.generate(Image.open(SAMPLE_IMAGE).convert("RGB"))

    # With the cache, each step feeds only the newest token.
    assert decoder_input_lengths == [1] * TINY_GENERATION_STEPS


def test_deplot_runner_records_a_stop_at_the_token_limit(tiny_deplot_dir):
    # The tiny model never writes its end token, so it always runs into the limit.
    runner = DeplotRunner(model_id=str(tiny_deplot_dir), revision=None, max_new_tokens=TINY_GENERATION_STEPS)
    reading = runner.run(SAMPLE_IMAGE)
    assert reading.extra == {"generated_tokens": TINY_GENERATION_STEPS, "stopped_at_limit": True}
