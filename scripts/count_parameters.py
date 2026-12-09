"""Count the parameters of the pretrained models from their weight files, without building a model.

docs/model_analysis.md quotes these counts. The weights are the ones the project loads:
DePlot at its pinned revision from the Hugging Face cache, and EasyOCR's detector (CRAFT,
craft_mlt_25k.pth) and English recognizer (english_g2.pth) from ~/.EasyOCR/model. Both are
downloaded on first use (by the app, the command line or scripts/run_chart_model.py). A
safetensors file is read from its header alone; a PyTorch file is loaded on the CPU with
weights_only=True. The running statistics of batch normalization are saved with the weights
but are buffers, not parameters, and are left out.

Usage (from the repository root):
    python scripts/count_parameters.py
"""

import json
import math
import struct
import sys
from collections import Counter
from pathlib import Path

# Make the repository root importable when this file is run as a script.
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from chart_digitizer.ai_path.deplot import DEPLOT_MODEL_ID, DEPLOT_REVISION  # noqa: E402

EASYOCR_DIR = Path.home() / ".EasyOCR" / "model"
# Batch-normalization buffers: in the weight file, not parameters.
BUFFERS = ("num_batches_tracked", "running_mean", "running_var")


def safetensors_shapes(path):
    """{tensor name: shape} from a safetensors header (an 8-byte little-endian length, then JSON)."""
    with open(path, "rb") as weights:
        size = struct.unpack("<Q", weights.read(8))[0]
        header = json.loads(weights.read(size))
    return {name: entry["shape"] for name, entry in header.items() if name != "__metadata__"}


def torch_shapes(path):
    """{tensor name: shape} of a PyTorch state dict, without the batch-normalization buffers."""
    import torch

    state = torch.load(path, map_location="cpu", weights_only=True)
    return {name.removeprefix("module."): list(tensor.shape) for name, tensor in state.items()
            if hasattr(tensor, "shape") and not name.endswith(BUFFERS)}


def report(title, shapes, depth):
    """Print the total and the count per name prefix of `depth` parts, largest first; return the shapes."""
    counts = Counter()
    for name, shape in shapes.items():
        counts[".".join(name.split(".")[:depth])] += math.prod(shape)
    print(f"{title}: {sum(counts.values()):,} parameters ({len(shapes)} tensors)")
    for name, count in sorted(counts.items(), key=lambda item: -item[1]):
        print(f"  {name}: {count:,}")
    return shapes


def main():
    """Count DePlot (encoder and decoder), CRAFT and the English recognizer, with a few telling shapes."""
    from huggingface_hub import hf_hub_download

    deplot = hf_hub_download(DEPLOT_MODEL_ID, "model.safetensors", revision=DEPLOT_REVISION, local_files_only=True)
    shapes = report(f"DePlot ({DEPLOT_MODEL_ID} at {DEPLOT_REVISION[:7]})", safetensors_shapes(deplot), 2)
    for key in ("encoder.embeddings.patch_projection.weight", "encoder.embeddings.row_embedder.weight",
                "decoder.embed_tokens.weight", "decoder.lm_head.weight"):
        print(f"  shape {key}: {shapes.get(key)}")

    report("EasyOCR detector CRAFT (craft_mlt_25k.pth)", torch_shapes(EASYOCR_DIR / "craft_mlt_25k.pth"), 1)
    recognizer = report("EasyOCR recognizer (english_g2.pth)", torch_shapes(EASYOCR_DIR / "english_g2.pth"), 1)
    for name, shape in recognizer.items():
        if name.startswith(("Prediction", "SequenceModeling.0.rnn.weight_ih_l0", "FeatureExtraction.ConvNet.0.weight")):
            print(f"  shape {name}: {shape}")


if __name__ == "__main__":
    main()
