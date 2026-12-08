"""Static checks on the OneChart Colab notebook (it cannot run here: it needs a CUDA GPU).

Its code cells must compile, it must open from GitHub in Colab, guard the GPU query, and
check the charts it downloads against a SHA-256 list that is in the repository.
"""

import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "onechart_val_colab.ipynb"
COLAB_LINK = ("https://colab.research.google.com/github/mingwon331/EF2039_Term_Proj_01/blob/main/"
              "notebooks/onechart_val_colab.ipynb")


def notebook_cells():
    """The notebook's cells as (cell type, source text)."""
    notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    return [(cell["cell_type"], "".join(cell["source"])) for cell in notebook["cells"]]


def test_every_code_cell_compiles():
    for index, (cell_type, source) in enumerate(notebook_cells()):
        if cell_type == "code":
            compile(source, f"{NOTEBOOK_PATH.name} cell {index}", "exec")


def test_the_notebook_opens_in_colab_guards_the_gpu_query_and_checks_its_charts():
    cells = notebook_cells()
    assert COLAB_LINK in cells[0][1]
    code = "\n".join(source for cell_type, source in cells if cell_type == "code")
    assert "except FileNotFoundError" in code and "nvidia-smi" in code
    assert "verify_checksums(" in code and "generate_charts.py" not in code

    # The checksum list the notebook names is committed, and the release zip it downloads is v0.1's.
    checksum_file = re.search(r'CHECKSUM_FILE = "([^"]+)"', code).group(1)
    assert (REPO_ROOT / checksum_file).is_file()
    assert "releases/download/v0.1/val_charts_v0.1.zip" in code
