"""Package one split of the generated charts as a zip and write the SHA-256 list of its files.

The zip is attached to a GitHub release; the list is committed (data/<split>_charts_<tag>.sha256),
and the OneChart Colab notebook checks the downloaded charts against it.

Usage (from the repository root, after generating the dataset):
    python scripts/make_split_release.py --split val --tag v0.1
    gh release upload v0.1 outputs/release/val_charts_v0.1.zip     # or gh release create
"""

import argparse
import sys
from pathlib import Path

# Make the repository root importable when this file is run as a script.
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from chart_digitizer.synth.release import build_split_release  # noqa: E402


def parse_arguments():
    """Read the command-line options."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", default="val", help="dataset split to package (default: val)")
    parser.add_argument("--tag", default="v0.1", help="release tag, used in the file names (default: v0.1)")
    parser.add_argument("--data", type=Path, default=REPO_ROOT / "data" / "generated",
                        help="generated dataset root (default: data/generated)")
    return parser.parse_args()


def main():
    """Write outputs/release/<split>_charts_<tag>.zip and data/<split>_charts_<tag>.sha256."""
    arguments = parse_arguments()
    name = f"{arguments.split}_charts_{arguments.tag}"
    zip_path = REPO_ROOT / "outputs" / "release" / f"{name}.zip"
    checksum_path = REPO_ROOT / "data" / f"{name}.sha256"
    file_count = build_split_release(arguments.data, arguments.split, zip_path, checksum_path)
    print(f"{file_count} files -> {zip_path} ({zip_path.stat().st_size / 1e6:.1f} MB); list: {checksum_path}")


if __name__ == "__main__":
    main()
