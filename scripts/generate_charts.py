"""Generate the synthetic chart dataset (or the small committed sample set).

Examples (run from the repository root):
    python scripts/generate_charts.py --seed 2039                # all 600 charts -> data/generated/
    python scripts/generate_charts.py --seed 2039 --splits val   # only the 120 validation charts
    python scripts/generate_charts.py --seed 2039 --samples      # 12 sample charts -> data/samples/
    python scripts/generate_charts.py --splits fresh             # the 120 fresh held-out charts

Every chart is seeded from (seed, split, index), so the same command always rebuilds the
same images and ground truth. Without --seed every split takes its own seed: 2039 for
train, val and test, 2040 for the fresh held-out split of the final evaluation.
"""

import argparse
import sys
import time
from pathlib import Path

# Make the repository root importable when this file is run as a script.
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from chart_digitizer.synth.dataset import SPLIT_SEEDS, SPLIT_SIZES, generate_samples, generate_splits  # noqa: E402


def parse_arguments():
    """Read the command-line options."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=None,
                        help="base random seed (default: each split's own, 2039; 2040 for fresh)")
    parser.add_argument("--splits", nargs="+", choices=list(SPLIT_SEEDS), default=list(SPLIT_SIZES),
                        help="splits to generate (default: train val test; fresh on request)")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "data" / "generated",
                        help="dataset root folder (default: data/generated)")
    parser.add_argument("--samples", action="store_true",
                        help="generate the 12-chart sample set instead of the splits")
    parser.add_argument("--samples-output", type=Path, default=REPO_ROOT / "data" / "samples",
                        help="sample set folder (default: data/samples)")
    return parser.parse_args()


def main():
    """Generate the requested charts and print a short summary."""
    arguments = parse_arguments()
    start_time = time.perf_counter()

    if arguments.samples:
        rows = generate_samples(seed=arguments.seed or SPLIT_SEEDS["train"], output_dir=arguments.samples_output)
        destination = arguments.samples_output
    else:
        rows = generate_splits(seed=arguments.seed, output_root=arguments.output,
                               splits=arguments.splits, show_progress=True)
        destination = arguments.output

    elapsed = time.perf_counter() - start_time
    print(f"{len(rows)} charts listed in {destination / 'index.csv'} ({elapsed:.1f} s)")


if __name__ == "__main__":
    main()
