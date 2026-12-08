"""Package one split of the generated dataset as a zip with a SHA-256 list of its files.

The zip is attached to a GitHub release, and the list is committed to the repository. The
OneChart Colab notebook downloads the zip and checks it against the list, instead of
regenerating the charts on Colab, where other fonts could change the images.

The zip holds an index.csv with the split's charts only, and every chart's image, JSON
and CSV file, under the same relative paths as in data/generated.
"""

import tempfile
import zipfile
from pathlib import Path

from chart_digitizer.checksums import write_checksum_list
from chart_digitizer.synth.dataset import read_index, write_index


def build_split_release(data_dir, split, zip_path, checksum_path):
    """Write the zip of one split and its checksum list; return the number of files in it."""
    data_dir, zip_path = Path(data_dir), Path(zip_path)
    rows = [row for row in read_index(data_dir / "index.csv") if row["split"] == split]
    if not rows:
        raise ValueError(f"no '{split}' charts in {data_dir / 'index.csv'}")
    chart_files = [row[column] for row in rows for column in ("image_file", "json_file", "csv_file")]

    with tempfile.TemporaryDirectory() as staging_name:
        # The split's own index.csv, then the chart files, all under the same relative paths.
        staging_dir = Path(staging_name)
        write_index(rows, staging_dir / "index.csv")
        relative_paths = ["index.csv"] + chart_files
        zip_path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.write(staging_dir / "index.csv", "index.csv")
            for relative_path in chart_files:
                archive.write(data_dir / relative_path, relative_path)

    # Hashes of exactly the bytes in the zip: unpack it once and hash what came out.
    Path(checksum_path).parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as check_name:
        with zipfile.ZipFile(zip_path) as archive:
            archive.extractall(check_name)
        write_checksum_list(check_name, relative_paths, checksum_path)
    return len(relative_paths)
