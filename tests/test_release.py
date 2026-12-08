"""Tests for the chart release: the zip of one split, its sha256 list, and the check the
Colab notebook runs on the downloaded files.
"""

import zipfile

import pytest

from chart_digitizer.checksums import file_sha256, verify_checksums
from chart_digitizer.synth.dataset import generate_splits, read_index
from chart_digitizer.synth.release import build_split_release


def test_the_release_zip_holds_every_listed_file_and_passes_the_check(tmp_path):
    data_dir = tmp_path / "generated"
    generate_splits(seed=2039, output_root=data_dir, splits=["val"], sizes={"val": 2})
    zip_path, checksum_path = tmp_path / "val_charts.zip", tmp_path / "val_charts.sha256"

    file_count = build_split_release(data_dir, "val", zip_path, checksum_path)

    assert file_count == 7  # index.csv and, per chart, its image, JSON and CSV
    extract_dir = tmp_path / "extracted"
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(extract_dir)
    assert verify_checksums(extract_dir, checksum_path) == 7
    assert [row["chart_id"] for row in read_index(extract_dir / "index.csv")] == ["val_0000", "val_0001"]


def test_the_check_names_missing_and_changed_files(tmp_path):
    (tmp_path / "a.png").write_bytes(b"chart a")
    (tmp_path / "b.png").write_bytes(b"chart b")
    checksum_path = tmp_path / "charts.sha256"
    checksum_path.write_text(f"{file_sha256(tmp_path / 'a.png')}  a.png\n{'0' * 64}  b.png\n{'1' * 64}  c.png\n",
                             encoding="utf-8")

    with pytest.raises(ValueError, match=r"missing \['c.png'\], changed \['b.png'\]"):
        verify_checksums(tmp_path, checksum_path)
