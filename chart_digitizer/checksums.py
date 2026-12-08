"""SHA-256 lists of data files: write them, and check files against them.

The Colab notebook downloads the validation charts as a zip from a GitHub release and
checks every file against the list committed in the repository, so that OneChart reads
exactly the images the laptops read. Only the standard library is used, because the
notebook runs this with Colab's Python, not the project environment.

The list has the format of the sha256sum tool: "<hash>  <path relative to the data folder>".
"""

import hashlib
from pathlib import Path

BLOCK_SIZE = 1 << 16
SHOWN_NAMES = 10  # file names shown in an error message


def file_sha256(path):
    """SHA-256 of a file's bytes, as a lowercase hex string."""
    digest = hashlib.sha256()
    with open(path, "rb") as data_file:
        for block in iter(lambda: data_file.read(BLOCK_SIZE), b""):
            digest.update(block)
    return digest.hexdigest()


def write_checksum_list(data_dir, relative_paths, checksum_path):
    """Write the hashes of the given files (paths relative to data_dir, "/" separators)."""
    lines = [f"{file_sha256(Path(data_dir) / relative_path)}  {relative_path}" for relative_path in relative_paths]
    Path(checksum_path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def read_checksum_list(checksum_path):
    """Read a checksum list into {relative path: hash}."""
    checksums = {}
    for line in Path(checksum_path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            expected_hash, relative_path = line.split(maxsplit=1)
            checksums[relative_path.strip().lstrip("*")] = expected_hash.lower()
    return checksums


def verify_checksums(data_dir, checksum_path):
    """Check every listed file under data_dir; return the number of files checked.

    Raises ValueError naming the files that are missing or whose bytes differ.
    """
    data_dir = Path(data_dir)
    missing, changed = [], []
    checksums = read_checksum_list(checksum_path)
    for relative_path, expected_hash in sorted(checksums.items()):
        file_path = data_dir / relative_path
        if not file_path.is_file():
            missing.append(relative_path)
        elif file_sha256(file_path) != expected_hash:
            changed.append(relative_path)
    if missing or changed:
        raise ValueError(f"Files do not match {Path(checksum_path).name}: missing {missing[:SHOWN_NAMES]}, "
                         f"changed {changed[:SHOWN_NAMES]} ({len(missing)} missing, {len(changed)} changed)")
    return len(checksums)
