"""Checks that the conda environment file and the pip requirements stay in sync.

environment.yml (conda route) and requirements.txt (venv route) must list the same
pip packages so that both setup routes install the same versions. These tests fail
when someone edits one file and forgets the other.
"""

from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def read_requirement_lines(requirements_path):
    """Return the non-empty, non-comment lines of a pip requirements file."""
    requirement_lines = []
    for raw_line in requirements_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if line and not line.startswith("#"):
            requirement_lines.append(line)
    return requirement_lines


def read_environment_file():
    """Load environment.yml from the repository root as a dictionary."""
    with open(REPO_ROOT / "environment.yml", encoding="utf-8") as environment_file:
        return yaml.safe_load(environment_file)


def test_environment_pip_section_matches_requirements():
    environment = read_environment_file()
    pip_sections = [
        dependency["pip"]
        for dependency in environment["dependencies"]
        if isinstance(dependency, dict) and "pip" in dependency
    ]
    assert len(pip_sections) == 1, "environment.yml needs exactly one pip section"
    assert pip_sections[0] == read_requirement_lines(REPO_ROOT / "requirements.txt")


def test_environment_pins_python_310():
    environment = read_environment_file()
    assert "python=3.10" in environment["dependencies"]
