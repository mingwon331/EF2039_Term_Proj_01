"""Chart digitizer: read a chart image and report which values not to trust.

The package is organized by pipeline stage:

- ``synth``: synthetic chart generator with exact ground truth.
- ``ai_path``: runners for pretrained chart-to-table models (AI path).
- ``eval``: matching predictions to ground truth and computing error metrics.
- ``cv_path``: classical computer-vision reader (placeholder, planned for Day 2).
- ``crosscheck``: flags values where the two paths disagree (placeholder, Day 2).
"""

__version__ = "0.1.0"
