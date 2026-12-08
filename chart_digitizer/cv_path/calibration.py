"""Map pixel rows to values on a linear y axis, from the tick labels that OCR read.

The fit is value = slope * row + intercept, by least squares on the ticks that agree with
each other. A misread label (a dropped decimal point, a 7 read as 1) would pull a plain
least-squares line away from the true one, so the ticks are first screened RANSAC-style:
every pair of readable ticks proposes a line, and the line that the most ticks agree with
(within TOLERANCE_PX, measured as a row distance) wins. There are at most a dozen ticks,
so all pairs are tried instead of a random sample, and the result is deterministic.

At least MIN_TICKS ticks must agree; otherwise there is no calibration. Values must grow
upwards (a negative slope), as on every chart in this project.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np

TOLERANCE_PX = 1.5   # a tick agrees with a line if its row is at most this far from it
MIN_TICKS = 2


@dataclass(frozen=True)
class TickReading:
    """One y-axis tick: where its mark is and what its label says."""

    pixel: float                 # row of the tick mark (continuous image coordinates)
    value: float | None          # the label as a number; None if it could not be read as one
    text: str = ""               # the label as OCR read it
    confidence: float = 0.0      # OCR confidence, 0..1


@dataclass(frozen=True)
class AxisCalibration:
    """value = slope * row + intercept, and what the fit was based on."""

    slope: float
    intercept: float
    r_squared: float
    ticks_used: tuple            # TickReadings that agree with the line
    ticks_rejected: tuple        # unreadable or disagreeing TickReadings
    residuals: tuple             # value - fitted value for each tick used

    def value_at(self, pixel):
        """The value shown at an image row."""
        return self.slope * pixel + self.intercept

    def pixel_of(self, value):
        """The image row at which a value is drawn."""
        return (value - self.intercept) / self.slope


def readable(tick):
    """True if a tick's label was read as a finite number."""
    return tick.value is not None and math.isfinite(tick.value)


def best_consensus(ticks, tolerance_px):
    """Indices of the largest set of ticks that agree with a line through two of them."""
    best_score, best_inliers = None, []
    for first, second in itertools.combinations(range(len(ticks)), 2):
        tick_a, tick_b = ticks[first], ticks[second]
        if tick_a.pixel == tick_b.pixel or tick_a.value == tick_b.value:
            continue
        slope = (tick_b.value - tick_a.value) / (tick_b.pixel - tick_a.pixel)
        if slope >= 0:
            continue   # values would grow downwards
        intercept = tick_a.value - slope * tick_a.pixel

        # Row distance of every tick from the proposed line; more agreeing ticks win, and
        # among equally many, the closer fit.
        distances = [abs(tick.pixel - (tick.value - intercept) / slope) for tick in ticks]
        inliers = [index for index, distance in enumerate(distances) if distance <= tolerance_px]
        score = (len(inliers), -sum(distances[index] for index in inliers))
        if best_score is None or score > best_score:
            best_score, best_inliers = score, inliers
    return best_inliers


def fit_calibration(ticks, tolerance_px=TOLERANCE_PX):
    """Fit value = slope * row + intercept to the agreeing ticks; None if fewer than MIN_TICKS agree."""
    ticks = list(ticks)
    readable_indices = [index for index, tick in enumerate(ticks) if readable(tick)]
    candidates = [ticks[index] for index in readable_indices]
    inliers = best_consensus(candidates, tolerance_px)
    if len(inliers) < MIN_TICKS:
        return None
    used_indices = {readable_indices[index] for index in inliers}

    # Least squares on the agreeing ticks only.
    used = [ticks[index] for index in sorted(used_indices)]
    pixels = np.array([tick.pixel for tick in used], dtype=float)
    values = np.array([tick.value for tick in used], dtype=float)
    slope, intercept = np.polyfit(pixels, values, 1)
    residuals = values - (slope * pixels + intercept)
    total_variation = float(np.sum((values - values.mean()) ** 2))
    r_squared = 1.0 - float(np.sum(residuals ** 2)) / total_variation if total_variation > 0 else 0.0
    return AxisCalibration(
        slope=float(slope),
        intercept=float(intercept),
        r_squared=r_squared,
        ticks_used=tuple(used),
        ticks_rejected=tuple(tick for index, tick in enumerate(ticks) if index not in used_indices),
        residuals=tuple(float(residual) for residual in residuals),
    )
