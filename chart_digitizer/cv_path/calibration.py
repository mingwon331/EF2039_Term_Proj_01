"""Map pixel rows to values on a linear y axis, from the tick labels that OCR read.

The fit is value = slope * row + intercept, by least squares on the ticks that agree with
each other. A misread label (a dropped decimal point, a 7 read as 1) would pull a plain
least-squares line away from the true one, so the ticks are first screened RANSAC-style:
every pair of readable ticks proposes a line, and the line that the most ticks agree with
(within TOLERANCE_PX, measured as a row distance) wins. There are at most a dozen ticks,
so all pairs are tried instead of a random sample, and the result is deterministic.

OCR also drops decimal points ("2.00" read as "200"), and on one axis it tends to drop
many of them, so the wrong readings agree with each other on a line 100 times too steep.
A reading can therefore carry alternative values (the label with the decimal point put
back). Every candidate value of a tick takes part in the screening; the line with the
most agreeing ticks wins, and among equally many, the line that takes more labels as
OCR read them. An axis of integers (0, 25, 50) thus stays integer, while one label read
with its point ("1.00") is enough to put the points back on the others.

At least MIN_TICKS ticks must agree; otherwise there is no calibration. Values must grow
upwards (a negative slope), as on every chart in this project.

The same rule can also go wrong: one label that lost a zero ("200" read as "20") lets
the other labels' alternatives (500 as 50.0, 400 as 40.0, ...) agree on a line ten times
too flat, which then fits more ticks than the labels as read. scale_conflict spots this
(the winner overrides several confident labels and changes the scale by a factor of
ten), the caller reads the conflicting labels again, and resolve_scale_conflict accepts
a new reading only if it recovers a digit (more digits than the first reading) and lies
on the line of the labels as OCR read them.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, replace

import numpy as np

TOLERANCE_PX = 1.5   # a tick agrees with a line if its row is at most this far from it
MIN_TICKS = 2
# A scale conflict: the winning line is SCALE_FACTOR times steeper or flatter than the line of
# the literal labels (within SCALE_TOLERANCE) and overrides at least CONFLICT_OVERRIDES labels
# that OCR read with a confidence of at least CONFLICT_CONFIDENCE.
SCALE_FACTOR = 10.0
SCALE_TOLERANCE = 0.05
CONFLICT_OVERRIDES = 2
CONFLICT_CONFIDENCE = 0.5


@dataclass(frozen=True)
class TickReading:
    """One y-axis tick: where its mark is and what its label says."""

    pixel: float                 # row of the tick mark (continuous image coordinates)
    value: float | None          # the label as a number; None if it could not be read as one
    text: str = ""               # the label as OCR read it
    confidence: float = 0.0      # OCR confidence, 0..1
    alternatives: tuple = ()     # other values the label may show (a decimal point OCR dropped)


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


def candidates(tick):
    """(value, read as is) pairs a tick's label may show: its reading first, then the alternatives."""
    values = []
    if tick.value is not None and math.isfinite(tick.value):
        values.append((float(tick.value), True))
    values.extend((float(value), False) for value in tick.alternatives if math.isfinite(value))
    return values


def best_consensus(tick_candidates, tolerance_px):
    """{tick index: value} of the largest set of ticks that agree with a line through two candidates."""
    best_score, best_choice = None, {}
    for first, second in itertools.combinations(range(len(tick_candidates)), 2):
        for (value_a, _), (value_b, _) in itertools.product(tick_candidates[first][1], tick_candidates[second][1]):
            pixel_a, pixel_b = tick_candidates[first][0], tick_candidates[second][0]
            if pixel_a == pixel_b or value_a == value_b:
                continue
            slope = (value_b - value_a) / (pixel_b - pixel_a)
            if slope >= 0:
                continue   # values would grow downwards
            intercept = value_a - slope * pixel_a

            # Every tick agrees through its candidate closest to the line (row distance).
            choice, literal_count, distance_sum = {}, 0, 0.0
            for index, (pixel, values) in enumerate(tick_candidates):
                distances = [(abs(pixel - (value - intercept) / slope), not literal, value)
                             for value, literal in values]
                if not distances:
                    continue
                distance, not_literal, value = min(distances)
                if distance <= tolerance_px:
                    choice[index] = value
                    literal_count += not not_literal
                    distance_sum += distance
            score = (len(choice), literal_count, -distance_sum)
            if best_score is None or score > best_score:
                best_score, best_choice = score, choice
    return best_choice


def fit_calibration(ticks, tolerance_px=TOLERANCE_PX):
    """Fit value = slope * row + intercept to the agreeing ticks; None if fewer than MIN_TICKS agree."""
    ticks = list(ticks)
    choice = best_consensus([(tick.pixel, candidates(tick)) for tick in ticks], tolerance_px)
    if len(choice) < MIN_TICKS:
        return None

    # Least squares on the agreeing ticks only, each with the value it agreed with.
    used = [replace(ticks[index], value=choice[index]) for index in sorted(choice)]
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
        ticks_rejected=tuple(tick for index, tick in enumerate(ticks) if index not in choice),
        residuals=tuple(float(residual) for residual in residuals),
    )


def literal_calibration(ticks):
    """The calibration from the labels as OCR read them (no decimal point put back), or None."""
    return fit_calibration([replace(tick, alternatives=()) for tick in ticks])


def scale_conflict(ticks, calibration):
    """Indices of the ticks to read again when the winning line may rest on a dropped digit; () if none.

    A conflict: the winning calibration is SCALE_FACTOR times steeper or flatter than the line
    of the literal labels, and takes at least CONFLICT_OVERRIDES confident labels as other
    values than OCR read. The ticks to read again are those off the literal line.
    """
    literal = literal_calibration(ticks) if calibration is not None else None
    if literal is None:
        return ()
    ratio = calibration.slope / literal.slope
    if not any(abs(ratio / factor - 1.0) <= SCALE_TOLERANCE for factor in (SCALE_FACTOR, 1.0 / SCALE_FACTOR)):
        return ()
    used_values = {tick.pixel: tick.value for tick in calibration.ticks_used}
    overridden = [tick for tick in ticks
                  if tick.pixel in used_values and tick.value is not None and used_values[tick.pixel] != tick.value
                  and tick.confidence >= CONFLICT_CONFIDENCE]
    if len(overridden) < CONFLICT_OVERRIDES:
        return ()
    on_literal_line = {tick.pixel for tick in literal.ticks_used}
    return tuple(index for index, tick in enumerate(ticks) if tick.pixel not in on_literal_line)


def digit_count(text):
    """The number of digits in a label."""
    return sum(character.isdigit() for character in str(text))


def resolve_scale_conflict(ticks, calibration, rereads, tolerance_px=TOLERANCE_PX):
    """(ticks, calibration) after the conflicting labels were read again.

    rereads is {tick index: [(text, confidence), ...]}, the readings in the order to try. The
    first that recovers a digit (more digits than the first reading: a dropped digit is the
    failure this repairs; fewer could undo decimal points rightly put back) and whose value
    lies on the line of the literal labels replaces the old reading, and the calibration is
    fitted again. Otherwise both are returned unchanged.
    """
    from chart_digitizer.cv_path.axis_text import axis_decimals, clean_label, decimal_alternatives, tick_label_values

    literal = literal_calibration(ticks)
    new_ticks = list(ticks)
    for index, candidates in rereads.items():
        for text, confidence in candidates:
            value = tick_label_values([text])[0] if text else None
            if (value is None or literal is None or digit_count(text) <= digit_count(ticks[index].text)
                    or abs(literal.pixel_of(value) - ticks[index].pixel) > tolerance_px):
                continue
            new_ticks[index] = replace(ticks[index], value=value, text=text, confidence=confidence)
            break
    if new_ticks == list(ticks):
        return ticks, calibration

    # The decimal-point alternatives of the new labels, as the label reader would give them.
    labels = [clean_label(tick.text) for tick in new_ticks]
    decimals = axis_decimals(labels)
    new_ticks = [replace(tick, alternatives=decimal_alternatives(label, decimals)) if tick is not ticks[index] else tick
                 for index, (tick, label) in enumerate(zip(new_ticks, labels))]
    refit = fit_calibration(new_ticks, tolerance_px)
    return (new_ticks, refit) if refit is not None else (ticks, calibration)
