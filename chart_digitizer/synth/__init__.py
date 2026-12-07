"""Synthetic chart generation with exact ground truth.

Charts are drawn with matplotlib from random but seeded parameters, so every value,
axis limit and mark pixel position is known exactly. The generated set is used to
measure how well each chart reader recovers the data table.
"""
