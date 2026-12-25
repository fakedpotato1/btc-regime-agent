"""Plain-English meaning of each position-sizing rule, shown by the agent and by the report page."""

SIZING_MEANING = {
    "A": "half size while the smoothed forecast says turbulent",
    "B": "size = 1 - P(turbulent)",
    "C": "size = P(calm) + 0.5 x P(normal) + 0.25 x P(turbulent)",
    "D": "volatility target: target volatility / forecast volatility, at most 1",
    "E": "half size while the smoothed forecast says calm",
    "F": "size = 1 - P(calm)",
    "G": "size = 0.25 x P(calm) + 0.5 x P(normal) + P(turbulent)",
}
