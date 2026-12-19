"""Simulate stationary multichannel time series with prescribed marginal distributions and Pearson correlations."""

from .translation import (
    calibrate,
    make_margin,
    simulate,
    simulate_blocks,
    stationary_factors,
    translate,
)

__all__ = [
    "calibrate",
    "make_margin",
    "simulate",
    "simulate_blocks",
    "stationary_factors",
    "translate",
]
