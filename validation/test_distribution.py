"""Laws for neoracer_spec.distribution."""

import math

import pytest

from neoracer_spec.distribution import Fixed, Normal, Uniform


def test_a_distribution_needs_finite_values_in_order():
    """A uniform of one value is not a Uniform: it is a Fixed."""
    bad = [(1.0, 1.0), (1.2, 1.1), (1.0, math.inf), (math.nan, 1.0), (-1e308, 1e308)]
    for low, high in bad:
        with pytest.raises(ValueError, match="uniform"):
            Uniform(low, high)
    for value in (math.inf, math.nan):
        with pytest.raises(ValueError, match="fixed"):
            Fixed(value)
    for mean, std in [(0.0, 0.0), (0.0, -1.0), (math.nan, 1.0), (0.0, math.inf)]:
        with pytest.raises(ValueError, match="normal"):
            Normal(mean, std)
