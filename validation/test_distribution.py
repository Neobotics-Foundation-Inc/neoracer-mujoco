"""Laws for neoracer_spec.distribution."""

import math

import numpy as np
import pytest

from neoracer_spec.distribution import Fixed, Normal, Uniform


def test_a_distribution_gives_an_array_what_it_gives_each_unit_draw():
    """at() of an array of unit draws is at() of each, within low and high
    if the distribution has them, and a Fixed gives its value whatever the
    draw."""
    units = np.random.default_rng(0).random(50)
    for distribution in (Fixed(0.7), Uniform(-0.2, 1.5), Normal(0.3, 0.04)):
        values = distribution.at(units)
        assert values.shape == units.shape, distribution
        assert values.tolist() == [distribution.at(u) for u in units.tolist()]
        if not isinstance(distribution, Normal):
            low, high = distribution.low, distribution.high
            assert np.all((low <= values) & (values <= high)), distribution
    assert Uniform(-0.2, 1.5).at(0.0) == -0.2
    assert Fixed(0.7).at(0.3) == 0.7
    assert Normal(0.3, 0.04).at(0.0) == 0.3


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
