"""Laws for neoracer_spec.distribution."""

import math

import numpy as np
import pytest

from neoracer_spec.distribution import Fixed, Uniform


def test_a_distribution_gives_an_array_what_it_gives_each_unit_draw():
    """at() of an array of unit draws is at() of each, within low and high,
    and a Fixed gives its value whatever the draw."""
    units = np.random.default_rng(0).random(50)
    for distribution in (Fixed(0.7), Uniform(-0.2, 1.5)):
        values = distribution.at(units)
        assert values.shape == units.shape, distribution
        assert values.tolist() == [distribution.at(u) for u in units.tolist()]
        assert np.all((distribution.low <= values) & (values <= distribution.high))
    assert Uniform(-0.2, 1.5).at(0.0) == -0.2
    assert Fixed(0.7).at(0.3) == 0.7


def test_a_distribution_needs_finite_values_in_order():
    """A uniform of one value is not a Uniform: it is a Fixed."""
    bad = [(1.0, 1.0), (1.2, 1.1), (1.0, math.inf), (math.nan, 1.0), (-1e308, 1e308)]
    for low, high in bad:
        with pytest.raises(ValueError, match="uniform"):
            Uniform(low, high)
    for value in (math.inf, math.nan):
        with pytest.raises(ValueError, match="fixed"):
            Fixed(value)
