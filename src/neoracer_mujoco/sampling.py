"""
Draw a value from a distribution (neoracer_spec.distribution) with numpy's
random generator.

A distribution is a pure function of a unit draw, so this module only makes
the unit draw that the distribution names. A distribution that names none
takes nothing from the generator, so a fixed value leaves every later draw
as it was.
"""

from typing import assert_never

import numpy as np

from neoracer_spec.distribution import Distribution


def draw(distribution: Distribution, rng: np.random.Generator) -> float:
    """A value of distribution. A Uniform(low, high) gives what
    rng.uniform(low, high) gives, and a Normal(mean, std) what
    rng.normal(mean, std) gives, bit for bit."""
    match distribution.draws:
        case "none":
            return distribution.at(0.0)
        case "uniform":
            return distribution.at(rng.random())
        case "normal":
            return distribution.at(rng.standard_normal())
        case _:
            assert_never(distribution.draws)
