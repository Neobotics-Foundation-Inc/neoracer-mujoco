"""Laws for sampling.py."""

import numpy as np

from neoracer_mujoco import sampling
from neoracer_spec.distribution import Fixed, Normal, Uniform


def test_draw_gives_what_numpy_draws():
    """A draw is numpy's own, bit for bit, so code that moves to a
    distribution keeps the values of its seeds; a Fixed takes no draw."""
    rng, expected = np.random.default_rng(0), np.random.default_rng(0)
    for _ in range(20):
        assert sampling.draw(Uniform(0.3, 0.9), rng) == expected.uniform(0.3, 0.9)
        assert sampling.draw(Fixed(0.5), rng) == 0.5
        assert sampling.draw(Normal(0.1, 0.04), rng) == expected.normal(0.1, 0.04)
    assert rng.random() == expected.random()
