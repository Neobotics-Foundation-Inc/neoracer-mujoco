"""Laws for sampling.py."""

import numpy as np
import pytest

from neoracer_mujoco import sampling
from neoracer_mujoco.sampling import Distribution, Key
from neoracer_spec.distribution import Fixed, Normal, Uniform


def test_a_described_distribution_draws_what_numpy_draws():
    """From the key's generator, bit for bit; a Fixed gives its value."""
    for seed in range(20):
        key = Key(seed)
        uniform = sampling.distribution(Uniform(0.3, 0.9)).sample(key)
        normal = sampling.distribution(Normal(0.1, 0.04)).sample(key)
        assert uniform == key.rng().uniform(0.3, 0.9)
        assert normal == key.rng().normal(0.1, 0.04)
        assert sampling.distribution(Fixed(0.5)).sample(key) == 0.5


def test_a_key_names_one_stream():
    """Equal keys give equal streams, whatever was drawn before, and a key,
    its children and theirs each give a stream of their own."""
    key = Key(3)
    before = key.child(1).rng().random(4)
    key.rng().random(100)
    np.testing.assert_array_equal(Key(3, (1,)).rng().random(4), before)
    keys = [key, Key(4), *(key.child(i) for i in range(4)), key.child(0).child(0)]
    assert len({k.rng().random() for k in keys}) == len(keys)


def test_the_children_of_a_key_are_independent():
    """The draws of 4000 children have the mean and the variance of
    independent uniforms, and neighbors do not correlate."""
    draws = np.array([Key(0).child(i).rng().random() for i in range(4000)])
    assert abs(draws.mean() - 0.5) < 0.02  # 4 sigma: 0.018
    assert abs(draws.var() - 1 / 12) < 0.005
    assert abs(np.corrcoef(draws[:-1], draws[1:])[0, 1]) < 0.065  # 4 sigma


def test_a_key_refuses_the_numbers_that_would_share_a_stream():
    """numpy cuts a number into words of 32 bits, so a child 2**32 would have
    the stream of a child's child. The largest key allowed has its own."""
    key = Key(2**128 - 1).child(2**32 - 1)
    assert key.rng().random() != key.child(0).rng().random()
    for seed in (-1, 2**128):
        with pytest.raises(ValueError, match="seed"):
            Key(seed)
    for index in (-1, 2**32):
        with pytest.raises(ValueError, match="path"):
            Key(0).child(index)


def test_product_and_map_make_distributions_from_others():
    """Part i of a product draws from child i, so changing a part changes no
    other's draw; map applies its function to the draw. A function of a key
    is a distribution like any other."""
    uniform = sampling.distribution(Uniform(0.0, 1.0))
    exponential = Distribution(lambda key: key.rng().exponential(0.1))
    key = Key(5)
    both = sampling.product([uniform, exponential]).sample(key)
    assert both == (uniform.sample(key.child(0)), exponential.sample(key.child(1)))
    changed = sampling.product([sampling.distribution(Fixed(2.0)), exponential])
    assert changed.sample(key) == (2.0, both[1])
    assert uniform.map(lambda x: [x, -x]).sample(key) == [
        uniform.sample(key),
        -uniform.sample(key),
    ]
