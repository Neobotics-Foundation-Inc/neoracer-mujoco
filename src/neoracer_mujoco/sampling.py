"""
Draw random values of any type.

A Distribution[T] is a function from a Key to a T. A Key is a value that
names one stream of random numbers, so the same key always gives the same
draw, and a draw changes nothing that another draw reads:

    friction = distribution(Uniform(0.5, 1.2))  # a Distribution[float]
    key = Key(seed=0)
    friction.sample(key.child(0))
    friction.sample(key.child(1))  # another draw, independent of the first

Give each draw a key of its own: two draws from one key are not independent.

distribution() makes one from the data types of neoracer_spec.distribution.
map() and product() make one from others, and any function of a key makes one
too: Distribution(lambda key: key.rng().exponential(0.1)).
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import assert_never

import numpy as np

from neoracer_spec.distribution import Fixed, Normal, Uniform


@dataclass(frozen=True)
class Key:
    """The name of a stream of random numbers: a seed, in [0, 2**128), and the
    path of children that leads from it, each in [0, 2**32). numpy tells the
    streams of any two such keys apart, and not those of larger numbers."""

    seed: int
    path: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if not 0 <= self.seed < 2**128:
            raise ValueError(f"a key needs a seed in [0, 2**128), not {self.seed}")
        if not all(0 <= i < 2**32 for i in self.path):
            raise ValueError(f"a key needs a path in [0, 2**32), not {self.path}")

    def child(self, index: int) -> Key:
        """The key of the index-th stream under this one, independent of this
        one and of every other child."""
        return Key(self.seed, (*self.path, index))

    def rng(self) -> np.random.Generator:
        """A new generator at the start of this key's stream."""
        return np.random.default_rng(
            np.random.SeedSequence(self.seed, spawn_key=self.path)
        )


@dataclass(frozen=True)
class Distribution[T]:
    """Something that can be sampled."""

    sample: Callable[[Key], T]
    """The draw that a key names: a pure function."""

    def map[U](self, f: Callable[[T], U]) -> Distribution[U]:
        """The distribution of f of a draw of this one."""
        return Distribution(lambda key: f(self.sample(key)))


def distribution(description: Fixed | Uniform | Normal) -> Distribution[float]:
    """The distribution that description describes."""
    match description:
        case Fixed(value):
            return Distribution(lambda key: value)
        case Uniform(low, high):
            return Distribution(lambda key: key.rng().uniform(low, high))
        case Normal(mean, std):
            return Distribution(lambda key: key.rng().normal(mean, std))
        case _:
            assert_never(description)


def product[T](parts: Sequence[Distribution[T]]) -> Distribution[tuple[T, ...]]:
    """Independent draws of every part, in order: part i draws from the
    key's child i, so changing one part changes no other's draw."""
    parts = tuple(parts)
    return Distribution(
        lambda key: tuple(part.sample(key.child(i)) for i, part in enumerate(parts))
    )
