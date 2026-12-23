"""
The distribution of a number, as data: a fixed value, one drawn within a
range, or one drawn around a mean.

These say what a number may be, and hold no way to draw one, so a spec or a
config that holds them can be compared, printed and exported. The simulator
draws from them with neoracer_mujoco.sampling.
"""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Fixed:
    """One value."""

    value: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.value):
            raise ValueError(f"a fixed value must be finite, not {self.value}")

    @property
    def low(self) -> float:
        return self.value

    @property
    def high(self) -> float:
        return self.value


@dataclass(frozen=True)
class Uniform:
    """Every value of [low, high) as likely as another. One value is a
    Fixed."""

    low: float
    high: float

    def __post_init__(self) -> None:
        # The span too: a draw is a fraction of it above low.
        if not (self.low < self.high and math.isfinite(self.high - self.low)):
            raise ValueError(f"a uniform needs low < high, a finite span, not {self}")


type Bounded = Fixed | Uniform
"""A distribution whose values all lie in [low, high]."""


@dataclass(frozen=True)
class Normal:
    """The normal distribution, as of a sensor's noise: std is its standard
    deviation, 1 sigma."""

    mean: float
    std: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.mean) and 0.0 < self.std < math.inf):
            raise ValueError(f"a normal needs a finite mean and std > 0, not {self}")
