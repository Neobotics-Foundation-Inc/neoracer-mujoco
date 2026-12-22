"""
The distribution of a number: a fixed value, one drawn within a range, or
one drawn around a mean.

A distribution holds no random generator. It is a pure function, at(), from
a unit draw to a value, and draws names the unit draw that it takes:

    Fixed(1.0).at(u)         1.0, whatever u is        draws "none"
    Uniform(0.5, 1.2).at(u)  0.5 + 0.7 u, u in [0, 1)  draws "uniform"
    Normal(0.0, 0.04).at(z)  0.04 z, z standard normal  draws "normal"

So whoever has the random generator makes the unit draws, and the same at()
gives the value of a float, a numpy array or a JAX array of them. The
simulator's generator is neoracer_mujoco.sampling.draw.

Distribution and Bounded are protocols, so a class of your own that has
their members works wherever they are asked for. For example, this one makes
halving a factor as likely as doubling it:

    @dataclass(frozen=True)
    class LogUniform:
        low: float
        high: float
        draws: ClassVar[Draws] = "uniform"

        def at(self, unit: Any) -> Any:
            return self.low * (self.high / self.low) ** unit
"""

import math
from dataclasses import dataclass
from typing import Any, ClassVar, Literal, Protocol, runtime_checkable

type Draws = Literal["none", "uniform", "normal"]
"""The unit draw that a distribution takes: none, uniform in [0, 1), or
standard normal, of mean 0 and standard deviation 1."""


class Unit(Protocol):
    """A unit draw or an array of them: a float, or a numpy or JAX array."""

    def __mul__(self, other: Any, /) -> Any: ...


class Distribution(Protocol):
    """A distribution of a number: the unit draw that it takes, and the value
    that it gives for one."""

    draws: ClassVar[Draws]

    def at[U: Unit](self, unit: U) -> U:
        """The value at unit, a draw of the kind that draws names, or an array
        of the values at an array of them."""
        ...


@runtime_checkable
class Bounded(Distribution, Protocol):
    """A distribution whose values all lie in [low, high]."""

    @property
    def low(self) -> float: ...

    @property
    def high(self) -> float: ...


@dataclass(frozen=True)
class Fixed:
    """One value."""

    value: float
    draws: ClassVar[Draws] = "none"

    def __post_init__(self) -> None:
        if not math.isfinite(self.value):
            raise ValueError(f"a fixed value must be finite, not {self.value}")

    @property
    def low(self) -> float:
        return self.value

    @property
    def high(self) -> float:
        return self.value

    def at[U: Unit](self, unit: U) -> U:
        """value, in the shape of unit."""
        return unit * 0.0 + self.value


@dataclass(frozen=True)
class Uniform:
    """Every value of [low, high) as likely as another. One value is a
    Fixed."""

    low: float
    high: float
    draws: ClassVar[Draws] = "uniform"

    def __post_init__(self) -> None:
        # The span too: at() multiplies by it.
        if not (self.low < self.high and math.isfinite(self.high - self.low)):
            raise ValueError(f"a uniform needs low < high, a finite span, not {self}")

    def at[U: Unit](self, unit: U) -> U:
        """The value at unit, uniform in [0, 1): low at 0, toward high at 1."""
        return unit * (self.high - self.low) + self.low


@dataclass(frozen=True)
class Normal:
    """The normal distribution, as of a sensor's noise: std is its standard
    deviation, 1 sigma."""

    mean: float
    std: float
    draws: ClassVar[Draws] = "normal"

    def __post_init__(self) -> None:
        if not (math.isfinite(self.mean) and 0.0 < self.std < math.inf):
            raise ValueError(f"a normal needs a finite mean and std > 0, not {self}")

    def at[U: Unit](self, unit: U) -> U:
        """The value at unit, a standard normal draw: mean at 0."""
        return unit * self.std + self.mean
