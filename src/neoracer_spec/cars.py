"""The cars that have a specification."""

from .racecar_neo_v2 import RacecarNeoV2
from .spec import Spec

type CarSpec = Spec | RacecarNeoV2
"""A car's specification: a NeoRacer's or a RACECAR Neo V2's. A program names
its car by this one value, and the simulator gives the car's model
(neoracer_mujoco.assets) and its firmware's parameters
(neoracer_mujoco.racecar.params) from it."""
