"""
The scan as vehicle_space_controller.py takes it: the angle of each beam,
ascending, + = left, and its range. The car's LiDAR (neoracer_mujoco.lidar)
gives a whole turn of slots instead, clockwise from the front.
"""

import math
from copy import replace

import numpy as np
import numpy.typing as npt

from neoracer_mujoco import lidar, racecar
from neoracer_spec.derive import LidarParams
from neoracer_spec.neoracer import NEORACER

type Scan = tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]
"""The beam angles (rad) and their ranges (m)."""

SLOTS = racecar.params(NEORACER).lidar.slots
"""The slots in a turn of the NeoRacer's LiDAR."""


def car_params(slots: int) -> racecar.CarParams:
    """The NeoRacer, its LiDAR with slots in a turn."""
    car = racecar.params(NEORACER)
    return replace(car, lidar=replace(car.lidar, slots=slots))


def ahead(params: LidarParams, scan: lidar.Scan) -> Scan:
    """The slots of scan that the LiDAR sees, as a Scan."""
    return scan_angles(params), scan[_seen(params)]


def scan_angles(params: LidarParams) -> npt.NDArray[np.float64]:
    """The beam angles of the LiDAR's Scan. One beam points along +X, and the
    others are symmetric about it."""
    slots = _seen(params).astype(np.float64)
    return -slots * (2 * math.pi / params.slots)


def _seen(params: LidarParams) -> lidar.Slots:
    """The slots that the LiDAR sees, from the rightmost to the leftmost. A
    slot on the left is negative: it counts back from the front, as an index
    of the scan does."""
    n = params.slots
    slots = np.flatnonzero(lidar.visible(params))
    return np.sort(np.where(2 * slots > n, slots - n, slots))[::-1]
