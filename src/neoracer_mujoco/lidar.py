"""
The spinning LiDAR: its slots a turn, its turns a second and the bearings
that it sees past the car, as LidarParams gives them from the car's spec.

The real LiDAR measures each slot when its head passes it, not the whole
turn at once. So sweep() casts, at each physics step, the rays of the slots
that the head passed in that step, from the car's pose at that step: a turn
takes several steps, and each casts its share of the slots. The scan of a
moving car is then skewed as the real one is. The rays start at the LiDAR
site (names.LIDAR_SITE) and lie in its XY plane, so they tilt with the
car. Like a MuJoCo rangefinder, a ray does not see the geoms of the site's
body.

Slot i points i / slots of a turn clockwise from the front, the order of a
racecar_core scan. It holds the distance (m) to the first geom along its
ray, or NO_RETURN (-1, as a rangefinder reads) for a blocked slot or no geom
within range. LidarParams holds the numbers.

A complete turn reaches the program LidarParams.latency after it ends, as
the driver and the computer pass it on; until then the LiDAR reports the
turn before it.

LidarParams (neoracer_spec.derive) defaults to the NeoRacer's LakiBeam L1. The model
sees every geom out to its range on a bright target; its range on a dark
one, its accuracy, a minimum range and missed returns are not modeled.
"""

import functools
import math
from dataclasses import dataclass

import mujoco
import numpy as np
import numpy.typing as npt

from neoracer_spec.derive import LidarParams

from . import contract
from .scene import Car
from .sensors import NO_RETURN

type Scan = npt.NDArray[np.float64]
"""Shape (slots,), a distance (m) for each slot."""
type Slots = npt.NDArray[np.intp]
"""Slot indices."""


@dataclass(frozen=True)
class LidarState:
    """The LiDAR between two physics steps. Start it with start()."""

    head: float
    """The slots of the turn in progress already measured, in [0, slots)."""
    sweeping: Scan
    """The turn in progress. Its slots at or past head are stale."""
    scan: Scan
    """The last complete turn whose latency has passed: what the LiDAR
    reports."""
    coming: tuple[Turn, ...]
    """The complete turns after scan, oldest first, whose latency has not
    passed yet."""


@dataclass(frozen=True)
class Turn:
    """A complete turn on its way to the program."""

    age: float
    """The time since the turn ended (s)."""
    scan: Scan


def start(
    params: LidarParams, model: mujoco.MjModel, data: mujoco.MjData, car: Car
) -> LidarState:
    """The LiDAR of a car that has stood still at the pose of data for a
    turn and its latency: its scan is complete, and a new turn begins."""
    scan = _measure(params, model, data, car, np.arange(params.slots))
    return LidarState(head=0.0, sweeping=scan, scan=scan, coming=())


SLOT_EPS = 1e-9
"""The part of a slot below which the head has not reached it: a step that
lands on a slot, up to rounding, does not measure it."""
AGE_EPS = 1e-12
"""The part of a second below which a turn's age reaches its latency: a turn
that arrives at a step, up to rounding, arrives at that step."""


def sweep(
    params: LidarParams,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    car: Car,
    state: LidarState,
    dt: float,
) -> LidarState:
    """The LiDAR after a physics step of dt (s), less than a turn, that left
    the car at the pose of data: it measures the slots that its head passed,
    and reports each complete turn once its latency has passed."""
    n = params.slots
    end = state.head + n * params.scan_rate * dt
    if not 0 < end - state.head < n:
        raise ValueError(f"a step of {dt} s is not between 0 and a turn")
    slots = np.arange(math.ceil(state.head - SLOT_EPS), math.ceil(end - SLOT_EPS))
    values = _measure(params, model, data, car, slots % n)
    sweeping = state.sweeping.copy()
    coming = tuple(Turn(t.age + dt, t.scan) for t in state.coming)
    done = slots < n
    sweeping[slots[done]] = values[done]
    if end >= n - SLOT_EPS:  # the turn is complete
        end -= n
        ended = max(end, 0.0) / (n * params.scan_rate)  # s ago
        coming += (Turn(ended, sweeping),)
        sweeping = np.full(n, NO_RETURN)
        sweeping[slots[~done] - n] = values[~done]
    arrived = sum(t.age >= params.latency - AGE_EPS for t in coming)
    scan = coming[arrived - 1].scan if arrived else state.scan
    return LidarState(
        head=max(end, 0.0), sweeping=sweeping, scan=scan, coming=coming[arrived:]
    )


def _measure(
    params: LidarParams,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    car: Car,
    slots: Slots,
) -> Scan:
    """cast for any slots: a blocked one reads NO_RETURN."""
    out = np.full(len(slots), NO_RETURN)
    seen = visible(params)[slots]
    if seen.any():
        out[seen] = cast(params, model, data, car, slots[seen])
    return out


@functools.cache
def visible(params: LidarParams) -> npt.NDArray[np.bool_]:
    """The slots it sees: their bearings in its field (contract.in_field),
    as the beams of a car's model."""
    return np.array([contract.in_field(b, params.field) for b in bearings(params)])


def cast(
    params: LidarParams,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    car: Car,
    slots: Slots,
) -> Scan:
    """The distance (m) of each of slots from the LiDAR, at the pose of data,
    or NO_RETURN. Every slot of slots must be visible."""
    site = data.bind_scalar(car.lidar)
    rays = _rays(params)[slots] @ site.xmat.reshape(3, 3).T  # world frame
    n = len(slots)
    dist, geom = np.empty(n), np.empty(n, dtype=np.int32)
    body = int(model.bind_scalar(car.lidar.parent).id)
    mujoco.mj_multiRay(
        model,
        data,
        site.xpos,
        rays.ravel(),
        None,
        True,
        body,
        geom,
        dist,
        None,
        n,
        params.max_range,
    )
    return np.where((geom >= 0) & (dist <= params.max_range), dist, NO_RETURN)


@functools.cache
def _rays(params: LidarParams) -> npt.NDArray[np.float64]:
    """Each slot's ray in the site frame, shape (slots, 3). Clockwise from +X
    is toward -Y."""
    b = bearings(params)
    return np.stack([np.cos(b), -np.sin(b), np.zeros(params.slots)], axis=1)


def bearings(params: LidarParams) -> npt.NDArray[np.float64]:
    """Each slot's bearing (rad), clockwise from the front."""
    return np.arange(params.slots, dtype=np.float64) * (2 * math.pi / params.slots)
