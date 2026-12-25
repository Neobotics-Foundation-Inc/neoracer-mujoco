"""
Aayan's NeoRacer: the NEORACER spec (src/neoracer_spec/neoracer.py) with
the values measured on his car in their place. Everything not set here is
NEORACER's, unchanged.

    from aayan_car import CAR, params
    scene = assets.compose(track, car=CAR)
    rc = MujocoRacecar(scene, data, car=params())

The measurements come from the same open-loop tests driven on the car and
in this model (Aayan's sysid tool, runs of 2026-12-19 and 2026-12-24).
car() takes the values a fit tries; CAR is the fitted car. README.md says how each was found.
"""

from dataclasses import replace

from neoracer_mujoco import racecar
from neoracer_spec.neoracer import NEORACER
from neoracer_spec.provenance import Source, calibrated, measured
from neoracer_spec.tree import at

SYSID = Source(
    "sysid",
    "Aayan's car, 2026-12-19 and 2026-12-24: speed steps, turns at full and"
    " half lock and a steering sine, driven open loop on a garage floor and in"
    " this model with the same commands, compared reading for reading",
)
BOARD = Source("board", "Aayan's car's OSCORE board, its battery line (b) and status, 2026-12-24")

FIRMWARE_RADIUS = NEORACER.wheel.radius.value
"""The radius the firmware computes the speed at (OSCORE_WHEEL_RADIUS_UM).
params() keeps the encoder at it whatever radius the wheels roll at, so a
spec with another wheel radius reads its speed as the car's firmware would."""

# The fitted values (README.md, "How the values were found"). The ESC's dead
# zone, fitted to the same runs, is NEORACER's own (Esc.dead_zone).
INNER_LOCK_DEGREES = 25.0
SERVO_LATENCY = 0.09


def car(
    inner_lock_degrees: float = INNER_LOCK_DEGREES,
    servo_latency: float = SERVO_LATENCY,
):
    """NEORACER with Aayan's car's values."""
    spec = NEORACER
    spec = at(spec, lambda c: c.battery.voltage).set(measured(
        11.3, BOARD, note="the battery line read 11.2 to 11.45 V during the tests",
    ))  # fmt: skip
    spec = at(spec, lambda c: c.steering.inner_lock_degrees).set(calibrated(
        inner_lock_degrees, SYSID,
        "the yaw rate of the turns at full and half lock and the steering"
        " sine's swing, with the speed fitted first",
        note="NEORACER's 30 is another car's. With the speed fitted, 25 matches"
        " the yaw rate at full lock to 7% (the model's lower), at half lock to"
        " 4% (higher), and the sine's swing to 3%",
    ))  # fmt: skip
    spec = at(spec, lambda c: c.servo.latency).set(calibrated(
        servo_latency, SYSID,
        "how late the yaw rate follows the steering command: steps to lock and"
        " back, and the steering sine at 1, 2 and 4 Hz",
        note="NEORACER's 0.052 is from another car's steps at rest. 0.09 puts the"
        " model's yaw rate within about 10 ms of the car's at every step",
    ))  # fmt: skip
    return spec


CAR = car()


def params(spec=None) -> racecar.CarParams:
    """The car's LiDAR, encoder and speed loop, with the firmware computing
    the speed at FIRMWARE_RADIUS whatever radius the wheels roll at."""
    p = racecar.params(spec or CAR)
    encoder = replace(p.encoder, radius=FIRMWARE_RADIUS)
    measure = replace(p.drive.measure, radius=FIRMWARE_RADIUS)
    return replace(p, encoder=encoder, drive=replace(p.drive, measure=measure))
