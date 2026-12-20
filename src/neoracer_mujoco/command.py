"""
The two commands a car takes: what a program on the car asks for
(SpeedAngle) and what its motor and servo take (ControlCommand).

Frame: +X forward, +Y left, +Z up.
Speed (m/s) and throttle in [-1, 1], + = forward. Steer angle (rad), + = left.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class SpeedAngle:
    """What a program on the car asks for: target, the speed (m/s, + =
    forward) for the firmware's speed loop to hold, and steer, the steering
    servo's angle (rad, + = left). racecar.ask gives it to a car."""

    target: float
    steer: float


@dataclass(frozen=True)
class ControlCommand:
    """throttle goes to the drive motor (in [-1, 1], + = forward); steer goes
    to the steering servo (rad, + = left). sim.apply_command writes both. It
    is the motor's own input, under the speed loop, which a program on the
    car does not set."""

    throttle: float
    steer: float
