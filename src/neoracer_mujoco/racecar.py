"""
A car's firmware and sensors around each physics step: the speed loop that
holds the speed the car's program asks for (speed_loop.py), the motor
encoder that measures the speed (encoder.py, or hall_encoder.py on the
RACECAR Neo V2) and the spinning LiDAR (lidar.py). They run whatever the
program does. The racecar_core adapter (racecar_core_adapter.py) runs a
program on them, and the JS package's racecar.ts does the same in the
browser.

start() readies a car at rest, ask() gives it the speed and the steering
angle that a program asks for (SpeedAngle), ask_share() the same with the
speed as a share of the car's full speed, and step() runs one physics
step with the car's command. step() runs the step in MuJoCo's two halves:
mj_step2 integrates it with the command, and mj_step1 brings the
positions, velocities and sensors up to data.time, so the encoder, the
LiDAR and the speed loop count the step from where it left the car.
Between two steps, data's sensors read the car at data.time, where after a
whole mj_step they read it a step earlier.

    car = racecar.start(racecar.params(NEORACER), scene, data)
    car = racecar.ask(car, SpeedAngle(target=1.5, steer=0.1))
    for _ in range(steps):
        car = racecar.step(scene, data, car)

start_cars and step_cars do the same for every car of a scene of several
(assets.compose_cars), each with its own firmware and sensors, around one
physics step:

    cars = racecar.start_cars([racecar.params(NEORACER)] * 2, scene, data)
    cars = tuple(racecar.ask(car, c) for car, c in zip(cars, commands))
    cars = racecar.step_cars(scene, data, cars)

Frame: +X forward, +Y left, +Z up.
"""

import math
import sys
from collections.abc import Sequence
from copy import replace
from dataclasses import dataclass
from typing import assert_never

import mujoco

from neoracer_spec import derive, derive_v2
from neoracer_spec.cars import CarSpec
from neoracer_spec.derive import EncoderParams, LidarParams, SpeedLoopParams
from neoracer_spec.derive_v2 import HallEncoderParams, ThrottleParams
from neoracer_spec.racecar_neo_v2 import RacecarNeoV2
from neoracer_spec.spec import Spec

from . import encoder, hall_encoder, lidar, sim, speed_loop
from .command import ControlCommand, SpeedAngle
from .scene import Car, Scene


@dataclass(frozen=True)
class CarState:
    """A car between two physics steps. Start it with start()."""

    parts: Car
    """The car's parts in the scene."""
    drive: SpeedLoop | Throttle
    steer: float
    """The steer servo's command (rad), + = left, which it takes at once."""
    encoder: Windowed | Hall
    lidar: Lidar


@dataclass(frozen=True)
class SpeedLoop:
    """A drive whose firmware holds a speed, as the NeoRacer's does."""

    params: SpeedLoopParams
    state: speed_loop.SpeedLoopState
    target: float
    """The speed (m/s) that the program asks it to hold, + = forward."""


@dataclass(frozen=True)
class Throttle:
    """A drive whose model holds a speed itself, as the RACECAR Neo V2's
    does: the program's throttle goes to the motor at once."""

    params: ThrottleParams
    throttle: float
    """In [-1, 1], + = forward, through the motor's throttle map
    (contract.throttle_map)."""


@dataclass(frozen=True)
class Windowed:
    """The NeoRacer's motor encoder (encoder.py)."""

    params: EncoderParams
    state: encoder.EncoderState


@dataclass(frozen=True)
class Hall:
    """The RACECAR Neo V2's motor encoder (hall_encoder.py)."""

    params: HallEncoderParams
    state: hall_encoder.HallEncoderState


@dataclass(frozen=True)
class Lidar:
    """The spinning LiDAR (lidar.py). Its state's scan is the last complete
    turn."""

    params: LidarParams
    state: lidar.LidarState


@dataclass(frozen=True)
class CarParams:
    """What a car's racecar_core gives a program beside its model: the
    LiDAR's scan, the encoder's speed, how the car holds a speed, and the
    share of full speed that speed 1 drives until the program calls
    set_max_speed."""

    lidar: LidarParams
    encoder: EncoderParams | HallEncoderParams
    drive: SpeedLoopParams | ThrottleParams
    """The firmware's speed loop (speed_loop.py), or, for a car whose model
    holds a speed itself, as the V2's does, the speed that each throttle
    holds."""
    start_max_speed: float = 1.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.start_max_speed <= 1.0:
            raise ValueError(
                f"start_max_speed must be in [0, 1], not {self.start_max_speed}"
            )


def params(car: CarSpec) -> CarParams:
    """What car's racecar_core gives a program: a NeoRacer's LiDAR and its
    firmware's encoder and speed loop, or a RACECAR Neo V2's LiDAR, its drive
    board's encoder and its racecar_core's start max speed."""
    match car:
        case Spec():
            p = derive.derive(car)
            return CarParams(lidar=p.lidar, encoder=p.encoder, drive=p.speed_loop)
        case RacecarNeoV2():
            v2 = derive_v2.derive(car)
            return CarParams(
                lidar=v2.lidar,
                encoder=v2.encoder,
                drive=v2.throttle,
                start_max_speed=v2.start_max_speed,
            )
        case _:
            assert_never(car)


def start(params: CarParams, scene: Scene, data: mujoco.MjData) -> CarState:
    """The scene's car (Scene.car) at rest at the pose of data, asked for
    nothing. It runs mj_forward on data first, so that every part starts
    from the car as it is."""
    mujoco.mj_forward(scene.model, data)
    return _start(params, scene.model, data, scene.car)


def start_cars(
    params: Sequence[CarParams], scene: Scene, data: mujoco.MjData
) -> tuple[CarState, ...]:
    """Each car of the scene, scene.cars[k] with params[k], at rest at the
    pose of data, asked for nothing, as start gives one. Raise ValueError
    unless there are params for each car."""
    if len(params) != len(scene.cars):
        raise ValueError(f"{len(params)} params for {len(scene.cars)} cars")
    mujoco.mj_forward(scene.model, data)
    return tuple(
        _start(p, scene.model, data, parts)
        for p, parts in zip(params, scene.cars, strict=True)
    )


def _start(
    params: CarParams, model: mujoco.MjModel, data: mujoco.MjData, parts: Car
) -> CarState:
    angle = _drive_angle(data, parts)
    drive: SpeedLoop | Throttle
    match params.drive:
        case SpeedLoopParams():
            loop = speed_loop.start(params.drive, angle)
            drive = SpeedLoop(params.drive, loop, 0.0)
        case ThrottleParams():
            drive = Throttle(params.drive, 0.0)
        case _:
            assert_never(params.drive)
    measure: Windowed | Hall
    match params.encoder:
        case EncoderParams():
            measure = Windowed(params.encoder, encoder.start(params.encoder, angle))
        case HallEncoderParams():
            measure = Hall(params.encoder, hall_encoder.start(params.encoder, angle))
        case _:
            assert_never(params.encoder)
    scan = lidar.start(params.lidar, model, data, parts)
    return CarState(parts, drive, 0.0, measure, Lidar(params.lidar, scan))


def ask(car: CarState, command: SpeedAngle) -> CarState:
    """car asked for command: its speed loop holds command.target, or its
    motor takes the throttle that holds the speed nearest it (throttle_for),
    and its steering servo takes command.steer."""
    match car.drive:
        case SpeedLoop():
            drive = replace(car.drive, target=command.target)
        case Throttle(params=params):
            throttle = throttle_for(params, command.target)
            drive = replace(car.drive, throttle=throttle)
        case _:
            assert_never(car.drive)
    return replace(car, drive=drive, steer=command.steer)


def throttle_for(params: ThrottleParams, speed: float) -> float:
    """The throttle, in [-1, 1], whose steady speed is nearest speed (m/s).
    No throttle but 0 holds less than params.floor: a speed nearer 0 than it
    gets 0, and one nearer it the smallest throttle there is."""
    size = abs(speed)
    if size <= params.floor / 2:
        return 0.0
    throttle = (size - params.floor) / params.slope
    return math.copysign(min(max(throttle, sys.float_info.min), 1.0), speed)


def ask_share(car: CarState, share: float, steer: float) -> CarState:
    """car asked for share, in [-1, 1], of its full speed, + = forward, as
    racecar_core's set_speed_angle asks, and for steer (rad, + = left): its
    speed loop holds that share of its max speed, or its motor takes share as
    the throttle."""
    match car.drive:
        case SpeedLoop(params=params):
            target = float(speed_loop.target(params, share))
            drive = replace(car.drive, target=target)
        case Throttle():
            drive = replace(car.drive, throttle=share)
        case _:
            assert_never(car.drive)
    return replace(car, drive=drive, steer=steer)


def apply(data: mujoco.MjData, car: CarState) -> None:
    """Write car's command to data.ctrl: its speed loop's throttle, or its
    program's, and its steer."""
    match car.drive:
        case SpeedLoop(state=loop):
            throttle = float(loop.throttle)
        case Throttle(throttle=throttle):
            pass
        case _:
            assert_never(car.drive)
    command = ControlCommand(throttle=throttle, steer=car.steer)
    sim.apply_command(car.parts, data, command)


def step(scene: Scene, data: mujoco.MjData, car: CarState) -> CarState:
    """Step data one physics step with car's command, from where start(),
    step() or mj_step1 left it, to after mj_step1 of the next step, and
    return the car after the encoder, the LiDAR and the speed loop count
    the step. data.ctrl is left with the returned car's command. The
    scene's other cars, if it has any, hold their ctrl: step_cars runs
    theirs too."""
    (after,) = step_cars(scene, data, [car])
    return after


def step_cars(
    scene: Scene, data: mujoco.MjData, cars: Sequence[CarState]
) -> tuple[CarState, ...]:
    """Step data one physics step with each of cars' commands, and return
    the cars after each one's encoder, LiDAR and speed loop count the step,
    as step does for one."""
    model = scene.model
    dt = float(model.opt.timestep)
    for car in cars:
        apply(data, car)
    mujoco.mj_step2(model, data)
    mujoco.mj_step1(model, data)
    after = tuple(_count(model, data, car, dt) for car in cars)
    for car in after:
        apply(data, car)
    return after


def _count(
    model: mujoco.MjModel, data: mujoco.MjData, car: CarState, dt: float
) -> CarState:
    """car after its encoder, its LiDAR and its speed loop count the step
    that left data where it is."""
    angle = _drive_angle(data, car.parts)
    drive: SpeedLoop | Throttle
    match car.drive:
        case SpeedLoop(params, loop, target):
            loop = speed_loop.step(params, loop, target, angle, dt)
            drive = SpeedLoop(params, loop, target)
        case Throttle():
            drive = car.drive
        case _:
            assert_never(car.drive)
    measure: Windowed | Hall
    match car.encoder:
        case Windowed(params, state):
            measure = Windowed(params, encoder.step(params, state, angle, dt))
        case Hall(params, state):
            measure = Hall(params, hall_encoder.step(params, state, angle, dt))
        case _:
            assert_never(car.encoder)
    p = car.lidar.params
    scan = lidar.sweep(p, model, data, car.parts, car.lidar.state, dt)
    return CarState(car.parts, drive, car.steer, measure, Lidar(p, scan))


def _drive_angle(data: mujoco.MjData, parts: Car) -> float:
    """The drivetrain's angle (rad) that the car's drive_pos sensor reads."""
    return float(data.bind_scalar(parts.sensors.drive_pos).data[0])
