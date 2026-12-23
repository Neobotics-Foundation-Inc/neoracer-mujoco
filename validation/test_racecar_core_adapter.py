"""
Laws for neoracer_mujoco.racecar_core_adapter, the MuJoCo backend for the
racecar_core controller interface.

The ctrl and LiDAR mapping tests use a new MjData and do not step the
physics: test_conformance.py shows that the contract.py signs move the car
the right way.

racecar_core signs: + speed = forward, + angle = right. contract.py signs:
+ throttle = forward, + steer = left.
"""

import copy
import os

import mujoco
import numpy as np
import pytest

from neoracer_mujoco import Scene, assets, contract, lidar, sim
from neoracer_mujoco.racecar import params
from neoracer_mujoco.racecar_core_adapter import MujocoRacecar
from neoracer_mujoco.scene import actuator_limits
from neoracer_spec.derive import derive
from neoracer_spec.derive_v2 import ThrottleParams
from neoracer_spec.neoracer import NEORACER

LIDAR = params(NEORACER).lidar
LOOP = derive(NEORACER).speed_loop


@pytest.fixture(scope="module")
def corridor() -> Scene:
    """The car in loop_corridor.xml, where every ray it does not block meets
    a wall within the LiDAR's range."""
    track = mujoco.MjSpec.from_file(os.path.join(assets.TRACK_DIR, "loop_corridor.xml"))
    return assets.compose(track, visuals=False)


def _drive_ctrl(scene: Scene, data: mujoco.MjData) -> float:
    """The ctrl of the drive motor: its voltage (V) on the NeoRacer."""
    return float(data.bind_scalar(scene.car.drive).ctrl[0])


def _steer_ctrl(scene: Scene, data: mujoco.MjData) -> float:
    return float(data.bind_scalar(scene.car.steer).ctrl[0])


def test_drive_writes_clipped_and_scaled_commands(scene):
    """Without a speed loop, as on the V2, for each speed, angle and
    max_speed, set_speed_angle drives the motor with the throttle
    clip(speed, -1, 1) * clip(max_speed, 0, 1), through its throttle map
    (here the NeoRacer's, that share of the battery's voltage), and writes
    -clip(angle, -1, 1) * steer_rad to the steer servo. The minus sign
    changes the racecar_core steer sign to the contract.py sign. A new drive
    has max_speed 1, and stop() writes 0 to both."""
    limits = actuator_limits(scene.model, scene.car)
    a, b, c = contract.throttle_map(scene.model, scene.car.drive)
    data = mujoco.MjData(scene.model)
    no_loop = copy.replace(params(NEORACER), drive=ThrottleParams(floor=0.0, slope=1.0))
    drive = MujocoRacecar(scene, data, car=no_loop).drive
    drive.set_speed_angle(1.0, 0.0)  # a new drive has max_speed 1
    assert _drive_ctrl(scene, data) == pytest.approx(limits.voltage)
    grid = np.linspace(-2.0, 2.0, 17)  # values inside and outside [-1, 1]
    for max_speed in grid:
        drive.set_max_speed(max_speed)
        scale = np.clip(max_speed, 0.0, 1.0)
        for speed in grid:
            for angle in grid:
                drive.set_speed_angle(speed, angle)
                t = np.clip(speed, -1.0, 1.0) * scale
                volts = a * t + b * np.sign(t) + c * abs(np.sign(t))
                steer = -np.clip(angle, -1.0, 1.0) * limits.steer_rad
                assert _drive_ctrl(scene, data) == pytest.approx(volts, abs=1e-12)
                assert _steer_ctrl(scene, data) == pytest.approx(steer, abs=1e-12)
    drive.stop()
    assert _drive_ctrl(scene, data) == 0.0
    assert _steer_ctrl(scene, data) == 0.0


def test_with_a_speed_loop_set_speed_angle_asks_for_a_speed(scene):
    """With the NeoRacer's speed loop, for each speed, angle and max_speed,
    set_speed_angle asks the loop for the speed clip(speed, -1, 1) *
    clip(max_speed, 0, 1) * max_speed and writes the steer at once. The
    throttle stays where the loop last set it, neutral on a new drive, until
    the loop's next tick. stop() asks for 0 and centers the steering."""
    limits = actuator_limits(scene.model, scene.car)
    data = mujoco.MjData(scene.model)
    drive = MujocoRacecar(scene, data, params(NEORACER)).drive
    grid = np.linspace(-2.0, 2.0, 17)
    for max_speed in grid:
        drive.set_max_speed(max_speed)
        scale = np.clip(max_speed, 0.0, 1.0)
        for speed in grid:
            for angle in grid:
                drive.set_speed_angle(speed, angle)
                target = np.clip(speed, -1.0, 1.0) * scale * LOOP.max_speed
                steer = -np.clip(angle, -1.0, 1.0) * limits.steer_rad
                assert drive.target == pytest.approx(target, abs=1e-12)
                assert _drive_ctrl(scene, data) == 0.0
                assert _steer_ctrl(scene, data) == pytest.approx(steer, abs=1e-12)
    drive.stop()
    assert drive.target == 0.0
    assert _steer_ctrl(scene, data) == 0.0


def test_set_max_speed_without_an_argument_restores_the_start(scene):
    """set_max_speed() without an argument goes back to the max speed the
    drive started with, as racecar_core's default does: 1.0 on the NeoRacer,
    0.25 on the V2. Speed 1 asks for that share of full speed at the start
    and after. CarParams refuses a start outside [0, 1]."""
    data = mujoco.MjData(scene.model)
    for start in (1.0, 0.25):
        car = copy.replace(params(NEORACER), start_max_speed=start)
        drive = MujocoRacecar(scene, data, car=car).drive
        drive.set_speed_angle(1.0, 0.0)
        assert drive.target == pytest.approx(start * LOOP.max_speed), start
        drive.set_max_speed(0.5)
        drive.set_max_speed()
        drive.set_speed_angle(1.0, 0.0)
        assert drive.target == pytest.approx(start * LOOP.max_speed), start
    for start in (2.0, -0.25):
        with pytest.raises(ValueError, match="start_max_speed"):
            copy.replace(params(NEORACER), start_max_speed=start)


def test_a_scan_is_clockwise_from_the_front_in_cm(corridor):
    """Index i of a scan points i * 360 / len(scan) degrees clockwise from the
    front: it reads, in cm, what the rangefinder at that bearing reads in m.
    A lidar_NNN beam points NNN degrees counterclockwise."""
    data = sim.settle(corridor.model)
    scan = MujocoRacecar(corridor, data, params(NEORACER)).lidar.get_samples()
    for bearing, beam in [
        (0, "lidar_000"),
        (45, "lidar_315"),
        (90, "lidar_270"),
        (270, "lidar_090"),
    ]:
        i = bearing * len(scan) // 360
        meters = data.bind_scalar(getattr(corridor.car.sensors, beam)).data[0]
        assert meters > 0.0, beam
        assert scan[i] == pytest.approx(100.0 * meters, rel=1e-6), beam


def test_no_return_and_the_blocked_rear_read_zero(scene, corridor):
    """racecar_core uses 0.0 for "no return". The car alone on its floor sees
    nothing, and in the corridor the rear quarter, which the car blocks,
    reads 0.0 too."""
    alone = MujocoRacecar(scene, sim.settle(scene.model), params(NEORACER)).lidar
    assert len(alone.get_samples()) == alone.get_num_samples() == LIDAR.slots
    assert np.all(alone.get_samples() == 0.0)
    scan = MujocoRacecar(
        corridor, sim.settle(corridor.model), params(NEORACER)
    ).lidar.get_samples()
    assert np.all(scan[~lidar.visible(LIDAR)] == 0.0)
    assert np.all(scan[lidar.visible(LIDAR)] > 0.0)


def test_go_before_set_start_update_raises(scene):
    """go() without callbacks fails with a clear error and steps nothing."""
    data = mujoco.MjData(scene.model)
    rc = MujocoRacecar(scene, data, params(NEORACER), max_steps=5)
    with pytest.raises(RuntimeError, match="set_start_update"):
        rc.go()
    assert data.time == 0.0
