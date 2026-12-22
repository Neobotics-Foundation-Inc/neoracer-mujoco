"""
Laws for physics.py: on the NeoRacer and on the RACECAR Neo V2, apply_physics
gives the model that compiling the changed car would give, whatever the model
held before, NOMINAL changes nothing, and FIELDS lists everything it
changes; and the wheel friction factor changes how much the wheels slip.
"""

import copy
import math
import os
from dataclasses import dataclass, replace
from typing import Any, ClassVar

import mujoco
import numpy as np
import pytest
from scenes import two_cars

from neoracer_mujoco import Scene, assets, batch, contract, physics, sensors, sim
from neoracer_mujoco.control.steering import ControlCommand
from neoracer_mujoco.physics import NOMINAL, NOMINAL_RANGES, Physics, ScenePhysics
from neoracer_mujoco.scene import Car, compile_scene
from neoracer_spec import derive, derive_v2
from neoracer_spec.distribution import Draws, Fixed, Uniform
from neoracer_spec.neoracer import NEORACER
from neoracer_spec.racecar_neo_v2 import RACECAR_NEO_V2

TRACK = os.path.join(assets.TRACK_DIR, "loop_corridor.xml")
CARS = (assets.DEFAULT_CAR, assets.V2_CAR)
CHANGED = Physics(
    wheel_friction=0.4,
    chassis_mass=1.3,
    motor_torque=0.7,
    steer_stiffness=1.6,
    lidar_rate=1.25,
)


def _scene(car: str = assets.DEFAULT_CAR) -> Scene:
    return assets.compose(mujoco.MjSpec.from_file(TRACK), car)


def _applied(scene: Scene, p: ScenePhysics) -> mujoco.MjModel:
    model = copy.deepcopy(scene.model)
    physics.apply_physics(model, scene, p)
    return model


def _drive(model: mujoco.MjModel, scene: Scene) -> np.ndarray:
    """The sensordata of 500 steps (about 1.4 s) of driving and steering,
    (500, nsensordata)."""
    data = sim.settle(model)
    out = []
    for t in range(500):
        steer = 0.3 * np.sin(t / 60)  # rad
        sim.apply_command(scene.car, data, ControlCommand(throttle=1.0, steer=steer))
        mujoco.mj_step(model, data)
        out.append(data.sensordata.copy())
    return np.array(out)


def test_apply_physics_equals_compiling_the_changed_car():
    """The same factors written into the MjSpec and compiled give the same
    drive, bit for bit. motor_torque divides the NeoRacer's DC motor's
    resistance, and multiplies both gains of the V2's speed controller: a
    factor on one of them alone would change the speed it holds."""
    for car_path in CARS:
        scene = _scene(car_path)
        edited, car = scene.spec.copy(), scene.car  # car names the elements
        for wheel in car.wheels:
            edited.geom(wheel.name).friction[0] *= CHANGED.wheel_friction
        body = edited.body(car.body.name)
        body.mass *= CHANGED.chassis_mass
        body.inertia = np.asarray(body.inertia) * CHANGED.chassis_mass
        for actuator in car.throttled:
            a = edited.actuator(actuator.name)
            if a.gaintype == mujoco.mjtGain.mjGAIN_DCMOTOR:
                a.gainprm[0] /= CHANGED.motor_torque  # the resistance
            elif a.gaintype == mujoco.mjtGain.mjGAIN_FIXED:
                a.gainprm[0] *= CHANGED.motor_torque  # motor's gain on ctrl
            else:
                a.gainprm[2] *= CHANGED.motor_torque  # motor_engage's on the speed
        servo = edited.actuator(car.steer.name)
        servo.gainprm[4] *= CHANGED.steer_stiffness  # the position loop's kp
        for name in sensors.LIDAR_BEAM_ORDER:
            beam = edited.sensor(getattr(car.sensors, name).name)
            beam.interval = np.asarray(beam.interval) / CHANGED.lidar_rate
            beam.delay /= CHANGED.lidar_rate
        compiled = compile_scene(edited, [assets.CAR_PREFIX])
        np.testing.assert_array_equal(
            _drive(_applied(scene, CHANGED), scene),
            _drive(compiled.model, compiled),
            err_msg=car_path,
        )


def test_applying_physics_again_does_not_compound():
    """apply_physics scales the nominal model, not the one it writes into:
    applying the same physics twice gives every field that applying it once
    gives."""
    for car_path in CARS:
        scene = _scene(car_path)
        once, twice = _applied(scene, CHANGED), _applied(scene, CHANGED)
        physics.apply_physics(twice, scene, CHANGED)
        for name in physics.FIELDS:
            np.testing.assert_array_equal(
                physics.field(twice, name),
                physics.field(once, name),
                err_msg=f"{car_path}: {name}",
            )


def test_the_nominal_physics_changes_no_field():
    for car_path in CARS:
        scene = _scene(car_path)
        model = _applied(scene, NOMINAL)
        for name in physics.FIELDS:
            np.testing.assert_array_equal(
                physics.field(model, name),
                physics.field(scene.model, name),
                err_msg=f"{car_path}: {name}",
            )


def test_each_car_takes_its_own_physics():
    """In a scene of two cars, a tuple of physics gives each car the
    parameters that its physics gives every car, and one Physics gives the
    tuple of it for each car. A tuple without one for each car is refused."""
    scene = two_cars()
    mixed = _applied(scene, (CHANGED, NOMINAL))
    for car, reference in zip(scene.cars, (_applied(scene, CHANGED), scene.model)):
        for name, value in _car_fields(mixed, car).items():
            np.testing.assert_array_equal(
                value, _car_fields(reference, car)[name], err_msg=name
            )
    each = _applied(scene, (CHANGED, CHANGED))
    for name in physics.FIELDS:
        np.testing.assert_array_equal(
            physics.field(each, name),
            physics.field(_applied(scene, CHANGED), name),
            err_msg=name,
        )
    with pytest.raises(ValueError, match="cars"):
        _applied(scene, (CHANGED,))


def _car_fields(model: mujoco.MjModel, car: Car) -> dict[str, np.ndarray]:
    """The values in model of every parameter that apply_physics writes for
    car, and of those that mj_setConst derives for its body and actuators."""
    body = model.bind_scalar(car.body)
    out = {
        "mass": body.mass,
        "inertia": body.inertia,
        "subtreemass": body.subtreemass,
        "invweight0": body.invweight0,
    }
    for wheel in car.wheels:
        out[wheel.name] = model.bind_scalar(wheel).friction
    for actuator in (*car.throttled, car.steer):
        bound = model.bind_scalar(actuator)
        out[actuator.name] = np.concatenate([bound.gainprm, bound.acc0])
    for beam in sensors.LIDAR_BEAM_ORDER:
        i = model.bind_scalar(getattr(car.sensors, beam)).id
        out[beam] = np.array([*model.sensor_interval[i], model.sensor_delay[i]])
    return {name: np.array(value) for name, value in out.items()}


def test_fields_lists_every_field_that_apply_physics_changes():
    """The Warp batch gives each environment its own copy of FIELDS only, so
    a field that apply_physics changes and FIELDS misses would be lost."""
    for car_path in CARS:
        scene = _scene(car_path)
        model = _applied(scene, CHANGED)
        changed = {
            name
            for name in dir(model)
            if isinstance(getattr(model, name), np.ndarray)
            and not np.array_equal(getattr(model, name), getattr(scene.model, name))
        }
        # light_poscom0 is where a light that tracks the center of mass
        # starts; it moves no body.
        assert changed - {"light_poscom0"} == set(physics.FIELDS), car_path


def test_a_faster_lidar_shows_its_scans_sooner():
    """With lidar_rate f, a driving car's front beam shows a new scan every
    turn of the head, 1 / (scan rate x f), to a physics step."""
    scan_rates = (
        derive.model(NEORACER).common.lidar.scan_rate,
        derive_v2.model(RACECAR_NEO_V2).common.lidar.scan_rate,
    )
    for car_path, scan_rate in zip(CARS, scan_rates, strict=True):
        scene = _scene(car_path)
        dt = scene.model.opt.timestep
        for rate in (0.8, 1.25):
            model = _applied(scene, replace(NOMINAL, lidar_rate=rate))
            front = batch.read(model, _drive(model, scene), scene.car.sensors.lidar_000)
            shown = np.flatnonzero(np.diff(front[:, 0]) != 0.0)
            gaps = np.diff(shown) * dt  # s
            assert len(gaps) >= 5, (car_path, rate)
            np.testing.assert_allclose(
                gaps, 1.0 / (scan_rate * rate), atol=dt * 1.01, err_msg=car_path
            )


def test_less_wheel_friction_means_more_slip():
    """At full throttle from rest, the rear wheels spin faster than the car
    moves, and more so as the friction drops. The nominal motor makes the
    wheels slip only below a friction of about 0.1, so the motor here is three
    times as strong."""
    scene = _scene()
    slips = []
    for friction in (0.05, 0.1, 0.2):
        model = _applied(
            scene, replace(NOMINAL, wheel_friction=friction, motor_torque=3.0)
        )
        data = sim.settle(model)
        sim.apply_command(scene.car, data, ControlCommand(throttle=1.0, steer=0.0))
        for _ in range(round(0.5 / model.opt.timestep)):
            mujoco.mj_step(model, data)
        spin = data.bind_scalar(scene.car.sensors.rl_wheel_vel).data[0]  # rad/s
        surface = spin * contract.wheel_radius(model, scene.car)
        speed = data.bind_scalar(scene.car.sensors.imu_linvel).data[0]
        slips.append(surface - speed)  # m/s
    assert slips[0] > slips[1] > slips[2] > 0


def test_sample_draws_each_factor_from_its_distribution():
    """sample draws the factors in the order of the fields, each as numpy
    draws a uniform, and a fixed factor takes no draw: so ranges that fix
    every factor leave the generator as it was, and adding physics
    randomization with no ranges changes no other random draw."""
    ranges = replace(
        NOMINAL_RANGES,
        wheel_friction=Uniform(0.3, 0.6),
        chassis_mass=Uniform(0.9, 1.1),
        motor_torque=Fixed(0.5),
    )
    rng, expected = np.random.default_rng(0), np.random.default_rng(0)
    for _ in range(20):
        assert physics.sample(ranges, rng) == replace(
            NOMINAL,
            wheel_friction=expected.uniform(0.3, 0.6),
            chassis_mass=expected.uniform(0.9, 1.1),
            motor_torque=0.5,
        )
    assert physics.sample(NOMINAL_RANGES, rng) == NOMINAL
    assert rng.uniform() == expected.uniform()


@dataclass(frozen=True)
class LogUniform:
    """A distribution that the library does not have: the logarithm of its
    values is uniform."""

    low: float
    high: float
    draws: ClassVar[Draws] = "uniform"

    def at(self, unit: Any) -> Any:
        return self.low * (self.high / self.low) ** unit


def test_a_factor_takes_a_distribution_from_outside_the_library():
    """sample draws it as its own at() says, and a Physics checks its low."""
    grip = LogUniform(0.5, 2.0)
    ranges = replace(NOMINAL_RANGES, wheel_friction=grip)
    rng, expected = np.random.default_rng(0), np.random.default_rng(0)
    for _ in range(20):
        drawn = physics.sample(ranges, rng)
        assert drawn == replace(NOMINAL, wheel_friction=grip.at(expected.random()))
    with pytest.raises(ValueError, match="wheel_friction"):
        replace(NOMINAL_RANGES, wheel_friction=LogUniform(-1.0, 2.0))


def test_a_physics_factor_must_be_finite_and_positive():
    """Whether the factor is a number or a distribution that can give one."""
    bad = (
        0.0,
        -1.0,
        math.inf,
        math.nan,
        Fixed(0.0),
        Uniform(0.0, 1.0),
        Uniform(-0.5, 1.0),
    )
    for factor in bad:
        with pytest.raises(ValueError, match="chassis_mass"):
            replace(NOMINAL, chassis_mass=factor)


def test_field_rows_gives_each_row_its_physics():
    """field_rows computes each different Physics once, and row i holds the
    fields of physics[i], in order."""
    scene = _scene()
    a, b = NOMINAL, CHANGED
    rows = physics.field_rows(scene, [a, b, a, b, b])
    models = {a: _applied(scene, a), b: _applied(scene, b)}
    for name in physics.FIELDS:
        expected = [np.asarray(physics.field(models[p], name)) for p in (a, b, a, b, b)]
        np.testing.assert_array_equal(rows[name], np.stack(expected), err_msg=name)
