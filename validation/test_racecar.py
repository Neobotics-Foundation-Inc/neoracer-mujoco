"""
Laws for racecar.py on a scene of several cars: each car's firmware runs on
its own sensors, and the cars share only the physics step.
"""

import os

import mujoco
import numpy as np
import pytest
from cases import case
from scenes import two_cars

from neoracer_mujoco import assets, racecar, sim
from neoracer_mujoco.control import SpeedAngle
from neoracer_mujoco.speed_loop import SpeedLoop
from neoracer_spec.derive_v2 import ThrottleParams
from neoracer_spec.neoracer import NEORACER
from neoracer_spec.racecar_neo_v2 import RACECAR_NEO_V2

LOOP = os.path.join(assets.TRACK_DIR, "loop_corridor.xml")
ASKS = (SpeedAngle(target=1.5, steer=0.05), SpeedAngle(target=0.8, steer=-0.05))
"""What the two cars' programs ask for: speeds and steering of their own."""
PARAMS = racecar.params(NEORACER)


def test_each_car_drives_as_it_drives_alone():
    """step_cars runs each car's firmware on its own sensors: two cars 1.5 m
    apart, asked for different speeds and steering, each drive as the only
    car of a scene, started where it starts, to rounding."""
    track = mujoco.MjSpec.from_file(LOOP)
    entries = [assets.Entry("a/"), assets.Entry("b/", (-1.5, 0.0))]
    scene = assets.compose_cars(track, entries, visuals=False)
    data = sim.settle(scene.model)
    started = racecar.start_cars([PARAMS] * 2, scene, data)
    cars = [racecar.ask(car, ask) for car, ask in zip(started, ASKS, strict=True)]
    alone = []
    for entry, ask in zip(entries, ASKS, strict=True):
        one = assets.compose_cars(track, [entry], visuals=False)
        one_data = sim.settle(one.model)
        alone.append(
            (one, one_data, racecar.ask(racecar.start(PARAMS, one, one_data), ask))
        )
    for k in range(500):
        cars = racecar.step_cars(scene, data, cars)
        for i, (one, one_data, car) in enumerate(alone):
            alone[i] = (one, one_data, racecar.step(one, one_data, car))
            np.testing.assert_allclose(
                data.bind_scalar(cars[i].parts.joint).qpos,
                one_data.bind_scalar(one.car.joint).qpos,
                rtol=0,
                atol=1e-9,
                err_msg=f"car {i}, step {k}",
            )


def test_step_cars_does_not_depend_on_the_order_of_the_cars():
    """step_cars of two cars in either order leaves data the same, bit for
    bit, and each car's speed loop and LiDAR the same."""
    scene = two_cars()
    runs = []
    for order in ((0, 1), (1, 0)):
        data = sim.settle(scene.model)
        started = racecar.start_cars([PARAMS] * 2, scene, data)
        cars = [racecar.ask(started[k], ASKS[k]) for k in order]
        for _ in range(500):
            cars = racecar.step_cars(scene, data, cars)
        by_car = [car for _, car in sorted(zip(order, cars, strict=True))]
        runs.append((data.qpos.copy(), data.sensordata.copy(), by_car))
    (qpos, sensordata, cars), (qpos_r, sensordata_r, cars_r) = runs
    np.testing.assert_array_equal(qpos_r, qpos)
    np.testing.assert_array_equal(sensordata_r, sensordata)
    for car, car_r in zip(cars, cars_r, strict=True):
        assert car_r.parts is car.parts
        assert isinstance(car.drive, SpeedLoop)
        assert isinstance(car_r.drive, SpeedLoop)
        assert car_r.drive.state.throttle == car.drive.state.throttle
        np.testing.assert_array_equal(car_r.lidar.state.scan, car.lidar.state.scan)


def test_every_car_reaches_the_speed_that_it_is_asked_for():
    """ask gives a car a speed in m/s, whether its firmware's speed loop
    holds it or its model does, either way: 3 s later the car drives at it,
    within 0.1 m/s."""
    for spec in (NEORACER, RACECAR_NEO_V2):
        scene = assets.load(spec)
        for target in (0.9, -0.9):  # both cars can, at most 1.07 on the V2
            with case((type(spec).__name__, target)):
                data = sim.settle(scene.model)
                car = racecar.start(racecar.params(spec), scene, data)
                car = racecar.ask(car, SpeedAngle(target, steer=0.0))
                for _ in range(sim.steps_in(3.0, scene.model.opt.timestep)):
                    car = racecar.step(scene, data, car)
                speed = data.bind_scalar(scene.car.sensors.imu_linvel).data[0]
                assert speed == pytest.approx(target, abs=0.1)


def _steady_speed(params: ThrottleParams, throttle: float) -> float:
    return float(np.sign(throttle) * (params.floor + params.slope * abs(throttle)))


def test_ask_share_and_ask_agree_on_every_car():
    """A share of full speed asks for the speed that it is: asking for that
    speed in m/s gives the car the same command."""
    for spec in (NEORACER, RACECAR_NEO_V2):
        scene = assets.load(spec)
        start = racecar.start(racecar.params(spec), scene, sim.settle(scene.model))
        for share in (-1.0, -0.3, 0.0, 0.02, 0.6, 1.0):
            with case((type(spec).__name__, share)):
                asked = racecar.ask_share(start, share, 0.1)
                assert asked.steer == 0.1
                match asked.drive:
                    case SpeedLoop(params=params, target=target):
                        assert target == share * params.max_speed
                    case racecar.Throttle(params=params, throttle=throttle):
                        assert throttle == share
                        speed = _steady_speed(params, share)
                        by_speed = racecar.ask(start, SpeedAngle(speed, 0.1)).drive
                        assert isinstance(by_speed, racecar.Throttle)
                        assert by_speed.throttle == pytest.approx(share, abs=1e-12)


def test_a_speed_that_no_throttle_gives_asks_for_the_nearest():
    """A drive whose smallest throttle holds 0.4 m/s holds 0 or at least that, and at
    most its full speed."""
    params = ThrottleParams(floor=0.4, slope=2.0)
    for speed, nearest in ((0.0, 0.0), (0.19, 0.0), (0.21, 0.4), (1.4, 1.4), (9, 2.4)):
        for sign in (1.0, -1.0):
            with case((speed, sign)):
                throttle = racecar.throttle_for(params, sign * speed)
                assert -1.0 <= throttle <= 1.0
                assert _steady_speed(params, throttle) == pytest.approx(sign * nearest)
