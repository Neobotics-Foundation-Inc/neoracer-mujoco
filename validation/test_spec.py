"""
Laws for neoracer_spec: every value of a car's specification has a source,
each car's XML gets the numbers derived from its spec and holds none itself,
each derivation keeps what it derives from, the settings beside the model
are the sensor modules' defaults, and the package runs without MuJoCo in the
Python of the browser's Pyodide.
"""

import ast
import builtins
import dataclasses
import math
import os
import pathlib
import subprocess
import sys

import mujoco
import numpy as np
import pytest
from cases import case

import neoracer_spec
from neoracer_mujoco import assets, contract, racecar, sensors, sim
from neoracer_mujoco.command import SpeedAngle
from neoracer_mujoco.control import ControlCommand
from neoracer_spec import (
    ackermann,
    derive,
    derive_v2,
    mjcf,
    names,
    parts,
    provenance,
    racecar_neo_v2,
    spec,
)
from neoracer_spec.neoracer import NEORACER
from neoracer_spec.provenance import Sourced
from neoracer_spec.racecar_neo_v2 import RACECAR_NEO_V2
from neoracer_spec.tree import at

CAR = NEORACER
V2 = RACECAR_NEO_V2
MODEL = derive.model(CAR)


@pytest.fixture(scope="module")
def scene():
    return assets.load()


def test_every_value_of_a_car_has_a_source():
    """In every car's spec, each part's every field is a Sourced, walk finds
    them all, and every conflict a value lists disagrees with it."""
    for car in (NEORACER, RACECAR_NEO_V2):
        paths = []
        for part in dataclasses.fields(car):
            p = getattr(car, part.name)
            for f in dataclasses.fields(p):
                path = f"{type(car).__name__}.{part.name}.{f.name}"
                assert isinstance(getattr(p, f.name), Sourced), path
                paths.append(path)
        walked = [f"{type(car).__name__}.{path}" for path, _ in provenance.walk(car)]
        assert walked == paths
        for path, s in provenance.walk(car):
            for alt in s.conflicts:
                assert alt.value != s.value, path


def test_a_template_that_holds_a_number_of_the_spec_is_refused():
    """The spec's numbers live in the spec alone. Each car's template in
    assets/ holds none of them, and the writer refuses it if it holds any
    one."""
    cars = [
        (assets.DEFAULT_CAR, mjcf.car_edits(MODEL)),
        (assets.V2_CAR, mjcf.racecar_neo_v2_edits(derive_v2.model(RACECAR_NEO_V2))),
    ]
    for path, edits in cars:
        with open(path, encoding="utf-8") as f:
            template = f.read()
        mjcf.apply(template, edits)
        for edit in edits:
            with case(f"{os.path.basename(path)}: {edit.path} {edit.attribute}"):
                held = mjcf.apply(template, [edit])
                with pytest.raises(ValueError, match="which the spec gives"):
                    mjcf.apply(held, edits)

    # The writer knows the attribute however the XML spells it.
    chassis = mjcf.Edit(mjcf.named("body", "chassis"), "pos", "0 0 2")
    for spelling in ('pos="0 0 1"', "pos='0 0 1'", 'pos = "0 0 1"'):
        xml = f'<mujoco><body name="chassis" {spelling}/></mujoco>'
        with pytest.raises(ValueError, match="which the spec gives"):
            mjcf.apply(xml, [chassis])


def test_a_beam_reads_the_range_when_the_head_passed_it_in_the_last_turn():
    """Each LiDAR rangefinder reads what an instant rangefinder at its site
    read when the head passed the beam in the last turn that ended the
    scan's latency ago, as the driver's scan reports it. MuJoCo times a
    sample to the physics step, so a new turn can show a step early or
    late."""
    bearings = range(0, 360, 45)
    cars = (
        (assets.DEFAULT_CAR, MODEL.common.lidar),
        (assets.V2_CAR, derive_v2.model(RACECAR_NEO_V2).common.lidar),
    )
    for path, beams in cars:
        car = assets.from_file(path)
        for bearing in bearings:
            beam = car.sensor(f"lidar_{bearing:03d}")
            car.add_sensor(
                name=f"instant_{bearing:03d}",
                type=mujoco.mjtSensor.mjSENS_RANGEFINDER,
                objtype=mujoco.mjtObj.mjOBJ_SITE,
                objname=beam.objname,
                intprm=beam.intprm.tolist(),
            )
        loop = os.path.join(assets.TRACK_DIR, "loop_corridor.xml")
        scene = assets.compose(mujoco.MjSpec.from_file(loop), car, visuals=False)
        model = scene.model
        dt = model.opt.timestep
        timed = [getattr(scene.car.sensors, f"lidar_{b:03d}") for b in bearings]
        instant = [
            scene.spec.sensor(f"{assets.CAR_PREFIX}instant_{b:03d}") for b in bearings
        ]
        data = sim.settle(model)
        times, readings, truths = [], [], []
        for _ in range(540):
            sim.apply_command(scene.car, data, ControlCommand(throttle=0.5, steer=0.2))
            mujoco.mj_step(model, data)
            times.append(data.time - dt)  # the state that the sensors read
            readings.append([data.bind_scalar(s).data[0] for s in timed])
            truths.append([data.bind_scalar(s).data[0] for s in instant])
        truth = np.array(truths)
        period = 1.0 / beams.scan_rate
        # The ranges change as the car drives, so the law is not trivial.
        assert np.mean(np.array(readings) != truth) > 0.8, path
        for k, now in enumerate(times):
            for j, bearing in enumerate(bearings):
                passes = (-bearing) % 360 / 360  # when in a turn
                steps = []
                for t in (now - dt, now, now + dt):
                    end = math.floor((t - beams.latency) / period + 1e-9) * period
                    passed = end - (1.0 - passes) * period
                    steps.append(round((passed - times[0]) / dt))
                if min(steps) < 1 or max(steps) + 1 >= len(times):
                    continue  # the head passed the beam before the record
                seen = {truth[s + o, j] for s in steps for o in (-1, 0, 1)}
                assert readings[k][j] in seen, (path, now, bearing)


def test_a_beam_on_the_edge_of_the_lidars_field_is_in_it():
    """At the model's precision, the beams that lie on the edges of a field
    of 90, 180, 270 or 360 degrees are in it, and the beams beyond are not."""
    for degrees in (90, 180, 270, 360):
        field = parts.precise(math.radians(degrees))
        for name in sensors.LIDAR_BEAM_ORDER:
            bearing = int(name.removeprefix("lidar_"))
            off_front = min(bearing, 360 - bearing)  # degrees
            expected = off_front <= degrees / 2
            assert sensors.beam_in_field(name, field) == expected, (degrees, name)


def test_a_beam_that_the_car_blocks_reads_no_return():
    """The model holds the field that its spec's LiDAR sees. In
    loop_corridor, with a wall in every direction, each beam in that field
    reads the wall, and each beam outside it reads no return: the NeoRacer's
    LiDAR, which sees 270 degrees, does not see straight back."""
    loop = os.path.join(assets.TRACK_DIR, "loop_corridor.xml")
    cars = (
        (assets.DEFAULT_CAR, derive.derive(CAR).lidar.field, {"lidar_180"}),
        (assets.V2_CAR, derive_v2.derive(RACECAR_NEO_V2).lidar.field, set()),
    )
    for path, field, blocked in cars:
        scene = assets.compose(mujoco.MjSpec.from_file(loop), path, visuals=False)
        model_field = contract.lidar_field(scene.model, scene.car.lidar)
        assert model_field == pytest.approx(field, rel=1e-5), path
        assert scene.car.sensors.blocked == blocked, path
        data = sim.settle(scene.model)
        ranges = sensors.lidar_ranges(sensors.read(scene.car.sensors, data))
        for name, distance in zip(sensors.LIDAR_BEAM_ORDER, ranges, strict=True):
            if name in blocked:
                assert distance == sensors.NO_RETURN, (path, name)
            else:
                assert distance > 0.0, (path, name)


def test_the_v2_model_has_the_cars_mass_center_of_mass_and_inertia():
    """The chassis, the wheels and the steering input's body together weigh
    the car's mass, with its center of mass and its principal moments of
    inertia, as MuJoCo computes them from the bodies. The derivation counts
    the steering input's body as a point; its own inertia is 1e-6 kg·m². The
    chassis' principal axes are the car's, so the wheels, below the center
    of mass and not midway along the car, leave products of inertia of
    under 0.2% of the moments."""
    model = assets.load(assets.V2_CAR).model
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)  # at qpos0: the springs neither up nor down
    car = model.body(names.CAR_BODY).id
    bodies = [b for b in range(model.nbody) if b == car or model.body_rootid[b] == car]
    mass = sum(model.body_mass[b] for b in bodies)
    com = sum(model.body_mass[b] * data.xipos[b] for b in bodies) / mass
    inertia = np.zeros((3, 3))
    for b in bodies:
        rot = data.ximat[b].reshape(3, 3)
        d = data.xipos[b] - com
        inertia += rot @ np.diag(model.body_inertia[b]) @ rot.T
        inertia += model.body_mass[b] * (d @ d * np.eye(3) - np.outer(d, d))
    c = RACECAR_NEO_V2.chassis
    spawn = data.xpos[car]
    assert mass == pytest.approx(c.mass.value)
    np.testing.assert_allclose(
        com - spawn, derive_v2.car_com(RACECAR_NEO_V2), atol=1e-6
    )
    np.testing.assert_allclose(np.diag(inertia), c.inertia.value, rtol=1e-3)
    np.testing.assert_allclose(inertia - np.diag(np.diag(inertia)), 0, atol=3e-5)


def test_the_v2_rests_in_the_middle_of_its_travel():
    """Each axle's springs hold their share of the weight with their joints
    at 0, the middle of their travel: the settled car's suspension is
    within 1 mm of it."""
    scene = assets.load(assets.V2_CAR)
    data = sim.settle(scene.model)
    for name in ("fl_susp", "fr_susp", "rl_susp", "rr_susp"):
        assert abs(data.joint(name).qpos[0]) < 0.001, name


def test_the_v2_spec_lists_its_questions_for_racecarsim():
    """racecarsim_questions finds where RacecarSim's model of the V2 is not
    the car: each value with a conflict from that model, and each the spec
    takes from it unchecked or corrects."""
    questions = racecar_neo_v2.racecarsim_questions(RACECAR_NEO_V2)
    assert [path for path, _ in questions] == [
        "chassis.wheelbase",
        "chassis.ride_height",
        "footprint.front",
        "footprint.rear",
        "footprint.right",
        "footprint.lidar_top",
        "footprint.antenna_top",
        "footprint.payload_bottom",
        "shape.payload_drop",
        "lidar.position",
        "imu.position",
        "camera.bottom",
    ]


def test_a_change_to_the_chassis_changes_the_xml():
    """Every chassis value reaches the model: a car with one of them changed
    gets a different XML."""
    with open(assets.DEFAULT_CAR, encoding="utf-8") as f:
        template = f.read()
    xml = mjcf.car_xml(MODEL, template)
    for name, car in [
        (
            "outline corner",
            at(CAR, lambda c: c.chassis.outline.value.corners).set(
                ((-0.2, -0.1), (0.2, -0.1), (0.2, 0.1), (-0.2, 0.1))
            ),
        ),
        ("outline top", at(CAR, lambda c: c.chassis.outline.value.top).set(0.15)),
        ("wheelbase", at(CAR, lambda c: c.chassis.wheelbase.value).set(0.29)),
        ("com_height", at(CAR, lambda c: c.chassis.com_height.value).set(0.02)),
    ]:
        assert mjcf.car_xml(derive.model(car), template) != xml, name


def test_the_drive_motor_turns_at_its_free_speed_and_stalls_at_its_torque(scene):
    """MuJoCo's dcmotor reads nominal as voltage, stall torque and free speed:
    its K and R give them back."""
    r, k = scene.model.bind_scalar(scene.car.drive).gainprm[:2]
    volts, stall, free = MODEL.drive.nominal
    assert volts / k == pytest.approx(free, rel=1e-5)
    assert volts * k / r == pytest.approx(stall, rel=1e-5)
    rating = CAR.motor.rating.value
    assert free == pytest.approx(math.radians(rating.free_speed_rpm * 6), rel=1e-5)


def test_a_rewound_motor_stalls_in_proportion_to_its_free_speed():
    rating = CAR.motor.rating.value
    for factor in (0.5, 2.0):
        faster = spec.rewound(rating, rating.free_speed_rpm * factor)
        assert faster.stall_torque == pytest.approx(rating.stall_torque * factor)
        assert faster.voltage == rating.voltage


def test_the_servo_has_its_datasheet_rating_at_a_rated_voltage():
    for rating in (CAR.servo.low.value, CAR.servo.high.value):
        servo = at(CAR.servo, lambda s: s.supply.value).set(rating.voltage)
        assert derive.servo_rating(servo) == pytest.approx(rating), rating.voltage


def test_the_servo_at_the_steering_input_is_its_rating_through_the_linkage(scene):
    """The linkage is the horn's angle at the driver's lock of its half range
    over full lock. The compiled servo stalls at the horn's torque times the
    linkage, runs free at the horn's speed over it, and its loop is clamped
    to its supply."""
    servo = scene.model.bind_scalar(scene.car.steer)
    r, k, *_, vclamp = servo.gainprm[:8]
    lock = servo.ctrlrange[1]
    horn = CAR.steering.driver_lock.value * CAR.servo.horn_half_range_degrees.value
    linkage = math.radians(horn) / lock
    assert derive.linkage_ratio(CAR) == pytest.approx(linkage)
    assert vclamp == CAR.servo.supply.value
    rating = derive.servo_rating(CAR.servo)
    horn_stall = rating.stall_torque_kgf_cm * 9.80665 / 100  # N·m
    horn_free = math.radians(60) / rating.seconds_per_60_degrees  # rad/s
    assert vclamp * k / r == pytest.approx(horn_stall * linkage, rel=1e-5)
    assert vclamp / k == pytest.approx(horn_free / linkage, rel=1e-5)


def test_the_steps_at_rest_take_the_cars_times(scene):
    """The model's steering, stepped at rest as the car's was (the driver's
    full lock from the center, to the other lock and back, each held 1 s),
    first moves (2% of the way) and ends each swing (95% of the way) within
    0.015 s of the car, timed from the command. The car's swing ends where
    its chassis stops turning, which is near the end of the swing."""
    model = scene.model
    data = sim.settle(model)
    servo = data.bind_scalar(scene.car.steer)
    lock = model.bind_scalar(scene.car.steer).ctrlrange[1]
    steps = CAR.servo.steps_at_rest.value
    for name, target, end in (
        ("center to lock", lock, steps.center_to_lock),
        ("lock to lock", -lock, steps.lock_to_lock),
        ("lock to center", 0.0, steps.lock_to_center),
    ):
        begin = float(servo.length[0])
        servo.ctrl = target
        first = last = math.inf
        for i in range(round(1.0 / model.opt.timestep)):
            mujoco.mj_step(model, data)
            t = (i + 1) * model.opt.timestep
            done = (servo.length[0] - begin) / (target - begin)
            if done >= 0.02:
                first = min(first, t)
            if done >= 0.95:
                last = min(last, t)
        with case(name):
            assert first == pytest.approx(steps.first_motion, abs=0.015)
            assert last == pytest.approx(end, abs=0.015)


def test_the_wall_drive_takes_the_cars_delay():
    """The model, driven from rest straight at a flat wall as the car was
    and logged as the car was, every 1/60 s, reports the front beam's range
    within 0.015 s of the car's delay after its encoder's distance driven. The
    distance driven is the encoder's speed integrated, and the delay is the
    shift that best fits range = start - scale * driven."""
    drive = CAR.lidar.wall_drive.value
    track = os.path.join(assets.TRACK_DIR, "straight_corridor.xml")
    bare = assets.compose(mujoco.MjSpec.from_file(track), visuals=False)
    lidar_x = sim.settle(bare.model).bind_scalar(bare.car.lidar).xpos[0]
    spec = mujoco.MjSpec.from_file(track)
    spec.worldbody.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.01, 1.0, 0.25],
        pos=[lidar_x + drive.distance + 0.01, 0.0, 0.25],
    )
    scene = assets.compose(spec, visuals=False)
    dt, log = scene.model.opt.timestep, 1 / 60
    data = sim.settle(scene.model)
    car = racecar.start(racecar.params(CAR), scene, data)
    rows = []
    for i in range(round((drive.seconds + 1.5) / dt)):
        t = i * dt
        if t >= len(rows) * log - 1e-9:
            rows.append((t, float(car.encoder.state.speed), car.lidar.state.scan[0]))
        target = drive.speed if t < drive.seconds else 0.0
        car = racecar.step(scene, data, racecar.ask(car, SpeedAngle(target, 0.0)))
    t, speed, range_ = np.array(rows).T
    driven = np.concatenate(
        [[0.0], np.cumsum(np.diff(t) * (speed[1:] + speed[:-1]) / 2)]
    )

    def misfit(shift: float) -> float:
        x = np.interp(t - shift, t, driven)
        fit = np.linalg.lstsq(np.c_[np.ones_like(x), x], range_, rcond=None)
        return float(np.std(range_ - np.c_[np.ones_like(x), x] @ fit[0]))

    delay = min(np.arange(0.0, 0.2, 0.002), key=misfit)
    assert delay == pytest.approx(drive.delay, abs=0.015)


def test_the_steady_speeds_take_the_cars_speeds(scene):
    """The model, driven straight from rest at each commanded speed of the
    car's speed steps, reports a steady speed within the speed loop's
    error_deadband of the car's: inside it the loop does not correct, so a
    loop settles anywhere there. The steady speed is the encoder's mean over
    the last second of the car's step."""
    for step, seconds in zip(
        CAR.speed_controller.steady_speeds.value, (3.0, 2.5, 2.0), strict=True
    ):
        data = sim.settle(scene.model)
        car = racecar.start(racecar.params(CAR), scene, data)
        car = racecar.ask(car, SpeedAngle(target=step.commanded, steer=0.0))
        speeds = []
        for i in range(round(seconds / scene.model.opt.timestep)):
            car = racecar.step(scene, data, car)
            if (i + 1) * scene.model.opt.timestep > seconds - 1.0:
                speeds.append(float(car.encoder.state.speed))
        with case(step.commanded):
            deadband = CAR.speed_controller.error_deadband.value
            assert np.mean(speeds) == pytest.approx(step.speed, abs=deadband)


def test_full_lock_turns_the_inner_wheel_to_its_lock():
    c = CAR.chassis
    lock = derive.steer_lock(CAR)
    inner = ackermann.left_wheel(c.wheelbase.value, c.track.value, lock)
    assert inner == pytest.approx(
        math.radians(CAR.steering.inner_lock_degrees.value), rel=1e-5
    )


def test_ideal_ackermann_steering_is_straight_at_0_and_mirrored():
    """A steering input of 0 turns neither front wheel, and the right wheel's
    angle at an input is the left's at its negation, negated."""
    l, w = CAR.chassis.wheelbase.value, CAR.chassis.track.value
    assert ackermann.left_wheel(l, w, 0.0) == 0.0
    assert ackermann.right_wheel(l, w, 0.0) == 0.0
    for steer in (-0.4, -0.1, 0.2, 0.45):
        with case(steer):
            right = ackermann.right_wheel(l, w, steer)
            assert right == -ackermann.left_wheel(l, w, -steer)


def test_the_ackermann_polynomials_follow_ideal_ackermann_steering():
    """Over each car's steering input range, each front wheel's polynomial
    is near ideal Ackermann steering from the virtual wheel: within 0.5 mrad
    on the NeoRacer, and within 5 mrad on the V2, whose linkage turns the
    virtual wheel at another slope each side, a bend at 0 that a polynomial
    rounds off."""
    cars = [
        ("neoracer", CAR.chassis, derive.model(CAR).common, lambda x: x, 5e-4),
        (
            "v2",
            V2.chassis,
            derive_v2.model(V2).common,
            lambda x: derive_v2.virtual_wheel(V2, x),
            5e-3,
        ),
    ]
    for name, chassis, common, virtual, bound in cars:
        with case(name):
            l, w = chassis.wheelbase.value, chassis.track.value
            st = common.steering
            x = np.linspace(*st.stops, 101)
            for poly, wheel in [
                (st.ackermann_left, ackermann.left_wheel),
                (st.ackermann_right, ackermann.right_wheel),
            ]:
                fit = np.polynomial.polynomial.polyval(x, poly)
                ideal = np.array([wheel(l, w, virtual(s)) for s in x])
                assert np.max(np.abs(fit - ideal)) < bound


def test_the_front_wheels_turn_as_far_as_the_ackermann_constraints_ask(scene):
    """Over the steering input's whole range, the polynomials keep each front
    wheel inside its steer joint's range."""
    model = scene.model
    lo, hi = model.joint("steer_input").range
    for name, joint in [
        ("ackermann_left", "fl_steer"),
        ("ackermann_right", "fr_steer"),
    ]:
        poly = model.equality(name).data[:5]
        angles = np.polynomial.polynomial.polyval(np.linspace(lo, hi, 101), poly)
        j_lo, j_hi = model.joint(joint).range
        assert j_lo < angles.min() and angles.max() < j_hi


def test_the_springs_hold_the_sprung_weight_at_rest():
    """At their rest positions the four springs hold the car less its
    wheels."""
    for name, car, common in [
        ("neoracer", CAR, derive.model(CAR).common),
        ("v2", V2, derive_v2.model(V2).common),
    ]:
        with case(name):
            s = common.springs
            held = -2 * sum(k * ref for k, ref in zip(s.stiffness, s.springref))
            sprung = car.chassis.mass.value - 4 * car.wheel.mass.value
            assert held == pytest.approx(sprung * parts.G, rel=1e-5)


def test_the_car_rests_at_the_heights_the_tape_gave(scene):
    """At rest the bottom of the chassis' outline and its top, the tub's
    underside and the top of the LiDAR, are within 2 mm of the heights
    measured on the car, and the axles are the tire's radius above the floor,
    less the tire's sink, under 1 mm. The two readings differ from the
    outline by 2 mm, which the mean of their lifts splits."""
    c = NEORACER.chassis
    heights, outline = c.resting_heights.value, c.outline.value
    data = sim.settle(scene.model)
    origin = data.bind_scalar(scene.car.body).xpos[2]
    assert origin + outline.bottom == pytest.approx(heights.tub_underside, abs=0.002)
    assert origin + outline.top == pytest.approx(heights.lidar_top, abs=0.002)
    radius = NEORACER.wheel.radius.value
    for wheel in scene.car.wheels:
        assert radius - 0.001 < data.bind_scalar(wheel).xpos[2] <= radius


def test_the_car_weighs_its_mass(scene):
    car = scene.model.bind_scalar(scene.car.body)
    assert car.subtreemass[0] == pytest.approx(CAR.chassis.mass.value)


def test_a_prism_is_convex_counterclockwise_and_upright():
    """A prism's corners run counterclockwise round a convex polygon, and its
    bottom is below its top: the outline is refused otherwise, since MuJoCo
    would collide with the convex hull of corners given clockwise, round a
    dent or with crossing edges, with nothing for fewer than three, and not
    at all for a corner or a height that is not finite."""
    square = ((-0.1, -0.1), (0.1, -0.1), (0.1, 0.1), (-0.1, 0.1))
    star = ((0.0, 0.3), (-0.2, -0.3), (0.3, 0.1), (-0.3, 0.1), (0.2, -0.3))
    spec.Prism(square, 0.0, 0.1)
    for name, corners, bottom, top in [
        ("clockwise", square[::-1], 0.0, 0.1),
        ("dented", (*square[:2], (0.0, 0.0), *square[2:]), 0.0, 0.1),
        ("crossing", star, 0.0, 0.1),
        ("empty", (), 0.0, 0.1),
        ("a segment", square[:2], 0.0, 0.1),
        ("a corner not a number", ((math.nan, -0.1), *square[1:]), 0.0, 0.1),
        ("endless", square, 0.0, math.inf),
        ("flat", square, 0.1, 0.1),
    ]:
        with case(name), pytest.raises(ValueError):
            spec.Prism(corners, bottom, top)


def test_a_car_whose_esc_coasts_at_neutral_is_refused():
    """The model's motor brakes at 0 V: it cannot be an ESC that coasts."""
    with pytest.raises(ValueError, match="coast"):
        derive.derive(at(CAR, lambda c: c.esc.neutral.value).set("coast"))


def test_a_car_whose_speed_loop_misses_the_encoders_window_is_refused():
    """The firmware measures the speed for its loop in the window that it
    reports the encoder's speed over, so the two periods must agree."""
    with pytest.raises(ValueError, match="report period"):
        derive.derive(at(CAR, lambda c: c.speed_controller.period.value).set(0.04))


def test_a_car_whose_computer_commands_a_throttle_is_refused():
    """Each car holds the speed that its computer commands: the NeoRacer with
    its firmware's speed loop, the V2 with its drive board. The models hold
    it so, and have no throttle command."""
    with pytest.raises(ValueError, match="throttle command"):
        derive.derive(at(CAR, lambda c: c.command.drive.value).set("throttle"))
    with pytest.raises(ValueError, match="throttle command"):
        derive_v2.derive(
            at(RACECAR_NEO_V2, lambda c: c.drive.command.value).set("throttle")
        )


def test_a_car_whose_full_lock_leaves_the_fit_range_is_refused():
    with pytest.raises(ValueError, match="fit_range"):
        at(CAR, lambda c: c.steering.inner_lock_degrees.value).set(31.0)


def test_a_number_reads_back_at_the_models_precision():
    for x in (0.0, 0.1, -0.2, 3.0, 1151.917, -0.0000136675, 0.0425 + 0.001):
        assert float(mjcf.number(x)) == parts.precise(x), x
        assert parts.precise(x) == pytest.approx(x, rel=5e-6), x


def test_the_spec_runs_without_mujoco():
    code = (
        "import sys\n"
        "from neoracer_spec import derive, mjcf\n"
        "from neoracer_spec.neoracer import NEORACER\n"
        "derive.derive(NEORACER)\n"
        "assert 'mujoco' not in sys.modules\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_the_spec_keeps_to_the_python_of_pyodide():
    """The browser's Pyodide runs Python 3.12: the package keeps to its
    syntax."""
    for path in sorted(pathlib.Path(neoracer_spec.__file__).parent.glob("*.py")):
        source = path.read_text(encoding="utf-8")
        ast.parse(source, filename=path.name, feature_version=(3, 12))


def _type_params(params: list[ast.type_param]) -> set[str]:
    return {
        p.name
        for p in params
        if isinstance(p, ast.TypeVar | ast.ParamSpec | ast.TypeVarTuple)
    }


def _named_before_defined(tree: ast.Module) -> list[str]:
    """The names that the module's annotations use before it defines them,
    when Python 3.12 evaluates them: a class's when it defines the class, a
    function's when it defines the function. No names when the module postpones
    its annotations."""
    if any(
        isinstance(node, ast.ImportFrom)
        and node.module == "__future__"
        and any(alias.name == "annotations" for alias in node.names)
        for node in tree.body
    ):
        return []
    defined, early = set(dir(builtins)), []

    def check(annotations: list[ast.expr | None], scope: set[str]) -> None:
        for annotation in annotations:
            for n in ast.walk(annotation) if annotation else ():
                if isinstance(n, ast.Name) and n.id not in scope:
                    early.append(n.id)

    def signature(f: ast.FunctionDef, scope: set[str]) -> None:
        a = f.args
        args = a.posonlyargs + a.args + a.kwonlyargs + [a.vararg, a.kwarg]
        own = scope | _type_params(f.type_params)
        check([x.annotation for x in args if x] + [f.returns], own)

    for node in tree.body:
        match node:
            case ast.Import() | ast.ImportFrom():
                defined |= {(a.asname or a.name).split(".")[0] for a in node.names}
            case ast.ClassDef():
                scope = defined | _type_params(node.type_params)
                for item in node.body:
                    if isinstance(item, ast.AnnAssign):
                        check([item.annotation], scope)
                    elif isinstance(item, ast.FunctionDef):
                        signature(item, scope)
                defined.add(node.name)
            case ast.FunctionDef():
                signature(node, defined)
                defined.add(node.name)
            case ast.AnnAssign(target=ast.Name(id=name)):
                check([node.annotation], defined)
                defined.add(name)
            case ast.Assign():
                defined |= {t.id for t in node.targets if isinstance(t, ast.Name)}
            case ast.TypeAlias(name=ast.Name(id=name)):
                defined.add(name)
    return early


def test_the_spec_imports_on_the_python_of_pyodide():
    """Python 3.12 evaluates annotations as it defines what they annotate,
    so a module whose types name types defined below them postpones its
    annotations (from __future__ import annotations): Pyodide can import
    every module of the package."""
    for path in sorted(pathlib.Path(neoracer_spec.__file__).parent.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=path.name)
        assert _named_before_defined(tree) == [], path.name
