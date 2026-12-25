"""
From the RACECAR Neo V2's specification (racecar_neo_v2.RacecarNeoV2) to
the numbers of its MuJoCo model, assets/racecar_neo_v2.xml (ModelParams),
and the settings beside the model (DerivedParams). Pure functions of the
values, without their provenance; no MuJoCo.

The car's firmware holds a speed, so its drive is two actuators on the
drivetrain, not the NeoRacer's DC motor. They push at the tires' contact
with the floor: their gear is the tire's radius, so a force is in N and a
speed in m/s.
- motor: a force of gain * ctrl.
- motor_engage: a force of -gain * speed * ctrl, with ctrl 1 while the
  throttle is not 0 and 0 when it is.
While the car drives they hold the speed ctrl. At throttle 0 neither pushes
and the car coasts on the drivetrain's friction, its drag brake, and the
wheels' damping, the drag that grows with the speed. The throttle sets
ctrl through a map in the actuators' user numbers (throttle_map), so that
the car holds its measured steady speeds against those drags.

Numbers that the model holds are kept to its precision, 6 significant
digits (parts.precise), so the code and the XML hold the same floats.

Frame: the car body's, as the NeoRacer's: +X forward, +Y left, +Z up, its
origin at the middle of the wheelbase on the axle line. The spec's positions
are in base_link, on the floor below the rear axle; body() moves them.
Quantities are in SI units unless a name says otherwise.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from . import parts
from .derive import LidarParams
from .parts import INPUT_BODY_MASS, Axles, precise, precise3
from .racecar_neo_v2 import RacecarNeoV2
from .spec import Vec3


@dataclass(frozen=True)
class DerivedParams:
    """Everything the simulators need, derived from a RacecarNeoV2."""

    model: ModelParams
    lidar: LidarParams
    encoder: HallEncoderParams
    throttle: ThrottleParams
    start_max_speed: float
    """The share of full throttle that racecar_core's speed 1 sends."""


@dataclass(frozen=True)
class ThrottleParams:
    """The steady speed that the car's drive holds at a throttle t in [-1, 1]:
    sign(t) * (floor + slope * |t|), and 0 at 0."""

    floor: float
    """The speed (m/s) that the smallest throttle holds."""
    slope: float
    """What a throttle of 1 adds to it (m/s)."""

    def __post_init__(self) -> None:
        if not self.floor >= 0.0:
            raise ValueError(f"floor must be >= 0 m/s, not {self.floor}")
        if not self.slope > 0.0:
            raise ValueError(f"slope must be > 0 m/s, not {self.slope}")


def throttle_params(spec: RacecarNeoV2) -> ThrottleParams:
    """A least-squares line through the measured steady speeds."""
    table = spec.drive.steady_speed.value
    slope, floor = np.polyfit([a.command for a in table], [a.value for a in table], 1)
    return ThrottleParams(floor=float(floor), slope=float(slope))


def derive(spec: RacecarNeoV2) -> DerivedParams:
    return DerivedParams(
        model=model(spec),
        lidar=lidar_params(spec),
        encoder=encoder_params(spec),
        throttle=throttle_params(spec),
        start_max_speed=spec.drive.start_max_speed.value,
    )


def lidar_params(spec: RacecarNeoV2) -> LidarParams:
    """A slot every sample of a turn, out to its range; it sees all around:
    the car blocks none of its turn, but its antennas are in it."""
    lidar = spec.lidar
    return LidarParams(
        slots=lidar.samples.value,
        scan_rate=lidar.scan_rate.value,
        max_range=lidar.max_range.value,
        field=2 * math.pi,
        latency=0.0,  # not measured on the V2
    )


@dataclass(frozen=True)
class HallEncoderParams:
    """How the drive board measures the speed: from the time between the
    edges of the motor's hall sensors."""

    edge_angle: float
    """The angle the drivetrain turns from one edge to the next."""
    radius: float
    """The tire's radius, which it measures the speed at."""
    alpha: float
    """The weight of each new edge's speed in its filter."""
    stop_timeout: float
    """The time without an edge after which it reads 0."""

    def __post_init__(self) -> None:
        if not self.edge_angle > 0.0:
            raise ValueError(f"edge_angle must be > 0 rad, not {self.edge_angle}")
        if not self.radius > 0.0:
            raise ValueError(f"radius must be > 0 m, not {self.radius}")
        if not 0.0 < self.alpha <= 1.0:
            raise ValueError(f"alpha must be in (0, 1], not {self.alpha}")
        if not self.stop_timeout > 0.0:
            raise ValueError(f"stop_timeout must be > 0 s, not {self.stop_timeout}")


def encoder_params(spec: RacecarNeoV2) -> HallEncoderParams:
    """The drive board's encoder: an edge every 1/edges of a turn of the
    motor, which turns the drivetrain through its gears."""
    o = spec.odometry
    edges = o.edges_per_motor_turn.value * o.motor_turns_per_wheel_turn.value
    return HallEncoderParams(
        edge_angle=2 * math.pi / edges,
        radius=wheel_radius(spec),
        alpha=o.filter_weight.value,
        stop_timeout=o.stop_timeout.value,
    )


@dataclass(frozen=True)
class ModelParams:
    """The RACECAR Neo V2's model: the parts that both cars' models have,
    and its own."""

    common: parts.Model
    drive: DriveParams
    antenna_center: Vec3
    """The left antenna's center; the right one is its mirror."""
    antenna_radius: float
    antenna_half_length: float


def model(spec: RacecarNeoV2) -> ModelParams:
    c, sh, w, s = spec.chassis, spec.shape, spec.wheel, spec.suspension
    drop = sh.payload_drop.value
    top = spec.footprint.antenna_top.value
    bottom = sh.antenna_bottom.value - drop
    payload = tuple(
        replace(b, center=(b.center[0], b.center[1], b.center[2] - drop))
        for b in sh.payload_boxes.value
    )
    refs = spring_refs(spec)
    half_travel = precise(s.travel.value / 2)
    return ModelParams(
        common=parts.Model(
            spawn_height=parts.spawn_height(wheel_radius(spec)),
            inertial=parts.Inertial(
                mass=precise(chassis_mass(spec)),
                pos=precise3(chassis_com(spec)),
                diaginertia=precise3(chassis_inertia(spec)),
            ),
            shapes=tuple(
                parts.CollisionBox(
                    b.name, precise3(body(spec, b.center)), precise3(b.half_size)
                )
                for b in sh.chassis_boxes.value + payload
            ),
            imu_position=precise3(body(spec, spec.imu.position.value)),
            lidar=parts.LidarBeams(
                position=precise3(body(spec, spec.lidar.position.value)),
                yaw=precise(math.radians(spec.lidar.yaw_degrees.value - 180)),
                scan_rate=precise(spec.lidar.scan_rate.value),
                field=precise(lidar_params(spec).field),
                latency=0.0,  # not measured on the V2
            ),
            wheels=parts.Wheels(
                half_wheelbase=precise(c.wheelbase.value / 2),
                half_track=precise(c.track.value / 2),
                drop=0.0,
                radius=precise(wheel_radius(spec)),
                half_width=precise(w.width.value / 2),
                mass=precise(w.mass.value),
                damping=wheel_damping(spec),
                friction=(
                    precise(w.friction.value.front),
                    precise(w.friction.value.rear),
                ),
            ),
            springs=parts.Springs(
                range=(-half_travel, half_travel),
                stiffness=(
                    precise(s.stiffness.value.front),
                    precise(s.stiffness.value.rear),
                ),
                damping=(precise(s.damping.value.front), precise(s.damping.value.rear)),
                springref=(precise(refs[0]), precise(refs[1])),
            ),
            steering=steering(spec),
            servo=servo(spec),
        ),
        drive=drive(spec),
        antenna_center=precise3(
            body(spec, (sh.antenna_x.value, sh.antenna_y.value, (top + bottom) / 2))
        ),
        antenna_radius=precise(sh.antenna_diameter.value / 2),
        antenna_half_length=precise((top - bottom) / 2),
    )


def body(spec: RacecarNeoV2, p: Vec3) -> Vec3:
    """A position in base_link (m) in the car body's frame."""
    x, y, z = p
    return (
        x - spec.chassis.wheelbase.value / 2,
        y,
        z - spec.wheel.axle_height.value,
    )


def chassis_mass(spec: RacecarNeoV2) -> float:
    return parts.chassis_mass(spec.chassis.mass.value, spec.wheel.mass.value)


def chassis_com(spec: RacecarNeoV2) -> Vec3:
    """The chassis body's center of mass: the car's, less the wheels and the
    steering input's body, which sit on the axle line."""
    x, y, z = (float(v) for v in _chassis_com(spec))
    return (x, y, z)


def _chassis_com(spec: RacecarNeoV2) -> np.ndarray:
    m, mw = spec.chassis.mass.value, spec.wheel.mass.value
    moment = m * car_com(spec) - mw * sum(_wheel_centers(spec))
    moment -= INPUT_BODY_MASS * _input_center(spec)
    return moment / chassis_mass(spec)


def car_com(spec: RacecarNeoV2) -> np.ndarray:
    """The whole car's center of mass in the body frame: front_weight_share
    of the wheelbase ahead of the rear axle, centered, at com_height."""
    c = spec.chassis
    x = c.front_weight_share.value * c.wheelbase.value
    return np.array(body(spec, (x, 0.0, c.com_height.value)))


def _wheel_centers(spec: RacecarNeoV2) -> list[np.ndarray]:
    x, y = spec.chassis.wheelbase.value / 2, spec.chassis.track.value / 2
    return [np.array([sx * x, sy * y, 0.0]) for sx in (1, -1) for sy in (1, -1)]


def _input_center(spec: RacecarNeoV2) -> np.ndarray:
    return np.array([spec.chassis.wheelbase.value / 2, 0.0, 0.0])


def chassis_inertia(spec: RacecarNeoV2) -> Vec3:
    """The chassis body's principal inertia (kg·m²) about its own center of
    mass: the whole car's, less the wheels' and the steering input's body's
    about the car's center of mass, moved to the chassis' (parallel axes)."""
    com, mw = car_com(spec), spec.wheel.mass.value
    inertia = np.diag(spec.chassis.inertia.value).astype(float)
    for center in _wheel_centers(spec):
        inertia -= np.diag(wheel_inertia(spec)) + _shift(mw, center - com)
    inertia -= _shift(INPUT_BODY_MASS, _input_center(spec) - com)
    inertia -= _shift(chassis_mass(spec), _chassis_com(spec) - com)
    return (float(inertia[0, 0]), float(inertia[1, 1]), float(inertia[2, 2]))


def _shift(mass: float, d: np.ndarray) -> np.ndarray:
    """A point mass's inertia (kg·m²) about a point d from it."""
    return mass * (float(d @ d) * np.eye(3) - np.outer(d, d))


def wheel_inertia(spec: RacecarNeoV2) -> Vec3:
    """A wheel's principal inertia (kg·m²) about its center, as a solid
    cylinder: about X, its spin axis Y, and Z."""
    m, r, w = spec.wheel.mass.value, wheel_radius(spec), spec.wheel.width.value
    across = m * (3 * r**2 + w**2) / 12
    return (across, m * r**2 / 2, across)


def wheel_radius(spec: RacecarNeoV2) -> float:
    return spec.wheel.diameter.value / 2


def effective_mass(spec: RacecarNeoV2) -> float:
    """The mass that a force at the tires accelerates (kg): the car's and
    its wheels' spin. A solid wheel adds half its mass for each of four."""
    return (
        spec.chassis.mass.value + 4 * wheel_inertia(spec)[1] / wheel_radius(spec) ** 2
    )


def spring_refs(spec: RacecarNeoV2) -> Axles:
    """Each axle's springs' rest position (m): each spring holds half the
    mass on its axle, less the axle's wheels."""
    c, k = spec.chassis, spec.suspension.stiffness.value
    m, share, mw = c.mass.value, c.front_weight_share.value, spec.wheel.mass.value
    front = parts.spring_ref((m * share - 2 * mw) / 2, k.front)
    rear = parts.spring_ref((m * (1 - share) - 2 * mw) / 2, k.rear)
    return (front, rear)


@dataclass(frozen=True)
class DriveParams:
    gain: float
    """The actuators' gain (N per m/s)."""
    gear: float
    """The tire's radius."""
    slope: float
    """The throttle map's slope (m/s)."""
    step: float
    """The throttle map's step (m/s)."""
    ctrl_limit: float
    """The throttle map at throttle 1 (m/s)."""
    brake: float
    """The drivetrain's frictionloss (N·m)."""
    delay: parts.Delay


def drive(spec: RacecarNeoV2) -> DriveParams:
    """The motor that holds the speed that a drive command sets
    (Drive.command), as the car's drive board does."""
    if spec.drive.command.value != "speed":
        raise ValueError(
            "the model's motor holds the speed that a drive command sets, so it"
            f" takes no {spec.drive.command.value} command"
        )
    r = wheel_radius(spec)
    slope, step = throttle_map(spec)
    brake, _ = coast_drag(spec)
    return DriveParams(
        gain=precise(spec.drive.gain.value),
        gear=precise(r),
        slope=precise(slope),
        step=precise(step),
        ctrl_limit=precise(slope + step),
        # The drivetrain's length is the wheels' mean angle: a force f on it
        # is f / r at the tires.
        brake=precise(brake * r),
        delay=parts.delay(spec.drive.latency.value),
    )


def wheel_damping(spec: RacecarNeoV2) -> float:
    """Each wheel's spin damping (N·m·s/rad): the drag per speed at the
    tires, shared by the four wheels."""
    _, drag = coast_drag(spec)
    return precise(drag * wheel_radius(spec) ** 2 / 4)


def throttle_map(spec: RacecarNeoV2) -> tuple[float, float]:
    """The motor's ctrl at a throttle t != 0, sign(t) * (step + slope * |t|),
    as (slope, step): the speed it holds is ctrl less the drags over the
    gain, so ctrl is set above the steady speed by that much."""
    held = throttle_params(spec)
    brake, drag = coast_drag(spec)
    gain = spec.drive.gain.value
    loss = 1 + drag / gain
    return (held.slope * loss, held.floor * loss + brake / gain)


def coast_drag(spec: RacecarNeoV2) -> tuple[float, float]:
    """The forces at the tires that slow the coasting car: its drag brake
    (N) and its drag per speed (N per m/s)."""
    a0, a1 = spec.drive.coast.value
    m = effective_mass(spec)
    return (m * a0, m * a1)


def steer_lock(spec: RacecarNeoV2) -> float:
    """The steering input at a command of 1 (rad), the servo's ctrlrange:
    the mean of the linkage's two slopes, so that the input is about the
    virtual wheel's angle."""
    return precise(_lock(spec))


def _lock(spec: RacecarNeoV2) -> float:
    k = spec.steering.linkage.value
    return (k.slope.left + k.slope.right) / 2


def steering(spec: RacecarNeoV2) -> parts.SteeringInput:
    """The steering input is the command times steer_lock. It stops where
    the virtual wheel reaches the linkage's stops."""
    k, lock = spec.steering.linkage.value, _lock(spec)
    return parts.steering_input(
        spec.chassis.wheelbase.value,
        spec.chassis.track.value,
        stops=(-k.stop.right / k.slope.right * lock, k.stop.left / k.slope.left * lock),
        virtual=lambda x: virtual_wheel(spec, x),
        armature=spec.steering.armature.value,
    )


def virtual_wheel(spec: RacecarNeoV2, steer: float) -> float:
    """The virtual wheel's angle (rad) at a steering input of steer (rad):
    the command, steer over steer_lock, times the linkage's slope on its
    side."""
    k = spec.steering.linkage.value
    return steer / _lock(spec) * (k.slope.left if steer >= 0 else k.slope.right)


def servo(spec: RacecarNeoV2) -> parts.Servo:
    s = spec.steering
    return parts.Servo(
        nominal=precise3(
            (s.servo_supply.value, s.servo_stall_torque.value, s.servo_free_speed.value)
        ),
        kp=precise(s.servo_kp.value),
        kd=precise(s.servo_kd.value),
        voltage_limit=precise(s.servo_supply.value),
        lock=steer_lock(spec),
        delay=parts.delay(s.latency.value),
    )
