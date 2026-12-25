"""
From a car's specification (spec.Spec) to what the simulators run
(DerivedParams): the MuJoCo model's numbers (ModelParams) and the settings
beside the model, the LiDAR's scan, the encoder's filter and the firmware's
speed loop. Pure functions of the values, without their provenance; no
MuJoCo.

Numbers that the model holds are kept to its precision, 6 significant
digits (parts.precise), so the code and the XML hold the same floats.

Frame: +X forward, +Y left, +Z up. Quantities are in SI units unless a name
says otherwise.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from . import ackermann, parts
from .parts import Nominal, precise, precise3
from .spec import (
    DcMotorRating,
    ServoRating,
    Spec,
    SteeringServo,
    Vec3,
)


@dataclass(frozen=True)
class DerivedParams:
    """Everything the simulators need, derived from a Spec."""

    model: ModelParams
    lidar: LidarParams
    encoder: EncoderParams
    speed_loop: SpeedLoopParams


def derive(spec: Spec) -> DerivedParams:
    return DerivedParams(
        model=model(spec),
        lidar=lidar_params(spec),
        encoder=encoder_params(spec),
        speed_loop=speed_loop_params(spec),
    )


@dataclass(frozen=True)
class LidarParams:
    """The LiDAR's scan: lidar_params(car) for a NeoRacer,
    derive_v2.lidar_params(car) for a RACECAR Neo V2."""

    slots: int
    """The slots in a turn."""
    scan_rate: float
    """Turns a second."""
    max_range: float
    """Its range on a bright target."""
    field: float
    """The bearings it sees, centered on the front."""
    latency: float
    """How long a complete turn takes to reach the program after the turn
    ends."""

    def __post_init__(self) -> None:
        if self.slots < 1:
            raise ValueError(f"slots must be >= 1, not {self.slots}")
        if not self.scan_rate > 0.0:
            raise ValueError(f"scan_rate must be > 0 Hz, not {self.scan_rate}")
        if not self.max_range > 0.0:
            raise ValueError(f"max_range must be > 0 m, not {self.max_range}")
        if not 0.0 < self.field <= 2 * math.pi:
            raise ValueError(f"field must be in (0, 2 pi] rad, not {self.field}")
        if not self.latency >= 0.0:
            raise ValueError(f"latency must be >= 0 s, not {self.latency}")


def lidar_params(spec: Spec) -> LidarParams:
    """The scan of the LiDAR: a slot every sample, out to its range on a bright
    target."""
    lidar = spec.lidar
    return LidarParams(
        slots=round(360 / lidar.resolution_degrees.value),
        scan_rate=lidar.scan_rate.value,
        max_range=lidar.range_bright.value,
        field=math.radians(lidar.field_degrees.value),
        latency=lidar.latency.value,
    )


@dataclass(frozen=True)
class EncoderParams:
    """How the firmware measures the speed from the motor encoder."""

    window: float
    """The firmware's control period."""
    radius: float
    """The tire's radius, which it measures the speed at."""
    alpha: float
    """The weight of the new window in the filter."""

    def __post_init__(self) -> None:
        if not self.window > 0.0:
            raise ValueError(f"window must be > 0 s, not {self.window}")
        if not self.radius > 0.0:
            raise ValueError(f"radius must be > 0 m, not {self.radius}")
        if not 0.0 < self.alpha <= 1.0:
            raise ValueError(f"alpha must be in (0, 1], not {self.alpha}")


def encoder_params(spec: Spec) -> EncoderParams:
    """The firmware's encoder, which measures the speed at the car's tire."""
    return EncoderParams(
        window=spec.encoder.report_period.value,
        radius=spec.wheel.radius.value,
        alpha=spec.encoder.filter_weight.value,
    )


@dataclass(frozen=True)
class SpeedLoopParams:
    """The firmware's speed loop: every period it measures the speed as the
    encoder does, with a filter of its own, and sets the ESC's pulse from a
    feed-forward on the commanded speed and a PID on the error. A pulse is in
    microseconds past neutral."""

    measure: EncoderParams
    """How it measures the speed: its window is the loop's period."""
    kp: float
    """Microseconds of pulse per m/s of error."""
    ki: float
    """Microseconds of pulse per meter of the error's integral."""
    kd: float
    """Microseconds of pulse per m/s² of the error's change."""
    integral_limit: float
    """The bound on the error's integral (m)."""
    error_deadband: float
    """The error under which the loop reads none (m/s)."""
    stop_speed: float
    """The commanded speed under which the loop sends neutral and starts over."""
    feed_forward: float
    """Microseconds of pulse per m/s commanded."""
    deadband: float
    """The feed-forward's pulse at a commanded speed of 0 (us)."""
    feed_forward_limit: float
    """The most pulse that the feed-forward sends (us)."""
    pulse_limit: float
    """The most pulse that the loop sends either way (us)."""
    esc_dead_zone: float
    """The pulse under which the ESC gives the motor no voltage (us)."""
    full_throttle_pulse: float
    """The pulse at which the ESC gives the motor the battery's whole voltage
    (us)."""
    max_speed: float
    """The speed that a program's full speed commands."""

    def __post_init__(self) -> None:
        for name in SPEED_LOOP_POSITIVE:
            if not getattr(self, name) > 0.0:
                raise ValueError(f"{name} must be > 0, not {getattr(self, name)}")
        for name in SPEED_LOOP_NONNEGATIVE:
            if not getattr(self, name) >= 0.0:
                raise ValueError(f"{name} must be >= 0, not {getattr(self, name)}")
        if not 0.0 <= self.deadband <= self.feed_forward_limit:
            raise ValueError(
                f"deadband must be in [0, feed_forward_limit], not {self.deadband}"
            )
        if not 0.0 <= self.esc_dead_zone < self.full_throttle_pulse:
            raise ValueError(
                "esc_dead_zone must be in [0, full_throttle_pulse), not"
                f" {self.esc_dead_zone}"
            )


SPEED_LOOP_POSITIVE = ("stop_speed", "pulse_limit", "full_throttle_pulse", "max_speed")
"""The fields of SpeedLoopParams that must be positive."""
SPEED_LOOP_NONNEGATIVE = (
    "kp",
    "ki",
    "kd",
    "integral_limit",
    "error_deadband",
    "feed_forward",
)
"""The fields of SpeedLoopParams that must not be negative: a gain or a bound
of 0 turns its part of the loop off."""


def speed_loop_params(spec: Spec) -> SpeedLoopParams:
    """The firmware's speed loop, which holds the speed that a drive command
    sets (Command.drive). The firmware measures the speed for it in the task
    that reports the encoder's speed, so the loop's period must be the
    encoder's report period."""
    if spec.command.drive.value != "speed":
        raise ValueError(
            "the model holds the speed that a drive command sets with the"
            f" firmware's speed loop, so it takes no {spec.command.drive.value}"
            " command"
        )
    s = spec.speed_controller
    if s.period.value != spec.encoder.report_period.value:
        raise ValueError(
            f"the speed loop's period, {s.period.value} s, is not the encoder's"
            f" report period, {spec.encoder.report_period.value} s"
        )
    return SpeedLoopParams(
        measure=EncoderParams(
            window=s.period.value,
            radius=spec.wheel.radius.value,
            alpha=s.speed_filter_weight.value,
        ),
        kp=s.kp.value,
        ki=s.ki.value,
        kd=s.kd.value,
        integral_limit=s.integral_limit.value,
        error_deadband=s.error_deadband.value,
        stop_speed=s.stop_speed.value,
        feed_forward=s.feed_forward.value,
        deadband=s.deadband.value,
        feed_forward_limit=s.feed_forward_limit.value,
        pulse_limit=s.pulse_limit.value,
        esc_dead_zone=spec.esc.dead_zone.value,
        full_throttle_pulse=spec.esc.full_throttle_pulse.value,
        max_speed=s.max_speed.value,
    )


@dataclass(frozen=True)
class ModelParams:
    """The NeoRacer's model: the parts that both cars' models have, and its
    own."""

    common: parts.Model
    drive: DcMotorParams
    wheel_mesh_scale: float
    """The scale of the cosmetic wheel meshes, to the tire."""


@dataclass(frozen=True)
class DcMotorParams:
    nominal: Nominal
    """The motor's nominal at the shaft."""
    gear: float
    """Shaft turns per turn of what it drives."""
    ctrl_limit: float
    """The voltage that |ctrl| reaches at most."""


def model(spec: Spec) -> ModelParams:
    if spec.esc.neutral.value != "brake":
        # MuJoCo's DC motor at 0 V shorts its windings, so the model cannot
        # coast.
        raise ValueError(
            f"the model's drive brakes at neutral, not {spec.esc.neutral.value!r}"
        )
    c, w, s = spec.chassis, spec.wheel, spec.suspension
    outline = c.outline.value
    fit = spec.steering.fit_range.value
    friction = precise(w.friction.value)
    k, d, ref = precise(s.stiffness.value), precise(s.damping.value), spring_ref(spec)
    return ModelParams(
        common=parts.Model(
            spawn_height=parts.spawn_height(w.radius.value, axle_drop(spec)),
            inertial=parts.Inertial(
                mass=precise(chassis_mass(spec)),
                pos=(0.0, 0.0, precise(c.com_height.value)),
                diaginertia=precise3(chassis_inertia(spec)),
            ),
            shapes=(
                parts.CollisionMesh(
                    "chassis",
                    tuple(
                        precise3((x, y, z))
                        for z in (outline.bottom, outline.top)
                        for x, y in outline.corners
                    ),
                ),
            ),
            imu_position=precise3(spec.imu.position.value),
            lidar=parts.LidarBeams(
                position=precise3(spec.lidar.position.value),
                yaw=0.0,
                scan_rate=precise(spec.lidar.scan_rate.value),
                field=precise(lidar_params(spec).field),
                latency=precise(spec.lidar.latency.value),
            ),
            wheels=parts.Wheels(
                half_wheelbase=precise(c.wheelbase.value / 2),
                half_track=precise(c.track.value / 2),
                drop=precise(axle_drop(spec)),
                radius=precise(w.radius.value),
                half_width=precise(w.width.value / 2),
                mass=precise(w.mass.value),
                damping=precise(w.drive_damping.value),
                friction=(friction, friction),
            ),
            springs=parts.Springs(
                range=(-precise(s.droop.value), precise(s.jounce.value)),
                stiffness=(k, k),
                damping=(d, d),
                springref=(precise(ref), precise(ref)),
            ),
            # The steering input is the virtual wheel's angle.
            steering=parts.steering_input(
                c.wheelbase.value,
                c.track.value,
                stops=(-fit, fit),
                virtual=lambda x: x,
                armature=spec.steering.armature.value,
            ),
            servo=parts.Servo(
                nominal=precise3(servo_nominal(spec)),
                kp=precise(spec.servo.kp.value),
                kd=precise(spec.servo.kd.value),
                voltage_limit=precise(spec.servo.supply.value),
                lock=steer_lock(spec),
                delay=parts.delay(spec.servo.latency.value),
            ),
        ),
        drive=DcMotorParams(
            nominal=precise3(nominal(spec.motor.rating.value)),
            gear=precise(spec.motor.gear_ratio.value),
            ctrl_limit=precise(spec.battery.voltage.value),
        ),
        wheel_mesh_scale=precise(w.radius.value / spec.visuals.mesh_wheel_radius.value),
    )


def nominal(rating: DcMotorRating) -> Nominal:
    return (rating.voltage, rating.stall_torque, rad_s(rating.free_speed_rpm))


def rad_s(rpm: float) -> float:
    return rpm * 2.0 * math.pi / 60.0


KGF_CM = 9.80665 / 100
"""A kgf·cm in N·m, at standard gravity, as servos are rated."""


def servo_nominal(spec: Spec) -> Nominal:
    """The servo at the steering input, through the linkage: its supply, its
    stall torque and its free speed."""
    rating, ratio = servo_rating(spec.servo), linkage_ratio(spec)
    free = math.radians(60.0) / rating.seconds_per_60_degrees  # rad/s at the horn
    return (rating.voltage, rating.stall_torque_kgf_cm * KGF_CM * ratio, free / ratio)


def servo_rating(servo: SteeringServo) -> ServoRating:
    """The servo's rating at its supply, interpolated between its datasheet's
    two lines."""
    lo, hi, supply = servo.low.value, servo.high.value, servo.supply.value
    w = (supply - lo.voltage) / (hi.voltage - lo.voltage)

    def lerp(a: float, b: float) -> float:
        return a + w * (b - a)

    return ServoRating(
        supply,
        lerp(lo.stall_torque_kgf_cm, hi.stall_torque_kgf_cm),
        lerp(lo.seconds_per_60_degrees, hi.seconds_per_60_degrees),
    )


def linkage_ratio(spec: Spec) -> float:
    """How far the servo's horn turns per radian of steering input: at full
    lock it is at driver_lock of its half range."""
    lock = spec.steering.driver_lock.value * spec.servo.horn_half_range_degrees.value
    return math.radians(lock) / steer_lock(spec)


def steer_lock(spec: Spec) -> float:
    """Full lock (rad of steering input), where the inner front wheel reaches
    its lock, to the model's precision."""
    c = spec.chassis
    inner = math.radians(spec.steering.inner_lock_degrees.value)
    return precise(ackermann.steer_for_inner(c.wheelbase.value, c.track.value, inner))


def chassis_mass(spec: Spec) -> float:
    return parts.chassis_mass(spec.chassis.mass.value, spec.wheel.mass.value)


def sprung_mass(spec: Spec) -> float:
    """The mass on the springs (kg): the car less its four wheels."""
    return spec.chassis.mass.value - 4 * spec.wheel.mass.value


def chassis_inertia(spec: Spec) -> Vec3:
    """The chassis' principal inertia (kg·m^2): its reference's, scaled to its
    mass."""
    ref = spec.chassis.inertia.value
    k = chassis_mass(spec) / ref.mass
    return (ref.inertia[0] * k, ref.inertia[1] * k, ref.inertia[2] * k)


def axle_drop(spec: Spec) -> float:
    """How far the wheels' axles sit below the chassis' origin (m) with the
    car at rest: what lifts the outline's bottom and its top, with the tires
    on the floor, to the chassis' resting heights. The two readings ask for
    different lifts by the tape's error and the car's pitch; this is their
    mean. The outline, the center of mass and the sensors are in the
    chassis' frame, so they all ride this much higher."""
    c = spec.chassis
    heights, outline = c.resting_heights.value, c.outline.value
    floor = -spec.wheel.radius.value
    lifts = (
        heights.tub_underside - (outline.bottom - floor),
        heights.lidar_top - (outline.top - floor),
    )
    return precise(sum(lifts) / len(lifts))


def spring_ref(spec: Spec) -> float:
    """The springs' rest position (m): each holds a quarter of the sprung
    mass."""
    return parts.spring_ref(sprung_mass(spec) / 4, spec.suspension.stiffness.value)
