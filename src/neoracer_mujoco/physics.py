"""
Change the car's physical parameters, for domain randomization: training a
controller on many slightly different cars, so that it also works on the
real one, whose parameters nobody knows exactly.

A Physics holds one value for each parameter that can change. Physics[float]
holds factors on the car of the XML, and NOMINAL, all 1.0, is that car.
PhysicsRanges says what each factor may be (neoracer_spec.distribution), and
distribution makes of it a Distribution of Physics[float] (sampling.py):

    ranges = replace(NOMINAL_RANGES, wheel_friction=Uniform(0.5, 1.2))
    params = distribution(ranges).sample(Key(seed=0))
    model = copy.deepcopy(scene.model)
    apply_physics(model, scene, params)  # model now has 0.5 to 1.2 x the grip

apply_physics changes only the compiled MjModel, not the MjSpec, so there is
nothing to recompile. It then runs mj_setConst, which updates what MuJoCo
derives from the masses, so the model is the same, bit for bit, as one
compiled with the new values. FIELDS names every MjModel field that it can
change, which the batches use to give each row its own physics.

In a scene of several cars, one Physics changes every car the same way, and
a tuple of them gives each car its own (ScenePhysics):

    each = sampling.product([distribution(ranges)] * len(scene.cars))
    apply_physics(model, scene, each.sample(key))

batch.py takes one ScenePhysics per row, and holds it as each row's values of
FIELDS. A batch on the CPU whose rows are on several scenes keeps one MjModel
for each different scene and ScenePhysics, so build such scenes with
visuals=False: the model is 1.6 MB instead of 35 MB.
"""

import copy
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, fields

import mujoco
import numpy as np
import numpy.typing as npt

from neoracer_spec.distribution import Bounded, Fixed, Uniform

from . import sampling, sensors
from .sampling import Distribution
from .scene import Car, Scene


@dataclass(frozen=True)
class Physics[T: float | Fixed | Uniform]:
    """One value for each parameter of a car that can change: a factor on the
    compiled car's (T is float), or the distribution of that factor."""

    wheel_friction: T
    """The factor on the sliding friction of each wheel geom, and so of each
    wheel's contacts (the wheels have contact priority). Below 1 the wheels slip
    more."""
    chassis_mass: T
    """The factor on the mass and the inertia of the car body."""
    motor_torque: T
    """The factor on the motor's torque, at every speed, or on the gain of a speed
    controller."""
    steer_stiffness: T
    """The factor on the gain kp of the steering servo's loop."""
    lidar_rate: T
    """The factor on the LiDAR's scan rate: each beam samples its range, and shows
    the sample, in 1 / lidar_rate times the time (mjcf.beam_timing)."""

    def __post_init__(self) -> None:
        for f in fields(self):
            value = getattr(self, f.name)
            low = value.low if isinstance(value, Fixed | Uniform) else value
            if not (math.isfinite(low) and low > 0.0):
                raise ValueError(f"{f.name} must be finite and > 0, not {value}")

    def map[U: float | Fixed | Uniform](self, f: Callable[[T], U]) -> Physics[U]:
        """f of each value, called in the order of the fields."""
        return Physics(
            wheel_friction=f(self.wheel_friction),
            chassis_mass=f(self.chassis_mass),
            motor_torque=f(self.motor_torque),
            steer_stiffness=f(self.steer_stiffness),
            lidar_rate=f(self.lidar_rate),
        )


NOMINAL = Physics(
    wheel_friction=1.0,
    chassis_mass=1.0,
    motor_torque=1.0,
    steer_stiffness=1.0,
    lidar_rate=1.0,
)
"""The car of the XML. A car with other factors is a variant of it:
replace(NOMINAL, wheel_friction=0.5)."""

type PhysicsRanges = Physics[Bounded]
"""The distribution of each factor of a car."""

NOMINAL_RANGES: PhysicsRanges = NOMINAL.map(Fixed)
"""The ranges that change nothing: every draw is NOMINAL."""


def distribution[D: Fixed | Uniform](
    ranges: Physics[D],
) -> Distribution[Physics[float]]:
    """The distribution of a Physics whose factors are drawn from ranges,
    each independent of the others (sampling.product)."""
    factors = [sampling.distribution(getattr(ranges, f.name)) for f in fields(ranges)]
    return sampling.product(factors).map(lambda values: Physics(*values))


type ScenePhysics = Physics[float] | tuple[Physics[float], ...]
"""The physics of a scene's cars: one Physics for every car, or one for each
car, in the order of Scene.cars."""


def apply_physics(model: mujoco.MjModel, scene: Scene, physics: ScenePhysics) -> None:
    """Write into model, a copy of scene.model, the parameters of each car of
    scene.model times the factors of its physics, then run mj_setConst.
    Raise ValueError if physics is a tuple without one Physics for each
    car."""
    if isinstance(physics, Physics):
        physics = (physics,) * len(scene.cars)
    if len(physics) != len(scene.cars):
        raise ValueError(f"{len(physics)} physics for {len(scene.cars)} cars")
    for car, p in zip(scene.cars, physics, strict=True):
        _apply_car(model, scene.model, car, p)
    mujoco.mj_setConst(model, mujoco.MjData(model))


def _apply_car(
    model: mujoco.MjModel, nominal: mujoco.MjModel, car: Car, physics: Physics[float]
) -> None:
    """Write into model the parameters of car in nominal times the factors of
    physics."""
    for wheel in car.wheels:
        friction = nominal.bind_scalar(wheel).friction[0]
        model.bind_scalar(wheel).friction[0] = friction * physics.wheel_friction
    body, body0 = model.bind_scalar(car.body), nominal.bind_scalar(car.body)
    body.mass = body0.mass * physics.chassis_mass
    body.inertia = body0.inertia * physics.chassis_mass
    # A DC motor's torque, the NeoRacer's, is K (V - K w) / R, with
    # gainprm[0] = R and gainprm[1] = K. Dividing R scales the torque at
    # every speed and keeps the free speed V / K. A speed controller's force,
    # the RACECAR Neo V2's, is its gains times ctrl and the speed.
    for actuator in car.throttled:
        a, a0 = model.bind_scalar(actuator), nominal.bind_scalar(actuator)
        if a0.gaintype[0] == mujoco.mjtGain.mjGAIN_DCMOTOR:
            a.gainprm[0] = a0.gainprm[0] / physics.motor_torque
        else:
            a.gainprm[:3] = a0.gainprm[:3] * physics.motor_torque
    # The servo's position loop applies kp (ctrl - q) volts, with
    # gainprm[4] = kp, so near its target its stiffness is proportional to kp.
    servo, servo0 = model.bind_scalar(car.steer), nominal.bind_scalar(car.steer)
    servo.gainprm[4] = servo0.gainprm[4] * physics.steer_stiffness
    # A beam's interval is its period and phase. MjModel's sensor views have
    # no interval or delay, so these two go by the sensor's id.
    for name in sensors.LIDAR_BEAM_ORDER:
        i = nominal.bind_scalar(getattr(car.sensors, name)).id
        model.sensor_interval[i] = nominal.sensor_interval[i] / physics.lidar_rate
        model.sensor_delay[i] = nominal.sensor_delay[i] / physics.lidar_rate


FIELDS = (
    "geom_friction",
    "body_mass",
    "body_inertia",
    "actuator_gainprm",
    "sensor_interval",
    "sensor_delay",
    "body_subtreemass",
    "body_invweight0",
    "dof_invweight0",
    "dof_M0",
    "tendon_invweight0",
    "actuator_acc0",
)
"""The MjModel fields that apply_physics writes, and those that mj_setConst
derives from them."""


def field(model: mujoco.MjModel, name: str) -> npt.NDArray[np.float64]:
    """The value of the field of model that name in FIELDS names."""
    return np.asarray(getattr(model, name))


def field_rows(
    scene: Scene, physics: Sequence[ScenePhysics]
) -> dict[str, npt.NDArray[np.float64]]:
    """For each name in FIELDS, the value of that field in a model with
    physics[i] applied, stacked over i: shape (len(physics), *field shape)."""
    scratch = copy.deepcopy(scene.model)
    distinct: dict[ScenePhysics, dict[str, npt.NDArray[np.float64]]] = {}
    for p in physics:
        if p not in distinct:
            apply_physics(scratch, scene, p)
            distinct[p] = {f: np.array(field(scratch, f)) for f in FIELDS}
    return {f: np.stack([distinct[p][f] for p in physics]) for f in FIELDS}
