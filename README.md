# NeoRacer MuJoCo Simulator

A MuJoCo simulation of the NeoRacer, a 1/12-scale autonomous racing car. You can drive one car in your own loop, step hundreds at once to train a policy, or run the same car in a browser with the JavaScript package in `js/`.

The car is described once, in `neoracer_spec`. The MuJoCo model, the sensor settings and the JavaScript package's numbers are all computed from that description.

The Gymnasium environment and the reinforcement learning are in [neoracer-rl](https://github.com/Neobotics-Foundation-Inc/neoracer-rl).

## The spec

`NEORACER`, in `src/neoracer_spec/neoracer.py`, describes the car part by part: the chassis, the wheels, the motor, the servo, what the car's computer commands, the firmware's speed loop and each sensor. Every number in it is a `Sourced[T]`. That holds the value, how we know it (`Measured`, `Calibrated`, `Documented`, `Assumed`, `Estimated` or `Chosen`), and what other sources say when they disagree:

```python
from neoracer_spec.neoracer import NEORACER

wheelbase = NEORACER.chassis.wheelbase
wheelbase.value  # in m
wheelbase.status  # Measured(source=Source(name='CAD', ...))
wheelbase.conflicts  # what the docs and the ROS driver say instead
```

To list what is still a guess:

```python
from neoracer_spec.provenance import Estimated, walk

[path for path, value in walk(NEORACER) if isinstance(value.status, Estimated)]
# ['chassis.com_height', 'chassis.inertia', 'wheel.mass', 'wheel.friction', ...]
```

The simulators don't read the spec directly. `derive(spec)` computes what they need:
- the model's masses, inertias, springs and motor;
- the LiDAR's scan rate and resolution;
- the encoder's filter;
- full lock.

The cars' XML files in `assets/` are templates. They hold each car's structure and the numbers that its spec does not give, and `assets` adds the spec's numbers when it loads the car, so an edit to the spec reaches the model with no other step. Load a car with `assets.load`, `assets.compose` or `assets.from_file`: a template alone does not compile. To open the cars in another MuJoCo tool, write them complete into a folder:

```sh
python -m neoracer_mujoco.write_car cars
```

The JS package's TypeScript is written from the spec when the package is built (`js/README.md`).

## The RACECAR Neo V2

A second car, the RACECAR Neo V2, has a spec in `src/neoracer_spec/racecar_neo_v2.py` and a model in `assets/racecar_neo_v2.xml`. Its values come from its measurement worksheet, from the calibration runs of a reference car, and from RacecarSim, the RACECAR Neo simulator in Unity, whose model of the car gives its shape and its meshes. These sources measure what the car does, such as its turning radius and its speed at each command, rather than its motor's and servo's ratings. So the V2's parts have their own types, and `derive_v2` turns them into the model's numbers. Values fitted against a reference are `Calibrated`: the LiDAR's mounting angle, and the model's own fits to the reference car's runs, such as the gain of its speed controller. `validation/test_racecar_neo_v2.py` drives those runs on the model and holds it to them.

`fit.py` goes from a recorded run to a value of the spec. `assets/runs/racecar_neo_v2/` holds the commands, the odometry and the IMU of twelve of the reference car's runs: ten straight runs and two full-lock circles. Each fit drives the runs' commands on the model and finds, with MuJoCo's least-squares optimizer (`mujoco.minimize`), the values at which the model does what the car did: `fit.racecar_neo_v2_drive` finds the speed controller's gain and the drive's latency at which the model's speed rises when the car's does in the straight runs, and `fit.racecar_neo_v2_steering_latency` the steering latency at which its yaw rate follows the car's gyro into the circles. The spec names the fit as each value's source, and `validation/test_fit.py` holds the spec to the fits, so a change to the model that moves a fit fails until the spec has the new value. `python -m neoracer_mujoco.fit` prints the fits next to the spec.

The V2's firmware holds a speed, so its throttle is a speed command. At 0 the car coasts to a stop on its drag brake; any other throttle holds at least the floor of the line fitted through the speeds that the spec measured (`derive_v2.steady_speed_line`), and 1 holds about the fastest of them. The steer is in radians, as on the NeoRacer, and the car reaches its steering stops at about half of full lock to the right:

```python
import os

from neoracer_mujoco import assets, lidar, sim
from neoracer_mujoco.command import ControlCommand
from neoracer_spec import derive_v2
from neoracer_spec.racecar_neo_v2 import RACECAR_NEO_V2

scene = assets.load(os.path.join(assets.ASSET_DIR, "racecar_neo_v2.xml"))
params = derive_v2.derive(RACECAR_NEO_V2)  # its LiDAR's slots are its samples a turn
data = sim.settle(scene.model)
# Half throttle holds about the speed that the spec measured there.
sim.apply_command(scene.car, data, ControlCommand(throttle=0.5, steer=0.0))
scan = lidar.start(params.lidar, scene.model, data, scene.car).scan
```

A `racecar_core` program runs on the V2 with its own LiDAR and encoder: `python examples/run_racecar_core.py my_controller.py --car racecar_neo_v2`. Its drive board reports the speed from the time between its motor's hall sensor edges (`hall_encoder.py`), and, as in RacecarSim, its `racecar_core` starts with a max speed below 1 (`Drive.start_max_speed`), the share of a full command that speed 1 sends.

## A scene

MuJoCo compiles an `MjSpec`, the editable model, into an `MjModel`, the arrays it simulates. A `Scene` keeps both, along with the parts of its cars:

```python
@dataclass(frozen=True)
class Scene:
    spec: mujoco.MjSpec
    """What was compiled."""
    model: mujoco.MjModel
    """The compiled model."""
    cars: tuple[Car, *tuple[Car, ...]]
    """Each car's parts, as elements of spec."""
    car_contacts: Mapping[tuple[int, int], mujoco.MjsSensor]
    """How many contacts each two cars have."""

    @property
    def car(self) -> Car:
        """The first car: the scene's car when it has one."""
```

`Car` holds the car's body, free joint, actuators, wheel geoms, LiDAR site and sensors, each as an element of `spec`. To read or write one, bind it to the model or to an `MjData` instead of looking up an index:

```python
data.bind_scalar(scene.car.steer).ctrl = 0.2  # rad, + = left
```

`load()` compiles the car on its own, on a floor. To drive it for a second and read its sensors:

```python
import mujoco

from neoracer_mujoco import load, read, sim
from neoracer_mujoco.command import ControlCommand

scene = load()
data = sim.settle(scene.model)  # the car at rest on the floor
sim.apply_command(scene.car, data, ControlCommand(throttle=0.5, steer=0.2))
for _ in range(round(1 / scene.model.opt.timestep)):  # 1 s
    mujoco.mj_step(scene.model, data)
read(scene.car.sensors, data)  # IMU, steering angles, wheel speeds, ...
```

The throttle runs from -1 to 1, as a fraction of the battery's voltage. The steer is the steering angle in radians, positive to the left, up to full lock, `derive.steer_lock(NEORACER)`. A program on the car asks for a speed instead, and the firmware's speed loop sets the throttle (`speed_loop.py`, below).

## The car on a track

A track is an `MjSpec` with all its walls in a body named `walls`, and it may mark where the car starts with a site named `start` (`assets.START_SITE`). `assets.compose` attaches the car there, facing the site's +X, or at the origin facing +X if the track has no start, and compiles both into a `Scene`:

```python
import os

from neoracer_mujoco import assets

track = mujoco.MjSpec.from_file(os.path.join(assets.TRACK_DIR, "loop_corridor.xml"))
scene = assets.compose(track)
```

The scene has the same kind of `Car`, so the loop above drives the car on the track without changes. `apply_command` only needs `scene.car`, and `read` only `scene.car.sensors`. In the scene, the names of the car's elements start with `assets.CAR_PREFIX`: its motor is `car/motor`, and `scene.car` holds the elements themselves.

Besides the four tracks in `assets/tracks/`, `track_generation` makes new ones from a seed. A closed random walk shapes them, so they have S-bends and hairpins. Difficulty runs from 0, wide and gentle, to 3, narrow and tight. `generate_track` works on geometry alone. It returns a `Track`, the centerline and the width along it, or `NoValidTrack` if no candidate passed its checks. `to_spec` turns a `Track` into an `MjSpec`:

```python
from neoracer_mujoco.track_generation import (
    NoValidTrack,
    Track,
    generate_track,
    settings_for_difficulty,
    to_spec,
)

match generate_track(7, settings_for_difficulty(1)):
    case Track() as track:
        scene = assets.compose(to_spec(track))
    case NoValidTrack():
        ...  # another seed, or looser settings
```

## The car and the track together

Every scene gets three sensors that only a simulator has: the car's position, its up axis, and how many contacts it has with the walls. With the `Track`, the position tells you how far around the lap the car is:

```python
from neoracer_mujoco.collision import car_touches_wall
from neoracer_mujoco.track_generation import lap_distance

data = sim.settle(scene.model)
...  # drive, as in the loop above
xy = data.bind_scalar(scene.car.truth.pos).data[:2]
lap_distance(track, xy)  # m along the centerline from the start
car_touches_wall(data, scene.car)  # True while the car touches a wall
```

The real LiDAR's head turns at its scan rate and measures its slots one after another, so the scan of a moving car is skewed. `lidar.sweep` models this. At each physics step it casts the slots that the head passed during that step, from the car's pose at that step, and returns the new `LidarState`.

`mj_step` leaves the poses at the start of its step, so the loop splits each step. `mj_step1` updates the poses, the sweep reads them, and `mj_step2` integrates:

```python
from neoracer_mujoco import lidar
from neoracer_spec.derive import derive

params = derive(NEORACER).lidar  # the NeoRacer's LakiBeam L1
dt = scene.model.opt.timestep  # s
data = sim.settle(scene.model)
mujoco.mj_step1(scene.model, data)
state = lidar.start(params, scene.model, data, scene.car)
for _ in range(round(1 / dt)):  # 1 s
    mujoco.mj_step2(scene.model, data)
    mujoco.mj_step1(scene.model, data)
    state = lidar.sweep(params, scene.model, data, scene.car, state, dt)
state.scan  # the last full turn whose latency has passed: a distance (m) a slot, clockwise from the front
```

The model's eight rangefinders, `lidar_000` to `lidar_315`, have the same timing in MuJoCo's own sensors, so `mj_step`, `mujoco.batch` and the Warp batch see it with no loop of their own. Each beam samples the range once a turn, when the head passes it (its `interval`), and shows the sample the scan's latency after the turn ends (its `delay`), as the scan that reaches the car's program does. So a beam reads a range up to two turns and the latency old. `mjcf.beam_timing` derives both settings from the spec's scan rate, and the latency (`Lidar.latency`, 0.05 s on the NeoRacer) is fitted to a drive at a wall. A beam that the car blocks reads -1, no return, as the real scan does: the NeoRacer's LiDAR sees only its field (`Lidar.field_degrees`), so its beam straight back never returns. The LiDAR site's user number holds the field, and `contract.lidar_field` reads it. `sensors.read` gives the blocked beams -1, but the rangefinders themselves still measure, so code that reads `sensordata` arrays, as a batch does, sets the beams in `scene.car.sensors.blocked` to -1 itself.

`encoder.py` models the speed that the firmware reports from the motor encoder in the same way. `speed_loop.py` models how the firmware holds the speed that a program asks for: every 20 ms it measures the speed as the encoder does, with a filter of its own, and sets the ESC's pulse from a feed-forward on the commanded speed and a PID on the error, with the firmware's gains, limits and rounding (`spec.SpeedController`). The throttle is that pulse's share of the ESC's full pulse.

The spec records what the car's computer commands (`spec.Command`). On the NeoRacer it is a speed in both of the firmware's control modes: over serial from the car's computer, and from the radio in RC mode. Nothing sends the ESC a throttle, so `derive` refuses a NeoRacer spec whose computer commands one. The V2's drive board holds a speed too (`racecar_neo_v2.Drive.command`).

`racecar.py` runs the speed loop, the encoder and the LiDAR around each physics step, as the car's firmware runs them whatever its program does: `racecar.start` readies a car at rest, `racecar.ask` gives it the speed and the steering angle that a program asks for (a `SpeedAngle`, which the LiDAR controllers return), and `racecar.step` runs a physics step with the car's command and counts it on each part. `racecar_core_adapter.py` puts them behind the `racecar_core` API that programs for the real car use. On the NeoRacer, `rc.drive.set_speed_angle(speed, angle)` asks for `speed` times the max speed, 6 m/s at full speed, and the loop holds it. Those programs run in the simulator unchanged:

```sh
python examples/run_racecar_core.py my_controller.py
```

## A variant of the NeoRacer

A variant of the NeoRacer is a different `Spec`. The model is derived from the spec, so everything that depends on a change follows it. For example, a heavier chassis also gets more inertia, and a spring preload that carries the extra weight:

```python
from dataclasses import replace

from neoracer_spec.provenance import estimated

heavy = replace(
    NEORACER,
    chassis=replace(NEORACER.chassis, mass=estimated(3.5, "with a camera mount")),
)
scene = assets.compose(to_spec(track), heavy)
```

It is still a `Scene` with a `Car`, so all the code above works on it, and `racecar.params(heavy)` gives its firmware's parameters. The RACECAR Neo V2 is a car in the same way: `assets.compose(to_spec(track), RACECAR_NEO_V2)`. `export.write(heavy, folder)` writes its XML, its meshes and an `.mjz` archive, for use outside Python.

## Several cars on one track

`assets.compose_cars` puts several cars on one track. Each `Entry` gives a car, the prefix of the names of its elements, where it starts, in meters from the track's start, forward and to the left, and which way it faces, in radians turned left from the start's heading:

```python
from neoracer_mujoco.assets import Entry, compose_cars

grid = [Entry("a/"), Entry("b/", offset=(-0.6, 0.25)), Entry("c/", offset=(-1.2, 0.0))]
scene = compose_cars(to_spec(track), grid)
scene.cars  # a Car for each entry, in order: the motor of the second is "b/motor"
```

On a generated track, `pose_along` gives the offset and the heading of a car that stands some meters along the centerline and across it, facing along the track, so a grid follows a bend behind the start. `sim.spawn_clears_walls` checks that no move of `sim.perturb_spawn` within a `SpawnRange`, before the car resettles, can put a car of a scene against a wall:

```python
from neoracer_mujoco.track_generation import pose_along

slots = {"a/": (0.0, 0.25), "b/": (0.0, -0.25), "c/": (-1.2, 0.25)}  # m along, across
grid = [Entry(prefix, *pose_along(track, *slot)) for prefix, slot in slots.items()]
scene = compose_cars(to_spec(track), grid)
sim.spawn_clears_walls(scene, sim.SpawnRange(lateral=0.02, yaw=0.1))
```

Each `Car` holds its own parts, so every function that takes a `Car`, as `sim.apply_command`, `lidar.sweep` or `collision.car_touches_wall` do, works on any car of the scene. The cars meet only in the physics: each car's LiDAR sees the others, and they collide. Each car has its own truth sensors, and `scene.car_contacts[i, j]` counts the contacts between `scene.cars[i]` and `scene.cars[j]`. A tuple of `Physics`, one for each car, gives each car its own parameters.

`racecar.start_cars` and `racecar.step_cars` run each car's firmware around one physics step:

```python
from neoracer_mujoco import racecar
from neoracer_mujoco.command import SpeedAngle

data = sim.settle(scene.model)
cars = racecar.start_cars([racecar.params(NEORACER)] * 3, scene, data)
cars = [racecar.ask(car, SpeedAngle(target=1.0, steer=0.0)) for car in cars]
for _ in range(1000):
    cars = racecar.step_cars(scene, data, cars)
```

In a batch, a row holds every car of the scene. `batch.command_cars` and `batch.drive` take the cars' commands with the cars on the last axis, shape `(nbatch, len(scene.cars))`. A controller of `neoracer_mujoco.control`, such as `track_centering`, drives a car of a batch row from `batch.readings(model, car, sensordata[i, -1])`, that car's `SensorReadings` in the row, as it drives the car of one `MjData` from `sensors.read`.

## Many cars at once

To train a policy you usually want many cars at once:
- `batch.CpuBatch` steps copies of a scene on every core, with `mujoco.batch`. Copies of one scene share its model and keep only their physics apart, so even copies with visuals take little memory.
- `batch_warp.WarpBatch` steps them on a CUDA GPU, with MuJoCo Warp. It needs `neoracer-mujoco[jax]` and `jax[cuda12]`.

Both take the same `Scene` and spec elements, and return arrays with one row per car:

```python
import numpy as np

from neoracer_mujoco import batch
from neoracer_mujoco.physics import NOMINAL

scene = assets.compose(to_spec(track), visuals=False)
cpu = batch.CpuBatch(scene, nbatch=64, nthread=4)
state = cpu.initial([sim.settle(scene.model)] * 64, [scene] * 64, [NOMINAL] * 64)
ctrl = batch.command(scene.model, scene.car, np.full(64, 0.5), np.zeros(64))
state, sensordata = cpu.step(state, ctrl, nstep=12)  # (64, 12, n)
pos = batch.read(scene.model, sensordata[:, -1], scene.car.truth.pos)  # (64, 3)
cpu.close()
```

- **`visuals=False`** drops the meshes that only make the car look right. The physics stays the same, and the model shrinks from 35 MB to 1.6 MB.
- **Bit-for-bit rows.** A CPU row matches a single `MjData` stepped the same way, bit for bit. `batch.DataBatch` steps one `MjData` that way, as a batch of one row, and `batch.drive` takes it as it takes a batch, so a single-car environment steps as a batch row does. A Warp row stays within 1 mm of a CPU row after ten steps.
- **`Physics`** is the other way to change the car. It scales a compiled car's wheel friction, chassis mass, motor torque, steering stiffness and LiDAR scan rate without recompiling, so each row can drive a slightly different car. `PhysicsRanges` says what each factor may be, a `Fixed` value or a `Uniform` range, and `physics.distribution(ranges).sample(Key(seed=0))` draws a car from it. A `sampling.Key` names one draw: the same key always gives the same car, and `key.child(i)` is the key of an independent one.
- **A track per row.** On the CPU, rows can also run on different tracks, if the tracks compile to the same size: generate them with `WallParams(boxes_per_wall=192)`. A `WarpBatch` steps every row on the one scene it was made with.

## Where the code lives

- `src/neoracer_spec/` holds the spec and the pure functions on it, and needs only numpy. Anything computed from the spec that doesn't need MuJoCo belongs here, so that every simulator can use it.
- `src/neoracer_mujoco/` holds everything that needs MuJoCo:
  - scenes, in `scene.py` and `assets.py`;
  - sensors, in `sensors.py`, `encoder.py`, `lidar.py` and `truth.py`, and the firmware's speed loop, in `speed_loop.py`, which `racecar.py` runs around each physics step;
  - batches, in `batch.py`, `batch_warp.py` and `physics.py`;
  - track generation, in `track_generation/`;
  - controllers, in `control/`;
  - fits of the spec's values to recorded runs, in `fit.py`;
  - the `racecar_core` adapter.
- Code that two modules share goes in a module both of them import. For example, the steering limits and speed shaping that both controllers use are in `control/steering.py`.
- `assets/` holds `neoracer.xml` and `racecar_neo_v2.xml` (templates, to which `assets.read_xml` adds the numbers of each car's spec), the meshes (Git LFS objects), the tracks, and the cars' recorded runs (`assets/runs/`).
- `js/` is the same car in MuJoCo's WebAssembly build. See [js/README.md](js/README.md).
- `examples/` holds runnable programs, `validation/` the tests, and `users/<github-name>/` personal experiments.

## Install

The package is not on PyPI. Each [GitHub Release](https://github.com/Neobotics-Foundation-Inc/neoracer-mujoco/releases) has:
- the wheel, with the car, the tracks and the meshes;
- `neoracer.mjz`, the car for MuJoCo without Python;
- the JS package.

The notes of the [latest release](https://github.com/Neobotics-Foundation-Inc/neoracer-mujoco/releases/latest) start with the `pip install` and `npm install` commands that install it.

To work on the package, clone it with [Git LFS](https://git-lfs.com) installed, since the meshes are LFS objects.

With [Nix](https://nixos.org), `nix develop` gives you Python 3.14 with every dependency, and Node for `js/`, all from nixpkgs' binary cache. The package runs from `src/`, so an edit takes effect on the next run.

Without Nix, install it editable on Python 3.14. `environment.yml` does the same with conda.

```sh
uv venv --python 3.14 && source .venv/bin/activate
uv pip install -e ".[dev]"
python -m pytest validation
```

## Examples

Run these from a clone; the examples aren't in the wheel.

| Command | What it does |
|---|---|
| `mjpython -m examples.run` | the car in the viewer under a demo controller |
| `python -m examples.manual_drive` | drive with the arrow keys, with a chase camera |
| `python -m examples.pygame_drive.drive` | drive with WASD or a gamepad, with a LiDAR radar and a lap timer (needs the `demo` extra) |
| `python -m examples.track_centering_demo` | the PD track-centering controller on the straight corridor |
| `python -m examples.track_generation` | generate tracks and describe them; add `--drive` under `mjpython` to drive one |
| `python examples/run_racecar_core.py CONTROLLER.py` | run a `racecar_core` program in the simulator |

## How close the models are to the real cars

The NeoRacer's model is checked against three sets of recordings of the real car, its steering steps at rest, its steady speeds on the flat and a drive at a wall, which times its LiDAR; nothing else is checked yet (issue #4). Use it to develop and compare controllers, not to predict lap times. These are the known gaps:
- **Speed.** At full throttle the car tops out at about 3.9 m/s, from its motor's rating in the motor's manual (the OSR-M545ED at 12 V: 11,000 rpm with no load, 207 mN·m at stall) on the 11.1 V battery. Nobody has timed the real car's top speed or its starts. On the flat the firmware's speed loop holds 0.5 to 2 m/s within 0.15 m/s, falls further short of faster speeds, since its integral gain is small, and sends full throttle for a speed that the motor cannot reach. The wheel damping is a guess that stands in for every drivetrain loss. The ESC gives the motor nothing for a pulse inside its dead zone (`Esc.dead_zone`), which is fitted to the car's steady speeds at 0.3, 0.6 and 1.2 m/s (`SpeedController.steady_speeds`), and past it a share of the voltage taken as proportional to the pulse (`Esc.full_throttle_pulse`), which nobody has measured.
- **Mass and inertia.** The total mass comes from the spec; nobody has weighed the car. The inertia and the height of the center of mass come from an older car's URDF.
- **Tires and suspension.** The tire friction and the springs are estimates. The body's height over the floor is the car's: the tub's underside and the top of the LiDAR rest within 2 mm of a tape's readings (`Chassis.resting_heights`). The car's pitch is not measured, so the model sits level.
- **Steering.** At full lock the inner front wheel turns to its measured angle. The servo is the car's at its datasheet rating, and its command delay is fitted to the car's steering steps at rest (`SteeringServo.steps_at_rest`), which `validation/test_spec.py` holds the model to. Nobody has timed the steering while the car moves.
- **Sensors.** They have no noise or bias, and the IMU never saturates. Only the LiDAR has a latency, fitted to the car's to within 0.015 s; the encoder and the IMU have none. The LiDAR has no minimum range and never misses a return. There is no camera (issue #3).

The RACECAR Neo V2's model drives a reference car's calibration runs as the car did: its steady speeds within 1%, its stops, its arcs at every steering command, its full-lock radii and its yaw rate after a full-lock command. These are the known gaps:
- **Speed.** After a start the car's speed peaks about 15% above its steady speed a second in, then sinks back over the next two; the model's rises straight to its steady speed. The car is quicker to stop than to start, and the model's one drive latency is fitted to the starts: after command 0 the model comes to rest 0.05 to 0.09 s after the car. In a long full-lock circle the car slows to 0.56 m/s, the model to 0.59 to 0.61 m/s.
- **Mass, springs and tires.** The inertia, the springs and the wheels' mass are RacecarSim's estimates. The tires' grip is fitted, and MuJoCo's contacts are not a tire model: at full lock the model's yaw rate wobbles by 3% at about 20 Hz.
- **Steering.** The two full-lock circles fix the steering's latency but not the servo's free speed: from 5.5 to 8 rad/s, each with its best latency, the model follows the gyro equally well. The servo's deadband and the linkage's play, which make the car drift at command 0 (`Steering.straight_drift_degrees_per_m`), are not modeled.
- **Shape.** The meshes and the collision boxes are RacecarSim's model of the car, with the payload lowered by `Shape.payload_drop` to put the LiDAR at its measured height. RacecarSim's payload is the payload's CAD, part by part, a little higher, so the model's payload floor sits a little below where the measured heights put the CAD's (`racecar_neo_v2.py` gives the numbers). `racecar_neo_v2.racecarsim_questions` lists where RacecarSim's model and the car disagree, for the model's designer.
- **Sensors.** The encoder over-reads in a full-lock turn by 3.4 to 3.6%, about as much as the car's (`Odometry.turn_overread`). The sensors have no noise or bias, and there is no camera.

## Citing

Use the "Cite this repository" button on GitHub, which reads `CITATION.cff`. `.github/citation.py` writes that file from the git history, so don't edit it by hand.
