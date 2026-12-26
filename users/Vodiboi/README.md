# Aayan's NeoRacer

`aayan_car.py` is the NeoRacer spec (`src/neoracer_spec/neoracer.py`) with
the values measured on my car in place of the ones from datasheets, docs and
another car. Everything it does not set is `NEORACER`'s, unchanged, so it
follows the simulator's updates.

```python
import sys; sys.path.insert(0, "users/Vodiboi")
from aayan_car import CAR, params
from neoracer_mujoco import assets
from neoracer_mujoco.racecar_core_adapter import MujocoRacecar

scene = assets.compose(track, car=CAR)
rc = MujocoRacecar(scene, data, car=params())
```

## What is changed

| value | `NEORACER` | my car | how it was found |
|---|---|---|---|
| `battery.voltage` | 11.1 V, nominal | **11.3 V**, measured | the board's battery line, 11.2 to 11.45 V during the tests |
| `steering.inner_lock_degrees` | 30, another car's | **25**, fitted | the yaw rate in turns at full and half lock and in a steering sine |
| `servo.latency` | 0.052 s, another car's | **0.09 s**, fitted | how late the yaw rate follows each steering command |

The ESC's dead zone, fitted to the same runs (68 us), is in `NEORACER`
itself (`Esc.dead_zone`), so this file doesn't set it.

## How the values were found

The same open-loop tests were driven on the car (a garage floor) and in this
model, and compared reading for reading: speed steps at 0.3, 0.6 and
1.2 m/s, turns at full lock both ways and half lock, a steering sine at 1, 2
and 4 Hz (2026-12-19), and a drive at a wall (2026-12-24). The fits tried
each value in the model and kept the one closest to the car, in order:
the steering lock, with the ESC's dead zone already fitted, then the servo
latency. The tests, logs and fitting code are in my sysid tool, outside this
repository.

## What still differs

- **The IMU's vibration while driving** ("spread" on the gyro and the
  accelerometer): 3 to 5 times what the model's sensors show. That is sensor
  noise, for the training code to add, not a spec value.
- **Starting from rest**: the car's speed starts to change 120 to 200 ms
  after a command, the model's after about 25 ms. It is not a delay: the car
  starts to stop about when the model does (90 to 120 ms against 105 ms).
  Nothing in the model makes it slow to start yet.
- **Stopping**: the car is stopped 200 to 370 ms after the command, the model
  after about 600 ms.
- **The LiDAR's delay**: about 50 ms later than the model's (the wall drive).
  Pull request #268 adds it to `NEORACER` (`Lidar.latency`).
- **The IMU at rest** swings with its heater, every 8 to 14 s (the board's
  firmware switches it on and off around 56 °C).

The wheel radius is left at 42.5 mm. The wall drive suggests the wheels roll
2 to 3% short of it (the LiDAR saw 0.966 of the encoder's distance; the same
drive in the model gave 0.992), but that is one run, and the difference is
small. Training should try radii around it instead. `params()` keeps the
encoder at the firmware's 42.5 mm whatever radius the spec gives, as on the
car.

Not measured, so still `NEORACER`'s: the mass, the inertia, the center of
mass, the suspension, the tires' grip and the motor's rating.
