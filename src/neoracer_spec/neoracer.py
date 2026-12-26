"""
The NeoRacer, part by part: the one place that says what the car is.

Every value names its source and how we know it (provenance.py). Where
sources disagree, the other values are its conflicts and its note says why
this one was chosen. provenance.walk lists them all. To make a variant of the
car, change a part with tree.at:

    at(NEORACER, lambda car: car.battery.voltage).set(assumed(7.4, ...))
"""

from .provenance import (
    Alternative,
    Source,
    assumed,
    calibrated,
    chosen,
    documented,
    estimated,
    measured,
)
from .spec import (
    Battery,
    Camera,
    Chassis,
    Command,
    DcMotorRating,
    DriveMotor,
    Esc,
    Imu,
    InertiaReference,
    Lidar,
    MotorEncoder,
    Prism,
    Resolution,
    RestingHeights,
    ServoRating,
    ServoSteps,
    Spec,
    SpeedController,
    SteadySpeed,
    Steering,
    SteeringServo,
    Suspension,
    Visuals,
    WallDrive,
    Wheel,
    rewound,
)

CAD = Source(
    "CAD",
    "the production car's CAD model: the Playground's neoracer-race.glb,"
    " measured by its tools/measure-car.mjs",
)
TAPE = Source(
    "tape",
    "measured on the car with a tape, on a flat floor with the wheels straight,"
    " 2026-11-12",
)
URDF = Source(
    "URDF",
    "neoracer-hardware-files, osracer-description/urdf/osracer.urdf:"
    " an older, lighter CAD model of the car",
)
SPEC = Source(
    "spec",
    "Koneshka's specification, 2026-09-29: about 3 kg, a custom RS545 brushed"
    " motor, a 14T pinion on a 48T spur, 85 mm tires",
)
TEAM = Source("team", "measured or stated by the team, 2026-10-16")
TEAM_RATES = Source(
    "team",
    "measured on the car by the team, 2026-07-21: /imu/fused and /odom at 200 Hz",
)
OSCORE_MANUAL = Source(
    "manual", "OSCORE manual, table 4.2.1: VCC_ESC = VCC_IN through, 9 to 26 V"
)
DOCS_CHASSIS = Source("docs", "neoracer-docs, hardware/chassis-and-cad")
DOCS_DRIVETRAIN = Source("docs", "neoracer-docs, hardware/drivetrain")
DOCS_OSCORE = Source("docs", "neoracer-docs, hardware/oscore-board")
DOCS_ENCODERS = Source("docs", "neoracer-docs, hardware/sensors/encoders")
DOCS_IMU = Source("docs", "neoracer-docs, hardware/sensors/imu")
DOCS_LIDAR = Source("docs", "neoracer-docs, hardware/sensors/lidar")
DOCS_CAMERA = Source("docs", "neoracer-docs, hardware/sensors/camera")
FIRMWARE = Source("firmware", "neoracer-pcb-firmware, firmware/source/main/config.h")
FIRMWARE_KCONFIG = Source(
    "firmware", "neoracer-pcb-firmware, firmware/source/main/Kconfig.projbuild"
)
FIRMWARE_IMU = Source("firmware", "neoracer-pcb-firmware, firmware/source/main/imu.cpp")
FIRMWARE_SERIAL = Source(
    "firmware", "neoracer-pcb-firmware, firmware/source/main/serial_cmd.cpp"
)
DRIVER_THROTTLE = Source("driver", "neoracer_ros2_driver, config/throttle.yaml")
DRIVER_TWIST = Source("driver", "neoracer_ros2_driver, config/twist_bridge.yaml")
DRIVER_CAMERA = Source("driver", "neoracer_ros2_driver, config/camera.yaml")
MOTOR_MANUAL = Source(
    "manual",
    "OSRBOT OSR-M545ED product manual v1.0 (2026-06), the car's motor, received"
    " 2026-11-11: at 12 V, 11,000 rpm within 8% and 0.8 A with no load, 207 mN·m"
    " and 21 A at stall",
)
REWOUND_RS545 = Source(
    "assumed",
    "before the manual: slypro.net's RS-545SH-4075 (9,300 rpm, 79.3 mN·m at 12 V)"
    " rewound to the docs' 11,000 rpm (spec.rewound)",
)
RS545SH = Source("datasheet", "the RS-545SH at 12 V: 24,000 rpm, 214 mN·m")
SERVO_DATASHEET = Source(
    "datasheet",
    "docs/datasheets/steering-servo-20kg.png: the car's servo's datasheet, a 20 kg"
    " waterproof high-torque digital servo (the team, 2026-10-22)",
)
SERVO_SPEC = Source(
    "team",
    "the team's specification for a replacement servo, 2026-10-22: 500 to"
    " 2500 us for 180 degrees of travel, 1500 us neutral, 50 Hz",
)
TEAM_SERVO = Source("team", "stated by the team, 2026-10-22")
STEPS_AT_REST = Source(
    "steps at rest",
    "the team's steering steps on a NeoRacer at rest on the floor, 2026-10-22:"
    " the driver's full lock written to the OSCORE board at speed 0, three"
    " cycles of center, left, right, center, timed from each command by the"
    " IMU at 200 Hz",
)
SERVO_FIT = Source(
    "model fit",
    "fitted in the MuJoCo model, assets/neoracer.xml, to the steps at rest;"
    " validation/test_spec.py holds the model to them",
)
SPEED_STEPS = Source(
    "speed steps",
    "speed steps on one NeoRacer (firmware NEORACER_V1.2-20260714) driving"
    " straight on a garage floor, 2026-12-19: from rest, 0.3, 0.6 and 1.2 m/s"
    " commanded through racecar_core for 3, 2.5 and 2 s, the encoder's"
    " speed logged at 30 Hz",
)
DRIVE_FIT = Source(
    "model fit",
    "fitted in the MuJoCo model, assets/neoracer.xml, to the speed steps;"
    " validation/test_spec.py holds the model to them",
)
WALL_DRIVE = Source(
    "wall drive",
    "one NeoRacer (firmware NEORACER_V1.2-20260714) driving at 0.3 m/s for 3 s"
    " straight at a flat wall 2.654 m ahead (tape), 2026-12-24: the front beam's"
    " range, as racecar_core's get_samples() gives it, against the encoder's"
    " distance driven, both logged at 60 Hz",
)
LIDAR_FIT = Source(
    "model fit",
    "fitted in the MuJoCo model, assets/neoracer.xml, to the wall drive, timed"
    " the same way; validation/test_spec.py holds the model to it",
)

_COM_HEIGHT = 0.0189
"""The height of the chassis' center of mass above the chassis' origin (m).
The IMU is assumed there."""

NEORACER = Spec(
    chassis=Chassis(
        wheelbase=measured(
            0.28764,
            CAD,
            note="the CAD model is the measured production car",
            conflicts=(
                Alternative(0.280, DOCS_CHASSIS),
                Alternative(0.285, DRIVER_TWIST),
            ),
        ),
        track=measured(0.224, CAD),
        resting_heights=measured(
            RestingHeights(tub_underside=0.028, lidar_top=0.214),
            TAPE,
            note="the body rides higher on its springs than the CAD model has it:"
            " with the axles at the chassis' origin and 42.5 mm tires, the outline"
            " puts the two 19.5 and 203.5 mm above the floor. The tape does not"
            " give the car's pitch",
        ),
        mass=documented(
            3.0,
            SPEC,
            note="about 3 kg, and the docs say under 3 kg; nobody has weighed it",
        ),
        com_height=estimated(_COM_HEIGHT, "the URDF's, an older car's"),
        inertia=estimated(
            InertiaReference(inertia=(0.002377, 0.0058394, 0.0070057), mass=1.6211),
            "the URDF's base_link, scaled to the chassis' mass; the URDF is an"
            " older, lighter car",
        ),
        outline=measured(
            Prism(
                corners=(
                    (-0.22377, -0.08490),
                    (-0.15100, -0.11798),
                    (0.15154, -0.12352),
                    (0.25531, -0.08040),
                    (0.25967, 0.07540),
                    (0.15223, 0.11751),
                    (-0.15198, 0.11755),
                    (-0.22377, 0.08489),
                ),
                bottom=-0.02298,
                top=0.16098,
            ),
            CAD,
            note="every part but the wheels, seen from above: the convex hull of"
            " their points (54 corners), in eight sides that enclose it with 0.6%"
            " more area; from the bottom of the chassis tub to the top of the"
            " LiDAR, 184 mm. The body is 481 x 241 mm; the docs' 380 x 300 x 220"
            " mm do not say what they measure",
        ),
    ),
    wheel=Wheel(
        radius=documented(
            0.0425,
            SPEC,
            note="the firmware's OSCORE_WHEEL_RADIUS_UM (42500) agrees, and Koneshka"
            " confirmed the 85 mm tire on 2026-08-22; the docs' 80 mm is out of date",
            conflicts=(
                Alternative(0.040, DOCS_DRIVETRAIN),
                Alternative(0.040, DOCS_CHASSIS),
                Alternative(0.04515, CAD),
            ),
        ),
        width=measured(0.04825, CAD),
        mass=estimated(0.0587, "the URDF's wheels"),
        friction=estimated(1.5, "no tire has been tested"),
        drive_damping=estimated(
            0.0005,
            "stands in for every drivetrain loss, and with the motor sets the"
            " top speed",
        ),
    ),
    suspension=Suspension(
        stiffness=estimated(600.0, "for a slightly overdamped spring, with damping"),
        damping=estimated(25.0, "for a slightly overdamped spring, with stiffness"),
        droop=estimated(0.010, "not measured"),
        jounce=estimated(0.015, "not measured"),
    ),
    battery=Battery(
        voltage=documented(
            11.1,
            TEAM,
            note="a 3S LiPo, nominal; the OSCORE board takes 9 to 26 V (docs,"
            " oscore-board)",
        )
    ),
    motor=DriveMotor(
        rating=documented(
            DcMotorRating(voltage=12.0, stall_torque=0.207, free_speed_rpm=11_000.0),
            MOTOR_MANUAL,
            note="the docs' 11,000 rpm with no load agrees. The firmware's speed"
            " loop reaches 7.35 m/s at full pulse and limits at 6 m/s, both beyond"
            " this motor's 4.3 m/s free speed. The website claims up to 25 km/h"
            " (6.9 m/s), which needs about 16,500 rpm at the motor through the"
            " 10.55 reduction and the 42.5 mm tire radius, and 6 m/s needs 14,200",
            conflicts=(
                Alternative(
                    rewound(
                        DcMotorRating(12.0, 0.0793, 9_300.0), free_speed_rpm=11_000.0
                    ),
                    REWOUND_RS545,
                ),
                Alternative(DcMotorRating(12.0, 0.214, 24_000.0), RS545SH),
            ),
        ),
        gear_ratio=documented(
            10.55,
            FIRMWARE_KCONFIG,
            note="OSCORE_GEAR_RATIO_MILLI = 10550: the 14T pinion on the 48T spur"
            " (Koneshka confirmed the spur on 2026-08-25) is 3.43:1, and the"
            " differentials the remaining 3.08:1; their tooth counts are not documented",
        ),
    ),
    esc=Esc(
        neutral=estimated(
            "brake",
            "the model's motor brakes at 0 V; nobody has said whether the ESC"
            " brakes or coasts",
        ),
        dead_zone=calibrated(
            68.0,
            DRIVE_FIT,
            "the steady speeds at 0.3, 0.6 and 1.2 m/s",
            note="without a dead zone the model settles 0.11 m/s too fast at"
            " 0.3 m/s: the firmware's 90 us feed-forward deadband all reaches"
            " the motor. From 64 to 72 us the model holds each steady speed"
            " within 0.04 m/s, inside the loop's error_deadband, so the fit"
            " pins the dead zone only to that range",
        ),
        full_throttle_pulse=assumed(
            500.0,
            FIRMWARE,
            "the firmware's pulses run 500 us either way of neutral (THROTTLE_MIN,"
            " THROTTLE_MAX); nobody has said how the ESC's output follows the"
            " pulse, so the model takes it as proportional, full at the end of"
            " that range",
        ),
    ),
    servo=SteeringServo(
        low=documented(
            ServoRating(
                voltage=5.0, stall_torque_kgf_cm=17.0, seconds_per_60_degrees=0.13
            ),
            SERVO_DATASHEET,
        ),
        high=documented(
            ServoRating(
                voltage=7.4, stall_torque_kgf_cm=20.0, seconds_per_60_degrees=0.10
            ),
            SERVO_DATASHEET,
            note="the docs' 20 kg·cm (hardware/drivetrain) is this line",
        ),
        supply=documented(
            6.0,
            TEAM_SERVO,
            note="the ESC's BEC: on the OSCORE schematic its red wire alone feeds"
            " VCC_ESC, the servo's power pin",
            conflicts=(Alternative(5.0, DOCS_OSCORE), Alternative(11.1, OSCORE_MANUAL)),
        ),
        horn_half_range_degrees=documented(
            45.0,
            SERVO_SPEC,
            note="180 degrees over 500 to 2500 us, so 90 degrees over the"
            " firmware's 1000 to 2000 us",
        ),
        kp=chosen(50.0, "so the servo settles without chatter at the model's step"),
        kd=chosen(1.0, "so the servo settles without chatter at the model's step"),
        latency=calibrated(
            0.052,
            SERVO_FIT,
            "the steps at rest: their first motion and the end of each swing,"
            " with the servo at its datasheet rating at 6 V",
            note="from the command written to the board. A racecar_core"
            " program's command also waits for the driver's mux, which resends"
            " it every 0.02 s (mux.yaml), 0.01 s on average, which this leaves out",
        ),
        steps_at_rest=measured(
            ServoSteps(
                first_motion=0.059,
                center_to_lock=0.175,
                lock_to_lock=0.229,
                lock_to_center=0.157,
            ),
            STEPS_AT_REST,
            note="first motion: the IMU's yaw rate or sideways acceleration leaves"
            " four times its noise; a swing ends where the yaw rate the scrubbing"
            " tires give the chassis falls under a quarter of its peak. With the"
            " front lifted off the floor the first motion is the same, so the"
            " delay is not the tires'",
        ),
    ),
    steering=Steering(
        inner_lock_degrees=measured(
            30.0,
            TEAM,
            note="the front wheels stop there; the firmware's and the driver's"
            " 30 degrees name the full pulse, of which the driver commands only"
            " driver_lock",
        ),
        driver_lock=documented(0.625, DRIVER_THROTTLE, note="max_steering"),
        fit_range=chosen(0.45, "wider than full lock"),
        armature=estimated(
            0.002,
            "tuned in simulation, not measured: the servo's rotor inertia and"
            " gear ratio are not known. Of 0.0002, 0.002 and 0.005, the smallest"
            " that stops the car shimmying at 15 to 30 Hz in part-throttle turns"
            " at the model's step; 0.0002 left the servo-held steering ringing"
            " near 60 Hz, faster than the step resolves",
        ),
    ),
    command=Command(
        drive=documented(
            "speed",
            FIRMWARE_SERIAL,
            note="the v command: a speed (m/s) and a steering angle (degrees);"
            " the speed is the speed loop's target. In RC mode the throttle"
            " stick sets the same target (main.cpp), so nothing sends the ESC a"
            " throttle",
        ),
        timeout=documented(0.5, FIRMWARE, note="SERIAL_TIMEOUT, 500 ms"),
    ),
    speed_controller=SpeedController(
        period=documented(0.02, FIRMWARE, note="CONTROL_INTERVAL"),
        kp=documented(447.0, FIRMWARE, note="PID_KP_DEFAULT"),
        ki=documented(4.7, FIRMWARE, note="PID_KI_DEFAULT"),
        kd=documented(4.7, FIRMWARE, note="PID_KD_DEFAULT"),
        integral_limit=documented(1000.0, FIRMWARE, note="PID_MAX_INTEGRAL"),
        error_deadband=documented(0.05, FIRMWARE, note="PID_DEADBAND"),
        stop_speed=documented(0.05, FIRMWARE, note="SPEED_STOP_THRESHOLD"),
        speed_filter_weight=documented(0.15, FIRMWARE, note="SPEED_LPF_ALPHA"),
        feed_forward=documented(68.0, FIRMWARE, note="THROTTLE_FF_GAIN_US_PER_MPS"),
        deadband=documented(90.0, FIRMWARE, note="THROTTLE_FF_DEADBAND_DEFAULT_US"),
        feed_forward_limit=documented(500.0, FIRMWARE, note="THROTTLE_FF_MAX_US"),
        pulse_limit=documented(
            500.0,
            FIRMWARE,
            note="THROTTLE_MIN and THROTTLE_MAX, 1000 and 2000 us, about"
            " THROTTLE_NEUTRAL, 1500 us",
        ),
        max_speed=documented(
            6.0,
            FIRMWARE,
            note="MAX_SPEED_FORWARD; the driver's max_speed_mps agrees",
        ),
        steady_speeds=measured(
            (
                SteadySpeed(commanded=0.3, speed=0.312),
                SteadySpeed(commanded=0.6, speed=0.576),
                SteadySpeed(commanded=1.2, speed=1.145),
            ),
            SPEED_STEPS,
            note="the encoder's mean over the last second of each step",
        ),
    ),
    encoder=MotorEncoder(
        pulses_per_turn=documented(
            1024,
            FIRMWARE_KCONFIG,
            note="OSCORE_ENCODER_PPR; the motor's manual (MOTOR_MANUAL) agrees: an"
            " incremental magnetic encoder of 1024 lines a turn, A and B at 5 V, with"
            " no Z. The docs: a Hall-effect encoder on the motor shaft, A, B and Z,"
            " of 1 to 4096 pulses",
        ),
        max_speed_rpm=documented(20_000.0, DOCS_ENCODERS),
        report_period=documented(
            0.02, FIRMWARE_KCONFIG, note="OSCORE_SPEED_CALC_INTERVAL_MS"
        ),
        filter_weight=documented(
            0.95,
            FIRMWARE,
            note="ODOM_SPEED_LPF_ALPHA, the speed the car reports; the speed loop"
            " filters more (speed_filter_weight)",
        ),
    ),
    imu=Imu(
        position=assumed(
            (0.0, 0.0, _COM_HEIGHT),
            DOCS_IMU,
            "at the center of mass; the IMU is on the OSCORE board, whose place"
            " on the car is not measured",
        ),
        rate=measured(
            200.0,
            TEAM_RATES,
            note="the QMI8658A and the QMC6309; the firmware averages 5 samples of"
            " the chip's 1000 Hz, and the docs give the same 200 Hz",
        ),
        accel_range_g=documented(
            4.0,
            FIRMWARE_IMU,
            note="the firmware's scale, of the chip's 2 to 16 g (docs); the"
            " model's IMU does not saturate: a crash in the simulator reads far"
            " past 4 g",
        ),
        gyro_range_dps=documented(
            1024.0,
            FIRMWARE_IMU,
            note="the firmware's scale, of the chip's 16 to 2048 degrees/s (docs)",
        ),
        magnetometer_range_gauss=documented(30.0, DOCS_IMU),
    ),
    lidar=Lidar(
        position=measured((-0.0442, 0.0, 0.11995), CAD),
        scan_rate=documented(
            30.0, DOCS_LIDAR, note="the LakiBeam L1; the driver runs it at 30 Hz"
        ),
        resolution_degrees=documented(0.25, DOCS_LIDAR),
        field_degrees=documented(270.0, DOCS_LIDAR),
        range_bright=documented(25.0, DOCS_LIDAR),
        range_dark=documented(15.0, DOCS_LIDAR),
        accuracy=documented(0.02, DOCS_LIDAR),
        latency=calibrated(
            0.05,
            LIDAR_FIT,
            "the wall drive: how late the front beam's range follows the"
            " encoder's distance driven",
            note="with no latency the model's range follows 0.024 s late, the"
            " car's 0.080 s: the model's own delay is only the turn's. Any"
            " latency from 0.04 to 0.06 s puts the model within the drive's"
            " 0.015 s, since the scan only changes once a turn",
        ),
        wall_drive=measured(
            WallDrive(speed=0.3, seconds=3.0, distance=2.654, delay=0.080),
            WALL_DRIVE,
            note="the distance driven is the encoder's speed integrated. The"
            " scan changes once a turn and the log every 1/60 s, so the delay"
            " is good to about 0.015 s",
        ),
    ),
    camera=Camera(
        position=measured((0.1692, 0.0, 0.06265), CAD),
        sensor=documented(Resolution(width=1920, height=1200, fps=120.0), DOCS_CAMERA),
        fov_degrees=documented(130.0, DOCS_CAMERA),
        focal_length=documented(0.0027, DOCS_CAMERA),
        shutter=documented("global", DOCS_CAMERA),
        stream=documented(
            Resolution(width=640, height=480, fps=60.0),
            DRIVER_CAMERA,
            note="the docs recommend the same",
        ),
    ),
    visuals=Visuals(
        mesh_wheel_radius=measured(
            0.05, URDF, note="the cosmetic meshes are the URDF car's"
        )
    ),
)
