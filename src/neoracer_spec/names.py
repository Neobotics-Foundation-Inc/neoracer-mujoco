"""
The names of the elements that every car's model has. mjcf.py gives the
elements of these names their numbers, and the simulator finds a car's parts
by them (neoracer_mujoco.contract). The XML templates in assets/ spell them
out, and mjcf.apply raises if a template lacks one.
"""

CAR_BODY = "chassis"
"""The car's root body, with the free joint."""

DRIVE_ACTUATOR = "motor"
STEER_ACTUATOR = "steer_servo"

LIDAR_SITE = "lidar_mount"
"""The site at the center of the spinning LiDAR (neoracer_mujoco.lidar). Its
+X axis is the scan's bearing 0, and its XY plane is the plane the scan
sweeps. Its user number is the field that the LiDAR sees
(contract.lidar_field)."""

WHEEL_GEOMS = ("fl_wheel", "fr_wheel", "rl_wheel", "rr_wheel")
"""The geoms that touch the ground, in the order fl, fr, rl, rr."""
