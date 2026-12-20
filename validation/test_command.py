"""Tests for the car's command types (neoracer_mujoco.command)."""

import subprocess
import sys

from neoracer_mujoco import command, control
from neoracer_mujoco.control import steering


def test_the_controllers_share_the_commands_types():
    """control and control.steering name the same SpeedAngle and
    ControlCommand as command, so code that imports them from either place
    passes the same type."""
    assert control.SpeedAngle is command.SpeedAngle
    assert control.ControlCommand is command.ControlCommand
    assert steering.SpeedAngle is command.SpeedAngle
    assert steering.ControlCommand is command.ControlCommand


def test_the_car_loads_without_the_controllers():
    """Importing sim and racecar, which step and drive a car, does not load
    the controllers of control/."""
    code = (
        "import sys; from neoracer_mujoco import sim, racecar; "
        "sys.exit('neoracer_mujoco.control' in sys.modules)"
    )
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0
