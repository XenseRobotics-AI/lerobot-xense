#!/usr/bin/env python

# Copyright 2025 The XenseRobotics Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from dataclasses import dataclass, field
from enum import Enum

from lerobot.cameras import CameraConfig
from lerobot.cameras.realsense import RealSenseCameraConfig
from lerobot.grippers import GripperConfig
from lerobot.robots.config import RobotConfig


class ARX5ControlMode(Enum):
    """Control modes for ARX5 robot arm.

    Attributes:
        JOINT_CONTROL: Joint space position control mode.
            Robot tracks target joint positions directly.
        CARTESIAN_CONTROL: Cartesian/EEF space control mode.
            Robot tracks end-effector pose in 6D space (x, y, z, roll, pitch, yaw).
        TEACH_MODE: Teaching mode with gravity compensation.
            Robot maintains zero torque while compensating for gravity,
            allowing free movement by hand for demonstration recording.
    """

    JOINT_CONTROL = "joint_control"
    CARTESIAN_CONTROL = "cartesian_control"
    TEACH_MODE = "teach_mode"  # Teaching mode with gravity compensation, control mode is joint control


@RobotConfig.register_subclass("arx5_follower")
@dataclass
class ARX5FollowerConfig(RobotConfig):
    """Configuration for single ARX5 arm follower robot."""

    # Arm configuration
    arm_model: str = "X5"
    arm_port: str = "can3"

    # Logging and threading
    log_level: str = "DEBUG"
    use_multithreading: bool = True

    # Control parameters
    controller_dt: float = 0.005  # 200Hz low-level control frequency
    interpolation_controller_dt: float = 0.02  # 50Hz high-level interpolation control frequency

    # default control mode is teach mode
    control_mode: ARX5ControlMode = ARX5ControlMode.CARTESIAN_CONTROL
    # default inference mode is false
    inference_mode: bool = False

    # Preview time in seconds for control interpolation
    # Higher values (0.03-0.05) provide smoother motion but more delay
    # Lower values (0.01-0.02) are more responsive but may cause jittering

    # For Cartesian mode: use default preview time 0.1s in low-level SDK
    preview_time: float = 0.03  # Default 30ms for Joint control

    # Gripper calibration (calibrated value from calibrate.py)
    gripper_open_readout: float = -3.4
    # Declared for parity with BiARX5Config, but nothing on this single-arm path
    # reads it yet: __post_init__ pins head + wrist unconditionally.
    enable_tactile: bool = False

    # Position settings (Joint space: 6 joints + gripper)
    home_position: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    # Start position; `None` (and only `None`) means "use this control mode's
    # default", filled in __post_init__. A recipe that names a pose keeps it —
    # __post_init__ used to overwrite unconditionally, so a bench recipe
    # silently recorded the stock pose instead of the one it spelled out.
    start_position: list[float] | None = None

    # Camera configuration
    cameras: dict[str, CameraConfig] = field(default_factory=lambda: {})

    # ── Gripper ── Typed block (see lerobot.grippers.GripperConfig); for a
    # single arm the gripper carries its own `side`, which is what names its
    # camera keys (`<side>_wrist`). None = no gripper; `gripper.pos` is then
    # absent from the feature schema.
    gripper: GripperConfig | None = None

    # Set in __post_init__ from the gripper block's own auto_discover_cameras flag:
    # when on, the wrist/tactile cameras are sniffed by the robot at connect rather
    # than pinned in the recipe.
    _taccap_autodiscover: bool = field(default=False, init=False)
    _serial_autodiscover: bool = field(default=False, init=False)

    @property
    def _autodiscover_cameras(self) -> bool:
        """True when the driver, not the recipe, supplies wrist + tactile cameras."""
        return self._taccap_autodiscover or self._serial_autodiscover

    def __post_init__(self):
        # Fill the control mode's default start pose only when the recipe left it
        # unset. Joint control opens the gripper (normalized 1.0); Cartesian uses
        # the candle pose the wrist camera was calibrated against.
        if self.start_position is None:
            if self.control_mode == ARX5ControlMode.JOINT_CONTROL:
                self.start_position = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
            else:
                self.start_position = [0.0, 0.967, 1.290, -0.970, 0.0, 0.0, 0.0]

        gt = self.gripper.type if self.gripper is not None else None
        discover = self.gripper is not None and self.gripper.auto_discover_cameras
        self._taccap_autodiscover = discover and gt == "taccap_follower"
        self._serial_autodiscover = discover and gt == "serial"

        # Default camera configuration if not provided. Skipped when the gripper
        # auto-discovers its own wrist/tactile cameras — those are injected at
        # connect, and a hard-coded RealSense wrist would just be a stale extra.
        if not self.cameras and not self._autodiscover_cameras:
            self.cameras = {
                "head": RealSenseCameraConfig(
                    serial_number_or_name="230322271365",
                    fps=60,
                    width=640,
                    height=480,
                ),
                "wrist": RealSenseCameraConfig(
                    serial_number_or_name="230322274234",
                    fps=60,
                    width=640,
                    height=480,
                ),
            }
