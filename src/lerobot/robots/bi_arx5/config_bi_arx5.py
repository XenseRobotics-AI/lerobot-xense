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

from dataclasses import dataclass, field, replace
from enum import Enum

from lerobot.cameras import CameraConfig
from lerobot.cameras.realsense import RealSenseCameraConfig
from lerobot.cameras.xense import XenseOutputType, XenseTactileCameraConfig
from lerobot.grippers import GripperConfig
from lerobot.robots.config import RobotConfig


class BiARX5ControlMode(Enum):
    """Control modes for BiARX5 robot arms.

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
    TEACH_MODE = "teach_mode"  # Teaching mode with gravity compensation


@RobotConfig.register_subclass("bi_arx5")
@dataclass
class BiARX5Config(RobotConfig):
    """Configuration for BiARX5 dual-arm robot."""

    # Arm configuration
    left_arm_model: str = "X5"
    left_arm_port: str = "can1"
    right_arm_model: str = "X5"
    right_arm_port: str = "can3"

    # Logging and threading
    log_level: str = "DEBUG"
    use_multithreading: bool = True  # For SDK background_send_recv

    # Control parameters
    controller_dt: float = 0.005  # 200Hz low-level control frequency
    interpolation_controller_dt: float = 0.02  # 50Hz high-level interpolation control frequency

    # Control mode (default: joint control for teleoperation)
    control_mode: BiARX5ControlMode = BiARX5ControlMode.TEACH_MODE

    # Inference mode
    inference_mode: bool = False

    # Preview time in seconds for control interpolation
    # Higher values (0.03-0.05) provide smoother motion but more delay
    # Lower values (0.01-0.02) are more responsive but may cause jittering
    # For Cartesian mode: use default preview time 0.1s in low-level SDK
    preview_time: float = 0.03  # Default 30ms for Joint control

    # Gripper calibration (calibrated values from calibrate.py for left and right arms)
    gripper_open_readout: list[float] = field(default_factory=lambda: [-3.4, -3.4])
    enable_tactile: bool = True

    # Position settings (Joint space: 6 joints + gripper). `start_position=None`
    # (and only None) means "use the control mode's default", filled in by the
    # driver's __init__; a recipe that names a pose keeps it.
    home_position: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    start_position: list[float] | None = None
    # Camera configuration
    cameras: dict[str, CameraConfig] = field(default_factory=lambda: {})

    # ── Grippers ── One `gripper:` block in the recipe describes BOTH arms; the two
    # are always a matched pair, and each backend resolves its own side at connect
    # (serial: board-SN parity, odd → left; taccap: the firmware-burned SN). The
    # block is cloned per side in __post_init__ with `side` stamped, so nothing in
    # the recipe has to name a side.
    #
    # The block is typed (see lerobot.grippers.GripperConfig), so `type: serial`
    # with a taccap knob in it — or a typo — is rejected at parse time instead of
    # being silently ignored.
    #
    # None = no gripper on either arm. Set {side}_use_gripper=False to drop just one.
    gripper: GripperConfig | None = None
    left_use_gripper: bool = True
    right_use_gripper: bool = True

    # Auto-created in __post_init__ (do not set directly)
    left_gripper: GripperConfig | None = field(default=None, init=False)
    right_gripper: GripperConfig | None = field(default=None, init=False)
    # Set in __post_init__ from the gripper block's own auto_discover_cameras flag:
    # when on, the wrist/tactile cameras are sniffed by the robot at connect rather
    # than pinned in the recipe.
    _taccap_autodiscover: bool = field(default=False, init=False)
    _serial_autodiscover: bool = field(default=False, init=False)

    def _side_gripper(self, side: str, use_gripper: bool) -> GripperConfig | None:
        """The shared ``gripper`` block with ``side`` stamped, or None for no gripper."""
        if not use_gripper or self.gripper is None:
            return None
        return replace(self.gripper, side=side)

    @property
    def _autodiscover_cameras(self) -> bool:
        """True when the driver, not the recipe, supplies wrist + tactile cameras."""
        return self._taccap_autodiscover or self._serial_autodiscover

    def __post_init__(self):
        # ── Per-side gripper configs ── clone the shared block, stamping the side.
        self.left_gripper = self._side_gripper("left", self.left_use_gripper)
        self.right_gripper = self._side_gripper("right", self.right_use_gripper)

        # With auto-discovery on, the wrist + tactile cameras travel with the
        # gripper, so the robot sniffs them at connect and the recipe pins only
        # `head`. Otherwise the recipe pins every camera.
        gt = self.gripper.type if self.gripper is not None else None
        discover = self.gripper is not None and self.gripper.auto_discover_cameras
        self._taccap_autodiscover = discover and gt == "taccap_follower"
        self._serial_autodiscover = discover and gt == "serial"

        # Legacy default cameras: only fill when the recipe pinned none. The
        # old hard-coded bench (RealSense wrists + Xense tactile) is preserved
        # for recipes that do not use the gripper block.
        if not self.cameras and not self._autodiscover_cameras:
            self._fill_legacy_default_cameras()
        pass

    def _fill_legacy_default_cameras(self) -> None:
        # Camera configuration based on tactile sensors setting.
        # Tactile keys are `<arm>_tactile_<finger>`; the finger is the sensor
        # serial's trailing-digit parity (odd -> left jaw, even -> right), the
        # same rule auto-discovery applies (`grippers.side_rules`).
        if self.enable_tactile:
            self.cameras = {
                "head": RealSenseCameraConfig(
                    serial_number_or_name="230322271365",
                    fps=30,
                    width=640,
                    height=480,
                    warmup_s=1.0,
                ),
                "left_wrist": RealSenseCameraConfig(
                    serial_number_or_name="230422271416",
                    fps=30,
                    width=640,
                    height=480,
                    warmup_s=1.0,
                ),
                "right_wrist": RealSenseCameraConfig(
                    serial_number_or_name="230322274234",
                    fps=30,
                    width=640,
                    height=480,
                    warmup_s=1.0,
                ),
                "right_tactile_left": XenseTactileCameraConfig(
                    serial_number="OG000339",
                    fps=30,
                    output_types=[XenseOutputType.RECTIFY],
                    warmup_s=1.0,
                ),
                "right_tactile_right": XenseTactileCameraConfig(
                    serial_number="OG000344",
                    fps=30,
                    output_types=[XenseOutputType.RECTIFY],
                    warmup_s=1.0,
                ),
                "left_tactile_left": XenseTactileCameraConfig(
                    serial_number="OG000337",
                    fps=30,
                    output_types=[XenseOutputType.RECTIFY],
                    warmup_s=1.0,
                ),
                "left_tactile_right": XenseTactileCameraConfig(
                    serial_number="OG000352",
                    fps=30,
                    output_types=[XenseOutputType.RECTIFY],
                    warmup_s=1.0,
                ),
            }
        else:
            self.cameras = {
                "head": RealSenseCameraConfig(
                    serial_number_or_name="230322271365",
                    fps=30,
                    width=640,
                    height=480,
                    warmup_s=0.05,
                ),
                "left_wrist": RealSenseCameraConfig(
                    serial_number_or_name="230422271416",
                    fps=30,
                    width=640,
                    height=480,
                    warmup_s=0.05,
                ),
                "right_wrist": RealSenseCameraConfig(
                    serial_number_or_name="230322274234",
                    fps=30,
                    width=640,
                    height=480,
                    warmup_s=0.05,
                ),
            }
        pass
