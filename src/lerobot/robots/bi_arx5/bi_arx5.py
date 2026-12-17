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

import math
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import cached_property
from typing import Any

import numpy as np

from lerobot.cameras.utils import make_cameras_from_configs
from lerobot.grippers import Gripper, make_gripper_from_config
from lerobot.grippers.camera_injection import (
    adopt_taccap_mcu_device,
    attach_wrist_fisheye_calibration,
    inject_serial_gripper_cameras,
    inject_taccap_cameras,
)
from lerobot.robots.bi_arx5.config_bi_arx5 import BiARX5Config, BiARX5ControlMode
from lerobot.robots.robot import Robot
from lerobot.utils.errors import DeviceAlreadyConnectedError, DeviceNotConnectedError
from lerobot.utils.robot_utils import (
    euler_to_quaternion,
    get_logger,
    normalize_quaternion,
    quaternion_to_euler,
    quaternion_to_rotation_6d,
    rotation_6d_to_quaternion,
)

# Per-arm unified Cartesian schema (matches bi_flexiv_rizon4_rt naming).
_BI_CARTESIAN_TCP_KEYS = ("tcp.x", "tcp.y", "tcp.z")
_BI_CARTESIAN_R6D_KEYS = ("tcp.r1", "tcp.r2", "tcp.r3", "tcp.r4", "tcp.r5", "tcp.r6")
_BI_CARTESIAN_GRIPPER_KEY = "gripper.pos"


def _prefixed_keys(prefix: str, keys: Sequence[str]) -> tuple[str, ...]:
    return tuple(f"{prefix}_{k}" for k in keys)


def _euler_pose_to_tcp_6d(pose_xyzrpy: Sequence[float], prefix: str) -> dict[str, float]:
    """Convert ARX5 SDK's native [x, y, z, roll, pitch, yaw] into a unified
    Cartesian dict prefixed with ``left_`` / ``right_``.
    """
    x, y, z, roll, pitch, yaw = (float(v) for v in pose_xyzrpy)
    quat = euler_to_quaternion(roll, pitch, yaw)
    quat = normalize_quaternion(quat, input_format="wxyz")
    r6d = quaternion_to_rotation_6d(float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3]))
    return {
        f"{prefix}_tcp.x": x,
        f"{prefix}_tcp.y": y,
        f"{prefix}_tcp.z": z,
        f"{prefix}_tcp.r1": float(r6d[0]),
        f"{prefix}_tcp.r2": float(r6d[1]),
        f"{prefix}_tcp.r3": float(r6d[2]),
        f"{prefix}_tcp.r4": float(r6d[3]),
        f"{prefix}_tcp.r5": float(r6d[4]),
        f"{prefix}_tcp.r6": float(r6d[5]),
    }


def _tcp_6d_action_to_euler(
    action: dict[str, Any], prefix: str, fallback_xyzrpy: Sequence[float]
) -> tuple[float, float, float, float, float, float]:
    """Extract Euler [x, y, z, roll, pitch, yaw] for one arm from an action dict.

    Primary input schema uses prefixed unified keys
    (``{prefix}_tcp.x/y/z`` + ``{prefix}_tcp.r1..r6``). Legacy Euler keys
    (``{prefix}_x/y/z/roll/pitch/yaw``) are kept as fallback so internal
    trajectory helpers that still interpolate in Euler keep working.
    """
    tcp_keys = _prefixed_keys(prefix, _BI_CARTESIAN_TCP_KEYS)
    r6d_keys = _prefixed_keys(prefix, _BI_CARTESIAN_R6D_KEYS)

    def _pick(new_key: str, legacy_key: str, default: float) -> float:
        if new_key in action:
            return float(action[new_key])
        if legacy_key in action:
            return float(action[legacy_key])
        return float(default)

    x = _pick(tcp_keys[0], f"{prefix}_x", fallback_xyzrpy[0])
    y = _pick(tcp_keys[1], f"{prefix}_y", fallback_xyzrpy[1])
    z = _pick(tcp_keys[2], f"{prefix}_z", fallback_xyzrpy[2])

    if all(k in action for k in r6d_keys):
        r6d = np.array([float(action[k]) for k in r6d_keys], dtype=np.float64)
        quat_wxyz = rotation_6d_to_quaternion(r6d)
        roll, pitch, yaw = quaternion_to_euler(
            float(quat_wxyz[0]),
            float(quat_wxyz[1]),
            float(quat_wxyz[2]),
            float(quat_wxyz[3]),
        )
    elif any(k in action for k in r6d_keys):
        raise ValueError(f"Incomplete rotation-6D action for prefix {prefix!r}: expected all of {r6d_keys}.")
    elif all(k in action for k in (f"{prefix}_roll", f"{prefix}_pitch", f"{prefix}_yaw")):
        roll = float(action[f"{prefix}_roll"])
        pitch = float(action[f"{prefix}_pitch"])
        yaw = float(action[f"{prefix}_yaw"])
    else:
        roll = float(fallback_xyzrpy[3])
        pitch = float(fallback_xyzrpy[4])
        yaw = float(fallback_xyzrpy[5])

    return x, y, z, float(roll), float(pitch), float(yaw)


try:
    import pyarx as arx5
except ImportError as e:
    raise ImportError(
        "pyarx not found. Build and install it first:\n  cd third_party/ARX5_SDK\n  bash build_python.sh"
    ) from e


class BiARX5(Robot):
    """
    [Bimanual ARX5 Arms]

    Dual ARX5 Arms Robot with support for Joint and Cartesian control modes.
    """

    config_class = BiARX5Config
    name = "bi_arx5"

    def __init__(self, config: BiARX5Config):
        super().__init__(config)
        self.config = config

        # Logger
        self.logger = get_logger("BiARX5")

        # Grippers — driver is selected by the nested config type (serial vs taccap
        # follower). Both implement the same duck-typed contract the arm relies on.
        self._left_gripper: Gripper | None = make_gripper_from_config(config.left_gripper)
        if self._left_gripper is None:
            self.logger.info("Left arm: no external gripper configured.")
        self._right_gripper: Gripper | None = make_gripper_from_config(config.right_gripper)
        if self._right_gripper is None:
            self.logger.info("Right arm: no external gripper configured.")

        # Init left and right arm when connect
        self.left_arm = None
        self.right_arm = None
        self._is_connected = False
        # Count of finished start-pose resets; the shared teleop/record loops
        # re-sync the teleoperator's target when this changes.
        self._reset_generation = 0

        # Control mode state variables
        self._is_joint_control_mode = False
        self._is_cartesian_control_mode = False
        self._is_gravity_compensation_mode = True

        # Use configurable preview time for inference mode
        # For CARTESIAN_CONTROL, we don't override SDK default (0.1s)
        if self.config.control_mode == BiARX5ControlMode.CARTESIAN_CONTROL:
            # Let SDK use its default preview_time (0.1s for cartesian_controller)
            self.default_preview_time = None
            self.logger.info("Cartesian control mode: using SDK default preview_time (0.1s)")
        elif self.config.inference_mode:
            self.default_preview_time = self.config.preview_time
            self.logger.info(f"Joint control mode (inference): using preview_time {self.default_preview_time}s")
        else:
            self.default_preview_time = 0.0
            self.logger.info(f"Joint control mode (teleop): using preview_time {self.default_preview_time}s")

        # Pre-compute action keys for faster lookup (performance optimization).
        # NOTE: In CARTESIAN_CONTROL these are the *legacy Euler keys* used only
        # by internal trajectory helpers (move_eef_trajectory, smooth_go_*),
        # which interpolate in Euler space. send_action() accepts both the new
        # unified ``left_tcp.* / right_tcp.*`` 6D-rotation schema (public, used
        # by teleop / record) and these legacy Euler keys, so trajectory
        # helpers keep working without rewrites. Do NOT use these names in
        # external action dicts — see action_features for the public schema.
        if config.control_mode == BiARX5ControlMode.CARTESIAN_CONTROL:
            self._left_action_keys = [
                "left_x",
                "left_y",
                "left_z",
                "left_roll",
                "left_pitch",
                "left_yaw",
            ]
            self._right_action_keys = [
                "right_x",
                "right_y",
                "right_z",
                "right_roll",
                "right_pitch",
                "right_yaw",
            ]
            self._left_gripper_key = "left_gripper_pos"
            self._right_gripper_key = "right_gripper_pos"
        else:
            self._left_action_keys = [f"left_joint_{i + 1}.pos" for i in range(6)]
            self._right_action_keys = [f"right_joint_{i + 1}.pos" for i in range(6)]
            self._left_gripper_key = "left_gripper.pos"
            self._right_gripper_key = "right_gripper.pos"

        # Pre-allocate command buffers (initialized in connect based on control mode)
        self._left_cmd_buffer = None  # JointState buffer for joint control
        self._right_cmd_buffer = None  # JointState buffer for joint control
        self._left_eef_cmd_buffer = None  # EEFState buffer for cartesian control
        self._right_eef_cmd_buffer = None  # EEFState buffer for cartesian control

        # Start pose: the recipe's if it named one, else this control mode's
        # stock pose. Overwriting unconditionally used to discard whatever the
        # recipe set, so a bench-specific pose was never actually driven.
        if config.start_position is None:
            if config.control_mode == BiARX5ControlMode.CARTESIAN_CONTROL:
                self.config.start_position = [0.0, 0.967, 1.290, -0.970, 0.0, 0.0, 0.0]
            else:
                self.config.start_position = [0.0, 0.948, 0.858, -0.573, 0.0, 0.0, 1.0]

        # Define home position (all joints at 0, gripper closed)
        self._home_position = self.config.home_position
        self._start_position = self.config.start_position

        # Robot configs
        self.robot_configs = {
            "left_config": arx5.RobotConfigFactory.get_instance().get_config(config.left_arm_model),
            "right_config": arx5.RobotConfigFactory.get_instance().get_config(config.right_arm_model),
        }

        # An external gripper (TacCap / XGripper) means the SDK must not drive CAN
        # motor id 8. The stock X5 preset has gripper_motor_type = DM_J4310; the
        # X5_taccap_rs00 preset is the same arm with gripper_motor_type = NONE and
        # the TacCap URDF that carries the gripper's mass in link6 for gravity
        # compensation.
        for side, gripper in (("left", self._left_gripper), ("right", self._right_gripper)):
            if gripper is None:
                continue
            rc = self.robot_configs[f"{side}_config"]
            if rc.gripper_motor_type != arx5.MotorType.NONE:
                raise ValueError(
                    f"{side} arm has an external gripper configured but the ARX5 SDK preset "
                    f"{rc.robot_model!r} still enables the CAN gripper motor "
                    f"(id {rc.gripper_motor_id}, {rc.gripper_motor_type}). Use a preset with "
                    f"gripper_motor_type = NONE, e.g. left_arm_model/right_arm_model: X5_taccap_rs00."
                )

        # Create solver for FK/IK calculations (both arms use same model). The
        # preset's urdf_path points at the model matching the arm's end effector
        # (X5_taccap_rs00 -> models/X5_taccap_rs00.urdf).
        urdf_path = self.robot_configs["left_config"].urdf_path
        self._solver = arx5.Arx5Solver(
            urdf_path,
            self.robot_configs["left_config"].joint_dof,
            self.robot_configs["left_config"].joint_pos_min,
            self.robot_configs["left_config"].joint_pos_max,
        )

        # For Cartesian mode, convert joint positions to EEF positions
        if config.control_mode == BiARX5ControlMode.CARTESIAN_CONTROL:
            home_joint_pos = np.array(self._home_position[:6], dtype=np.float64)
            start_joint_pos = np.array(self._start_position[:6], dtype=np.float64)

            # Convert home and start positions to EEF space using FK
            self._home_position_eef = np.concatenate(
                [
                    self._solver.forward_kinematics(home_joint_pos),
                    [self._home_position[6]],  # gripper
                ]
            )
            self._start_position_eef = np.concatenate(
                [
                    self._solver.forward_kinematics(start_joint_pos),
                    [self._start_position[6]],  # gripper
                ]
            )
            self.logger.info(f"EEF home position (FK): {self._home_position_eef}")
            self.logger.info(f"EEF start position (FK): {self._start_position_eef}")

        # Gripper calibration applies to the SDK's own gripper motor only. With an
        # external gripper there is no CAN id 8 to calibrate, and the value would
        # just be inert log noise suggesting otherwise.
        if self._left_gripper is None and self._right_gripper is None:
            self.robot_configs["left_config"].gripper_open_readout = config.gripper_open_readout[0]
            self.robot_configs["right_config"].gripper_open_readout = config.gripper_open_readout[1]
            self.logger.info(
                f"Set left gripper_open_readout to: {self.robot_configs['left_config'].gripper_open_readout}"
            )
            self.logger.info(
                f"Set right gripper_open_readout to: {self.robot_configs['right_config'].gripper_open_readout}"
            )

        # Controller config - select based on control mode
        if config.control_mode == BiARX5ControlMode.CARTESIAN_CONTROL:
            controller_type = "cartesian_controller"
            # Cartesian controller requires background_send_recv = True
            use_background = True
        else:
            controller_type = "joint_controller"
            use_background = config.use_multithreading

        self.controller_configs = {
            "left_config": arx5.ControllerConfigFactory.get_instance().get_config(
                controller_type, self.robot_configs["left_config"].joint_dof
            ),
            "right_config": arx5.ControllerConfigFactory.get_instance().get_config(
                controller_type, self.robot_configs["right_config"].joint_dof
            ),
        }
        self.logger.info(f"Using {controller_type} for control mode: {config.control_mode.value}")

        # Set controller_dt and default_preview_time
        self.controller_configs["left_config"].controller_dt = config.controller_dt
        self.controller_configs["right_config"].controller_dt = config.controller_dt
        # Only override default_preview_time if not CARTESIAN_CONTROL (preserve SDK default 0.1s)
        if self.default_preview_time is not None:
            self.controller_configs["left_config"].default_preview_time = self.default_preview_time
            self.controller_configs["right_config"].default_preview_time = self.default_preview_time

        # Background send/recv setting
        self.controller_configs["left_config"].background_send_recv = use_background
        self.controller_configs["right_config"].background_send_recv = use_background

        # External cameras — with taccap_follower auto-discover mode, resolve the
        # per-side wrist camera + GSPS tactile SNs from hardware and inject them
        # into config.cameras before building. observation_features is a
        # cached_property accessed later, so it sees the completed cameras dict.
        if getattr(config, "_taccap_autodiscover", False):
            self._inject_taccap_cameras()
        elif getattr(config, "_serial_autodiscover", False):
            self._inject_serial_gripper_cameras()
        self.cameras = make_cameras_from_configs(config.cameras)
        np.set_printoptions(precision=3, suppress=True)

    def _inject_taccap_cameras(self) -> None:
        """Auto-discover per-side TacCap wrist + GSPS tactile devices into
        ``config.cameras``. Called only in taccap_follower auto-discover mode."""
        sides = tuple(
            side
            for side, enabled in (
                ("left", self.config.left_use_gripper and self._left_gripper is not None),
                ("right", self.config.right_use_gripper and self._right_gripper is not None),
            )
            if enabled
        )
        if not sides:
            return
        mcu_devices = inject_taccap_cameras(
            self.config.cameras,
            sides=sides,
            enable_tactile=self.config.gripper.enable_tactile,
            logger=self.logger,
            undistort_wrist=self.config.gripper.undistort_wrist,
            fisheye_balance=self.config.gripper.fisheye_balance,
        )
        # The sweep already resolved each gripper's MCU path; pin it so the
        # driver's connect() skips a second scan of the same bus.
        for side, mcu_device in mcu_devices.items():
            gripper = self._left_gripper if side == "left" else self._right_gripper
            adopt_taccap_mcu_device(gripper, side, mcu_device, self.logger)

    def _inject_serial_gripper_cameras(self) -> None:
        """Same as _inject_taccap_cameras for serial (parallel-jaw) grippers.

        Only asks about sides that actually have a gripper, so a bench running
        one arm without one does not fail discovery for the other.
        """
        sides = tuple(
            side
            for side, enabled in (
                ("left", self.config.left_use_gripper and self._left_gripper is not None),
                ("right", self.config.right_use_gripper and self._right_gripper is not None),
            )
            if enabled
        )
        inject_serial_gripper_cameras(
            self.config.cameras,
            sides=sides,
            enable_tactile=self.config.gripper.enable_tactile,
            logger=self.logger,
        )

    @property
    def _motors_ft(self) -> dict[str, type]:
        """Return motor features based on control mode."""
        if self.config.control_mode == BiARX5ControlMode.CARTESIAN_CONTROL:
            # External Cartesian schema: per-arm position + 6D rotation + gripper.
            # Internally the ARX5 SDK still consumes Euler; conversion happens in
            # send_action()/get_observation(). Matches bi_flexiv_rizon4_rt's
            # left_tcp.* / right_tcp.* / left_gripper.pos / right_gripper.pos
            # naming so bimanual datasets share one schema across vendors.
            features: dict[str, type] = {}
            for prefix in ("left", "right"):
                for key in _BI_CARTESIAN_TCP_KEYS:
                    features[f"{prefix}_{key}"] = float
                for key in _BI_CARTESIAN_R6D_KEYS:
                    features[f"{prefix}_{key}"] = float
                features[f"{prefix}_{_BI_CARTESIAN_GRIPPER_KEY}"] = float
            return features
        else:
            # Joint mode (including teach mode): 6 joints + gripper per arm
            joint_names = [f"joint_{i}" for i in range(1, 7)] + ["gripper"]
            return {f"left_{joint}.pos": float for joint in joint_names} | {
                f"right_{joint}.pos": float for joint in joint_names
            }

    @property
    def _cameras_ft(self) -> dict[str, tuple]:
        return {cam: (self.config.cameras[cam].height, self.config.cameras[cam].width, 3) for cam in self.cameras}

    @cached_property
    def observation_features(self) -> dict[str, type | tuple]:
        print(f"camera_features: {self._cameras_ft}")
        return {**self._motors_ft, **self._cameras_ft}

    @cached_property
    def action_features(self) -> dict[str, type]:
        return self._motors_ft

    @property
    def is_connected(self) -> bool:
        return (
            self._is_connected
            and self.left_arm is not None
            and self.right_arm is not None
            and all(cam.is_connected for cam in self.cameras.values())
        )

    def is_gravity_compensation_mode(self) -> bool:
        """Check if robot is currently in gravity compensation mode"""
        if not self._is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")
        return self._is_gravity_compensation_mode

    def is_joint_control_mode(self) -> bool:
        """Check if robot is currently in joint control mode"""
        if not self._is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")
        return self._is_joint_control_mode

    def is_cartesian_control_mode(self) -> bool:
        """Check if robot is currently in cartesian control mode"""
        if not self._is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")
        return self._is_cartesian_control_mode

    def _connect_cameras_parallel(self) -> None:
        """Open all cameras concurrently (RealSense + Xense tactile warmup overlaps in time)."""
        if not self.cameras:
            return
        n = len(self.cameras)
        max_workers = min(n, 8)
        self.logger.info(f"Connecting {n} camera(s) in parallel (max_workers={max_workers})...")
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(cam.connect): name for name, cam in self.cameras.items()}
            for fut in as_completed(futures):
                name = futures[fut]
                try:
                    fut.result()
                except Exception as e:
                    self.logger.error(f"Camera '{name}' connect failed: {e}")
                    raise

    def _disconnect_cameras_parallel(self) -> None:
        if not self.cameras:
            return
        n = len(self.cameras)
        max_workers = min(n, 8)
        self.logger.info(f"Disconnecting {n} camera(s) in parallel...")
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(cam.disconnect): name for name, cam in self.cameras.items()}
            for fut in as_completed(futures):
                name = futures[fut]
                try:
                    fut.result()
                except Exception as e:
                    self.logger.warn(f"Camera '{name}' disconnect failed: {e}")

    def connect(self, calibrate: bool = False, go_to_start: bool = True) -> None:
        if self._is_connected:
            raise DeviceAlreadyConnectedError(f"{self} already connected, do not run `robot.connect()` twice.")

        try:
            self.logger.info(f"Creating left arm controller (mode: {self.config.control_mode.value})...")
            if self.config.control_mode == BiARX5ControlMode.CARTESIAN_CONTROL:
                self.left_arm = arx5.Arx5CartesianController(
                    self.robot_configs["left_config"],
                    self.controller_configs["left_config"],
                    self.config.left_arm_port,
                )
            else:
                self.left_arm = arx5.Arx5JointController(
                    self.robot_configs["left_config"],
                    self.controller_configs["left_config"],
                    self.config.left_arm_port,
                )
            time.sleep(0.5)
            self.logger.info(f"✅ Left arm controller created successfully ({type(self.left_arm).__name__})")
            self.logger.info(f"Left arm preview_time: {self.controller_configs['left_config'].default_preview_time}")

            self.logger.info(f"Creating right arm controller (mode: {self.config.control_mode.value})...")
            if self.config.control_mode == BiARX5ControlMode.CARTESIAN_CONTROL:
                self.right_arm = arx5.Arx5CartesianController(
                    self.robot_configs["right_config"],
                    self.controller_configs["right_config"],
                    self.config.right_arm_port,
                )
            else:
                self.right_arm = arx5.Arx5JointController(
                    self.robot_configs["right_config"],
                    self.controller_configs["right_config"],
                    self.config.right_arm_port,
                )
            time.sleep(0.5)
            self.logger.info(f"✅ Right arm controller created successfully ({type(self.right_arm).__name__})")
            self.logger.info(f"Right arm preview_time: {self.controller_configs['right_config'].default_preview_time}")

            # Verify SDK is using the correct gripper_open_readout
            left_robot_config = self.left_arm.get_robot_config()
            right_robot_config = self.right_arm.get_robot_config()
            self.logger.info(f"SDK left gripper_open_readout: {left_robot_config.gripper_open_readout}")
            self.logger.info(f"SDK right gripper_open_readout: {right_robot_config.gripper_open_readout}")
        except Exception as e:
            self.logger.error(f"Failed to create robot controller: {e}")
            self.left_arm = None
            self.right_arm = None
            raise e

        self._is_connected = True
        # Set log level
        self.set_log_level(self.config.log_level)

        # Connect external grippers (in parallel) before the cameras: the wrist
        # fisheye intrinsics are read off each gripper's MCU while it is open,
        # and the camera needs them before building its remap tables.
        def _connect_gripper(gripper, use_gripper, side):
            if gripper and use_gripper:
                self.logger.info(f"Connecting {side} gripper...")
                gripper.connect()

        with ThreadPoolExecutor(max_workers=2) as ex:
            lg = ex.submit(_connect_gripper, self._left_gripper, self.config.left_use_gripper, "left")
            rg = ex.submit(_connect_gripper, self._right_gripper, self.config.right_use_gripper, "right")
            lg.result()
            rg.result()

        attach_wrist_fisheye_calibration(
            self.cameras, {"left": self._left_gripper, "right": self._right_gripper}, self.logger
        )

        # Reset to home using SDK method
        self.reset_to_home()

        # Set gravity compensation gain
        self.set_to_gravity_compensation_mode()

        self._connect_cameras_parallel()

        # Initialize command buffers for optimized send_action
        if self.config.control_mode == BiARX5ControlMode.CARTESIAN_CONTROL:
            self._left_eef_cmd_buffer = arx5.EEFState()
            self._right_eef_cmd_buffer = arx5.EEFState()
            self._left_cmd_buffer = None
            self._right_cmd_buffer = None
        else:
            self._left_cmd_buffer = arx5.JointState(self.robot_configs["left_config"].joint_dof)
            self._right_cmd_buffer = arx5.JointState(self.robot_configs["right_config"].joint_dof)
            self._left_eef_cmd_buffer = None
            self._right_eef_cmd_buffer = None

        self.logger.info("Dual-ARX5 Robot connected.")
        if go_to_start:
            self.smooth_go_start(duration=2.0)
            self.logger.info("✅ Robot go to start position, both arms are now in gravity compensation mode")
        else:
            self.logger.info("Robot go to home position, both arms are now in gravity compensation mode")

        # Log current gain
        gain = self.left_arm.get_gain()
        self.logger.info(f"Current left arm gain: {gain.kp()}, {gain.kd()}, {gain.gripper_kp}, {gain.gripper_kd}")
        gain = self.right_arm.get_gain()
        self.logger.info(f"Current right arm gain: {gain.kp()}, {gain.kd()}, {gain.gripper_kp}, {gain.gripper_kd}")

        if self.config.inference_mode:
            if self.config.control_mode == BiARX5ControlMode.CARTESIAN_CONTROL:
                self.set_to_normal_cartesian_control()
                self.logger.info("✅ Robot is now in cartesian control mode for inference")
            elif self.config.control_mode == BiARX5ControlMode.JOINT_CONTROL:
                self.set_to_normal_position_control()
                self.logger.info("✅ Robot is now in joint position control mode for inference")
            else:
                self.logger.error(f"Invalid inference time control mode: {self.config.control_mode.value}")
                raise ValueError(f"Invalid inference time control mode: {self.config.control_mode.value}")
            self.logger.info(
                f"✅ Robot is now connected and ready for inference in {self.config.control_mode.value} mode."
            )
        else:  # Teleoperation mode
            if self.config.control_mode == BiARX5ControlMode.CARTESIAN_CONTROL:
                self.set_to_normal_cartesian_control()
                self.logger.info("✅ Robot is now in cartesian control mode for teleoperation")
            elif self.config.control_mode == BiARX5ControlMode.JOINT_CONTROL:
                self.set_to_normal_position_control()
                self.logger.info("✅ Robot is now in position control mode for teleoperation")
            elif self.config.control_mode == BiARX5ControlMode.TEACH_MODE:
                self.set_to_gravity_compensation_mode()
                self.logger.info("✅ Robot is now in gravity compensation mode for teleoperation")
            else:
                self.logger.error(f"Invalid teleoperation control mode: {self.config.control_mode.value}")
                raise ValueError(f"Invalid teleoperation control mode: {self.config.control_mode.value}")
            self.logger.info(
                f"✅ Robot is now connected and ready for teleoperation in {self.config.control_mode.value} mode."
            )

    @property
    def is_calibrated(self) -> bool:
        """ARX5 does not need to calibrate in runtime"""
        self.logger.info("ARX5 does not need to calibrate in runtime, skip...")
        return True

    def calibrate(self) -> None:
        """ARX5 does not need to calibrate in runtime"""
        self.logger.info("ARX5 does not need to calibrate in runtime, skip...")
        return

    def configure(self) -> None:
        """Configure the robot"""
        self.logger.info("ARX5 does not need to configure in runtime, skip...")
        pass

    def setup_motors(self) -> None:
        """ARX5 motors are pre-configured, no runtime setup needed"""
        self.logger.info(f"{self} ARX5 motors are pre-configured, no runtime setup needed")
        self.logger.info("Motor IDs are defined in the robot configuration:")
        self.logger.info("  - Joint motors: [1, 2, 4, 5, 6, 7]")
        self.logger.info("  - Gripper motor: 8")
        self.logger.info("Make sure your hardware matches these ID configurations")
        return

    def _spacemouse_arm_side(self) -> str:
        """Arm used by single-arm teleop helpers: ``config.id`` ``left``/``l`` or ``right``/``r`` (default right)."""
        rid = (self.config.id or "right").strip().lower()
        if rid in ("left", "l"):
            return "left"
        return "right"

    def get_start_eef_pose(self) -> np.ndarray:
        if not self._is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")
        if self.config.control_mode != BiARX5ControlMode.CARTESIAN_CONTROL:
            raise ValueError("get_start_eef_pose requires CARTESIAN_CONTROL mode")
        return self._start_position_eef.copy()

    def _gripper_of(self, side: str) -> Gripper | None:
        return self._left_gripper if side == "left" else self._right_gripper

    def _gripper_connected(self, side: str) -> Gripper | None:
        """The external gripper for ``side`` if one is configured and connected."""
        gripper = self._gripper_of(side)
        if gripper is not None and getattr(gripper, "is_connected", False):
            return gripper
        return None

    def _read_gripper_pos(self, side: str, sdk_gripper_pos: float) -> float:
        """Normalized [0, 1] gripper position: external gripper if present, else SDK readout."""
        gripper = self._gripper_of(side)
        if gripper is not None and getattr(gripper, "is_connected", False):
            return float(gripper.get_gripper_position())
        return float(sdk_gripper_pos)

    def _write_gripper_pos(self, side: str, value: float) -> bool:
        """Send a normalized [0, 1] gripper command to the external gripper.

        Returns True when the command was routed to an external gripper, False
        when the arm's own SDK gripper motor should handle it.
        """
        gripper = self._gripper_of(side)
        if gripper is None:
            return False
        if not getattr(gripper, "is_connected", False):
            return True
        gripper.set_gripper_position(float(value))
        return True

    def get_current_tcp_pose_quat(self) -> tuple[np.ndarray, np.ndarray]:
        """Per-arm TCP pose as ``[x, y, z, qw, qx, qy, qz, gripper_pos]``.

        The flavour ``bi_pico4`` and the shared Cartesian teleop/record loops
        re-sync from: they hand ``pose[:7]`` and ``pose[7]`` straight to
        ``Pico4.reset_to_pose``. Derived from the SDK's Euler
        ``pose_6d()`` through the same ZYX conversion
        :func:`_euler_pose_to_tcp_6d` uses for the observation schema, so the
        pose the teleoperator integrates from is the pose recorded.
        """
        return self._arm_pose_quat("left"), self._arm_pose_quat("right")

    def _arm_pose_quat(self, side: str) -> np.ndarray:
        if not self._is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")
        if self.config.control_mode != BiARX5ControlMode.CARTESIAN_CONTROL:
            raise ValueError("get_current_tcp_pose_quat requires CARTESIAN_CONTROL mode")
        arm = self.left_arm if side == "left" else self.right_arm
        eef_state = arm.get_eef_state()
        x, y, z, roll, pitch, yaw = (float(v) for v in np.asarray(eef_state.pose_6d()).reshape(6))
        quat = normalize_quaternion(euler_to_quaternion(roll, pitch, yaw), input_format="wxyz")
        gripper_pos = self._read_gripper_pos(side, float(eef_state.gripper_pos))
        return np.array([x, y, z, *quat, gripper_pos], dtype=np.float64)

    def get_current_tcp_pose_euler(self) -> np.ndarray:
        """Current TCP pose for the arm from :meth:`_spacemouse_arm_side`, **including gripper**.

        Use ``--robot.id=left`` or ``right`` when one SpaceMouse drives a single arm (default right).

        Returns:
            ``numpy.ndarray`` of shape ``(7,)``: ``[x, y, z, roll, pitch, yaw, gripper_pos]``.
            Index ``6`` is the live normalized gripper position (external gripper if
            configured, else the SDK's ``get_eef_state().gripper_pos``).
        """
        if not self._is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")
        if self.config.control_mode != BiARX5ControlMode.CARTESIAN_CONTROL:
            raise ValueError("get_current_tcp_pose_euler requires CARTESIAN_CONTROL mode")
        side = self._spacemouse_arm_side()
        arm = self.left_arm if side == "left" else self.right_arm
        eef_state = arm.get_eef_state()
        pose_6d = np.asarray(eef_state.pose_6d(), dtype=np.float64).reshape(6)
        gripper_pos = self._read_gripper_pos(side, float(eef_state.gripper_pos))
        # [x, y, z, roll, pitch, yaw, gripper_pos]
        return np.array([*pose_6d, gripper_pos], dtype=np.float32)

    def get_observation(self) -> dict[str, Any]:
        if not self._is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")

        obs_dict = {}

        if self.config.control_mode == BiARX5ControlMode.CARTESIAN_CONTROL:
            # SDK returns Euler [x, y, z, roll, pitch, yaw] per arm; publish the
            # unified left_tcp.* / right_tcp.* + 6D rotation schema.
            left_eef_state = self.left_arm.get_eef_state()
            left_pose_xyzrpy = np.asarray(left_eef_state.pose_6d(), dtype=np.float64).reshape(6)
            obs_dict.update(_euler_pose_to_tcp_6d(left_pose_xyzrpy, prefix="left"))
            obs_dict[f"left_{_BI_CARTESIAN_GRIPPER_KEY}"] = self._read_gripper_pos(
                "left", float(left_eef_state.gripper_pos)
            )

            right_eef_state = self.right_arm.get_eef_state()
            right_pose_xyzrpy = np.asarray(right_eef_state.pose_6d(), dtype=np.float64).reshape(6)
            obs_dict.update(_euler_pose_to_tcp_6d(right_pose_xyzrpy, prefix="right"))
            obs_dict[f"right_{_BI_CARTESIAN_GRIPPER_KEY}"] = self._read_gripper_pos(
                "right", float(right_eef_state.gripper_pos)
            )
        else:
            # Joint mode (including teach mode): get joint states
            left_joint_state = self.left_arm.get_joint_state()
            left_pos = left_joint_state.pos().copy()
            for i in range(6):
                obs_dict[f"left_joint_{i + 1}.pos"] = float(left_pos[i])
            obs_dict["left_gripper.pos"] = self._read_gripper_pos("left", float(left_joint_state.gripper_pos))

            right_joint_state = self.right_arm.get_joint_state()
            right_pos = right_joint_state.pos().copy()
            for i in range(6):
                obs_dict[f"right_joint_{i + 1}.pos"] = float(right_pos[i])
            obs_dict["right_gripper.pos"] = self._read_gripper_pos("right", float(right_joint_state.gripper_pos))

        # Add camera observations
        camera_times = {}
        for cam_key, cam in self.cameras.items():
            start = time.perf_counter()
            image = cam.async_read()
            dt_ms = (time.perf_counter() - start) * 1e3
            obs_dict[cam_key] = image
            camera_times[cam_key] = dt_ms

        # Store camera timing info for debugging
        self.last_camera_times = camera_times

        return obs_dict

    def send_action(self, action: dict[str, Any]) -> dict[str, Any]:
        if not self._is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")

        if self.config.control_mode == BiARX5ControlMode.CARTESIAN_CONTROL:
            # External schema is left_tcp.* / right_tcp.* (6D rotation) + gripper.
            # SDK still wants Euler; do the conversion at the boundary, one arm
            # at a time, falling back to the current buffer for any missing
            # axis so partial actions hold that component.
            for prefix, cmd, arm in (
                ("left", self._left_eef_cmd_buffer, self.left_arm),
                ("right", self._right_eef_cmd_buffer, self.right_arm),
            ):
                pose_xyzrpy = cmd.pose_6d()
                fallback = [float(pose_xyzrpy[i]) for i in range(6)]
                x, y, z, roll, pitch, yaw = _tcp_6d_action_to_euler(action, prefix, fallback)
                pose_xyzrpy[0] = x
                pose_xyzrpy[1] = y
                pose_xyzrpy[2] = z
                pose_xyzrpy[3] = roll
                pose_xyzrpy[4] = pitch
                pose_xyzrpy[5] = yaw
                # Accept either the unified key ({prefix}_gripper.pos) or the
                # legacy one ({prefix}_gripper_pos) used by internal trajectory
                # helpers.
                gkey_new = f"{prefix}_{_BI_CARTESIAN_GRIPPER_KEY}"
                gkey_legacy = f"{prefix}_gripper_pos"
                if gkey_new in action:
                    gpos = float(action[gkey_new])
                elif gkey_legacy in action:
                    gpos = float(action[gkey_legacy])
                else:
                    gpos = None
                if gpos is not None and not self._write_gripper_pos(prefix, gpos):
                    cmd.gripper_pos = gpos
                # External gripper: keep the SDK command at 0 (its gripper motor
                # is disabled anyway); the real command went to the gripper driver.
                if self._gripper_of(prefix) is not None:
                    cmd.gripper_pos = 0.0
                arm.set_eef_cmd(cmd)
        else:
            # Joint mode (including teach mode): use joint commands
            left_cmd = self._left_cmd_buffer
            left_pos = left_cmd.pos()
            for i, key in enumerate(self._left_action_keys):
                left_pos[i] = action.get(key, left_pos[i])
            left_gpos = action.get(self._left_gripper_key)
            if left_gpos is not None and not self._write_gripper_pos("left", float(left_gpos)):
                left_cmd.gripper_pos = float(left_gpos)
            if self._gripper_of("left") is not None:
                left_cmd.gripper_pos = 0.0
            self.left_arm.set_joint_cmd(left_cmd)

            right_cmd = self._right_cmd_buffer
            right_pos = right_cmd.pos()
            for i, key in enumerate(self._right_action_keys):
                right_pos[i] = action.get(key, right_pos[i])
            right_gpos = action.get(self._right_gripper_key)
            if right_gpos is not None and not self._write_gripper_pos("right", float(right_gpos)):
                right_cmd.gripper_pos = float(right_gpos)
            if self._gripper_of("right") is not None:
                right_cmd.gripper_pos = 0.0
            self.right_arm.set_joint_cmd(right_cmd)

        return action

    @staticmethod
    def _ease_in_out_quad(t: float) -> float:
        """Smooth easing function used for joint interpolation."""
        tt = t * 2.0
        if tt < 1.0:
            return (tt * tt) / 2.0
        tt -= 1.0
        return -(tt * (tt - 2.0) - 1.0) / 2.0

    def move_joint_trajectory(
        self,
        target_joint_poses: (dict[str, Sequence[float]] | Sequence[dict[str, Sequence[float]]]),
        durations: float | Sequence[float],
        *,
        easing: str = "ease_in_out_quad",
        steps_per_segment: int | None = None,
    ) -> None:
        """Move both arms smoothly towards the provided joint targets.

        Uses send_action to send interpolated commands step by step, ensuring
        both arms move synchronously in the same loop iteration.

        Args:
            target_joint_poses: A dictionary with "left" and "right" keys (each a
                sequence of 6 or 7 joint values including the gripper) or a
                sequence of such dictionaries to execute multiple segments.
            durations: Duration in seconds for the corresponding target poses.
            easing: Easing profile to apply ("ease_in_out_quad" or "linear").
            steps_per_segment: Optional fixed number of interpolation steps per
                segment. When omitted the controller's ``controller_dt`` is used
                to compute the number of steps from the duration.

        Raises:
            DeviceNotConnectedError: If the robot is not connected.
            ValueError: If inputs are malformed.
        """
        if not self._is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")

        trajectory = [target_joint_poses] if isinstance(target_joint_poses, dict) else list(target_joint_poses)

        segment_durations = [float(durations)] if isinstance(durations, (int, float)) else [float(d) for d in durations]

        if len(trajectory) != len(segment_durations):
            raise ValueError("target_joint_poses and durations must have the same length")

        # Determine controller timestep (fallback to 10 ms if unavailable)
        controller_dt = getattr(self.config, "interpolation_controller_dt", 0.01)

        # Fetch the current joint positions as starting state
        def _get_current_state() -> tuple[np.ndarray, np.ndarray]:
            left_state = self.left_arm.get_joint_state()
            right_state = self.right_arm.get_joint_state()
            left = np.concatenate([left_state.pos().copy(), [self._read_gripper_pos("left", left_state.gripper_pos)]])
            right = np.concatenate(
                [right_state.pos().copy(), [self._read_gripper_pos("right", right_state.gripper_pos)]]
            )
            return left, right

        current_left, current_right = _get_current_state()

        def _parse_target(
            segment: dict[str, Sequence[float]],
            default_left: np.ndarray,
            default_right: np.ndarray,
        ) -> tuple[np.ndarray, np.ndarray]:
            if not {"left", "right"}.issubset(segment):
                raise ValueError("Each segment must contain both 'left' and 'right' targets")

            def _to_array(values: Sequence[float], default: np.ndarray) -> np.ndarray:
                arr = np.asarray(values, dtype=np.float64)
                if arr.shape[0] not in (6, 7):
                    raise ValueError("Each arm target must provide 6 joint values (+ optional gripper)")
                if arr.shape[0] == 6:
                    arr = np.concatenate([arr, [default[-1]]])
                return arr

            left_target = _to_array(segment["left"], default_left)
            right_target = _to_array(segment["right"], default_right)
            return left_target, right_target

        def _apply_easing(alpha: float) -> float:
            alpha = np.clip(alpha, 0.0, 1.0)
            if easing == "ease_in_out_quad":
                return self._ease_in_out_quad(alpha)
            if easing == "linear":
                return alpha
            raise ValueError(f"Unsupported easing profile: {easing}")

        # Pre-store action keys for joint mode (avoid string formatting in loop)
        left_joint_keys = [f"left_joint_{i + 1}.pos" for i in range(6)]
        right_joint_keys = [f"right_joint_{i + 1}.pos" for i in range(6)]

        try:
            for segment, duration in zip(trajectory, segment_durations, strict=True):
                target_left, target_right = _parse_target(segment, current_left, current_right)

                if duration <= 0:
                    action = dict(zip(left_joint_keys, target_left[:6].tolist(), strict=True))
                    action.update(dict(zip(right_joint_keys, target_right[:6].tolist(), strict=True)))
                    action["left_gripper.pos"] = float(target_left[6])
                    action["right_gripper.pos"] = float(target_right[6])
                    self.send_action(action)
                    current_left, current_right = target_left, target_right
                    continue

                steps = (
                    steps_per_segment
                    if steps_per_segment is not None
                    else max(1, int(math.ceil(duration / controller_dt)))
                )

                for step in range(1, steps + 1):
                    progress = step / steps
                    ratio = _apply_easing(progress)
                    interp_left = current_left + (target_left - current_left) * ratio
                    interp_right = current_right + (target_right - current_right) * ratio

                    action = dict(zip(left_joint_keys, interp_left[:6].tolist(), strict=True))
                    action.update(dict(zip(right_joint_keys, interp_right[:6].tolist(), strict=True)))
                    action["left_gripper.pos"] = float(interp_left[6])
                    action["right_gripper.pos"] = float(interp_right[6])

                    self.send_action(action)
                    time.sleep(duration / steps if steps_per_segment else controller_dt)

                current_left, current_right = target_left, target_right
        except KeyboardInterrupt:
            self.logger.warn("Joint trajectory interrupted by user. Holding current pose.")

    def move_eef_trajectory(
        self,
        target_eef_poses: (dict[str, Sequence[float]] | Sequence[dict[str, Sequence[float]]]),
        durations: float | Sequence[float],
        *,
        easing: str = "linear",
        steps_per_segment: int | None = None,
    ) -> None:
        """Move both arms smoothly towards the provided EEF targets (Cartesian mode).

        Uses send_action to send interpolated commands step by step, ensuring
        both arms move synchronously in the same loop iteration.

        Args:
            target_eef_poses: A dictionary with "left" and "right" keys (each a
                sequence of 6 or 7 values for EEF pose + optional gripper) or a
                sequence of such dictionaries to execute multiple segments.
            durations: Duration in seconds for the corresponding target poses.
            easing: Easing profile to apply ("ease_in_out_quad" or "linear").
            steps_per_segment: Optional fixed number of interpolation steps per
                segment. When omitted the controller's ``controller_dt`` is used
                to compute the number of steps from the duration.

        Raises:
            DeviceNotConnectedError: If the robot is not connected.
            ValueError: If inputs are malformed or not in Cartesian mode.
        """
        if not self._is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")

        if self.config.control_mode != BiARX5ControlMode.CARTESIAN_CONTROL:
            raise ValueError("move_eef_trajectory requires CARTESIAN_CONTROL mode")

        trajectory = [target_eef_poses] if isinstance(target_eef_poses, dict) else list(target_eef_poses)

        segment_durations = [float(durations)] if isinstance(durations, (int, float)) else [float(d) for d in durations]

        if len(trajectory) != len(segment_durations):
            raise ValueError("target_eef_poses and durations must have the same length")

        # Determine controller timestep (fallback to 10 ms if unavailable)
        controller_dt = getattr(self.config, "interpolation_controller_dt", 0.01)

        # Fetch the current EEF positions as starting state
        def _get_current_state() -> tuple[np.ndarray, np.ndarray]:
            left_state = self.left_arm.get_eef_state()
            right_state = self.right_arm.get_eef_state()
            left = np.concatenate(
                [left_state.pose_6d().copy(), [self._read_gripper_pos("left", left_state.gripper_pos)]]
            )
            right = np.concatenate(
                [right_state.pose_6d().copy(), [self._read_gripper_pos("right", right_state.gripper_pos)]]
            )
            return left, right

        current_left, current_right = _get_current_state()

        def _parse_target(
            segment: dict[str, Sequence[float]],
            default_left: np.ndarray,
            default_right: np.ndarray,
        ) -> tuple[np.ndarray, np.ndarray]:
            if not {"left", "right"}.issubset(segment):
                raise ValueError("Each segment must contain both 'left' and 'right' targets")

            def _to_array(values: Sequence[float], default: np.ndarray) -> np.ndarray:
                arr = np.asarray(values, dtype=np.float64)
                if arr.shape[0] not in (6, 7):
                    raise ValueError("Each arm target must provide 6 EEF values (+ optional gripper)")
                if arr.shape[0] == 6:
                    arr = np.concatenate([arr, [default[-1]]])
                return arr

            left_target = _to_array(segment["left"], default_left)
            right_target = _to_array(segment["right"], default_right)
            return left_target, right_target

        def _apply_easing(alpha: float) -> float:
            alpha = np.clip(alpha, 0.0, 1.0)
            if easing == "ease_in_out_quad":
                return self._ease_in_out_quad(alpha)
            if easing == "linear":
                return alpha
            raise ValueError(f"Unsupported easing profile: {easing}")

        try:
            for segment, duration in zip(trajectory, segment_durations, strict=True):
                target_left, target_right = _parse_target(segment, current_left, current_right)

                if duration <= 0:
                    action = dict(zip(self._left_action_keys, target_left[:6].tolist(), strict=True))
                    action[self._left_gripper_key] = float(target_left[6])
                    action.update(dict(zip(self._right_action_keys, target_right[:6].tolist(), strict=True)))
                    action[self._right_gripper_key] = float(target_right[6])
                    self.send_action(action)
                    current_left, current_right = target_left, target_right
                    continue

                steps = (
                    steps_per_segment
                    if steps_per_segment is not None
                    else max(1, int(math.ceil(duration / controller_dt)))
                )

                for step in range(1, steps + 1):
                    progress = step / steps
                    ratio = _apply_easing(progress)
                    interp_left = current_left + (target_left - current_left) * ratio
                    interp_right = current_right + (target_right - current_right) * ratio

                    action = dict(zip(self._left_action_keys, interp_left[:6].tolist(), strict=True))
                    action[self._left_gripper_key] = float(interp_left[6])
                    action.update(dict(zip(self._right_action_keys, interp_right[:6].tolist(), strict=True)))
                    action[self._right_gripper_key] = float(interp_right[6])

                    self.send_action(action)
                    time.sleep(duration / steps if steps_per_segment else controller_dt)

                current_left, current_right = target_left, target_right
        except KeyboardInterrupt:
            self.logger.warn("EEF trajectory interrupted by user. Holding current pose.")

    def disconnect(self):
        if not self._is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")

        # Open external grippers before the arms return home so the jaws get out
        # of the way while the arms move (mirrors bi_flexiv_rizon4_rt).
        for side, gripper, use_gripper in [
            ("left", self._left_gripper, self.config.left_use_gripper),
            ("right", self._right_gripper, self.config.right_use_gripper),
        ]:
            if gripper and use_gripper:
                try:
                    gripper.set_gripper_position(1.0)
                    self.logger.info(f"{side} gripper: open command sent.")
                except Exception as e:
                    self.logger.warn(f"{side} gripper open command failed (non-fatal): {e}")

        try:
            self.logger.info("Disconnecting arms...")
            self.smooth_go_home(easing="ease_in_out_quad")  # Auto-calculated duration
            # Set both arms to damping
            self.left_arm.set_to_damping()
            self.right_arm.set_to_damping()
            self.logger.info("✅ Both arms disconnected successfully")
        except KeyboardInterrupt:
            self.logger.warn("Disconnect interrupted. Forcing damping mode on both arms...")
            self.left_arm.set_to_damping()
            self.right_arm.set_to_damping()
            self.logger.info("✅ Both arms set to damping mode for safety")
        except Exception as e:
            self.logger.warn(f"Failed to disconnect arms: {e}")

        # Disconnect external grippers.
        for side, gripper, use_gripper in [
            ("left", self._left_gripper, self.config.left_use_gripper),
            ("right", self._right_gripper, self.config.right_use_gripper),
        ]:
            if gripper and use_gripper:
                try:
                    gripper.disconnect()
                except Exception as e:
                    self.logger.warn(f"{side} gripper disconnect error: {e}")

        self._disconnect_cameras_parallel()

        # Destroy arm objects
        self.left_arm = None
        self.right_arm = None

        self._is_connected = False
        self.logger.info(f"{self} disconnected.")

    def set_log_level(self, level: str):
        """Set robot log level

        Args:
            level: Log level string, supports: TRACE, DEBUG, INFO, WARNING, ERROR, CRITICAL, OFF
        """
        log_level_map = {
            "TRACE": arx5.LogLevel.TRACE,
            "DEBUG": arx5.LogLevel.DEBUG,
            "INFO": arx5.LogLevel.INFO,
            "WARNING": arx5.LogLevel.WARNING,
            "ERROR": arx5.LogLevel.ERROR,
            "CRITICAL": arx5.LogLevel.CRITICAL,
            "OFF": arx5.LogLevel.OFF,
        }

        if level.upper() not in log_level_map:
            raise ValueError(f"Invalid log level: {level}. Supported levels: {list(log_level_map.keys())}")

        log_level = log_level_map[level.upper()]

        if self.left_arm is not None:
            self.left_arm.set_log_level(log_level)
        if self.right_arm is not None:
            self.right_arm.set_log_level(log_level)

    def reset_to_initial_position(self) -> None:
        """Drive both arms back to the start pose (blocking).

        The shared Cartesian teleop and record loops call this on a reset
        trigger (keyboard Space, or BiPico4's A button), and re-sync the
        teleoperator from ``get_current_tcp_pose_quat()`` once it returns.
        ARX5 has no background servo thread, so the trajectory runs inline and
        the loop is standing still for its duration — ``rt_moving`` stays False
        on purpose, otherwise the loops would skip sends they have already
        waited out.
        """
        if not self._is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")
        self.smooth_go_start()
        self._reset_generation += 1

    @property
    def reset_generation(self) -> int:
        """Count of finished resets; the shared loops re-sync teleop when it changes."""
        return self._reset_generation

    def reset_to_home(self):
        """Reset both arms to home position"""
        if self.left_arm is None or self.right_arm is None:
            raise DeviceNotConnectedError(f"{self} is not connected.")

        self.left_arm.reset_to_home()
        self.right_arm.reset_to_home()
        self.logger.info("Both arms reset to home position.")

    def set_to_gravity_compensation_mode(self):
        """Switch from normal position control to gravity compensation mode.

        Uses SDK's set_to_gravity_compensation() which:
        1. Sets kp=0, kd=default (damping only, no position control)
        2. Resets interpolator to current position (important for Cartesian mode)
        """
        if not self._is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")

        if self._is_gravity_compensation_mode:
            self.logger.info("Both arms are already in gravity compensation mode")
            return

        self.logger.info("Switching to gravity compensation mode...")

        # Use SDK's set_to_gravity_compensation() which properly resets the interpolator
        if self._is_joint_control_mode:
            self.logger.info("Switching to gravity compensation mode from joint control mode...")
        elif self._is_cartesian_control_mode:
            self.logger.info("Switching to gravity compensation mode from cartesian control mode...")

        self.left_arm.set_to_gravity_compensation()
        self.right_arm.set_to_gravity_compensation()

        # Update control mode state
        self._is_gravity_compensation_mode = True
        self._is_joint_control_mode = False
        self._is_cartesian_control_mode = False

        self.logger.info("✅ Both arms are now in gravity compensation mode")

    def set_to_normal_position_control(self):
        """Switch from gravity compensation to normal position control mode"""
        if not self._is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")

        self.logger.info("Switching to normal position control mode...")

        is_joint_mode = (
            self.config.control_mode == BiARX5ControlMode.JOINT_CONTROL
            or self.config.control_mode == BiARX5ControlMode.TEACH_MODE
        )

        if self._is_gravity_compensation_mode and is_joint_mode:
            # Reset to default gain
            left_cfg = self.controller_configs["left_config"]
            default_gain = self.left_arm.get_gain()
            default_gain.kp()[:] = left_cfg.default_kp * 0.5
            default_gain.kd()[:] = left_cfg.default_kd * 1.5
            default_gain.gripper_kp = left_cfg.default_gripper_kp
            default_gain.gripper_kd = left_cfg.default_gripper_kd

            self.left_arm.set_gain(default_gain)
            self.right_arm.set_gain(default_gain)

            # Update control mode state
            self._is_joint_control_mode = True
            self._is_cartesian_control_mode = False
            self._is_gravity_compensation_mode = False

            self.logger.info("✅ Both arms are now in normal position control mode")
        elif not self._is_gravity_compensation_mode and is_joint_mode:
            self.logger.info("Both arms are already in normal position control mode")
            return
        else:
            self.logger.warn(f"Can't switch to position control from mode: {self.config.control_mode}")
            return

    def set_to_normal_cartesian_control(self):
        """Switch from gravity compensation to normal cartesian control mode"""
        if not self._is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")

        self.logger.info("Switching to normal cartesian control mode...")

        is_cartesian_mode = self.config.control_mode == BiARX5ControlMode.CARTESIAN_CONTROL

        if self._is_gravity_compensation_mode and is_cartesian_mode:
            # Reset to default gain
            left_cfg = self.controller_configs["left_config"]
            default_gain = self.left_arm.get_gain()
            default_gain.kp()[:] = left_cfg.default_kp
            default_gain.kd()[:] = left_cfg.default_kd
            default_gain.gripper_kp = left_cfg.default_gripper_kp
            default_gain.gripper_kd = left_cfg.default_gripper_kd

            self.left_arm.set_gain(default_gain)
            self.right_arm.set_gain(default_gain)

            # Update control mode state
            self._is_joint_control_mode = False
            self._is_cartesian_control_mode = True
            self._is_gravity_compensation_mode = False

            self.logger.info("✅ Both arms switched from gravity compensation to normal cartesian control mode")
        elif not self._is_gravity_compensation_mode and is_cartesian_mode:
            self.logger.info("Both arms are already in normal cartesian control mode")
            return
        else:
            self.logger.warn(f"Can't switch to cartesian control from mode: {self.config.control_mode}")
            return

    def _calculate_motion_duration(
        self,
        target_left: np.ndarray,
        target_right: np.ndarray,
        min_duration: float = 1.0,
        speed_factor: float = 2.0,
    ) -> float:
        """
        Calculate motion duration based on maximum joint/EEF position error.

        This follows the SDK's reset_to_home logic:
        duration = max(max_pos_error, min_duration)

        Args:
            target_left: Target position for left arm (7 elements: 6 joints/pose + gripper)
            target_right: Target position for right arm (7 elements: 6 joints/pose + gripper)
            min_duration: Minimum duration in seconds (default: 1.0)
            speed_factor: Multiplier for speed adjustment (default: 2.0)

        Returns:
            Calculated duration in seconds
        """
        # Always use Joint space for duration calculation (consistent units in radians)
        # This follows SDK's reset_to_home logic which uses joint position error
        left_state = self.left_arm.get_joint_state()
        right_state = self.right_arm.get_joint_state()
        current_left = np.concatenate([left_state.pos(), [self._read_gripper_pos("left", left_state.gripper_pos)]])
        current_right = np.concatenate([right_state.pos(), [self._read_gripper_pos("right", right_state.gripper_pos)]])

        # Calculate maximum position error across both arms (excluding gripper)
        left_error = np.abs(current_left[:6] - target_left[:6]).max()
        right_error = np.abs(current_right[:6] - target_right[:6]).max()
        max_error = max(left_error, right_error)

        # Duration = max(max_error, min_duration) * speed_factor
        duration = max(max_error, min_duration) * speed_factor
        self.logger.info(f"Calculated motion duration: {duration:.1f} seconds")
        return duration

    def smooth_go_start(self, duration: float | None = None, easing: str = "ease_in_out_quad") -> None:
        """
        Smoothly move both arms to the start position using trajectory interpolation.

        For Joint mode:
        1. Switches to normal position control mode
        2. Moves both arms to start position over the specified duration
        3. Switches back to gravity compensation mode

        For Cartesian mode:
        1. Moves both arms to start EEF position over the specified duration
        (No mode switching needed - already in position control)

        Args:
            duration: Duration in seconds for the movement. If None, automatically
                calculated based on distance to target (like SDK's reset_to_home).
            easing: Easing profile to apply ("ease_in_out_quad" or "linear")

        Raises:
            DeviceNotConnectedError: If the robot is not connected.
        """
        if not self._is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")

        # Calculate duration if not provided
        # Always use Joint space for duration calculation (consistent units in radians)
        if duration is None:
            target = np.array(self._start_position)  # Joint space target
            duration = self._calculate_motion_duration(target, target)

        self.logger.info(f"Smoothly going to start position over {duration:.1f} seconds...")

        if self.config.control_mode == BiARX5ControlMode.CARTESIAN_CONTROL:
            # Cartesian mode: use EEF trajectory
            self.logger.info("Cartesian mode: use EEF trajectory interpolation.")

            # Set current position as command first (required for interpolator)
            left_state = self.left_arm.get_eef_state()
            right_state = self.right_arm.get_eef_state()

            left_cmd = arx5.EEFState(left_state.pose_6d(), left_state.gripper_pos)
            left_cmd.timestamp = self.left_arm.get_timestamp() + 0.01
            self.left_arm.set_eef_cmd(left_cmd)

            right_cmd = arx5.EEFState(right_state.pose_6d(), right_state.gripper_pos)
            right_cmd.timestamp = self.right_arm.get_timestamp() + 0.01
            self.right_arm.set_eef_cmd(right_cmd)

            # Switch to normal cartesian control
            self.set_to_normal_cartesian_control()

            # Prepare start poses for both arms
            start_poses = {
                "left": self._start_position_eef.copy(),
                "right": self._start_position_eef.copy(),
            }

            self.move_eef_trajectory(
                target_eef_poses=start_poses,
                durations=duration,
                easing=easing,
            )
            self.logger.info(f"✅ Successfully going to start position in {self.config.control_mode.value} mode")
        else:
            # Joint mode: use joint trajectory interpolation
            self.logger.info("Joint mode: use joint trajectory interpolation.")

            # First, set current position as target to avoid large position error
            left_state = self.left_arm.get_joint_state()
            right_state = self.right_arm.get_joint_state()

            current_left_cmd = arx5.JointState(self.robot_configs["left_config"].joint_dof)
            current_left_cmd.pos()[:] = left_state.pos()
            current_left_cmd.gripper_pos = left_state.gripper_pos

            current_right_cmd = arx5.JointState(self.robot_configs["right_config"].joint_dof)
            current_right_cmd.pos()[:] = right_state.pos()
            current_right_cmd.gripper_pos = right_state.gripper_pos

            self.left_arm.set_joint_cmd(current_left_cmd)
            self.right_arm.set_joint_cmd(current_right_cmd)

            # Now safe to switch to normal position control
            self.set_to_normal_position_control()

            # Prepare start poses for both arms
            start_poses = {
                "left": self._start_position.copy(),
                "right": self._start_position.copy(),
            }

            # Execute smooth trajectory to start position
            self.move_joint_trajectory(target_joint_poses=start_poses, durations=duration, easing=easing)
            self.logger.info(f"✅ Successfully going to start position in {self.config.control_mode.value} mode")

    def smooth_go_home(self, duration: float | None = None, easing: str = "ease_in_out_quad") -> None:
        """
        Smoothly move both arms to the home position using trajectory interpolation.

        For Joint mode:
        1. Switches to normal position control mode
        2. Moves both arms to home position over the specified duration
        3. Switches back to gravity compensation mode

        For Cartesian mode:
        1. Moves both arms to home EEF position over the specified duration

        Args:
            duration: Duration in seconds for the movement. If None, automatically
                calculated based on distance to target (like SDK's reset_to_home).
            easing: Easing profile to apply ("ease_in_out_quad" or "linear")

        Raises:
            DeviceNotConnectedError: If the robot is not connected.
        """
        if not self._is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")

        # Calculate duration if not provided
        # Always use Joint space for duration calculation (consistent units in radians)
        if duration is None:
            target = np.array(self._home_position)  # Joint space target
            duration = self._calculate_motion_duration(target, target)

        self.logger.info(f"Smoothly returning to home position over {duration:.1f} seconds...")

        if self.config.control_mode == BiARX5ControlMode.CARTESIAN_CONTROL:
            # Cartesian mode: use EEF trajectory
            self.logger.info("Cartesian mode: use EEF trajectory interpolation.")

            # Set current position as command first (required for interpolator)
            left_state = self.left_arm.get_eef_state()
            right_state = self.right_arm.get_eef_state()

            left_cmd = arx5.EEFState(left_state.pose_6d(), left_state.gripper_pos)
            left_cmd.timestamp = self.left_arm.get_timestamp() + 0.01
            self.left_arm.set_eef_cmd(left_cmd)

            right_cmd = arx5.EEFState(right_state.pose_6d(), right_state.gripper_pos)
            right_cmd.timestamp = self.right_arm.get_timestamp() + 0.01
            self.right_arm.set_eef_cmd(right_cmd)

            # Switch to normal cartesian control (if in gravity compensation mode)
            self.set_to_normal_cartesian_control()

            # Prepare home poses for both arms
            home_poses = {
                "left": self._home_position_eef.copy(),
                "right": self._home_position_eef.copy(),
            }

            self.move_eef_trajectory(
                target_eef_poses=home_poses,
                durations=duration,
                easing=easing,
            )
            self.logger.info(f"✅ Successfully returned to home position in {self.config.control_mode.value} mode")
        else:
            # Joint mode: use joint trajectory
            # First, set current position as target to avoid large position error
            left_state = self.left_arm.get_joint_state()
            right_state = self.right_arm.get_joint_state()

            current_left_cmd = arx5.JointState(self.robot_configs["left_config"].joint_dof)
            current_left_cmd.pos()[:] = left_state.pos()
            current_left_cmd.gripper_pos = left_state.gripper_pos

            current_right_cmd = arx5.JointState(self.robot_configs["right_config"].joint_dof)
            current_right_cmd.pos()[:] = right_state.pos()
            current_right_cmd.gripper_pos = right_state.gripper_pos

            self.left_arm.set_joint_cmd(current_left_cmd)
            self.right_arm.set_joint_cmd(current_right_cmd)

            # Now safe to switch to normal position control
            self.set_to_normal_position_control()

            # Prepare home poses for both arms
            home_poses = {
                "left": self._home_position.copy(),
                "right": self._home_position.copy(),
            }

            # Execute smooth trajectory to home position
            self.move_joint_trajectory(target_joint_poses=home_poses, durations=duration, easing=easing)

            # Switch back to gravity compensation mode
            self.set_to_gravity_compensation_mode()

            self.logger.info("✅ Successfully returned to home position and switched to gravity compensation mode")
