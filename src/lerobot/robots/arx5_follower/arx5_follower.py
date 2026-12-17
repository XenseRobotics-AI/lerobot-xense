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
from lerobot.robots.arx5_follower.config_arx5_follower import ARX5ControlMode, ARX5FollowerConfig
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

# External (dataset / teleop) Cartesian schema is unified with Flexiv RT,
# Elite CS66 and Pico4: position + 6D rotation (first two columns of R).
_CARTESIAN_TCP_KEYS = ("tcp.x", "tcp.y", "tcp.z")
_CARTESIAN_R6D_KEYS = ("tcp.r1", "tcp.r2", "tcp.r3", "tcp.r4", "tcp.r5", "tcp.r6")
_CARTESIAN_GRIPPER_KEY = "gripper.pos"


def _euler_pose_to_tcp_6d(pose_xyzrpy: Sequence[float]) -> dict[str, float]:
    """Convert ARX5 SDK's native [x, y, z, roll, pitch, yaw] to the external
    6D-rotation dict {tcp.x, tcp.y, tcp.z, tcp.r1..tcp.r6}."""
    x, y, z, roll, pitch, yaw = (float(v) for v in pose_xyzrpy)
    quat = euler_to_quaternion(roll, pitch, yaw)
    quat = normalize_quaternion(quat, input_format="wxyz")
    r6d = quaternion_to_rotation_6d(float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3]))
    return {
        "tcp.x": x,
        "tcp.y": y,
        "tcp.z": z,
        "tcp.r1": float(r6d[0]),
        "tcp.r2": float(r6d[1]),
        "tcp.r3": float(r6d[2]),
        "tcp.r4": float(r6d[3]),
        "tcp.r5": float(r6d[4]),
        "tcp.r6": float(r6d[5]),
    }


def _tcp_6d_action_to_euler(
    action: dict[str, Any], fallback_xyzrpy: Sequence[float]
) -> tuple[float, float, float, float, float, float]:
    """Pull [x, y, z, roll, pitch, yaw] out of an action dict.

    Primary input schema is the unified Cartesian one — ``tcp.x/y/z`` for
    position and ``tcp.r1..tcp.r6`` (6D rotation, first two columns of R) for
    orientation. Legacy Euler keys (``x/y/z/roll/pitch/yaw``) are also
    accepted so internal helpers like ``move_eef_trajectory`` that interpolate
    in Euler can still feed ``send_action``. Missing keys fall back to
    ``fallback_xyzrpy``.
    """
    x = (
        float(action["tcp.x"])
        if "tcp.x" in action
        else (float(action["x"]) if "x" in action else float(fallback_xyzrpy[0]))
    )
    y = (
        float(action["tcp.y"])
        if "tcp.y" in action
        else (float(action["y"]) if "y" in action else float(fallback_xyzrpy[1]))
    )
    z = (
        float(action["tcp.z"])
        if "tcp.z" in action
        else (float(action["z"]) if "z" in action else float(fallback_xyzrpy[2]))
    )

    if all(k in action for k in _CARTESIAN_R6D_KEYS):
        r6d = np.array([float(action[k]) for k in _CARTESIAN_R6D_KEYS], dtype=np.float64)
        quat_wxyz = rotation_6d_to_quaternion(r6d)
        roll, pitch, yaw = quaternion_to_euler(
            float(quat_wxyz[0]),
            float(quat_wxyz[1]),
            float(quat_wxyz[2]),
            float(quat_wxyz[3]),
        )
    elif any(k in action for k in _CARTESIAN_R6D_KEYS):
        raise ValueError("Incomplete rotation-6D action: expected all of tcp.r1..tcp.r6 together.")
    elif all(k in action for k in ("roll", "pitch", "yaw")):
        roll = float(action["roll"])
        pitch = float(action["pitch"])
        yaw = float(action["yaw"])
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


class ARX5Follower(Robot):
    """
    [Single ARX5 Arm Follower Robot]

    A simplified version of BiARX5 for single-arm operation.
    Suitable for teleoperation with one follower arm.
    """

    config_class = ARX5FollowerConfig
    name = "arx5_follower"

    def __init__(self, config: ARX5FollowerConfig):
        super().__init__(config)
        self.config = config

        # Logger
        self.logger = get_logger("ARX5Follower")

        # Gripper — driver selected by the nested config type (serial vs taccap
        # follower). Both implement the same duck-typed contract the arm relies on.
        self._gripper: Gripper | None = make_gripper_from_config(config.gripper)
        if self._gripper is None:
            self.logger.info("No external gripper configured.")

        # Init arm when connect
        self.arm = None
        self._is_connected = False
        # Count of finished start-pose resets; the shared teleop/record loops
        # re-sync the teleoperator's target when this changes.
        self._reset_generation = 0

        # Control mode state variables
        self._is_joint_control_mode = False
        self._is_cartesian_control_mode = False
        self._is_gravity_compensation_mode = True

        # Use configurable preview time for inference mode (JOINT_CONTROL only)
        # For CARTESIAN_CONTROL, we don't override SDK default (0.1s)
        if self.config.control_mode == ARX5ControlMode.CARTESIAN_CONTROL:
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
        # unified ``tcp.x/y/z + tcp.r1..r6`` 6D-rotation schema (public, used by
        # teleop / record) and these legacy Euler keys via the helper
        # ``_tcp_6d_action_to_euler`` so trajectory helpers keep working. Do
        # NOT use these names in external action dicts — see action_features
        # for the public schema.
        if config.control_mode == ARX5ControlMode.CARTESIAN_CONTROL:
            self._action_keys = [
                "x",
                "y",
                "z",
                "roll",
                "pitch",
                "yaw",
            ]
            self._gripper_key = "gripper_pos"
        else:
            self._action_keys = [f"joint_{i + 1}.pos" for i in range(6)]
            self._gripper_key = "gripper.pos"

        # Pre-allocate command buffers (initialized in connect based on control mode)
        self._cmd_buffer = None  # JointState buffer for joint control
        self._eef_cmd_buffer = None  # EEFState buffer for cartesian control

        # Define home position (all joints at 0, gripper closed)
        self._home_position = self.config.home_position
        self._start_position = self.config.start_position

        # Robot config
        self.robot_config = arx5.RobotConfigFactory.get_instance().get_config(config.arm_model)
        # An external gripper (TacCap / XGripper) means the SDK must not drive CAN
        # motor id 8. The stock X5 preset has gripper_motor_type = DM_J4310; the
        # X5_taccap_rs00 preset is the same arm with gripper_motor_type = NONE and
        # the TacCap URDF that carries the gripper's mass in link6 for gravity
        # compensation.
        if self._gripper is not None and self.robot_config.gripper_motor_type != arx5.MotorType.NONE:
            raise ValueError(
                f"External gripper configured but the ARX5 SDK preset {self.robot_config.robot_model!r} "
                f"still enables the CAN gripper motor (id {self.robot_config.gripper_motor_id}, "
                f"{self.robot_config.gripper_motor_type}). Use a preset with gripper_motor_type = NONE, "
                f"e.g. arm_model: X5_taccap_rs00."
            )
        # Create solver for FK/IK calculations. The preset's urdf_path points at
        # the model matching the arm's end effector (X5_taccap_rs00 ->
        # models/X5_taccap_rs00.urdf).
        urdf_path = self.robot_config.urdf_path
        self._solver = arx5.Arx5Solver(
            urdf_path,
            self.robot_config.joint_dof,
            self.robot_config.joint_pos_min,
            self.robot_config.joint_pos_max,
        )

        if config.control_mode == ARX5ControlMode.CARTESIAN_CONTROL:
            # Convert joint positions to EEF positions using FK
            home_joint_pos = np.array(self._home_position[:6], dtype=np.float64)
            start_joint_pos = np.array(self._start_position[:6], dtype=np.float64)
            # Replace with EEF positions (x, y, z, roll, pitch, yaw, gripper)
            self._home_position_eef = np.concatenate(
                [
                    self._solver.forward_kinematics(home_joint_pos),
                    [self._home_position[6]],  # gripper
                ]
            )
            # For start position: use FK for xyz, but set rpy to 0 for better teleoperation
            # This ensures the end-effector is parallel to XYZ axes
            start_eef_pose = self._solver.forward_kinematics(start_joint_pos)
            start_eef_pose[3:6] = 0.0  # Set roll, pitch, yaw to 0
            self._start_position_eef = np.concatenate(
                [start_eef_pose, [self._start_position[6]]]  # gripper
            )
            self.logger.info(f"EEF home position (FK): {self._home_position}")
            self.logger.info(f"EEF start position (FK with rpy=0): {self._start_position}")

        # Gripper calibration applies to the SDK's own gripper motor only. With an
        # external gripper there is no CAN id 8 to calibrate, and the value would
        # just be inert log noise suggesting otherwise.
        if self._gripper is None:
            self.robot_config.gripper_open_readout = config.gripper_open_readout
            self.logger.info(f"Set gripper_open_readout to: {self.robot_config.gripper_open_readout}")

        # Controller config - select based on control mode
        if config.control_mode == ARX5ControlMode.CARTESIAN_CONTROL:
            controller_type = "cartesian_controller"
            # Cartesian controller requires background_send_recv = True
            use_background = True
        else:
            controller_type = "joint_controller"
            use_background = config.use_multithreading

        self.controller_config = arx5.ControllerConfigFactory.get_instance().get_config(
            controller_type, self.robot_config.joint_dof
        )
        self.logger.info(f"Using {controller_type} for control mode: {config.control_mode.value}")

        # Set controller_dt and default_preview_time
        self.controller_config.controller_dt = config.controller_dt
        # Only override default_preview_time if not CARTESIAN_CONTROL (preserve SDK default 0.1s)
        if self.default_preview_time is not None:
            self.controller_config.default_preview_time = self.default_preview_time

        # Background send/recv setting
        self.controller_config.background_send_recv = use_background

        # External cameras — with taccap_follower auto-discover mode, resolve the
        # wrist camera + GSPS tactile SNs from hardware and inject them into
        # config.cameras before building. observation_features is a
        # cached_property accessed later, so it sees the completed cameras dict.
        if getattr(config, "_taccap_autodiscover", False):
            self._inject_taccap_cameras()
        elif getattr(config, "_serial_autodiscover", False):
            self._inject_serial_gripper_cameras()
        self.cameras = make_cameras_from_configs(config.cameras)
        np.set_printoptions(precision=3, suppress=True)

    @property
    def _gripper_side(self) -> str:
        """The side this arm's gripper reports itself as.

        A single arm has no side of its own, but the gripper does — it is stamped
        on the block in the recipe and burned into the unit's firmware SN. Camera
        keys follow it (``<side>_wrist``), which is what keeps a single-arm
        dataset's schema interchangeable with a bimanual one's.
        """
        return getattr(self.config.gripper, "side", "left")

    def _inject_taccap_cameras(self) -> None:
        """Auto-discover this arm's TacCap wrist + GSPS tactile devices into
        ``config.cameras``. Called only in taccap_follower auto-discover mode."""
        mcu_devices = inject_taccap_cameras(
            self.config.cameras,
            sides=(self._gripper_side,),
            enable_tactile=self.config.gripper.enable_tactile,
            logger=self.logger,
            undistort_wrist=self.config.gripper.undistort_wrist,
            fisheye_balance=self.config.gripper.fisheye_balance,
        )
        # The sweep already resolved the gripper's MCU path; pin it so the
        # driver's connect() skips a second scan of the same bus.
        for found_side, mcu_device in mcu_devices.items():
            adopt_taccap_mcu_device(self._gripper, found_side, mcu_device, self.logger)

    def _inject_serial_gripper_cameras(self) -> None:
        """Same as _inject_taccap_cameras for serial (parallel-jaw) grippers."""
        inject_serial_gripper_cameras(
            self.config.cameras,
            sides=(self._gripper_side,),
            enable_tactile=self.config.gripper.enable_tactile,
            logger=self.logger,
        )

    @property
    def _motors_ft(self) -> dict[str, type]:
        """Return motor features based on control mode."""
        if self.config.control_mode == ARX5ControlMode.CARTESIAN_CONTROL:
            # External Cartesian schema: position + 6D rotation + gripper.
            # Internally the ARX5 SDK still consumes Euler [x, y, z, roll, pitch, yaw],
            # but send_action()/get_observation() do the conversion so datasets and
            # teleop bridges all see the unified 6D representation.
            features: dict[str, type] = dict.fromkeys(_CARTESIAN_TCP_KEYS, float)
            features.update(dict.fromkeys(_CARTESIAN_R6D_KEYS, float))
            features[_CARTESIAN_GRIPPER_KEY] = float
            return features
        else:
            # Joint mode (including teach mode): 6 joints + gripper
            joint_names = [f"joint_{i}" for i in range(1, 7)] + ["gripper"]
            return {f"{joint}.pos": float for joint in joint_names}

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
        return self._is_connected and self.arm is not None and all(cam.is_connected for cam in self.cameras.values())

    def is_gravity_compensation_mode(self) -> bool:
        """Check if robot is currently in gravity compensation mode"""
        if not self._is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")
        return self._is_gravity_compensation_mode

    def is_joint_control_mode(self) -> bool:
        """Check if robot is currently in position control mode"""
        if not self._is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")
        return self._is_joint_control_mode

    def is_cartesian_control_mode(self) -> bool:
        """Check if robot is currently in cartesian control mode"""
        if not self._is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")
        return self._is_cartesian_control_mode

    def connect(self, calibrate: bool = False, go_to_start: bool = True) -> None:
        if self._is_connected:
            raise DeviceAlreadyConnectedError(f"{self} already connected, do not run `robot.connect()` twice.")

        try:
            self.logger.info(f"Creating arm controller (mode: {self.config.control_mode.value})...")
            if self.config.control_mode == ARX5ControlMode.CARTESIAN_CONTROL:
                self.arm = arx5.Arx5CartesianController(
                    self.robot_config,
                    self.controller_config,
                    self.config.arm_port,
                )
            else:
                # Joint control or Teach mode
                self.arm = arx5.Arx5JointController(
                    self.robot_config,
                    self.controller_config,
                    self.config.arm_port,
                )
            time.sleep(0.5)
            self.logger.info(f"✅ Arm controller created successfully ({type(self.arm).__name__})")
            self.logger.info(f"preview_time: {self.controller_config.default_preview_time}")
            # Verify SDK is using the correct gripper_open_readout
            sdk_robot_config = self.arm.get_robot_config()
            self.logger.info(f"SDK gripper_open_readout: {sdk_robot_config.gripper_open_readout}")
        except Exception as e:
            self.logger.error(f"Failed to create robot controller: {e}")
            self.arm = None
            raise e

        self._is_connected = True
        # Set log level
        self.set_log_level(self.config.log_level)

        # Connect the external gripper before cameras: the wrist fisheye
        # intrinsics are read off the gripper's MCU while it is open, and the
        # camera needs them before building its remap tables.
        if self._gripper is not None:
            self.logger.info(f"Connecting gripper ({type(self._gripper).__name__})...")
            self._gripper.connect()
        attach_wrist_fisheye_calibration(self.cameras, {self._gripper_side: self._gripper}, self.logger)

        # Reset to home using SDK method
        self.reset_to_home()

        # Set gravity compensation gain
        self.set_to_gravity_compensation_mode()

        # Connect cameras
        for cam in self.cameras.values():
            cam.connect()

        # Initialize command buffer for optimized send_action
        if self.config.control_mode == ARX5ControlMode.CARTESIAN_CONTROL:
            self._eef_cmd_buffer = arx5.EEFState()
            self._cmd_buffer = None  # Not used in cartesian mode
        else:
            self._cmd_buffer = arx5.JointState(self.robot_config.joint_dof)
            self._eef_cmd_buffer = None  # Not used in joint mode

        # Go to start position, ready for data collection or inference
        self.logger.info("ARX5 Follower Robot connected.")
        if go_to_start:
            self.smooth_go_start(duration=2.0)
            self.logger.info("✅ Robot go to start position, arm is now in gravity compensation mode")
        else:
            self.logger.info("Robot go to home position, arm is now in gravity compensation mode")

        gain = self.arm.get_gain()
        self.logger.info(f"Current arm gain: {gain.kp()}, {gain.kd()}, {gain.gripper_kp}, {gain.gripper_kd}")

        if self.config.inference_mode:
            if self.config.control_mode == ARX5ControlMode.CARTESIAN_CONTROL:
                self.set_to_normal_cartesian_control()
                self.logger.info("✅ Robot is now in cartesian control mode for inference")
            elif self.config.control_mode == ARX5ControlMode.JOINT_CONTROL:
                self.set_to_normal_position_control()
                self.logger.info("✅ Robot is now in joint position control mode for inference")
            else:
                self.logger.error(f"Invalid inference time control mode: {self.config.control_mode.value}")
                raise ValueError(f"Invalid inference time control mode: {self.config.control_mode.value}")
            self.logger.info(
                f"✅ Robot is now connected and ready for inference in {self.config.control_mode.value} mode."
            )
        else:  # in teleoperation mode
            if self.config.control_mode == ARX5ControlMode.CARTESIAN_CONTROL:
                self.set_to_normal_cartesian_control()
                self.logger.info("✅ Robot is now in gravity compensation mode for teleoperation")
            elif self.config.control_mode == ARX5ControlMode.JOINT_CONTROL:
                self.set_to_normal_position_control()
                self.logger.info("✅ Robot is now in position control mode for teleoperation")
            elif self.config.control_mode == ARX5ControlMode.TEACH_MODE:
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
        """
        ARX5 does not need to calibrate in runtime, skip...
        """
        self.logger.info("ARX5 does not need to calibrate in runtime, skip...")
        return self.is_connected

    def calibrate(self) -> None:
        """ARX5 does not need to calibrate in runtime, skip..."""
        self.logger.info("ARX5 does not need to calibrate in runtime, skip...")
        return

    def configure(self) -> None:
        """
        ARX5 does not need to configure in runtime, skip...
        """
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

    def get_start_eef_pose(self) -> np.ndarray:
        if not self._is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")
        if self.config.control_mode != ARX5ControlMode.CARTESIAN_CONTROL:
            raise ValueError("get_start_eef_pose requires CARTESIAN_CONTROL mode")
        return self._start_position_eef

    def _read_gripper_pos(self, sdk_gripper_pos: float) -> float:
        """Normalized [0, 1] gripper position: external gripper if present, else SDK readout."""
        if self._gripper is not None and getattr(self._gripper, "is_connected", False):
            return float(self._gripper.get_gripper_position())
        return float(sdk_gripper_pos)

    def _write_gripper_pos(self, value: float) -> bool:
        """Send a normalized [0, 1] gripper command to the external gripper.

        Returns True when the command was routed to an external gripper, False
        when the arm's own SDK gripper motor should handle it.
        """
        if self._gripper is None:
            return False
        if not getattr(self._gripper, "is_connected", False):
            return True
        self._gripper.set_gripper_position(float(value))
        return True

    def get_current_tcp_pose_quat(self) -> np.ndarray:
        """Current TCP pose as ``[x, y, z, qw, qx, qy, qz, gripper_pos]``.

        The quaternion flavour ``pico4`` and the shared Cartesian teleop/record
        loops re-sync from (``reset_to_pose(pose[:7], pose[7])``). Derived from
        the SDK's Euler ``pose_6d()`` through the same ZYX conversion
        :func:`_euler_pose_to_tcp_6d` uses for the observation schema.
        """
        if not self._is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")
        if self.config.control_mode != ARX5ControlMode.CARTESIAN_CONTROL:
            raise ValueError("get_current_tcp_pose_quat requires CARTESIAN_CONTROL mode")
        eef_state = self.arm.get_eef_state()
        x, y, z, roll, pitch, yaw = (float(v) for v in np.asarray(eef_state.pose_6d()).reshape(6))
        quat = normalize_quaternion(euler_to_quaternion(roll, pitch, yaw), input_format="wxyz")
        gripper_pos = self._read_gripper_pos(float(eef_state.gripper_pos))
        return np.array([x, y, z, *quat, gripper_pos], dtype=np.float64)

    def get_current_tcp_pose_euler(self) -> np.ndarray:
        """Current TCP pose in Euler form, including gripper (same as Flexiv / SpaceMouse init).

        Returns:
            ``numpy.ndarray`` of shape ``(7,)``: ``[x, y, z, roll, pitch, yaw, gripper_pos]``.
            Index ``6`` is the live normalized gripper value (external gripper if
            configured, else ``get_eef_state().gripper_pos``), consistent with
            :meth:`get_observation` / :meth:`send_action` under Cartesian mode.
        """
        if not self._is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")
        if self.config.control_mode != ARX5ControlMode.CARTESIAN_CONTROL:
            raise ValueError("get_current_tcp_pose_euler requires CARTESIAN_CONTROL mode")
        eef_state = self.arm.get_eef_state()
        pose_6d = np.asarray(eef_state.pose_6d(), dtype=np.float64).reshape(6)
        gripper_pos = self._read_gripper_pos(float(eef_state.gripper_pos))
        # [x, y, z, roll, pitch, yaw, gripper_pos]
        return np.array([*pose_6d, gripper_pos], dtype=np.float32)

    def get_observation(self) -> dict[str, Any]:
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")

        obs_dict = {}

        if self.config.control_mode == ARX5ControlMode.CARTESIAN_CONTROL:
            # Cartesian mode: SDK returns Euler [x, y, z, roll, pitch, yaw];
            # publish the unified tcp.* + 6D rotation schema.
            eef_state = self.arm.get_eef_state()
            pose_xyzrpy = np.asarray(eef_state.pose_6d(), dtype=np.float64).reshape(6)
            obs_dict.update(_euler_pose_to_tcp_6d(pose_xyzrpy))
            obs_dict[_CARTESIAN_GRIPPER_KEY] = self._read_gripper_pos(float(eef_state.gripper_pos))
        else:
            # Joint mode (including teach mode): get joint state
            joint_state = self.arm.get_joint_state()
            pos = joint_state.pos().copy()
            for i in range(6):  # 6 joints
                obs_dict[f"joint_{i + 1}.pos"] = float(pos[i])
            obs_dict["gripper.pos"] = self._read_gripper_pos(float(joint_state.gripper_pos))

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

        if self.config.control_mode == ARX5ControlMode.CARTESIAN_CONTROL:
            # External schema is tcp.x/y/z + tcp.r1..r6 + gripper.pos; SDK still
            # consumes Euler internally, so translate at the boundary.
            cmd = self._eef_cmd_buffer
            pose_xyzrpy = cmd.pose_6d()
            fallback = [float(pose_xyzrpy[i]) for i in range(6)]
            x, y, z, roll, pitch, yaw = _tcp_6d_action_to_euler(action, fallback)
            pose_xyzrpy[0] = x
            pose_xyzrpy[1] = y
            pose_xyzrpy[2] = z
            pose_xyzrpy[3] = roll
            pose_xyzrpy[4] = pitch
            pose_xyzrpy[5] = yaw
            # Accept either the unified key ("gripper.pos") or the legacy one
            # ("gripper_pos") used by internal trajectory helpers.
            gpos = None
            if _CARTESIAN_GRIPPER_KEY in action:
                gpos = float(action[_CARTESIAN_GRIPPER_KEY])
            elif "gripper_pos" in action:
                gpos = float(action["gripper_pos"])
            if gpos is not None and not self._write_gripper_pos(gpos):
                cmd.gripper_pos = gpos
            # External gripper: keep the SDK command at 0 (its gripper motor is
            # disabled anyway); the real command went to the gripper driver.
            if self._gripper is not None:
                cmd.gripper_pos = 0.0
            self.arm.set_eef_cmd(cmd)
        else:
            # Joint mode (including teach mode): use joint command
            cmd = self._cmd_buffer
            pos = cmd.pos()
            for i, key in enumerate(self._action_keys):
                pos[i] = action.get(key, pos[i])
            gpos = action.get(self._gripper_key)
            if gpos is not None and not self._write_gripper_pos(float(gpos)):
                cmd.gripper_pos = float(gpos)
            if self._gripper is not None:
                cmd.gripper_pos = 0.0
            # Debug: Print commands before sending
            # print(
            #     f"Arm command - pos: {cmd.pos()}, gripper: {cmd.gripper_pos}"
            # )
            self.arm.set_joint_cmd(cmd)
        # Return the input action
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
        target_joint_poses: Sequence[float] | Sequence[Sequence[float]],
        durations: float | Sequence[float],
        *,
        easing: str = "ease_in_out_quad",
        steps_per_segment: int | None = None,
    ) -> None:
        """Move the arm smoothly towards the provided joint targets.

        Uses send_action to send interpolated commands step by step.

        Args:
            target_joint_poses: A sequence of 6 or 7 joint values (including gripper)
                or a sequence of such sequences to execute multiple segments.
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

        # Normalize input to list of targets
        if isinstance(target_joint_poses[0], (int, float)):
            trajectory = [target_joint_poses]
        else:
            trajectory = list(target_joint_poses)

        segment_durations = [float(durations)] if isinstance(durations, (int, float)) else [float(d) for d in durations]

        if len(trajectory) != len(segment_durations):
            raise ValueError("target_joint_poses and durations must have the same length")

        # Determine controller timestep (fallback to 10 ms if unavailable)
        controller_dt = getattr(self.config, "interpolation_controller_dt", 0.01)

        # Fetch the current joint position as starting state
        def _get_current_state() -> np.ndarray:
            state = self.arm.get_joint_state()
            return np.concatenate([state.pos().copy(), [self._read_gripper_pos(state.gripper_pos)]])

        current = _get_current_state()

        def _parse_target(values: Sequence[float], default: np.ndarray) -> np.ndarray:
            arr = np.asarray(values, dtype=np.float64)
            if arr.shape[0] not in (6, 7):
                raise ValueError("Target must provide 6 or 7 joint values")
            if arr.shape[0] == 6:
                arr = np.concatenate([arr, [default[-1]]])
            return arr

        def _apply_easing(alpha: float) -> float:
            alpha = np.clip(alpha, 0.0, 1.0)
            if easing == "ease_in_out_quad":
                return self._ease_in_out_quad(alpha)
            if easing == "linear":
                return alpha
            raise ValueError(f"Unsupported easing profile: {easing}")

        try:
            for segment, duration in zip(trajectory, segment_durations, strict=True):
                target = _parse_target(segment, current)

                if duration <= 0:
                    action = dict(zip(self._action_keys, target[:6].tolist(), strict=True))
                    action[self._gripper_key] = float(target[6])
                    self.send_action(action)
                    current = target
                    continue

                steps = (
                    steps_per_segment
                    if steps_per_segment is not None
                    else max(1, int(math.ceil(duration / controller_dt)))
                )

                for step in range(1, steps + 1):
                    progress = step / steps
                    ratio = _apply_easing(progress)
                    interp = current + (target - current) * ratio

                    action = dict(zip(self._action_keys, interp[:6].tolist(), strict=True))
                    action[self._gripper_key] = float(interp[6])

                    self.send_action(action)
                    time.sleep(duration / steps if steps_per_segment else controller_dt)

                current = target
        except KeyboardInterrupt:
            self.logger.warn("Joint trajectory interrupted by user. Holding current pose.")

    def move_eef_trajectory(
        self,
        target_eef_poses: Sequence[float] | Sequence[Sequence[float]],
        durations: float | Sequence[float],
        *,
        easing: str = "linear",
        steps_per_segment: int | None = None,
    ) -> None:
        """Move the arm smoothly towards the provided EEF targets (Cartesian mode).

        Uses send_action to send interpolated commands step by step.

        Args:
            target_eef_poses: A sequence of 6 or 7 values (x,y,z,roll,pitch,yaw + optional gripper)
                or a sequence of such sequences to execute multiple segments.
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

        if self.config.control_mode != ARX5ControlMode.CARTESIAN_CONTROL:
            raise ValueError("move_eef_trajectory requires CARTESIAN_CONTROL mode")

        # Normalize input to list of targets
        trajectory = [target_eef_poses] if isinstance(target_eef_poses[0], (int, float)) else list(target_eef_poses)

        segment_durations = [float(durations)] if isinstance(durations, (int, float)) else [float(d) for d in durations]

        if len(trajectory) != len(segment_durations):
            raise ValueError("target_eef_poses and durations must have the same length")

        # Determine controller timestep (fallback to 10 ms if unavailable)
        controller_dt = getattr(self.config, "interpolation_controller_dt", 0.01)

        # Fetch the current EEF position as starting state
        def _get_current_state() -> np.ndarray:
            state = self.arm.get_eef_state()
            return np.concatenate([state.pose_6d().copy(), [self._read_gripper_pos(state.gripper_pos)]])

        current = _get_current_state()

        def _parse_target(values: Sequence[float], default: np.ndarray) -> np.ndarray:
            arr = np.asarray(values, dtype=np.float64)
            if arr.shape[0] not in (6, 7):
                raise ValueError("Target must provide 6 EEF values (+ optional gripper)")
            if arr.shape[0] == 6:
                arr = np.concatenate([arr, [default[-1]]])
            return arr

        def _apply_easing(alpha: float) -> float:
            alpha = np.clip(alpha, 0.0, 1.0)
            if easing == "ease_in_out_quad":
                return self._ease_in_out_quad(alpha)
            if easing == "linear":
                return alpha
            raise ValueError(f"Unsupported easing profile: {easing}")

        try:
            for segment, duration in zip(trajectory, segment_durations, strict=True):
                target = _parse_target(segment, current)

                if duration <= 0:
                    action = dict(zip(self._action_keys, target[:6].tolist(), strict=True))
                    action[self._gripper_key] = float(target[6])
                    self.send_action(action)
                    current = target
                    continue

                steps = (
                    steps_per_segment
                    if steps_per_segment is not None
                    else max(1, int(math.ceil(duration / controller_dt)))
                )

                for step in range(1, steps + 1):
                    progress = step / steps
                    ratio = _apply_easing(progress)
                    interp = current + (target - current) * ratio

                    action = dict(zip(self._action_keys, interp[:6].tolist(), strict=True))
                    action[self._gripper_key] = float(interp[6])

                    self.send_action(action)
                    time.sleep(duration / steps if steps_per_segment else controller_dt)

                current = target

        except KeyboardInterrupt:
            self.logger.warn("EEF trajectory interrupted by user. Holding current pose.")

    def disconnect(self):
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")

        # Open the external gripper before the arm returns home so the jaws get
        # out of the way while the arm moves.
        if self._gripper is not None:
            try:
                self._gripper.set_gripper_position(1.0)
                self.logger.info("Gripper: open command sent.")
            except Exception as e:
                self.logger.warn(f"Gripper open command failed (non-fatal): {e}")

        # Reset to home and set to damping mode for safety
        try:
            self.logger.info("Disconnecting arm...")
            self.reset_to_home()
            self.arm.set_to_damping()
            self.logger.info("✅ Arm disconnected successfully")
        except KeyboardInterrupt:
            self.logger.warn("Disconnect interrupted by user. Setting to damping mode...")
            self.arm.set_to_damping()
            self.logger.info("✅ Arm set to damping mode for safety")
        except Exception as e:
            self.logger.warn(f"Arm disconnect failed: {e}")

        # Disconnect the external gripper.
        if self._gripper is not None:
            try:
                self._gripper.disconnect()
            except Exception as e:
                self.logger.warn(f"Gripper disconnect error: {e}")

        # Disconnect cameras
        for cam in self.cameras.values():
            cam.disconnect()

        # Destroy arm object - this triggers SDK cleanup
        self.arm = None
        self._is_connected = False
        self.logger.info(f"{self} disconnected.")

    def set_log_level(self, level: str):
        """Set robot log level

        Args:
            level: Log level string, supports: TRACE, DEBUG, INFO, WARNING, ERROR, CRITICAL, OFF
        """
        # Convert string to LogLevel enum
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

        # Set log level for arm if connected
        if self.arm is not None:
            self.arm.set_log_level(log_level)

    def reset_to_initial_position(self) -> None:
        """Drive the arm back to the start pose (blocking).

        The shared Cartesian teleop and record loops call this on a reset
        trigger, then re-sync the teleoperator from
        ``get_current_tcp_pose_quat()``. ARX5 has no background servo thread, so
        the trajectory runs inline and ``rt_moving`` stays False on purpose.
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
        """Reset arm to home position"""
        if self.arm is None:
            raise DeviceNotConnectedError(f"{self} is not connected.")
        self.arm.reset_to_home()
        self.logger.info("Arm reset to home position.")

    def set_to_gravity_compensation_mode(self):
        """Switch from normal position control or cartesian control to gravity compensation mode.

        Uses SDK's set_to_gravity_compensation() which:
        1. Sets kp=0, kd=default (damping only, no position control)
        2. Resets interpolator to current position (important for Cartesian mode)
        3. Gravity compensation is handled by SDK if controller_config.gravity_compensation=True
        """
        if not self._is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")

        if self._is_gravity_compensation_mode:
            self.logger.info("Arm is already in gravity compensation mode")
            return

        self.logger.info("Switching to gravity compensation mode...")

        # Use SDK's set_to_gravity_compensation() which properly resets the interpolator
        if self._is_joint_control_mode:
            self.logger.info("Switching to gravity compensation mode from joint control mode...")
        elif self._is_cartesian_control_mode:
            self.logger.info("Switching to gravity compensation mode from cartesian control mode...")

        self.arm.set_to_gravity_compensation()
        # Update control mode state
        self._is_gravity_compensation_mode = True
        self._is_joint_control_mode = False
        self._is_cartesian_control_mode = False

        self.logger.info("✅ Arm is now in gravity compensation mode.")

    def set_to_normal_position_control(self):
        """Switch from gravity compensation to normal position control or cartesian control mode"""
        if not self._is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")

        self.logger.info("Switching to normal position control mode...")

        is_joint_mode = (
            self.config.control_mode == ARX5ControlMode.JOINT_CONTROL
            or self.config.control_mode == ARX5ControlMode.TEACH_MODE
        )

        if self._is_gravity_compensation_mode and is_joint_mode:
            # Reset to default gain
            default_gain = self.arm.get_gain()
            default_gain.kp()[:] = self.controller_config.default_kp * 0.5
            default_gain.kd()[:] = self.controller_config.default_kd * 1.5
            default_gain.gripper_kp = self.controller_config.default_gripper_kp
            default_gain.gripper_kd = self.controller_config.default_gripper_kd

            self.arm.set_gain(default_gain)

            # Update control mode state
            self._is_joint_control_mode = True
            self._is_cartesian_control_mode = False
            self._is_gravity_compensation_mode = False
            self.logger.info("✅ Arm is now in normal position control mode")
        elif not self._is_gravity_compensation_mode and is_joint_mode:
            self.logger.info("Arm is already in normal position control mode")
            return
        else:
            self.logger.warn(
                f"Can't switch to normal position control mode from current mode: {self.config.control_mode}"
            )
            return

    def set_to_normal_cartesian_control(self):
        """Switch from gravity compensation to normal cartesian control mode"""
        if not self._is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")

        self.logger.info("Switching to normal cartesian control mode...")

        is_cartesian_mode = self.config.control_mode == ARX5ControlMode.CARTESIAN_CONTROL

        if self._is_gravity_compensation_mode and is_cartesian_mode:
            # Reset to default gain
            default_gain = self.arm.get_gain()
            default_gain.kp()[:] = self.controller_config.default_kp
            default_gain.kd()[:] = self.controller_config.default_kd
            default_gain.gripper_kp = self.controller_config.default_gripper_kp
            default_gain.gripper_kd = self.controller_config.default_gripper_kd

            self.arm.set_gain(default_gain)

            # Update control mode state
            self._is_joint_control_mode = False
            self._is_cartesian_control_mode = True
            self._is_gravity_compensation_mode = False

            self.logger.info("✅ Arm is now switch from gravity compensation to normal cartesian control mode")
        elif not self._is_gravity_compensation_mode and is_cartesian_mode:
            self.logger.info("Arm is already in normal cartesian control mode")
            return
        else:
            self.logger.warn(
                f"Can't switch to normal cartesian control mode from current mode: {self.config.control_mode}"
            )
            return

    def _calculate_motion_duration(
        self,
        target: np.ndarray,
        min_duration: float = 0.5,
        speed_factor: float = 2.0,
    ) -> float:
        """
        Calculate motion duration based on maximum joint/EEF position error.

        This follows the SDK's reset_to_home logic:
        duration = max(max_pos_error, min_duration)

        Args:
            target: Target position (7 elements: 6 joints/pose + gripper)
            min_duration: Minimum duration in seconds (default: 1.0)
            speed_factor: Multiplier for speed adjustment (default: 2.0)

        Returns:
            Calculated duration in seconds
        """
        # Always use Joint space for duration calculation (consistent units in radians)
        # This follows SDK's reset_to_home logic which uses joint position error
        state = self.arm.get_joint_state()
        current = np.concatenate([state.pos(), [self._read_gripper_pos(state.gripper_pos)]])

        # Calculate maximum position error (excluding gripper)
        max_error = np.abs(current[:6] - target[:6]).max()

        # Duration = max(max_error, min_duration) * speed_factor
        duration = max(max_error, min_duration) * speed_factor
        self.logger.info(f"Calculated motion duration: {duration:.1f} seconds")
        return duration

    def smooth_go_start(self, duration: float | None = None, easing: str = "ease_in_out_quad") -> None:
        """
        Smoothly move the arm to the start position using trajectory interpolation.

        For Joint mode:
        1. Switches to normal position control mode
        2. Moves the arm to start position over the specified duration
        3. Switches back to gravity compensation mode

        For Cartesian mode:
        1. Moves the arm to start EEF position over the specified duration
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
        if duration is None:
            target = np.array(self._start_position)
            duration = self._calculate_motion_duration(target)

        self.logger.info(f"Smoothly going to start position over {duration:.1f} seconds...")

        if self.config.control_mode == ARX5ControlMode.CARTESIAN_CONTROL:
            # Cartesian mode: use EEF trajectory
            self.logger.info("Cartesian mode: use EEF trajectory interpolation.")
            state = self.arm.get_eef_state()
            current_cmd = arx5.EEFState(state.pose_6d(), state.gripper_pos)
            # Must set a future timestamp (SDK requires timestamp > current_time for interpolation)
            current_cmd.timestamp = self.arm.get_timestamp() + 0.01
            self.arm.set_eef_cmd(current_cmd)

            # Now safe to switch to normal cartesian control
            self.set_to_normal_cartesian_control()

            self.move_eef_trajectory(
                target_eef_poses=self._start_position_eef.copy(),
                durations=duration,
                easing=easing,
            )
            self.logger.info(f"✅ Successfully going to start position in {self.config.control_mode.value} mode")
        else:
            # Joint mode: use joint trajectory interpolation
            self.logger.info("Joint mode: use joint trajectory interpolation.")
            # First, set current position as target to avoid large position error
            state = self.arm.get_joint_state()

            # Set current position as command to avoid SDK protection
            current_cmd = arx5.JointState(self.robot_config.joint_dof)
            current_cmd.pos()[:] = state.pos()
            current_cmd.gripper_pos = state.gripper_pos

            self.arm.set_joint_cmd(current_cmd)

            # Now safe to switch to normal position control
            self.set_to_normal_position_control()

            # Execute smooth trajectory to start position
            self.move_joint_trajectory(
                target_joint_poses=self._start_position.copy(),
                durations=duration,
                easing=easing,
            )
            self.logger.info(f"✅ Successfully going to start position in {self.config.control_mode.value} mode")

    def smooth_go_home(self, duration: float | None = None, easing: str = "ease_in_out_quad") -> None:
        """
        Smoothly move the arm to the home position using trajectory interpolation.

        For Joint mode:
        1. Switches to normal position control mode
        2. Moves the arm to home position over the specified duration
        3. Switches back to gravity compensation mode

        For Cartesian mode:
        1. Moves the arm to home EEF position over the specified duration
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
        if duration is None:
            target = np.array(self._home_position)
            duration = self._calculate_motion_duration(target)

        self.logger.info(f"Smoothly returning to home position over {duration:.1f} seconds...")

        if self.config.control_mode == ARX5ControlMode.CARTESIAN_CONTROL:
            # Cartesian mode: use EEF trajectory
            self.logger.info("Cartesian mode: use EEF trajectory interpolation.")

            # Set current position as command first (required for interpolator)
            state = self.arm.get_eef_state()
            current_cmd = arx5.EEFState(state.pose_6d(), state.gripper_pos)
            current_cmd.timestamp = self.arm.get_timestamp() + 0.01
            self.arm.set_eef_cmd(current_cmd)

            # Switch to normal cartesian control (if in gravity compensation mode)
            self.set_to_normal_cartesian_control()

            self.move_eef_trajectory(
                target_eef_poses=self._home_position_eef.copy(),
                durations=duration,
                easing=easing,
            )
            self.logger.info(f"✅ Successfully returned to home position in {self.config.control_mode.value} mode")
        else:
            # Joint mode: need to switch modes
            # First, set current position as target to avoid large position error
            state = self.arm.get_joint_state()

            # Set current position as command to avoid SDK protection
            current_cmd = arx5.JointState(self.robot_config.joint_dof)
            current_cmd.pos()[:] = state.pos()
            current_cmd.gripper_pos = state.gripper_pos

            self.arm.set_joint_cmd(current_cmd)

            # Now safe to switch to normal position control
            self.set_to_normal_position_control()

            # Execute smooth trajectory to home position
            self.move_joint_trajectory(
                target_joint_poses=self._home_position.copy(),
                durations=duration,
                easing=easing,
            )

            # Switch back to gravity compensation mode (only for joint mode)
            self.set_to_gravity_compensation_mode()
            self.logger.info("✅ Successfully returned to home position and switched to gravity compensation mode")
