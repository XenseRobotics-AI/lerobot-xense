#!/usr/bin/env python

# Copyright 2026 The XenseRobotics Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""Elite CS66 robot integration for LeRobot."""

import importlib
import threading
import time
from contextlib import suppress
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np

from lerobot.cameras.utils import make_cameras_from_configs
from lerobot.grippers import Gripper, command_gripper_position, make_gripper_from_config
from lerobot.grippers.camera_injection import (
    adopt_taccap_mcu_device,
    attach_wrist_fisheye_calibration,
    inject_serial_gripper_cameras,
    inject_taccap_cameras,
)
from lerobot.robots.elite_cs66_rt.config_elite_cs66_rt import (
    EliteCS66RTConfig,
    EliteCS66RTControlMode,
)
from lerobot.robots.elite_cs66_rt.joint_reset import JointReset, joint_sample
from lerobot.robots.elite_cs66_rt.tool_rs485 import (
    EliteToolRS485,
    connect_elite_gripper,
    disconnect_elite_tool_gripper,
)
from lerobot.robots.robot import Robot
from lerobot.utils.errors import DeviceAlreadyConnectedError, DeviceNotConnectedError
from lerobot.utils.robot_utils import (
    best_effort,
    get_logger,
    quaternion_to_euler,
    quaternion_to_rotation_6d,
    rotation_6d_to_quaternion,
)
from lerobot.utils.rotation import Rotation

TCP_POSITION_KEYS = ("tcp.x", "tcp.y", "tcp.z")
TCP_ROTATION_6D_KEYS = ("tcp.r1", "tcp.r2", "tcp.r3", "tcp.r4", "tcp.r5", "tcp.r6")
JOINT_POSITION_KEYS = tuple(f"joint_{i}.pos" for i in range(1, 7))
JOINT_VELOCITY_KEYS = tuple(f"joint_{i}.vel" for i in range(1, 7))
JOINT_EFFORT_KEYS = tuple(f"joint_{i}.effort" for i in range(1, 7))


def _import_elite_sdk():
    try:
        sdk = importlib.import_module("libpyelite")
    except ImportError as exc:
        raise ImportError(
            "libpyelite is not installed in this environment. Build/install its wheel "
            "inside the active LeRobot environment before connecting an Elite CS66 robot."
        ) from exc
    if not hasattr(sdk.EliteDriverConfig, "sender_rt_priority"):
        raise RuntimeError(
            f"Installed libpyelite at {sdk.__file__} lacks sender_rt_priority. "
            "Run ./setup_env.sh --install --elite in the active environment."
        )
    return sdk


def _pose6_to_matrix(pose: np.ndarray) -> np.ndarray:
    """Convert the existing controller pose boundary to native SE(3)."""
    pose = np.asarray(pose, dtype=np.float64)
    if pose.shape != (6,) or not np.isfinite(pose).all():
        raise ValueError("Expected finite six-element controller pose")
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_rotvec(pose[3:]).as_matrix()
    matrix[:3, 3] = pose[:3]
    return matrix


def _matrix_to_pose6(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float64)
    return np.concatenate((matrix[:3, 3], Rotation.from_matrix(matrix[:3, :3]).as_rotvec()))


def _configure_native_driver(cfg, config, tool, side=None, world_from_base=None) -> None:
    if not hasattr(cfg, "max_consecutive_write_failures"):
        raise RuntimeError(
            "Installed libpyelite predates max_consecutive_write_failures; rebuild it from "
            "third_party/libpyelite (./setup_env.sh --install --elite)."
        )
    fields = (
        "preserve_configuration",
        "configuration_margin",
        "configuration_joint_span",
        "boundary_orientation_tolerance",
    )
    for field in fields:
        if not hasattr(cfg.planner, field):
            raise RuntimeError(
                f"Installed libpyelite lacks PlannerConfig.{field}; rebuild it from "
                "third_party/libpyelite (./setup_env.sh --install --elite)."
            )
    from libpyelite.control_profile import configure_native_driver

    configure_native_driver(cfg, config, tool, side, world_from_base)


def _validate_configuration_model(cs, cfg) -> None:
    """Validate the effective model, including an assembly's selected arm chain."""
    if not cfg.planner.preserve_configuration:
        return
    model = cs.PinkIKModel(cfg.model_path or cs.model_path())
    lower = np.asarray(model.lower_limits, dtype=np.float64)
    upper = np.asarray(model.upper_limits, dtype=np.float64)
    velocity = np.asarray(model.velocity_limits, dtype=np.float64)
    if (
        lower.shape != (6,)
        or upper.shape != (6,)
        or velocity.shape != (6,)
        or not np.isfinite(lower).all()
        or not np.isfinite(upper).all()
        or not np.isfinite(velocity).all()
        or np.any(lower >= upper)
        or np.any(velocity <= 0)
    ):
        raise ValueError("Configuration preservation requires six finite bounded joints with positive velocity limits")


def _rotvec_to_quaternion(rotvec: np.ndarray) -> np.ndarray:
    qx, qy, qz, qw = Rotation.from_rotvec(rotvec).as_quat()
    return np.array([qw, qx, qy, qz], dtype=np.float64)


def _quaternion_to_rotvec(quat_wxyz: np.ndarray) -> np.ndarray:
    quat = np.asarray(quat_wxyz, dtype=np.float64)
    if quat.shape != (4,):
        raise ValueError(f"Expected quaternion [qw, qx, qy, qz], got shape {quat.shape}")
    return Rotation.from_quat(np.array([quat[1], quat[2], quat[3], quat[0]])).as_rotvec()


def _controller_tcp_to_pose6(tcp_pose: np.ndarray) -> np.ndarray:
    """Convert Elite RTSI [x,y,z,roll,pitch,yaw] feedback to rotvec."""
    tcp_pose = np.asarray(tcp_pose, dtype=np.float64)
    if tcp_pose.shape != (6,) or not np.isfinite(tcp_pose).all():
        raise ValueError("Expected finite six-element Elite TCP feedback")
    roll, pitch, yaw = tcp_pose[3:]
    matrix = np.eye(4)
    matrix[:3, :3] = (
        Rotation.from_rotvec([0.0, 0.0, yaw]).as_matrix()
        @ Rotation.from_rotvec([0.0, pitch, 0.0]).as_matrix()
        @ Rotation.from_rotvec([roll, 0.0, 0.0]).as_matrix()
    )
    matrix[:3, 3] = tcp_pose[:3]
    return _matrix_to_pose6(matrix)


# A derived tool offset beyond this is a model/base mismatch, not a real end effector.
_MAX_DERIVED_TOOL_OFFSET_M = 0.5


def _derive_controller_tool(cs, rtsi, model_path: str, timeout_s: float = 1.0) -> list[float]:
    """Row-major tool0 <- pendant TCP, recovered as ``FK_flange(q)^-1 @ T_tcp``.

    The native planner needs the TCP offset explicitly, while ``getActualTCPPose()``
    reports the pose of whatever TCP the teach pendant has active. Recipes without a
    ``tool_transform`` would otherwise plan the flange onto the pendant TCP, so the
    offset is read back from one coherent RTSI sample instead.
    """
    deadline = time.monotonic() + timeout_s
    while True:
        before = rtsi.getTimestamp()
        q = np.asarray(rtsi.getActualJointPositions(), dtype=np.float64)
        tcp = np.asarray(rtsi.getActualTCPPose(), dtype=np.float64)
        if before > 0 and before == rtsi.getTimestamp() and np.isfinite(q).all() and np.isfinite(tcp).all():
            break
        if time.monotonic() > deadline:
            raise RuntimeError("No coherent RTSI sample to derive the controller TCP from")
        time.sleep(0.005)
    flange = cs.PinkIKModel(model_path).fk(q.tolist())
    tool = np.linalg.inv(flange) @ _pose6_to_matrix(_controller_tcp_to_pose6(tcp))
    offset = float(np.linalg.norm(tool[:3, 3]))
    if offset > _MAX_DERIVED_TOOL_OFFSET_M:
        raise RuntimeError(
            f"Controller TCP sits {offset * 1000:.0f} mm from the model flange; check the "
            "URDF/base calibration or set tool_transform explicitly."
        )
    return tool.ravel().tolist()


def _reach_exceeded(pose_base: np.ndarray, max_reach_radius: float | None) -> float | None:
    """Return the base-origin distance (m) of ``pose_base`` if it exceeds the
    reach radius, else ``None``.

    Distance is measured from the robot base-frame origin — the frame RTSI reports
    TCP poses in. A target beyond the arm's reachable radius drives the controller
    IK into a boundary singularity where ``servoj`` is rejected and external
    control drops (writeServoj fails for ~1 s, then the servo loop raises). Callers
    hold the last in-reach pose instead. ``None`` radius disables the guard.

    This is a conservative *spherical* guard from the base origin, not an exact
    reachability test — the true workspace is offset to the shoulder and excludes
    a column near the base — so keep a margin below the measured failure radius.
    """
    if max_reach_radius is None:
        return None
    dist = float(np.linalg.norm(np.asarray(pose_base, dtype=np.float64)[:3]))
    return dist if dist > max_reach_radius else None


class EliteCS66RT(Robot):
    """Single Elite CS66 arm using libpyelite external control.

    Cartesian mode:
        action/observation features are tcp.x/y/z plus tcp.r1..tcp.r6.
        Elite's native [rx, ry, rz] rotation vector is kept as an internal SDK
        detail and converted inside send_action()/get_observation().

    Joint mode:
        action features are joint_1.pos ... joint_6.pos and are streamed with
        writeServoj(..., cartesian=False).
    """

    config_class = EliteCS66RTConfig
    name = "elite_cs66_rt"

    # RTSI fields we actively read, each with why it is needed. Validated against
    # the output recipe in connect() so a recipe missing one raises before we seed
    # control state: SDK getters silently return zeros on a missing field (see
    # RtsiRecipe.hpp::getValue), which would otherwise let the robot MoveJ toward
    # the world origin on the first reset.
    _ZERO_READ = "its getter returns zeros when absent, so the arm would believe it sits at the origin"
    _REQUIRED_RTSI_OUTPUT_FIELDS = {
        "timestamp": "the native servo waits for it to advance before seeding and to detect stale feedback",
        "actual_TCP_pose": _ZERO_READ,
        "actual_joint_positions": _ZERO_READ,
        "actual_joint_speeds": _ZERO_READ,
        "actual_joint_torques": _ZERO_READ,
        "robot_mode": "the native planner checks whether the robot can move",
        "safety_status": "the native planner checks robot safety before moving",
        "actual_TCP_force": "the native planner checks the contact wrench limit",
    }

    def __init__(self, config: EliteCS66RTConfig):
        super().__init__(config)
        self.config = config
        logger_suffix = config.id if config.id is not None else hex(id(self))
        self.logger = get_logger(f"EliteCS66RT.{logger_suffix}")

        self._cs = None
        self._dashboard = None
        self._driver = None
        self._rtsi = None
        self._is_connected = False
        self._gripper: Gripper | None = make_gripper_from_config(config.gripper)
        self._last_tcp_command: np.ndarray | None = None
        self._last_submit_time: float = 0.0  # monotonic time _last_tcp_command was submitted
        self._reach_warn_time: float = 0.0  # throttle for the workspace-guard warning
        self._servo_lock = threading.Lock()
        self._q_start: np.ndarray | None = None
        self._joint_reset = JointReset(config, self.logger)

        # External cameras — with the gripper's cameras auto-discovered, resolve
        # the wrist camera + GSPS tactile SNs from hardware and inject them into
        # config.cameras before building, so the feature schema sees them.
        if getattr(config, "_taccap_autodiscover", False):
            self._inject_taccap_cameras()
        elif getattr(config, "_serial_autodiscover", False):
            self._inject_serial_gripper_cameras()
        self.cameras = make_cameras_from_configs(config.cameras)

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

    @cached_property
    def observation_features(self) -> dict[str, type | tuple[int, int, int]]:
        features: dict[str, type | tuple[int, int, int]] = {}

        if self.config.observe_tcp:
            features.update(dict.fromkeys(TCP_POSITION_KEYS + TCP_ROTATION_6D_KEYS, float))
        if self.config.observe_joints:
            features.update(dict.fromkeys(JOINT_POSITION_KEYS, float))
            features.update(dict.fromkeys(JOINT_VELOCITY_KEYS, float))
            features.update(dict.fromkeys(JOINT_EFFORT_KEYS, float))

        if self._gripper is not None:
            features["gripper.pos"] = float

        for cam_name in self.cameras:
            features[cam_name] = (self.config.cameras[cam_name].height, self.config.cameras[cam_name].width, 3)
        return features

    @cached_property
    def action_features(self) -> dict[str, type]:
        if self.config.control_mode == EliteCS66RTControlMode.JOINT_SERVO:
            features = dict.fromkeys(JOINT_POSITION_KEYS, float)
        else:
            features = dict.fromkeys(TCP_POSITION_KEYS + TCP_ROTATION_6D_KEYS, float)

        if self._gripper is not None:
            features["gripper.pos"] = float
        return features

    @property
    def is_connected(self) -> bool:
        return (
            self._is_connected
            and self._driver is not None
            and self._rtsi is not None
            and all(cam.is_connected for cam in self.cameras.values())
        )

    @property
    def is_calibrated(self) -> bool:
        # Elite CS66 is factory calibrated; there is no runtime calibration step,
        # so always return True (matches flexiv_rizon4_rt). Connection state is
        # a separate concern, checked via ``is_connected``.
        return True

    def calibrate(self) -> None:
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")

    def configure(self) -> None:
        pass

    def _resolve_sdk_resource(self, filename: str) -> str:
        assert self._cs is not None
        module_file = getattr(self._cs, "__file__", None)
        if not module_file:
            raise RuntimeError("Cannot resolve libpyelite package path.")
        path = Path(module_file).resolve().parent / filename
        if not path.exists():
            raise FileNotFoundError(f"Elite SDK resource not found: {path}")
        return str(path)

    @staticmethod
    def _read_recipe_fields(path: str) -> list[str]:
        """Parse a recipe file (one variable per line, blanks and # comments stripped)."""
        lines = Path(path).read_text().splitlines()
        return [s for s in (line.strip() for line in lines) if s and not s.startswith("#")]

    def _validate_output_recipe(self, path: str) -> None:
        fields = set(self._read_recipe_fields(path))
        missing = [f for f in self._REQUIRED_RTSI_OUTPUT_FIELDS if f not in fields]
        if missing:
            reasons = "; ".join(f"{f}: {self._REQUIRED_RTSI_OUTPUT_FIELDS[f]}" for f in missing)
            raise ValueError(f"RTSI output recipe at {path} is missing required field(s) — {reasons}.")

    def _resolve_recipe(self, configured: str | Path | None, filename: str) -> str:
        if configured is not None:
            path = Path(configured).expanduser()
            if not path.exists():
                raise FileNotFoundError(f"Configured RTSI recipe not found: {path}")
            return str(path)

        sdk_path = None
        with suppress(FileNotFoundError):
            sdk_path = self._resolve_sdk_resource(filename)
        if sdk_path:
            return sdk_path

        module_recipe = Path(__file__).resolve().parent / "resource" / filename
        if module_recipe.exists():
            return str(module_recipe)
        raise FileNotFoundError(
            f"Could not find {filename}. Set rtsi_output_recipe/rtsi_input_recipe in EliteCS66RTConfig."
        )

    def _make_driver_config(self):
        assert self._cs is not None
        cfg = self._cs.EliteDriverConfig()
        cfg.robot_ip = self.config.robot_ip
        cfg.local_ip = self.config.local_ip
        # Headless is the only supported deployment path for this fleet:
        # SDK injects external_control.script via primary 30001; no teach
        # pendant / External Control plug-in involved. See
        # config_elite_cs66_rt.py docstring.
        cfg.headless_mode = True
        if self.config.script_file_path is not None:
            cfg.script_file_path = str(Path(self.config.script_file_path).expanduser())
        else:
            cfg.script_file_path = self._resolve_sdk_resource("external_control.script")
        _configure_native_driver(cfg, self.config, self.config.tool_transform)
        _validate_configuration_model(self._cs, cfg)
        if self.config.tool_transform is None:
            assert self._rtsi is not None
            cfg.tool = _derive_controller_tool(self._cs, self._rtsi, cfg.model_path or self._cs.model_path())
            offset_mm = np.asarray(cfg.tool, dtype=np.float64).reshape(4, 4)[:3, 3] * 1000
            self.logger.info(
                f"tool_transform unset; using the controller TCP, offset (mm) "
                f"{np.array2string(offset_mm, precision=2)}. Pin it in the recipe to make it explicit."
            )
        self.logger.info(
            f"native planner TCP caps: {cfg.planner.max_linear_velocity:g} m/s, "
            f"{cfg.planner.max_angular_velocity:g} rad/s"
        )
        return cfg

    def connect(self, calibrate: bool = False, go_to_start: bool = True) -> None:
        if self.is_connected:
            raise DeviceAlreadyConnectedError(f"{self} already connected, do not run connect() twice.")

        if self.config.gripper is not None and self.config.gripper.type == "dh-ag95":
            EliteToolRS485.preflight(self.config.tool_rs485)

        self._joint_reset.prepare_connection()
        self._q_start = None
        self._cs = _import_elite_sdk()
        # No Python real-time scheduling; native workers own the servo path.

        try:
            output_recipe = self._resolve_recipe(self.config.rtsi_output_recipe, "output_recipe.txt")
            self._validate_output_recipe(output_recipe)
            input_recipe = self._resolve_recipe(self.config.rtsi_input_recipe, "input_recipe.txt")

            self._rtsi = self._cs.RtsiIOInterface(output_recipe, input_recipe, self.config.rtsi_frequency)
            # Keep the handle on self even if connect() fails (e.g. RTSI "IN_USE"
            # when another client still holds the input registers) so
            # _cleanup_after_failed_connect() can disconnect() it. Dropping the
            # reference here would orphan the C++ object, whose destructor then
            # fires at interpreter shutdown ("terminate called ..." -> Aborted).
            if not self._rtsi.connect(self.config.robot_ip):
                raise ConnectionError(f"Failed to connect Elite RTSI server at {self.config.robot_ip}:30004")

            self._dashboard = self._cs.DashboardClientInterface()
            if not self._dashboard.connect(self.config.robot_ip):
                raise ConnectionError(f"Failed to connect Elite dashboard at {self.config.robot_ip}")

            if not self._dashboard.powerOn():
                raise RuntimeError("Elite CS66 powerOn() failed.")

            if not self._dashboard.brakeRelease():
                raise RuntimeError("Elite CS66 brakeRelease() failed.")

            driver_config = self._make_driver_config()
            driver_construct_time = time.monotonic()
            self._driver = self._cs.EliteDriver(driver_config)
            # Match SDK example timing: let EliteDriver finish wiring up its
            # reverse / trajectory / script-command sockets, AND give the
            # constructor's primary-port script push a chance to land before
            # we decide it failed. Without this pre-window we'd unconditionally
            # fire the safety-net sendExternalControlScript() on every connect.
            if self.config.external_control_settle_s > 0:
                time.sleep(self.config.external_control_settle_s)

            # EliteDriver's constructor already pushed external_control.script
            # to primary 30001. Re-send only if the controller hasn't connected
            # back to our reverse socket yet (transient write loss).
            if not self._driver.isRobotConnected() and not self._driver.sendExternalControlScript():
                raise RuntimeError("Failed to send Elite external control script.")

            deadline = time.monotonic() + self.config.connect_timeout_s
            while not self._driver.isRobotConnected():
                if time.monotonic() > deadline:
                    raise TimeoutError("Timed out waiting for Elite external control script connection.")
                time.sleep(0.01)

            # SDK example sleeps another second here before the first
            # writeServoj; without it the robot-side script can RST the
            # reverse socket. We collapse that into a "minimum total elapsed
            # time since EliteDriver construction" check — fast handshakes
            # don't pay the full second twice.
            remaining = self.config.external_control_settle_s - (time.monotonic() - driver_construct_time)
            if remaining > 0:
                time.sleep(remaining)

            if self.config.payload_mass is not None:
                ok = self._driver.setPayload(self.config.payload_mass, list(self.config.payload_cog))
                self.logger.info(
                    f"setPayload(mass={self.config.payload_mass} kg, "
                    f"cog={self.config.payload_cog}) -> {'ok' if ok else 'FAILED'}"
                )

            # Gripper before cameras, which is the order the other three arms
            # use. It is not cosmetic here: the wrist fisheye intrinsics live in
            # the gripper's MCU flash, so the gripper has to be open to be read,
            # and a wrist camera has to hold the calibration before its own
            # connect() builds the remap tables. Connecting cameras first left
            # no point at which the calibration could be handed over.
            if self._gripper is not None:
                self.logger.info(f"Connecting gripper ({type(self._gripper).__name__})...")
                connect_elite_gripper(
                    self._gripper,
                    self._driver,
                    self.config.robot_ip,
                    self.config.tool_rs485,
                    self.config.connect_timeout_s,
                )

            attach_wrist_fisheye_calibration(self.cameras, {self._gripper_side: self._gripper}, self.logger)

            for cam in self.cameras.values():
                cam.connect()
        except BaseException:
            self._cleanup_after_failed_connect()
            raise

        self._is_connected = True

        # MoveJ to start_position before any servoj streaming. Pass
        # go_to_start=False to skip (crash-recovery / re-attach scenarios
        # where the arm is already mid-pose). MoveJ runs **before** the
        # servo loop starts so it can own the reverse socket exclusively.
        if go_to_start:
            try:
                self.logger.info(
                    f"Elite CS66 moving to start_position over {self.config.start_move_duration_s:.1f}s..."
                )
                self._move_j_blocking(
                    list(self.config.start_position_rad),
                    self.config.start_move_duration_s,
                )
            except BaseException:
                self._is_connected = False
                self._cleanup_after_failed_connect()
                raise

        if self.config.control_mode == EliteCS66RTControlMode.CARTESIAN_SERVO:
            current_tcp = _controller_tcp_to_pose6(self._rtsi.getActualTCPPose())
            self._last_tcp_command = current_tcp.copy()
        try:
            self._start_servo_loop()
            # Save actual joints only after successful native startup. With
            # go_to_start=False this is the reattached pose, not the recipe pose.
            self._q_start = joint_sample(self._rtsi)[1]
        except BaseException:
            self._is_connected = False
            self._cleanup_after_failed_connect()
            raise

    def _cleanup_after_failed_connect(self) -> None:
        self._joint_reset.close()
        self._q_start = None
        self._clear_reset_targets()
        disconnect_elite_tool_gripper(self._gripper, self.logger)
        # Drop the driver / dashboard / RTSI handles first.
        with best_effort(self.logger, "stopping control"):
            if self._driver is not None:
                self._driver.stopControl(1000)
        with best_effort(self.logger, "closing the dashboard connection"):
            if self._dashboard is not None:
                self._dashboard.disconnect()
        with best_effort(self.logger, "closing the RTSI connection"):
            if self._rtsi is not None:
                self._rtsi.disconnect()
        # Also release any cameras that may have been opened in connect()'s
        # try-block before the failure point.
        for name, cam in self.cameras.items():
            with best_effort(self.logger, f"releasing camera {name}"):
                if cam.is_connected:
                    cam.disconnect()
        # And the gripper, if connect() got that far.
        if self._gripper is not None:
            with best_effort(self.logger, "releasing the gripper"):
                if self._gripper.is_connected:
                    self._gripper.disconnect()
        self._driver = None
        self._dashboard = None
        self._rtsi = None
        self._is_connected = False

    def _start_servo_loop(self) -> None:
        assert self._driver is not None and self._rtsi is not None
        self._driver.startServo(self._rtsi)

    def _stop_servo_loop(self) -> None:
        if self._driver is not None:
            self._driver.stopServo()

    def _move_j_blocking(self, target_joints: list[float], duration_s: float) -> None:
        assert self._driver is not None
        was_running = self._driver.status().running
        self._stop_servo_loop()
        # The arm moves under MoveJ, so the last streamed target no longer applies.
        with self._servo_lock:
            self._last_tcp_command = None
        try:
            self._driver.moveJ(list(target_joints), float(duration_s), self.config.move_j_timeout_ms)
        except BaseException:
            # Restart even after a failed MoveJ, or every later send_action hits a stopped
            # servo; the MoveJ error stays the one raised. startServo re-seeds from measured q.
            if was_running:
                with best_effort(self.logger, "restarting the native servo after a failed MoveJ", level="warn"):
                    self._start_servo_loop()
            raise
        if was_running:
            self._start_servo_loop()

    def _raise_servo_error_if_any(self) -> None:
        if self._driver is not None:
            self._driver.check_error()

    def _tcp_rotvec_to_feature_values(self, tcp_pose: np.ndarray) -> dict[str, float]:
        values = {
            "tcp.x": float(tcp_pose[0]),
            "tcp.y": float(tcp_pose[1]),
            "tcp.z": float(tcp_pose[2]),
        }
        quat = _rotvec_to_quaternion(tcp_pose[3:6])
        r6d = quaternion_to_rotation_6d(float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3]))
        values.update({key: float(value) for key, value in zip(TCP_ROTATION_6D_KEYS, r6d, strict=True)})
        return values

    def get_observation(self) -> dict[str, Any]:
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")

        assert self._rtsi is not None
        obs: dict[str, Any] = {}

        if self.config.observe_tcp:
            tcp_pose = _controller_tcp_to_pose6(self._rtsi.getActualTCPPose())
            obs.update(self._tcp_rotvec_to_feature_values(tcp_pose))
        if self.config.observe_joints:
            joints = self._rtsi.getActualJointPositions()
            obs.update({key: float(value) for key, value in zip(JOINT_POSITION_KEYS, joints, strict=True)})
            joint_vel = self._rtsi.getActualJointVelocity()
            obs.update({key: float(value) for key, value in zip(JOINT_VELOCITY_KEYS, joint_vel, strict=True)})
            joint_effort = self._rtsi.getActualJointTorques()
            obs.update({key: float(value) for key, value in zip(JOINT_EFFORT_KEYS, joint_effort, strict=True)})

        if self._gripper is not None:
            obs["gripper.pos"] = self._gripper.get_gripper_position()

        for cam_name, cam in self.cameras.items():
            obs[cam_name] = cam.async_read()
        return obs

    def _warn_reach_exceeded(self, target: np.ndarray) -> None:
        now = time.monotonic()
        if now - self._reach_warn_time < 1.0:
            return
        self._reach_warn_time = now
        dist = float(np.linalg.norm(target[:3]))
        self.logger.warn(
            f"Commanded TCP {dist * 1000:.0f}mm from base exceeds max_reach_radius "
            f"{self.config.max_reach_radius * 1000:.0f}mm; holding last in-reach pose "
            f"(bring the target back inside the workspace to resume)."
        )

    def _native_tracking(self) -> bool:
        """Whether the native servo is up and still working toward a submitted target."""
        if self._driver is None:
            return False
        status = self._driver.status()
        return bool(status.running and not status.error)

    def _merge_base_pose(self) -> np.ndarray:
        """Pose a partial action is merged against.

        The last submitted target while it is fresh: the planner's commanded pose is
        an intermediate, speed-limited sample, so copying it into a position-only
        action would freeze an in-flight rotation halfway. Once the target is stale
        the planner re-seeds from the measured joints, so the commanded pose (or the
        measured TCP, when the servo is down) is the right base again.
        """
        with self._servo_lock:
            last = None if self._last_tcp_command is None else self._last_tcp_command.copy()
            fresh = time.monotonic() - self._last_submit_time <= self.config.command_stale_timeout_s
        tracking = self._native_tracking()
        if last is not None and fresh and tracking:
            return last
        if tracking:
            return _matrix_to_pose6(self._driver.commanded_pose())
        assert self._rtsi is not None
        return _controller_tcp_to_pose6(self._rtsi.getActualTCPPose())

    def _cartesian_action_to_tcp_pose(self, action: dict[str, Any]) -> np.ndarray:
        target = self._merge_base_pose()

        # Last in-reach pose (before this action is applied); held if the merged
        # target leaves the workspace, so the arm never chases an unreachable target.
        held = target.copy()

        for i, key in enumerate(TCP_POSITION_KEYS):
            if key in action:
                target[i] = float(action[key])

        if any(key in action for key in TCP_ROTATION_6D_KEYS):
            if not all(key in action for key in TCP_ROTATION_6D_KEYS):
                raise ValueError("Incomplete rotation-6D action. Expected tcp.r1 through tcp.r6 together.")
            r6d = np.array([float(action[key]) for key in TCP_ROTATION_6D_KEYS], dtype=np.float64)
            # No ±2π branch matching: the target reaches the planner as a rotation
            # matrix, and every downstream delta is computed through Rotation.
            target[3:6] = _quaternion_to_rotvec(rotation_6d_to_quaternion(r6d))

        if _reach_exceeded(target, self.config.max_reach_radius) is not None:
            self._warn_reach_exceeded(target)
            return held
        return target

    def _trace_send_action(self, action: dict[str, Any], target_tcp: np.ndarray) -> None:
        """Log enough state to diagnose joint-velocity-limit trips after the fact.

        Emits two records per send_action:
          1. ``elite-trace`` (DEBUG) — full target / current / delta dump on every
             call; goes only to the file sink.
          2. ``elite-trace-warn`` (WARN) — promoted when the per-step delta
             *between consecutive sent targets* (vs_last) exceeds the
             configured thresholds. We deliberately do NOT alarm on the
             delta against RTSI's reported current pose: RTSI's rotvec
             encoding is unstable near orientation singularities and can
             flip 2π·axis between consecutive ticks without the robot
             physically moving, which generates a constant stream of
             false positives. ``vs_last`` is host-side-only and stable.
        """
        if not self.config.trace_servoj:
            return
        try:
            current = _controller_tcp_to_pose6(self._rtsi.getActualTCPPose())
        except Exception:
            return
        last = self._last_tcp_command.copy() if self._last_tcp_command is not None else current.copy()

        d_lin_vs_current = float(np.linalg.norm(target_tcp[:3] - current[:3]))
        d_lin_vs_last = float(np.linalg.norm(target_tcp[:3] - last[:3]))

        cur_rot = Rotation.from_rotvec(current[3:6])
        tgt_rot = Rotation.from_rotvec(target_tcp[3:6])
        last_rot = Rotation.from_rotvec(last[3:6])
        d_ang_vs_current = float(np.linalg.norm((tgt_rot * cur_rot.inv()).as_rotvec()))
        d_ang_vs_last = float(np.linalg.norm((tgt_rot * last_rot.inv()).as_rotvec()))

        r1 = float(action.get("tcp.r1", float("nan")))
        r2 = float(action.get("tcp.r2", float("nan")))
        r6d_norms = (
            np.linalg.norm([action.get(f"tcp.r{i + 1}", 0.0) for i in range(3)]) if "tcp.r1" in action else float("nan")
        )

        msg = (
            f"send_action tgt=({target_tcp[0]:+.4f},{target_tcp[1]:+.4f},{target_tcp[2]:+.4f},"
            f"rv=[{target_tcp[3]:+.3f},{target_tcp[4]:+.3f},{target_tcp[5]:+.3f}]) "
            f"cur=({current[0]:+.4f},{current[1]:+.4f},{current[2]:+.4f},"
            f"rv=[{current[3]:+.3f},{current[4]:+.3f},{current[5]:+.3f}]) "
            f"d_lin(vs_cur={d_lin_vs_current * 1000:.2f}mm,vs_last={d_lin_vs_last * 1000:.2f}mm) "
            f"d_ang(vs_cur={np.rad2deg(d_ang_vs_current):.2f}deg,vs_last={np.rad2deg(d_ang_vs_last):.2f}deg) "
            f"r6d_col1_norm={r6d_norms:.3f} r1={r1:+.3f} r2={r2:+.3f}"
        )
        self.logger.debug(msg)

        # Alarm on host-side jumps only (vs_last). vs_cur deltas can be huge
        # near orientation singularities purely from RTSI's rotvec axis-sign
        # noise; alarming on that drowns the log in false warnings while the
        # robot is in fact tracking smoothly.
        if (
            self.config.trace_translation_threshold > 0 and d_lin_vs_last > self.config.trace_translation_threshold
        ) or (self.config.trace_rotation_threshold > 0 and d_ang_vs_last > self.config.trace_rotation_threshold):
            self.logger.warn(f"LARGE STEP {msg}")

    def _trace_send_action_joint(self, target_joints: list[float], current_joints: list[float]) -> None:
        """Joint-mode counterpart to ``_trace_send_action``.

        RTSI joint readings are clean (no SO(3) branch-cut noise), so unlike
        the Cartesian path we trace deltas against the actual current joints
        directly — no host-side ``_last_joint_command`` anchor needed.
        """
        if not self.config.trace_servoj:
            return
        deltas = [t - c for t, c in zip(target_joints, current_joints, strict=True)]
        max_abs_delta = max(abs(d) for d in deltas) if deltas else 0.0
        msg = (
            "joint send_action "
            f"tgt=[{','.join(f'{j:+.3f}' for j in target_joints)}] "
            f"cur=[{','.join(f'{j:+.3f}' for j in current_joints)}] "
            f"delta=[{','.join(f'{d:+.3f}' for d in deltas)}] "
            f"max_abs={max_abs_delta:.3f}rad"
        )
        self.logger.debug(msg)

        if self.config.trace_joint_threshold > 0 and max_abs_delta > self.config.trace_joint_threshold:
            self.logger.warn(f"LARGE JOINT STEP {msg}")

    def send_action(self, action: dict[str, Any]) -> dict[str, Any]:
        # The gate spans checking reset ownership and submitting the action;
        # a reset cannot latch between those operations.
        with self._joint_reset.lock:
            if self._joint_reset.closing:
                raise DeviceNotConnectedError(f"{self} is disconnecting.")
            if self._joint_reset.active:
                return self._action_during_reset(action)
            return self._send_action(action)

    def _action_during_reset(self, action: dict[str, Any]) -> dict[str, Any]:
        """While a reset owns the arm, forward only the gripper and report what is held.

        The arm entries are the measured pose, with the keys and frame of
        get_observation, so a caller that records the returned action always
        gets every action key.
        """
        assert self._rtsi is not None
        if self.config.control_mode == EliteCS66RTControlMode.JOINT_SERVO:
            joints = self._rtsi.getActualJointPositions()
            held = {key: float(value) for key, value in zip(JOINT_POSITION_KEYS, joints, strict=True)}
        else:
            held = self._tcp_rotvec_to_feature_values(_controller_tcp_to_pose6(self._rtsi.getActualTCPPose()))
        if self._gripper is not None:
            if "gripper.pos" in action:
                held["gripper.pos"] = command_gripper_position(self._gripper, float(action["gripper.pos"]))
            else:
                held["gripper.pos"] = self._gripper.get_gripper_position()
        return held

    def _send_action(self, action: dict[str, Any]) -> dict[str, Any]:
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")
        assert self._driver is not None
        self._raise_servo_error_if_any()

        sent: dict[str, Any] = {}

        if self.config.control_mode == EliteCS66RTControlMode.CARTESIAN_SERVO:
            target_tcp = self._cartesian_action_to_tcp_pose(action)
            self._trace_send_action(action, target_tcp)
            self._driver.submit_target(_pose6_to_matrix(target_tcp))
            with self._servo_lock:
                self._last_tcp_command = target_tcp.copy()
                self._last_submit_time = time.monotonic()
            sent.update(self._tcp_rotvec_to_feature_values(target_tcp))
        else:
            if not all(key in action for key in JOINT_POSITION_KEYS):
                missing = [key for key in JOINT_POSITION_KEYS if key not in action]
                raise ValueError(f"Missing joint servo action keys: {missing}")
            target_joints = [float(action[key]) for key in JOINT_POSITION_KEYS]
            assert self._rtsi is not None
            current_joints = list(self._rtsi.getActualJointPositions())
            self._trace_send_action_joint(target_joints, current_joints)
            self._driver.submit_joints(target_joints)
            sent.update(dict(zip(JOINT_POSITION_KEYS, target_joints, strict=True)))

        if self._gripper is not None and "gripper.pos" in action:
            sent["gripper.pos"] = command_gripper_position(self._gripper, float(action["gripper.pos"]))

        return sent

    def disconnect(self) -> None:
        # Idempotent: re-running disconnect after a failed connect or after a
        # previous successful disconnect should be a quiet no-op, not raise.
        if not self._is_connected and self._driver is None and self._rtsi is None and self._dashboard is None:
            # Retry a tool session whose SSH cleanup failed on the prior call.
            disconnect_elite_tool_gripper(self._gripper, self.logger)
            self.logger.warn(f"{self} is not connected, skipping disconnect.")
            return

        # Join before releasing handles or starting home motion; the worker
        # cancels its targets and cannot write after this returns.
        self._joint_reset.close()
        self._q_start = None
        self._clear_reset_targets()
        for cam in self.cameras.values():
            with best_effort(self.logger, "disconnecting camera", level="warn"):
                if cam.is_connected:
                    cam.disconnect()

        self._stop_servo_loop()

        # Smooth return to home before tearing down the reverse socket.
        # Always attempted; on failure we log and continue with shutdown so a
        # faulted arm can't deadlock disconnect().
        if self._driver is not None and self._rtsi is not None:
            try:
                self.logger.info(
                    f"Elite CS66 returning to home_position over {self.config.home_move_duration_s:.1f}s..."
                )
                self._move_j_blocking(
                    list(self.config.home_position_rad),
                    self.config.home_move_duration_s,
                )
            except Exception as exc:
                self.logger.warn(f"Return-to-home failed; proceeding with shutdown anyway: {exc}")
            # MoveJ may have restarted the servo loop in its finally block; kill
            # it again before stopControl.
            self._stop_servo_loop()

        disconnect_elite_tool_gripper(self._gripper, self.logger)
        if self._driver is not None:
            try:
                # Clean shutdown: write idle so the controller-side script
                # ramps joint velocity to 0, then stopControl to release
                # reverse sockets so the next connect() can bind them.
                self._driver.writeIdle(self.config.command_timeout_ms)
                self._driver.stopControl(1000)
            finally:
                self._driver = None

        if self._dashboard is not None:
            try:
                self._dashboard.disconnect()
            finally:
                self._dashboard = None

        if self._rtsi is not None:
            try:
                self._rtsi.disconnect()
            finally:
                self._rtsi = None

        if self._gripper is not None:
            try:
                if self._gripper.is_connected:
                    self._gripper.disconnect()
            except Exception as exc:
                self.logger.warn(f"Gripper disconnect failed: {exc}")

        self._is_connected = False

    def get_native_status(self):
        """Native IK diagnostics, watchdog errors and planner overruns."""
        return self._driver.status() if self._driver is not None else None

    @property
    def rt_running(self) -> bool:
        return self._driver is not None and self._driver.status().running

    @property
    def rt_moving(self) -> bool:
        return self._joint_reset.moving()

    @property
    def reset_generation(self) -> int:
        """Count of finished resets (any outcome); loops re-sync teleop when it changes."""
        return self._joint_reset.generation

    def get_reset_status(self) -> dict:
        """Measured reset outcome; a failure is logged once and reported here."""
        return self._joint_reset.status()

    def get_current_tcp_pose_quat(self) -> np.ndarray:
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")
        assert self._rtsi is not None
        tcp_pose = _controller_tcp_to_pose6(self._rtsi.getActualTCPPose())
        quat = _rotvec_to_quaternion(tcp_pose[3:6])
        gripper_pos = self._gripper.get_gripper_position() if self._gripper is not None else 0.0
        return np.array(
            [tcp_pose[0], tcp_pose[1], tcp_pose[2], quat[0], quat[1], quat[2], quat[3], gripper_pos],
            dtype=np.float64,
        )

    def get_current_tcp_pose_euler(self) -> np.ndarray:
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")
        assert self._rtsi is not None
        tcp_pose = _controller_tcp_to_pose6(self._rtsi.getActualTCPPose())
        quat = _rotvec_to_quaternion(tcp_pose[3:6])
        euler = quaternion_to_euler(float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3]))
        gripper_pos = self._gripper.get_gripper_position() if self._gripper is not None else 0.0
        return np.array(
            [tcp_pose[0], tcp_pose[1], tcp_pose[2], euler[0], euler[1], euler[2], gripper_pos],
            dtype=np.float64,
        )

    def get_commanded_tcp_pose_euler(self) -> np.ndarray:
        """Native planned TCP pose in Euler form, including gripper.

        Falls back to the measured TCP while the native servo is down or faulted, when
        the planner's pose is either its initial value or frozen at the fault.
        """
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")
        if not self._native_tracking():
            return self.get_current_tcp_pose_euler()
        tcp_pose = _matrix_to_pose6(self._driver.commanded_pose())
        quat = _rotvec_to_quaternion(tcp_pose[3:6])
        euler = quaternion_to_euler(float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3]))
        gripper_pos = self._gripper.get_gripper_position() if self._gripper is not None else 0.0
        return np.array(
            [tcp_pose[0], tcp_pose[1], tcp_pose[2], euler[0], euler[1], euler[2], gripper_pos],
            dtype=np.float64,
        )

    def reset_to_initial_position(self) -> None:
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")
        self._joint_reset.start(
            {"arm": self._driver},
            {"arm": self._rtsi},
            {"arm": self._q_start},
            lambda targets: None,
            self._clear_reset_targets,
        )

    def _clear_reset_targets(self) -> None:
        with self._servo_lock:
            self._last_tcp_command = None
            self._last_submit_time = 0.0
