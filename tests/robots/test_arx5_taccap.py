#!/usr/bin/env python

# Copyright 2026 The XenseRobotics Inc. team. All rights reserved.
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

"""ARX5 (BiARX5 / ARX5Follower) wired to an external TacCap gripper.

Covers the pieces that only exist once an external gripper replaces the stock
CAN gripper motor:

* the ``gripper:`` block is cloned per side with ``side`` stamped (bimanual), or
  kept as-is (single arm), and drives camera auto-discovery flags;
* the SDK must not drive CAN motor id 8 when an external gripper is attached:
  the stock ``X5`` preset is refused and ``X5_taccap_rs00`` is accepted;
* observations report the gripper's normalized [0, 1] position, and actions are
  routed to the gripper driver while the SDK's gripper command channel stays at
  0;
* the ``X5_taccap_rs00`` preset exists in the SDK and points at the generated
  TacCap URDF with ``gripper_motor_type = NONE``.
"""

from importlib.util import find_spec
from unittest.mock import patch

import numpy as np
import pytest

from lerobot.grippers import TaccapFollowerConfig
from lerobot.robots.arx5_follower.config_arx5_follower import ARX5FollowerConfig
from lerobot.robots.bi_arx5.config_bi_arx5 import BiARX5Config

HAS_PYARX = find_spec("pyarx") is not None

requires_pyarx = pytest.mark.skipif(not HAS_PYARX, reason="pyarx not installed")


# --------------------------------------------------------------------------- #
# Config: the gripper block is cloned per side / carries discovery
# --------------------------------------------------------------------------- #


def test_bi_arx5_clones_one_gripper_block_to_both_sides():
    cfg = BiARX5Config(gripper=TaccapFollowerConfig(auto_discover_cameras=False))

    assert cfg.left_gripper.side == "left"
    assert cfg.right_gripper.side == "right"
    assert cfg.left_gripper is not cfg.right_gripper


def test_bi_arx5_use_gripper_flags_drop_one_side():
    cfg = BiARX5Config(gripper=TaccapFollowerConfig(), left_use_gripper=False)

    assert cfg.left_gripper is None
    assert cfg.right_gripper.side == "right"


def test_bi_arx5_without_a_gripper_block_has_no_gripper():
    cfg = BiARX5Config()

    assert cfg.left_gripper is None
    assert cfg.right_gripper is None
    assert cfg._taccap_autodiscover is False
    assert cfg._serial_autodiscover is False
    # Legacy bench defaults stay for recipes that do not use the gripper block.
    assert "left_wrist" in cfg.cameras


def test_bi_arx5_taccap_discovery_defaults_on_and_skips_legacy_cameras():
    cfg = BiARX5Config(gripper=TaccapFollowerConfig())

    assert cfg._taccap_autodiscover is True
    assert cfg._serial_autodiscover is False
    assert cfg._autodiscover_cameras is True
    # With discovery on the wrist/tactile cameras come from the gripper, so the
    # hard-coded bench RealSense/Xense cameras must not be injected.
    assert cfg.cameras == {}


def test_bi_arx5_keeps_recipe_pinned_cameras():
    from lerobot.cameras.realsense import RealSenseCameraConfig

    head = RealSenseCameraConfig(serial_number_or_name="337322070722", fps=30, width=640, height=480)
    cfg = BiARX5Config(
        cameras={"head": head},
        gripper=TaccapFollowerConfig(auto_discover_cameras=True),
    )

    assert list(cfg.cameras) == ["head"]


def test_arx5_follower_keeps_the_side_its_recipe_pinned():
    cfg = ARX5FollowerConfig(gripper=TaccapFollowerConfig(side="right"))

    assert cfg.gripper.side == "right"
    assert cfg._taccap_autodiscover is True
    assert cfg.cameras == {}


def test_arx5_follower_legacy_cameras_without_discovery():
    cfg = ARX5FollowerConfig()

    assert cfg.gripper is None
    assert "wrist" in cfg.cameras
    assert cfg._taccap_autodiscover is False


# --------------------------------------------------------------------------- #
# SDK preset and URDF
# --------------------------------------------------------------------------- #


@requires_pyarx
def test_x5_taccap_rs00_preset_is_arm_only_and_points_at_the_taccap_urdf():
    import pyarx

    factory = pyarx.RobotConfigFactory.get_instance()
    stock = factory.get_config("X5")
    taccap = factory.get_config("X5_taccap_rs00")

    assert stock.gripper_motor_type == pyarx.MotorType.DM_J4310
    assert taccap.gripper_motor_type == pyarx.MotorType.NONE
    assert taccap.urdf_path.endswith("X5_taccap_rs00.urdf")
    assert taccap.eef_link_name == "eef_link"
    assert taccap.joint_dof == stock.joint_dof
    assert list(taccap.joint_pos_min) == list(stock.joint_pos_min)
    assert list(taccap.joint_pos_max) == list(stock.joint_pos_max)


@requires_pyarx
def test_solver_on_the_taccap_urdf_keeps_eef_kinematics_and_link6_dynamics(monkeypatch):
    """The generated URDF must parse with the SDK's chain split intact.

    libsolver.so uses eef_link for FK/IK and link6 for inverse dynamics; the
    TacCap's mass is merged into link6 because that is the only body the RNE
    solver reaches. If the URDF broke the chain, or the merge went missing,
    either this fails to build or the gravity torque matches stock X5.
    """
    import sys

    import pyarx

    # kdl_parser resolves its package via the active environment's ament index.
    monkeypatch.setenv("AMENT_PREFIX_PATH", sys.prefix)
    cfg = pyarx.RobotConfigFactory.get_instance().get_config("X5_taccap_rs00")
    solver = pyarx.Arx5Solver(
        cfg.urdf_path,
        cfg.joint_dof,
        cfg.joint_pos_min,
        cfg.joint_pos_max,
        cfg.base_link_name,
        cfg.eef_link_name,
        cfg.gravity_vector,
    )
    q = np.array([0.0, 0.9, 0.9, -0.6, 0.0, 0.0])
    tau = np.asarray(solver.inverse_dynamics(q, np.zeros(6), np.zeros(6)), dtype=float).ravel()
    # Stock X5 gravity torque at this pose is ~[0, -1.70, 5.83, 1.36, 0, 0].
    # The TacCap merge (link6 0.6 -> 1.565 kg) raises it substantially.
    assert abs(tau[1]) > 3.0
    assert abs(tau[2]) > 8.0


# --------------------------------------------------------------------------- #
# Robot wiring (mocked arm controllers)
# --------------------------------------------------------------------------- #


class _FakeGripper:
    def __init__(self, position=0.5):
        self.is_connected = True
        self._position = position
        self.commands = []

    def get_gripper_position(self):
        return self._position

    def set_gripper_position(self, value):
        self.commands.append(value)
        self._position = value


class _FakeJointState:
    def __init__(self, gripper_pos=0.0, pose_6d=None):
        self._pos = np.zeros(6)
        self.gripper_pos = gripper_pos
        self._pose_6d = np.zeros(6) if pose_6d is None else np.asarray(pose_6d, dtype=np.float64)

    def pos(self):
        return self._pos

    def pose_6d(self):
        return self._pose_6d


class _FakeArm:
    def __init__(self, eef_pose=None, gripper_pos=0.0):
        self.joint_cmds = []
        self.eef_cmds = []
        self._eef_pose = eef_pose
        self._gripper_pos = gripper_pos

    def get_joint_state(self):
        return _FakeJointState(self._gripper_pos)

    def get_eef_state(self):
        return _FakeJointState(self._gripper_pos, self._eef_pose)

    def get_timestamp(self):
        return 0.0

    def set_joint_cmd(self, cmd):
        self.joint_cmds.append(cmd)

    def set_eef_cmd(self, cmd):
        self.eef_cmds.append(cmd)


class _FakeSolver:
    def __init__(self, *args, **kwargs):
        pass

    def forward_kinematics(self, q):
        return np.zeros(6)


def _make_bi_arx5(model="X5_taccap_rs00", gripper=None):
    """Construct BiARX5 without touching hardware."""
    import pyarx

    cfg = BiARX5Config(
        left_arm_model=model,
        right_arm_model=model,
        left_use_gripper=False,
        right_use_gripper=False,
        gripper=gripper,
    )
    with (
        patch.object(pyarx, "Arx5Solver", _FakeSolver),
        patch(
            "lerobot.robots.bi_arx5.bi_arx5.make_cameras_from_configs",
            return_value={},
        ),
    ):
        return __import__("lerobot.robots.bi_arx5.bi_arx5", fromlist=["BiARX5"]).BiARX5(cfg)


@requires_pyarx
def test_bi_arx5_refuses_external_gripper_with_the_stock_x5_preset():
    cfg = BiARX5Config(
        left_arm_model="X5",
        right_arm_model="X5",
        gripper=TaccapFollowerConfig(auto_discover_cameras=False),
    )
    with pytest.raises(ValueError, match="X5_taccap_rs00"):
        __import__("lerobot.robots.bi_arx5.bi_arx5", fromlist=["BiARX5"]).BiARX5(cfg)


@requires_pyarx
def test_bi_arx5_constructs_gripper_drivers_for_both_sides():
    cfg = BiARX5Config(
        left_arm_model="X5_taccap_rs00",
        right_arm_model="X5_taccap_rs00",
        gripper=TaccapFollowerConfig(auto_discover_cameras=False),
    )
    import pyarx

    with (
        patch.object(pyarx, "Arx5Solver", _FakeSolver),
        patch("lerobot.robots.bi_arx5.bi_arx5.make_cameras_from_configs", return_value={}),
    ):
        robot = __import__("lerobot.robots.bi_arx5.bi_arx5", fromlist=["BiARX5"]).BiARX5(cfg)

    assert robot._left_gripper is not None
    assert robot._right_gripper is not None
    assert robot._left_gripper.config.side == "left"
    assert robot._right_gripper.config.side == "right"


@requires_pyarx
def test_bi_arx5_joint_mode_routes_gripper_to_external_driver():
    import pyarx

    robot = _make_bi_arx5()
    robot._is_connected = True
    robot.left_arm = _FakeArm()
    robot.right_arm = _FakeArm()
    robot._left_gripper = _FakeGripper(0.3)
    robot._right_gripper = _FakeGripper(0.7)
    robot._left_cmd_buffer = pyarx.JointState(6)
    robot._right_cmd_buffer = pyarx.JointState(6)

    action = {
        **{f"left_joint_{i}.pos": 0.1 for i in range(1, 7)},
        **{f"right_joint_{i}.pos": 0.2 for i in range(1, 7)},
        "left_gripper.pos": 0.8,
        "right_gripper.pos": 0.4,
    }
    robot.send_action(action)

    assert robot._left_gripper.commands == [0.8]
    assert robot._right_gripper.commands == [0.4]
    # The SDK still has no gripper motor: its command channel stays at zero.
    assert robot._left_cmd_buffer.gripper_pos == 0.0
    assert robot._right_cmd_buffer.gripper_pos == 0.0


@requires_pyarx
def test_bi_arx5_cartesian_mode_routes_gripper_to_external_driver():
    import pyarx

    robot = _make_bi_arx5()
    robot.config.control_mode = __import__(
        "lerobot.robots.bi_arx5.config_bi_arx5", fromlist=["BiARX5ControlMode"]
    ).BiARX5ControlMode.CARTESIAN_CONTROL
    robot._is_connected = True
    robot.left_arm = _FakeArm()
    robot.right_arm = _FakeArm()
    robot._left_gripper = _FakeGripper(0.3)
    robot._right_gripper = _FakeGripper(0.7)
    robot._left_eef_cmd_buffer = pyarx.EEFState()
    robot._right_eef_cmd_buffer = pyarx.EEFState()

    action = {
        "left_tcp.x": 0.1,
        "right_tcp.x": 0.2,
        "left_gripper.pos": 0.25,
        "right_gripper.pos": 0.75,
    }
    robot.send_action(action)

    assert robot._left_gripper.commands == [0.25]
    assert robot._right_gripper.commands == [0.75]
    assert robot._left_eef_cmd_buffer.gripper_pos == 0.0
    assert robot._right_eef_cmd_buffer.gripper_pos == 0.0


@requires_pyarx
def test_bi_arx5_observation_reports_external_gripper_position():
    robot = _make_bi_arx5()
    robot._is_connected = True
    robot.left_arm = _FakeArm()
    robot.right_arm = _FakeArm()
    robot._left_gripper = _FakeGripper(0.25)
    robot._right_gripper = _FakeGripper(0.75)

    obs = robot.get_observation()

    assert obs["left_gripper.pos"] == 0.25
    assert obs["right_gripper.pos"] == 0.75


@requires_pyarx
def test_arx5_follower_routes_gripper_to_external_driver():
    """Single-arm follower: observation/action use the external gripper in [0, 1]."""
    import pyarx

    from lerobot.robots.arx5_follower.config_arx5_follower import ARX5ControlMode

    cfg = ARX5FollowerConfig(
        arm_model="X5_taccap_rs00",
        control_mode=ARX5ControlMode.JOINT_CONTROL,
        gripper=TaccapFollowerConfig(auto_discover_cameras=False),
    )
    with (
        patch.object(pyarx, "Arx5Solver", _FakeSolver),
        patch("lerobot.robots.arx5_follower.arx5_follower.make_cameras_from_configs", return_value={}),
    ):
        follower = __import__("lerobot.robots.arx5_follower.arx5_follower", fromlist=["ARX5Follower"]).ARX5Follower(cfg)

    follower._is_connected = True
    follower.arm = _FakeArm()
    follower._gripper = _FakeGripper(0.6)

    obs = follower.get_observation()
    assert obs["gripper.pos"] == 0.6

    follower._gripper = _FakeGripper(0.1)
    action = {
        **{f"joint_{i}.pos": 0.0 for i in range(1, 7)},
        "gripper.pos": 0.9,
    }
    follower._cmd_buffer = pyarx.JointState(6)
    follower.send_action(action)
    assert follower._gripper.commands == [0.9]
    assert follower._cmd_buffer.gripper_pos == 0.0


# --------------------------------------------------------------------------- #
# Shared Cartesian-loop API: pose re-sync + reset
# --------------------------------------------------------------------------- #


def _make_follower(control_mode="cartesian_control", gripper=None):
    """Construct ARX5Follower without touching hardware."""
    import pyarx

    from lerobot.robots.arx5_follower.config_arx5_follower import ARX5ControlMode

    cfg = ARX5FollowerConfig(
        arm_model="X5_taccap_rs00",
        control_mode=ARX5ControlMode(control_mode),
        gripper=gripper,
    )
    with (
        patch.object(pyarx, "Arx5Solver", _FakeSolver),
        patch("lerobot.robots.arx5_follower.arx5_follower.make_cameras_from_configs", return_value={}),
    ):
        return __import__("lerobot.robots.arx5_follower.arx5_follower", fromlist=["ARX5Follower"]).ARX5Follower(cfg)


@requires_pyarx
def test_bi_arx5_get_current_tcp_pose_quat_is_per_arm_with_gripper():
    robot = _make_bi_arx5()
    robot.config.control_mode = __import__(
        "lerobot.robots.bi_arx5.config_bi_arx5", fromlist=["BiARX5ControlMode"]
    ).BiARX5ControlMode.CARTESIAN_CONTROL
    robot._is_connected = True
    robot.left_arm = _FakeArm(eef_pose=[0.1, 0.2, 0.3, 0.0, 0.0, np.pi / 2], gripper_pos=0.25)
    robot.right_arm = _FakeArm(eef_pose=[0.4, 0.5, 0.6, 0.0, 0.0, 0.0], gripper_pos=0.75)
    robot._left_gripper = _FakeGripper(0.25)
    robot._right_gripper = _FakeGripper(0.75)

    left, right = robot.get_current_tcp_pose_quat()

    assert left.shape == (8,)
    assert right.shape == (8,)
    np.testing.assert_allclose(left[:3], [0.1, 0.2, 0.3])
    np.testing.assert_allclose(right[:3], [0.4, 0.5, 0.6])
    # yaw = pi/2 -> quaternion [cos(pi/4), 0, 0, sin(pi/4)]
    np.testing.assert_allclose(left[3:7], [np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4)], atol=1e-9)
    np.testing.assert_allclose(right[3:7], [1.0, 0.0, 0.0, 0.0], atol=1e-9)
    assert left[7] == 0.25
    assert right[7] == 0.75


@requires_pyarx
def test_bi_arx5_reset_to_initial_position_drives_start_and_bumps_generation():
    robot = _make_bi_arx5()
    robot._is_connected = True
    robot.smooth_go_start = lambda: None

    assert robot.reset_generation == 0
    robot.reset_to_initial_position()
    assert robot.reset_generation == 1


@requires_pyarx
def test_arx5_follower_get_current_tcp_pose_quat_matches_observation_pose():
    follower = _make_follower()
    follower._is_connected = True
    follower.arm = _FakeArm(eef_pose=[0.1, 0.2, 0.3, 0.0, 0.0, np.pi / 2], gripper_pos=0.5)
    follower._gripper = _FakeGripper(0.6)

    pose = follower.get_current_tcp_pose_quat()

    assert pose.shape == (8,)
    np.testing.assert_allclose(pose[:3], [0.1, 0.2, 0.3])
    np.testing.assert_allclose(pose[3:7], [np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4)], atol=1e-9)
    assert pose[7] == 0.6


@requires_pyarx
def test_arx5_follower_reset_to_initial_position_drives_start_and_bumps_generation():
    follower = _make_follower()
    follower._is_connected = True
    follower.smooth_go_start = lambda: None

    assert follower.reset_generation == 0
    follower.reset_to_initial_position()
    assert follower.reset_generation == 1


def test_recipe_start_position_is_not_overwritten_by_control_mode_default():
    """A recipe that names a start pose must keep it; only None means 'default'."""
    from lerobot.robots.bi_arx5.config_bi_arx5 import BiARX5ControlMode

    pose = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.5]
    bi = BiARX5Config(start_position=pose, control_mode=BiARX5ControlMode.CARTESIAN_CONTROL)
    assert bi.start_position == pose

    from lerobot.robots.arx5_follower.config_arx5_follower import ARX5ControlMode

    follower = ARX5FollowerConfig(start_position=pose, control_mode=ARX5ControlMode.CARTESIAN_CONTROL)
    assert follower.start_position == pose

    # And an unset pose still resolves to the control mode's stock pose.
    assert ARX5FollowerConfig(control_mode=ARX5ControlMode.JOINT_CONTROL).start_position[-1] == 1.0
    assert BiARX5Config().start_position is None
