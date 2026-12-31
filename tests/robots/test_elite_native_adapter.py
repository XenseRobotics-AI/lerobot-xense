"""Adapter behaviour around the native libpyelite driver, with the driver mocked.

Most tests need no libpyelite and cover the review fixes for PR #30 on every
host. Native configuration mapping tests require the optional SDK.
"""

import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import draccus
import numpy as np
import pytest
import yaml

from lerobot.cameras.realsense.configuration_realsense import RealSenseCameraConfig  # noqa: F401
from lerobot.robots.bi_elite_cs66_rt.bi_elite_cs66_rt import BiEliteCS66RT
from lerobot.robots.bi_elite_cs66_rt.config_bi_elite_cs66_rt import BiEliteCS66RTConfig
from lerobot.robots.bi_elite_cs66_rt.pico4 import EliteBiPico4Action
from lerobot.robots.elite_cs66_rt.config_elite_cs66_rt import EliteCS66RTConfig
from lerobot.robots.elite_cs66_rt.elite_cs66_rt import (
    EliteCS66RT,
    _configure_native_driver,
    _derive_controller_tool,
    _import_elite_sdk,
    _pose6_to_matrix,
)
from lerobot.utils.rotation import Rotation

MEASURED_RPY = [0.4, -0.1, 0.3, 0.0, 0.0, 0.0]  # RTSI [x, y, z, roll, pitch, yaw]


def _status(running=True, error="", reset_active=False):
    return SimpleNamespace(running=running, error=error, reset_active=reset_active)


def _driver(running=True, error=""):
    driver = Mock()
    driver.status.return_value = _status(running, error)
    driver.commanded_pose.return_value = np.eye(4)
    return driver


def _rtsi():
    rtsi = Mock()
    rtsi.getActualTCPPose.return_value = list(MEASURED_RPY)
    rtsi.getActualJointPositions.return_value = [0.0] * 6
    return rtsi


# Robots built with mocked drivers but marked connected. Robot.__del__ would
# otherwise disconnect them at GC time, driving the mocks from the bimanual
# return-home thread pool and deadlocking on Mock's internal lock.
_ROBOTS: list = []


@pytest.fixture(autouse=True)
def _disconnect_mocked_robots():
    yield
    while _ROBOTS:
        _ROBOTS.pop()._is_connected = False


def _single():
    robot = EliteCS66RT(EliteCS66RTConfig(gripper=None, cameras={}))
    robot._driver, robot._rtsi = _driver(), _rtsi()
    robot._is_connected = True
    _ROBOTS.append(robot)
    return robot


def _bi():
    robot = BiEliteCS66RT(
        BiEliteCS66RTConfig(
            left_use_gripper=False,
            right_use_gripper=False,
            left_world_rotation=np.eye(3).tolist(),
            right_world_rotation=np.eye(3).tolist(),
        )
    )
    for side in ("left", "right"):
        robot._driver[side], robot._rtsi[side] = _driver(), _rtsi()
    robot._is_connected = True
    _ROBOTS.append(robot)
    return robot


def _pose(rotvec, xyz=(0.3, 0.0, 0.4)):
    return np.concatenate([xyz, rotvec]).astype(np.float64)


def test_bimanual_tracking_gap_is_distinct_from_input_jump_and_throttled(monkeypatch):
    robot = _bi()
    robot.logger = Mock()
    robot.config.native_max_target_rotation_jump = 0.3
    robot.config.native_max_target_translation_jump = 0.1
    target = _pose([0, 0, 0.502366], xyz=MEASURED_RPY[:3])
    robot._last_tcp_command["left"] = _pose([0, 0, 0.4765], xyz=MEASURED_RPY[:3])
    status = robot._driver["left"].status.return_value
    status.commanded_pose = _pose6_to_matrix(_pose([0, 0, 0.1], xyz=MEASURED_RPY[:3])).ravel()
    status.planner = SimpleNamespace(sequence=2646)
    status.rollbacks, status.last_rollback_sequence, status.last_seed_reason = 3, 2645, "rollback"
    clock = Mock(return_value=1.0)
    monkeypatch.setattr("lerobot.robots.bi_elite_cs66_rt.bi_elite_cs66_rt.time", SimpleNamespace(monotonic=clock))
    for _ in range(2):
        robot._trace_send_action("left", {}, target)
    robot.logger.warn.assert_called_once()
    msg = robot.logger.warn.call_args.args[0]
    assert "TCP TRACKING GAP" in msg and "d_ang(vs_last=1.48deg)" in msg
    assert "vs_measured=(0.00mm,0.5024rad)" in msg
    assert "vs_published=(0.00mm,0.4024rad) published_sequence=2646" in msg
    assert "rollbacks=3 last_rollback_sequence=2645 last_seed_reason=rollback" in msg
    clock.return_value = 2.0
    robot._trace_send_action("left", {}, target)
    assert robot.logger.warn.call_count == 2


def test_bimanual_trace_keeps_command_deltas_without_measured_feedback():
    robot = _bi()
    robot.logger = Mock()
    feedback = robot._rtsi["left"].getActualTCPPose
    robot.send_action({"left_tcp.x": 0.40})
    feedback.assert_called_once()
    robot.send_action({"left_tcp.x": 0.41})
    feedback.assert_called_once()
    robot.config.native_max_target_translation_jump = 0.1
    feedback.side_effect = RuntimeError("feedback unavailable")
    sent = robot.send_action({"left_tcp.x": 0.42})
    assert feedback.call_count == 2
    assert sent["left_tcp.x"] == pytest.approx(0.42)
    assert any(
        "[left]" in msg and "vs_last=10.00mm" in msg and "vs_measured=" not in msg
        for (msg,), _ in robot.logger.debug.call_args_list
    )


def test_bimanual_rollback_diagnostics_compatible_with_old_wheel():
    assert BiEliteCS66RT._rollback_trace(_status()) == "rollback_diagnostics=unavailable"


def test_clamp_reports_accepted_world_goal_and_warns_even_without_tracing():
    robot = _bi()
    robot.logger = Mock()
    robot.config.clamp_cartesian_target_jumps = True
    robot.config.trace_servoj = False
    robot._R_wb["left"] = Rotation.from_rotvec([0.4, -0.2, 0.1]).as_matrix()
    robot._p_wb["left"] = np.array([-0.08, 0.28, 1.22])
    left, right = robot._driver["left"], robot._driver["right"]
    applied = _pose([0, 0, 0.3], xyz=(0.1, 0, 0))
    left.submit_clamped_target.return_value = (8, _pose6_to_matrix(applied), True)
    right.submit_clamped_target.side_effect = lambda raw: (8, raw, False)
    target = _pose([0, 0, 0.9], xyz=(0.3, 0, 0))
    action = robot._tcp_rotvec_to_feature_values("left", robot._base_pose6_to_world("left", target))
    expected = robot._tcp_rotvec_to_feature_values("left", robot._base_pose6_to_world("left", applied))
    action["right_tcp.x"] = 0.01
    for _ in range(2):
        sent = robot.send_action(action)
        np.testing.assert_allclose(left.submit_clamped_target.call_args.args[0], _pose6_to_matrix(target), atol=1e-6)
        for key, value in expected.items():
            assert sent[key] == pytest.approx(value, abs=1e-6)
        assert sent["right_tcp.x"] == pytest.approx(0.01)
        np.testing.assert_allclose(robot._last_tcp_command["left"], applied, atol=1e-9)
    left.submit_target.assert_not_called()
    robot.logger.warn.assert_called_once()
    assert "[left] TCP JUMP CLAMPED sequence=8" in robot.logger.warn.call_args.args[0]


def test_clamping_does_not_swallow_a_controller_fault():
    robot = _bi()
    robot.config.clamp_cartesian_target_jumps = True
    robot._driver["left"].submit_clamped_target.side_effect = RuntimeError("controller fault")
    with pytest.raises(RuntimeError, match="controller fault"):
        robot.send_action({"left_tcp.x": 0.5})
    robot._driver["right"].submit_clamped_target.assert_not_called()


@pytest.mark.parametrize("clamp", [False, True])
def test_release_cancels_once_and_holds_tcp_action_while_other_arm_tracks(clamp):
    robot = _bi()
    robot.config.trace_servoj = False
    robot.config.clamp_cartesian_target_jumps = clamp
    left, right = robot._driver.values()
    robot._gripper["right"] = gripper = Mock()
    for driver in (left, right):
        driver.submit_clamped_target.side_effect = lambda raw: (1, raw, False)
    submit = "submit_clamped_target" if clamp else "submit_target"
    action = {"left_tcp.x": 0.31, "right_tcp.x": 0.55, "right_gripper.pos": 0.6}
    robot.send_action(EliteBiPico4Action(action, frozenset({"right"})))
    right.cancel.assert_not_called()
    getattr(right, submit).assert_not_called()
    action.update(robot._tcp_rotvec_to_feature_values("right", _pose([0.1, 0.2, 0.3], (0.55, 0.01, 0.3))))
    active = robot.send_action(action)
    expected = {k: v for k, v in active.items() if k.startswith("right_tcp.")}
    assert len(expected) == 9
    assert expected["right_tcp.x"] == pytest.approx(0.55)
    released = EliteBiPico4Action(action, frozenset({"right"}))
    for x in (0.39, 0.40, 0.41):
        released["right_gripper.pos"] = x
        robot._rtsi["right"].getActualTCPPose.return_value = [x, *MEASURED_RPY[1:]]
        sent = robot.send_action(released)
        assert {k: sent[k] for k in expected} == expected
        assert sent["left_tcp.x"] == pytest.approx(0.31)
        assert sent["right_gripper.pos"] == x
        gripper.set_gripper_position.assert_called_with(x)
        assert set(sent) == set(robot.action_features)
    right.cancel.assert_called_once_with()
    left.cancel.assert_not_called()
    assert getattr(left, submit).call_count == gripper.set_gripper_position.call_count == 5
    assert getattr(right, submit).call_count == 1
    assert robot._last_tcp_command["right"] is None
    assert robot._last_submit_time["right"] == 0.0
    action["right_tcp.x"] = 0.41
    assert robot.send_action(action)["right_tcp.x"] == pytest.approx(0.41)
    assert getattr(right, submit).call_count == 2


def test_release_holds_accepted_goal_and_reset_restores_pico_seed():
    robot = _bi()
    robot.config.clamp_cartesian_target_jumps = True
    robot.config.trace_servoj = False
    left = robot._driver["left"]
    applied = _pose([0.0, 0.0, 0.3], (0.11, 0.01, 0.25))
    left.submit_clamped_target.return_value = (1, _pose6_to_matrix(applied), True)
    both = frozenset({"left", "right"})
    idle = EliteBiPico4Action({"left_tcp.x": 0.38}, both)
    assert robot.send_action(idle)["left_tcp.x"] == pytest.approx(0.38)
    robot._rtsi["left"].getActualTCPPose.return_value = [0.35, *MEASURED_RPY[1:]]
    target = robot._tcp_rotvec_to_feature_values("left", _pose([0, 0, 0.9], (0.32, 0.05, 0.23)))
    active = robot.send_action(EliteBiPico4Action(target, frozenset({"right"})))
    assert active["left_tcp.x"] == pytest.approx(0.11)
    for key, value in robot._tcp_rotvec_to_feature_values("left", applied).items():
        assert active[key] == pytest.approx(value, abs=1e-6)
    np.testing.assert_allclose(robot._last_tcp_command["left"], applied, atol=1e-9)
    assert robot.send_action(EliteBiPico4Action(target, both)) == active
    assert robot.send_action(EliteBiPico4Action({"left_tcp.x": 0.6}, both)) == active
    left.submit_clamped_target.assert_called_once()
    left.cancel.assert_called_once()
    robot._clear_reset_targets()
    assert robot.send_action(EliteBiPico4Action({"left_tcp.x": 0.34}, both))["left_tcp.x"] == pytest.approx(0.34)
    left.cancel.assert_called_once()


def test_released_grips_do_not_hide_faults_or_cancel_a_reset():
    robot = _bi()
    disabled = EliteBiPico4Action({}, frozenset({"left", "right"}))
    robot._last_submit_time["left"] = 1.0
    robot._joint_reset.active = True
    robot.send_action(disabled)
    robot._driver["left"].cancel.assert_not_called()
    robot._joint_reset.active = False
    robot._driver["right"].check_error.side_effect = RuntimeError("sender failure")
    with pytest.raises(RuntimeError, match="sender failure"):
        robot.send_action(disabled)


# ── MoveJ keeps the servo alive ─────────────────────────────────────────────


@pytest.mark.parametrize("make", [_single, _bi])
def test_failed_movej_restarts_servo_and_reraises(make):
    robot = make()
    driver = robot._driver if isinstance(robot, EliteCS66RT) else robot._driver["left"]
    driver.moveJ.side_effect = RuntimeError("MoveJ timed out")
    args = ([0.0] * 6, 1.0) if isinstance(robot, EliteCS66RT) else ("left", [0.0] * 6, 1.0)
    with pytest.raises(RuntimeError, match="MoveJ timed out"):
        robot._move_j_blocking(*args)
    driver.stopServo.assert_called_once()
    driver.startServo.assert_called_once()


def test_movej_error_wins_over_restart_error():
    robot = _single()
    robot._driver.moveJ.side_effect = RuntimeError("MoveJ timed out")
    robot._driver.startServo.side_effect = RuntimeError("RTSI timestamp is not advancing")
    with pytest.raises(RuntimeError, match="MoveJ timed out"):
        robot._move_j_blocking([0.0] * 6, 1.0)


def test_restart_failure_after_successful_movej_is_raised():
    robot = _single()
    robot._driver.startServo.side_effect = RuntimeError("RTSI timestamp is not advancing")
    with pytest.raises(RuntimeError, match="not advancing"):
        robot._move_j_blocking([0.0] * 6, 1.0)


def test_movej_drops_the_stale_streamed_target():
    robot = _single()
    robot._last_tcp_command = _pose([0.0, 0.0, 1.0])
    robot._move_j_blocking([0.0] * 6, 1.0)
    assert robot._last_tcp_command is None


# ── Partial actions merge against the last submitted target ─────────────────


def test_position_only_action_keeps_the_in_flight_rotation():
    robot = _single()
    goal = _pose([0.0, 0.0, 1.2])
    robot._last_tcp_command, robot._last_submit_time = goal.copy(), time.monotonic()
    # The planner is still rotating: its commanded pose sits halfway.
    robot._driver.commanded_pose.return_value = _pose6_to_matrix(_pose([0.0, 0.0, 0.6]))

    target = robot._cartesian_action_to_tcp_pose({"tcp.x": 0.5})

    np.testing.assert_allclose(target[:3], [0.5, 0.0, 0.4])
    np.testing.assert_allclose(Rotation.from_rotvec(target[3:]).as_matrix(), _pose6_to_matrix(goal)[:3, :3])


def test_stale_target_falls_back_to_the_commanded_pose():
    robot = _single()
    robot._last_tcp_command = _pose([0.0, 0.0, 1.2])
    robot._last_submit_time = time.monotonic() - robot.config.command_stale_timeout_s - 1.0
    commanded = _pose([0.0, 0.0, 0.6])
    robot._driver.commanded_pose.return_value = _pose6_to_matrix(commanded)
    np.testing.assert_allclose(robot._merge_base_pose(), commanded, atol=1e-12)


def test_faulted_servo_merges_against_the_measured_tcp():
    robot = _single()
    robot._last_tcp_command, robot._last_submit_time = _pose([0.0, 0.0, 1.2]), time.monotonic()
    robot._driver.status.return_value = _status(running=False, error="RTSI feedback stale")
    np.testing.assert_allclose(robot._merge_base_pose()[:3], MEASURED_RPY[:3])


def test_bimanual_position_only_action_keeps_the_in_flight_rotation():
    robot = _bi()
    goal = _pose([0.0, 0.0, 1.2])
    robot._last_tcp_command["left"], robot._last_submit_time["left"] = goal.copy(), time.monotonic()
    robot._driver["left"].commanded_pose.return_value = _pose6_to_matrix(_pose([0.0, 0.0, 0.6]))

    target = robot._cartesian_action_to_tcp_pose("left", {"left_tcp.x": 0.5})

    np.testing.assert_allclose(Rotation.from_rotvec(target[3:]).as_matrix(), _pose6_to_matrix(goal)[:3, :3])


def test_submit_records_target_and_time():
    robot = _single()
    before = time.monotonic()
    robot.send_action({"tcp.x": 0.5})
    robot._driver.submit_target.assert_called_once()
    assert robot._last_tcp_command[0] == 0.5
    assert robot._last_submit_time >= before


# ── Commanded pose getter falls back to the measured TCP ────────────────────


def test_commanded_pose_getter_falls_back_when_servo_is_down():
    robot = _single()
    robot._driver.status.return_value = _status(running=False)
    np.testing.assert_allclose(robot.get_commanded_tcp_pose_euler()[:3], MEASURED_RPY[:3])
    robot._driver.commanded_pose.assert_not_called()


def test_bimanual_commanded_pose_getter_falls_back_per_arm():
    robot = _bi()
    robot._driver["left"].status.return_value = _status(running=False, error="fault")
    robot._driver["right"].commanded_pose.return_value = _pose6_to_matrix(_pose([0.0, 0.0, 0.0], (0.1, 0.2, 0.3)))
    left, right = robot.get_commanded_tcp_pose_euler()
    np.testing.assert_allclose(left[:3], MEASURED_RPY[:3])
    np.testing.assert_allclose(right[:3], [0.1, 0.2, 0.3])
    robot._driver["left"].commanded_pose.assert_not_called()


# ── Controller TCP is derived when tool_transform is unset ──────────────────


def _cs_with_flange(flange):
    model = Mock()
    model.fk.return_value = flange
    return SimpleNamespace(PinkIKModel=Mock(return_value=model))


def _rtsi_at(tcp_matrix):
    # Inverse of the Rz(yaw) @ Ry(pitch) @ Rx(roll) that RTSI feedback encodes.
    r = tcp_matrix[:3, :3]
    roll, pitch, yaw = np.arctan2(r[2, 1], r[2, 2]), -np.arcsin(r[2, 0]), np.arctan2(r[1, 0], r[0, 0])
    rtsi = Mock()
    rtsi.getTimestamp.return_value = 12.5
    rtsi.getActualJointPositions.return_value = [0.1] * 6
    rtsi.getActualTCPPose.return_value = [*tcp_matrix[:3, 3], roll, pitch, yaw]
    return rtsi


def test_derived_tool_recovers_the_pendant_tcp():
    flange = _pose6_to_matrix(_pose([0.3, -0.2, 0.5], (0.4, -0.1, 0.5)))
    tool = _pose6_to_matrix(_pose([0.0, 0.0, 0.2], (0.0019, -0.04363, 0.21187)))
    derived = _derive_controller_tool(_cs_with_flange(flange), _rtsi_at(flange @ tool), "model.urdf")
    np.testing.assert_allclose(np.reshape(derived, (4, 4)), tool, atol=1e-9)


def test_implausible_derived_tool_is_refused():
    flange = np.eye(4)
    far = np.eye(4)
    far[:3, 3] = [0.0, 0.0, 0.9]
    with pytest.raises(RuntimeError, match="from the model flange"):
        _derive_controller_tool(_cs_with_flange(flange), _rtsi_at(far), "model.urdf")


def test_derivation_needs_a_live_rtsi_stream():
    rtsi = _rtsi_at(np.eye(4))
    rtsi.getTimestamp.return_value = 0.0
    with pytest.raises(RuntimeError, match="coherent RTSI sample"):
        _derive_controller_tool(_cs_with_flange(np.eye(4)), rtsi, "model.urdf", timeout_s=0.05)


# ── Config plumbing ─────────────────────────────────────────────────────────


def _native_cfg():
    return pytest.importorskip("libpyelite").EliteDriverConfig()


def test_write_failure_tolerance_reaches_the_native_sender():
    native = _native_cfg()
    _configure_native_driver(native, EliteCS66RTConfig(servo_failure_tolerance_ticks=250), None)
    assert native.max_consecutive_write_failures == 250


@pytest.mark.parametrize("cls", [EliteCS66RTConfig, BiEliteCS66RTConfig])
def test_sender_priority_config(cls):
    assert cls().sender_rt_priority == 40
    for value in (-1, 100, True, 40.5):
        with pytest.raises(ValueError, match="sender_rt_priority"):
            cls(sender_rt_priority=value)


@pytest.mark.parametrize("cls", [EliteCS66RTConfig, BiEliteCS66RTConfig])
@pytest.mark.parametrize("priority", [0, 1, 55, 99])
def test_sender_priority_reaches_native_driver(cls, priority):
    native = _native_cfg()
    _configure_native_driver(native, cls(sender_rt_priority=priority), None)
    assert native.sender_rt_priority == priority


def test_incompatible_wheel_is_rejected_before_connect(monkeypatch):
    sdk = SimpleNamespace(EliteDriverConfig=object, __file__="old-wheel/__init__.py")
    monkeypatch.setitem(sys.modules, "libpyelite", sdk)
    with pytest.raises(RuntimeError, match="old-wheel.*sender_rt_priority.*--install --elite"):
        _import_elite_sdk()


def test_recipe_speed_cap_sets_planner_directly():
    native = _native_cfg()
    _configure_native_driver(native, EliteCS66RTConfig(max_lin_speed=0.25, max_ang_speed=2.0), None)
    assert native.planner.max_linear_velocity == 0.25
    assert native.planner.max_angular_velocity == 2.0


def test_deprecated_native_tcp_speed_aliases_warn_and_reject_conflicts():
    native = _native_cfg()
    with pytest.warns(DeprecationWarning, match="native_max_tcp_linear_velocity"):
        config = EliteCS66RTConfig(native_max_tcp_linear_velocity=0.8)
    with pytest.warns(DeprecationWarning, match="native_max_tcp_linear_velocity"):
        _configure_native_driver(native, config, None)
    assert native.planner.max_linear_velocity == 0.8
    assert native.planner.max_angular_velocity == 1.0

    with (
        pytest.warns(DeprecationWarning, match="native_max_tcp_linear_velocity"),
        pytest.raises(ValueError, match="conflicts with deprecated native_max_tcp_linear_velocity"),
    ):
        BiEliteCS66RTConfig(max_lin_speed=1.0, native_max_tcp_linear_velocity=0.5)


def test_single_and_bimanual_planner_defaults_agree():
    single, bi = EliteCS66RTConfig(), BiEliteCS66RTConfig()
    assert single.max_lin_speed == bi.max_lin_speed is None
    assert single.max_ang_speed == bi.max_ang_speed is None
    assert single.native_max_tcp_linear_velocity == bi.native_max_tcp_linear_velocity is None
    assert single.native_max_tcp_angular_velocity == bi.native_max_tcp_angular_velocity is None
    assert single.command_timeout_ms == bi.command_timeout_ms == 500
    assert single.move_j_timeout_ms == bi.move_j_timeout_ms == 800
    assert single.payload_mass == bi.payload_mass is None
    assert single.payload_cog == bi.payload_cog
    assert single.servoj_lookahead_time == bi.servoj_lookahead_time
    assert single.servoj_gain == bi.servoj_gain
    assert single.native_preserve_configuration and bi.native_preserve_configuration
    assert single.native_joint_motion_limits and bi.native_joint_motion_limits


@pytest.mark.parametrize("cls", [EliteCS66RTConfig, BiEliteCS66RTConfig])
def test_servoj_tuning_reaches_native_driver(cls):
    native = _native_cfg()
    _configure_native_driver(native, cls(servoj_lookahead_time=0.05, servoj_gain=700), None)
    assert native.servoj_lookahead_time == pytest.approx(0.05)
    assert native.servoj_gain == 700


@pytest.mark.parametrize("cls", [EliteCS66RTConfig, BiEliteCS66RTConfig])
def test_configuration_policy_fields_reach_native_planner(cls):
    native = _native_cfg()
    config = cls(
        native_preserve_configuration=True,
        native_configuration_margin=0.08,
        native_configuration_joint_span=2.8,
        native_boundary_orientation_tolerance=0.02,
    )
    _configure_native_driver(native, config, None)
    assert native.planner.preserve_configuration
    assert native.planner.configuration_margin == 0.08
    assert native.planner.configuration_joint_span == 2.8
    assert native.planner.boundary_orientation_tolerance == 0.02


@pytest.mark.parametrize(
    "path", sorted((Path(__file__).resolve().parents[2] / "recipes").glob("*/bi_elite_cs66_rt/*.yaml"))
)
def test_bimanual_recipes_decode_with_native_safety(path):
    values = yaml.safe_load(path.read_text())["robot"]
    values.pop("type")
    config = draccus.decode(BiEliteCS66RTConfig, values)
    assert values["native_collision_hardware_test_mode"] is False
    assert config.native_collision_hardware_test_mode is False
    assert config.max_lin_speed is not None and config.max_lin_speed > 0
    assert config.max_ang_speed is not None and config.max_ang_speed > 0
    assert config.native_max_tcp_linear_velocity is None
    assert config.native_max_tcp_angular_velocity is None
    if path.name.startswith("diagonal-") or path.parent.parent.name == "record":
        assert (config.max_lin_speed, config.max_ang_speed) == (0.25, 1.0)
    assert config.native_cartesian_motion_limits
    assert config.native_joint_motion_limits
    assert config.native_preserve_configuration
    if config.native_assembly is None or config.gripper.type == "serial":
        assert config.native_collision_profile is None
    else:
        assert config.native_collision_profile == "auto"


def test_xgripper_without_collision_keeps_commands_observations_and_record_fields(monkeypatch):
    from lerobot.scripts.lerobot_record import _build_raw_passthrough_dataset_features

    robot = _bi()
    robot._is_connected = False
    for side, position in (("left", 0.2), ("right", 0.7)):
        # Only the existing public gripper API is available; no snapshot method.
        gripper = Mock(spec_set=["config", "get_gripper_position", "set_gripper_position"])
        gripper.config = SimpleNamespace(type="serial")
        gripper.get_gripper_position.return_value = position
        robot._gripper[side] = gripper
        robot._driver[side].status.return_value = _status()
        robot._rtsi[side].getTimestamp.return_value = 1.0
        robot._rtsi[side].getActualJointVelocity.return_value = [0.0] * 6
        robot._rtsi[side].getActualJointTorques.return_value = [0.0] * 6

    monkeypatch.setattr("lerobot.robots.bi_elite_cs66_rt.bi_elite_cs66_rt._import_elite_sdk", Mock())
    monkeypatch.setattr(robot, "_connect_arm", Mock())  # No hardware is contacted.
    configure = Mock(side_effect=AssertionError("collision calibration must not run"))
    publisher = Mock(side_effect=AssertionError("collision snapshots must not start"))
    monkeypatch.setattr(robot, "_configure_station_grippers", configure)
    monkeypatch.setattr(robot, "_start_station_gripper_publisher", publisher)
    robot.connect()
    assert robot.is_connected
    configure.assert_not_called()
    publisher.assert_not_called()
    assert robot._coordinator is None

    observation = robot.get_observation()
    assert observation["left_gripper.pos"] == 0.2
    assert observation["right_gripper.pos"] == 0.7
    action = {"left_gripper.pos": 0.4, "right_gripper.pos": 0.6}
    sent = robot.send_action(action)
    for side in ("left", "right"):
        key = f"{side}_gripper.pos"
        robot._gripper[side].set_gripper_position.assert_called_once_with(action[key])
        assert sent[key] == action[key]

    features = _build_raw_passthrough_dataset_features(robot, use_videos=False)
    for key in action:
        assert key in features["action"]["names"]
        assert key in features["observation.state"]["names"]


def test_servoj_time_error_says_why():
    with pytest.raises(ValueError, match="overruns its period"):
        EliteCS66RTConfig(servoj_time=0.002)


@pytest.mark.parametrize("cls", [EliteCS66RT, BiEliteCS66RT])
def test_missing_timestamp_is_explained(cls, tmp_path):
    recipe = tmp_path / "output_recipe.txt"
    recipe.write_text("actual_TCP_pose\nactual_joint_positions\nactual_joint_speeds\nactual_joint_torques\n")
    robot = _single() if cls is EliteCS66RT else _bi()
    with pytest.raises(ValueError, match="timestamp: the native servo waits for it to advance"):
        robot._validate_output_recipe(str(recipe))


def test_a_libpyelite_without_the_tolerance_field_says_to_rebuild():
    class _OldConfig:  # pybind objects reject unknown attributes the same way
        __slots__ = ("ik", "planner", "command_timeout_ms")

    native = _OldConfig()
    native.ik, native.planner = SimpleNamespace(), SimpleNamespace()
    with pytest.raises(RuntimeError, match="rebuild it"):
        _configure_native_driver(native, EliteCS66RTConfig(), None)


def test_hardware_test_mode_requires_collision_checking():
    with pytest.raises(ValueError, match="requires an enabled native_collision_profile"):
        BiEliteCS66RTConfig(native_collision_hardware_test_mode=True)
