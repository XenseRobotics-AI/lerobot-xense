import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import yaml

from lerobot.robots.bi_elite_cs66_rt.station_guard import StationCoordinator, open_station


def joint_steps(previous, delta=0.0001):
    return [
        SimpleNamespace(
            previous=list(q),
            candidate=(np.asarray(q) + delta).tolist(),
            active=True,
            lower=[-6.3] * 6,
            upper=[6.3] * 6,
            max_velocity=[1.0] * 6,
            joint_motion_limits=False,
            max_acceleration=[0.0] * 6,
            max_jerk=[0.0] * 6,
            intercepted_translation_gap=0.0,
        )
        for q in previous
    ]


@pytest.mark.parametrize(
    "decision", ["SAFE", "INTERCEPTED_HOLD", "RETREAT", "UNCHECKED", "unknown", "string", "integer"]
)
def test_only_approved_joint_pair_can_reach_senders(decision):
    status = pytest.importorskip("xense_roboguard").StepStatus
    previous = [[0.1] * 6, [-0.2] * 6]
    approved = [[0.10001] * 6, [-0.19998] * 6]
    unexpected = {"unknown": object(), "string": "SAFE", "integer": int(status.SAFE)}
    flag = unexpected.get(decision, getattr(status, decision, None))
    station, logger = Mock(), Mock()
    station.guard.certify_step.return_value = SimpleNamespace(status=flag, q=approved)
    adapter = StationCoordinator(station, None, 0.004, logger)
    command, hold = adapter.filter_step(joint_steps(previous), 0.004)
    if decision in ("SAFE", "INTERCEPTED_HOLD"):
        assert command == approved
        assert hold == (decision == "INTERCEPTED_HOLD")
        logger.warn.assert_not_called()
    else:
        assert command == previous and hold
        logger.warn.assert_called_once()


@pytest.mark.parametrize("failure", ["stale_gripper", "bad_shape", "nonfinite"])
def test_failed_certification_latches_a_paired_hold(failure):
    status = pytest.importorskip("xense_roboguard").StepStatus
    station, logger = Mock(), Mock()
    if failure == "stale_gripper":
        station.guard.begin_tick.side_effect = RuntimeError("stale gripper geometry")
    else:
        q = [[0.0] * 6] if failure == "bad_shape" else [[np.nan] * 6] * 2
        station.guard.certify_step.return_value = SimpleNamespace(status=status.SAFE, q=q)
    previous = [[0.1] * 6, [-0.2] * 6]
    adapter = StationCoordinator(station, None, 0.004, logger)
    for _ in range(2):
        assert adapter.filter_step(joint_steps(previous), 0.004) == (previous, True)
    assert adapter.status().error
    logger.warn.assert_called_once()
    station.guard.begin_tick.assert_called_once()


def test_collision_target_gap_warns_once_per_arm_until_reanchored():
    status = pytest.importorskip("xense_roboguard").StepStatus
    station, logger = Mock(), Mock()
    previous = [[0.1] * 6, [-0.2] * 6]
    steps = joint_steps(previous)
    adapter = StationCoordinator(station, None, 0.004, logger)
    for decision, left, right in (
        (status.INTERCEPTED_HOLD, 0.10225, 0),
        (status.SAFE, 0.10225, 0),
        (status.INTERCEPTED_HOLD, 0.11, 0.15),
        (status.SAFE, 0, 0.15),
        (status.INTERCEPTED_HOLD, 0.103, 0),
    ):
        steps[0].intercepted_translation_gap, steps[1].intercepted_translation_gap = left, right
        station.guard.certify_step.return_value = SimpleNamespace(status=decision, q=previous)
        assert adapter.filter_step(steps, 0.004) == (previous, decision == status.INTERCEPTED_HOLD)
    assert [call.args[0].split()[0] for call in logger.warn.call_args_list] == ["[left]", "[right]", "[left]"]


def test_real_station_certifies_one_dual_elite_step():
    pytest.importorskip("xense_roboguard")
    assembly = pytest.importorskip("libpyelite.assembly").Assembly("diagonal-08")
    with open_station(assembly, "auto", [np.eye(4)] * 2) as station:
        steps = joint_steps([assembly.initial_pose(side) for side in ("left", "right")])
        adapter = StationCoordinator(station, None, 0.004, Mock())
        joints, hold = adapter.filter_step(steps, 0.004)
        assert adapter.status().decision == "SAFE" and not hold
        np.testing.assert_allclose(joints, [step.candidate for step in steps])
        assert station.check_joint_path([arm.previous for arm in steps], joints).safe


@pytest.mark.parametrize(("side", "direction"), [(0, -1), (1, 1)], ids=["left", "right"])
def test_hardware_mode_anchors_after_both_start_and_intercepts_on_bench_08(side, direction):
    pytest.importorskip("xense_roboguard")
    assembly_cls = pytest.importorskip("libpyelite.assembly").Assembly
    recipe = Path(__file__).resolve().parents[2] / "recipes/teleop/bi_elite_cs66_rt/diagonal-08-taccap.yaml"
    robot = yaml.safe_load(recipe.read_text())["robot"]
    sides = ("left", "right")
    start = np.array([robot[f"{name}_start_position_rad"] for name in sides])
    tools = [robot[f"{name}_tool_transform"] for name in sides]
    assembly = assembly_cls(robot["native_assembly"])
    profile = robot["native_collision_profile"]
    with (
        open_station(assembly, profile, tools) as normal,
        open_station(assembly, profile, tools, hardware_test_mode=True) as test,
    ):
        adapter = StationCoordinator(test, None, 0.004, Mock())
        step_size = 0.004
        max_steps = 65  # A 0.26 rad shoulder sweep reaches the compact plate on either arm.
        end = start.copy()
        end[side, 1] += direction * step_size * max_steps
        assert normal.check_joint_path(start, end).safe

        # This arm is still finishing MoveJ. Using its in-flight TCP would anchor
        # its plate away from the actual start and change the interception point.
        early = joint_steps(end)
        early[side].active = False
        assert adapter.filter_step(early, 0.004) == (end.tolist(), True)
        _, hold = adapter.filter_step(joint_steps(start, delta=0), 0.004)
        assert adapter.status().decision == "SAFE" and not hold
        expected_plate = "hardware_test_plate_" + sides[side]
        blocked = test.check_joint_path(start, end)
        assert not blocked.safe and expected_plate in blocked.pair

        q = start.copy()
        for _ in range(max_steps):
            steps = joint_steps(q, delta=0)
            steps[side].candidate[1] += direction * step_size
            approved, hold = adapter.filter_step(steps, 0.004)
            assert not adapter.status().error
            q = np.array(approved)
            if hold:
                break
        assert hold and adapter.status().decision == "INTERCEPTED_HOLD"
        assert abs(q[side, 1] - start[side, 1]) < step_size * max_steps
        # A hold resets the guard's dynamics; reset preflight still sees the same plate.
        assert expected_plate in test.check_joint_path(q, end).pair
        steps = joint_steps(q, delta=0)
        steps[side].candidate[1] -= direction * step_size
        approved, hold = adapter.filter_step(steps, 0.004)
        assert not hold and direction * (approved[side][1] - q[side, 1]) < 0


def test_disabled_recipe_overrides_test_profile_for_one_session(tmp_path):
    pytest.importorskip("xense_roboguard")
    assembly = pytest.importorskip("libpyelite.assembly").Assembly("diagonal-08")
    settings = json.loads((assembly.root / "collision.json").read_text())
    settings["hardware_test_mode"] = True
    custom = tmp_path / "collision.json"
    custom.write_text(json.dumps(settings))
    original = custom.read_bytes()
    with open_station(assembly, custom, [np.eye(4)] * 2, hardware_test_mode=False) as station:
        assert station.collision.profile["hardware_test_mode"] is False
        assert custom.read_bytes() == original
    assert custom.read_bytes() == original
