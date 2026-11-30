from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from lerobot.robots.bi_elite_cs66_rt.station_guard import StationCoordinator, make_station


def joint_steps(previous, delta=0.0001):
    return [
        SimpleNamespace(
            previous=list(q), candidate=(np.asarray(q) + delta).tolist(), active=True,
            lower=[-6.3] * 6, upper=[6.3] * 6, max_velocity=[1.0] * 6,
            joint_motion_limits=False, max_acceleration=[0.0] * 6, max_jerk=[0.0] * 6,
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


def test_real_station_certifies_one_dual_elite_step():
    pytest.importorskip("xense_roboguard")
    assembly = pytest.importorskip("libpyelite.assembly").Assembly("diagonal-08")
    station = make_station(assembly, "auto", [np.eye(4)] * 2)
    steps = joint_steps([assembly.initial_pose(side) for side in ("left", "right")])
    adapter = StationCoordinator(station, None, 0.004, Mock())
    joints, hold = adapter.filter_step(steps, 0.004)
    assert adapter.status().decision == "SAFE" and not hold
    np.testing.assert_allclose(joints, [step.candidate for step in steps])
    assert station.check_joint_path([arm.previous for arm in steps], joints).safe
