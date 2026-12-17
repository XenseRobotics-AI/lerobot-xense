#!/usr/bin/env python

# Copyright 2026 The XenseRobotics Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""ARX5 has to reach the Cartesian loop, not the passive joint monitor.

`arx5_teleop_loop` reads joint states and draws a panel — it never calls
`teleop.get_action()` or `robot.send_action()`. It predates the arm having a
Cartesian path at all, and for a while `bi_arx5 + bi_pico4` routed into it and
did nothing. These tests pin the dispatch: an ARX5 with a Pico4-family
teleoperator must go through the shared Cartesian loop, seeded with the arm's
own TCP pose, and the two Cartesian teleoperators must not be crossed over
(single-arm device on the bimanual arm, or the reverse).
"""

from unittest.mock import Mock, patch

import numpy as np
import pytest

from lerobot.robots.arx5_follower.config_arx5_follower import ARX5FollowerConfig
from lerobot.robots.bi_arx5.config_bi_arx5 import BiARX5Config
from lerobot.scripts import lerobot_teleoperate as cli
from lerobot.scripts.teleop_device_loops import BiPico4Policy, Pico4Policy
from lerobot.teleoperators.bi_pico4.config_bi_pico4 import BiPico4Config
from lerobot.teleoperators.pico4.config_pico4 import Pico4Config

LEFT = np.array([0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0, 0.7])
RIGHT = np.array([0.4, 0.5, 0.6, 1.0, 0.0, 0.0, 0.0, 0.3])
ONE = np.array([0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0, 0.5])


def _run(robot_cfg, teleop_cfg, *, bimanual: bool):
    robot = Mock(
        get_current_tcp_pose_quat=Mock(return_value=(LEFT, RIGHT) if bimanual else ONE),
    )
    teleop = Mock()
    with (
        patch.object(cli, "make_robot_from_config", return_value=robot),
        patch.object(cli, "make_teleoperator_from_config", return_value=teleop),
        patch.object(cli, "run_cartesian_teleop_loop") as loop,
        patch.object(cli, "_cleanup"),
    ):
        cli.teleoperate(cli.TeleoperateConfig(robot=robot_cfg, teleop=teleop_cfg, fps=30))
    return robot, teleop, loop


def test_bimanual_arx5_seeds_both_arms_from_their_own_tcp_pose():
    robot, teleop, loop = _run(BiARX5Config(), BiPico4Config(), bimanual=True)

    robot.connect.assert_called_once_with(go_to_start=True)
    np.testing.assert_allclose(teleop.connect.call_args.kwargs["left_tcp_pose_quat"], LEFT)
    np.testing.assert_allclose(teleop.connect.call_args.kwargs["right_tcp_pose_quat"], RIGHT)
    assert isinstance(loop.call_args.kwargs["policy"], BiPico4Policy)
    # ARX5 has no background servo thread to stand aside for.
    assert loop.call_args.kwargs["honour_rt_moving"] is False


def test_single_arm_arx5_seeds_from_one_tcp_pose():
    robot, teleop, loop = _run(ARX5FollowerConfig(), Pico4Config(), bimanual=False)

    robot.connect.assert_called_once_with(go_to_start=True)
    np.testing.assert_allclose(teleop.connect.call_args.kwargs["current_tcp_pose_quat"], ONE)
    assert isinstance(loop.call_args.kwargs["policy"], Pico4Policy)
    assert loop.call_args.kwargs["honour_rt_moving"] is False


@pytest.mark.parametrize(
    ("robot_cfg", "teleop_cfg"),
    [
        (BiARX5Config(), Pico4Config()),
        (ARX5FollowerConfig(), BiPico4Config()),
    ],
)
def test_cartesian_teleoperators_are_not_crossed_between_arm_shapes(robot_cfg, teleop_cfg):
    """A single-arm device can only address one arm's action keys, and the
    bimanual device emits prefixed keys a single arm never reads. Neither
    pairing may reach the Cartesian loop — and it must fail loudly, because the
    `else` branch below is the passive joint monitor, which would otherwise
    look like a working session that drives nothing.

    `teleoperate()` catches and logs ordinary exceptions rather than
    propagating them, so the assertion is on the log line plus the loop never
    being entered.
    """
    robot = Mock(get_current_tcp_pose_quat=Mock(return_value=(LEFT, RIGHT)))
    with (
        patch.object(cli, "make_robot_from_config", return_value=robot),
        patch.object(cli, "make_teleoperator_from_config", return_value=Mock()),
        patch.object(cli, "run_cartesian_teleop_loop") as loop,
        patch.object(cli, "_cleanup"),
        patch.object(cli, "logger") as log,
    ):
        cli.teleoperate(cli.TeleoperateConfig(robot=robot_cfg, teleop=teleop_cfg, fps=30))
    loop.assert_not_called()
    messages = " ".join(str(c.args[0]) for c in log.error.call_args_list)
    assert "needs --teleop.type=" in messages
