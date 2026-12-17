#!/usr/bin/env python

# Copyright 2026 The XenseRobotics Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""ARX5 recording seeds the teleoperator from the arm's own pose.

`record()` seeds every other Cartesian rig from `get_current_tcp_pose_quat()`
after driving to the start pose. ARX5 fell through to the bare
`teleop.connect()` — Bi-Pico4 then started from a zero pose, so the first grip
sent the arms a target at the world origin. These tests pin the ARX5 branch,
including that it connects *before* the teleoperator is seeded (the seed has to
describe where the arms actually ended up).
"""

import pathlib
from unittest.mock import Mock, patch

import numpy as np
import pytest

from lerobot.robots.arx5_follower.config_arx5_follower import ARX5FollowerConfig
from lerobot.robots.bi_arx5.config_bi_arx5 import BiARX5Config
from lerobot.scripts import lerobot_record as cli
from lerobot.teleoperators.bi_pico4.config_bi_pico4 import BiPico4Config
from lerobot.teleoperators.pico4.config_pico4 import Pico4Config

LEFT = np.array([0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0, 0.7])
RIGHT = np.array([0.4, 0.5, 0.6, 1.0, 0.0, 0.0, 0.0, 0.3])
ONE = np.array([0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0, 0.5])


def _run(robot_cfg, teleop_cfg, *, bimanual: bool):
    events = []
    robot = Mock(
        cameras={},
        name="fake_arx5",
        get_current_tcp_pose_quat=Mock(return_value=(LEFT, RIGHT) if bimanual else ONE),
    )
    robot.connect.side_effect = lambda **kw: events.append(("robot.connect", kw))
    teleop = Mock()
    teleop.connect.side_effect = lambda **kw: events.append(("teleop.connect", kw))
    teleop.is_connected = False

    # num_episodes=0 keeps the record loop out of it: connect + seeding is what
    # this test is about, and both happen before the first episode.
    dataset = cli.DatasetRecordConfig(
        repo_id="Xense/test_arx5_dispatch",
        single_task="dispatch",
        num_episodes=0,
        num_image_writer_processes=0,
        num_image_writer_threads_per_camera=0,
        video=False,
    )
    with (
        patch.object(cli, "make_robot_from_config", return_value=robot),
        patch.object(cli, "make_teleoperator_from_config", return_value=teleop),
        patch.object(cli, "init_keyboard_listener", return_value=(None, {"stop_recording": True})),
        patch.object(cli, "LeRobotDataset"),
        patch.object(cli, "_build_raw_passthrough_dataset_features", return_value={}),
        patch.object(cli, "hw_to_dataset_features", return_value={}),
        patch.object(cli, "combine_feature_dicts", return_value={}),
        patch.object(cli, "sanity_check_dataset_name"),
        patch.object(cli, "sanity_check_dataset_robot_compatibility"),
        patch.object(cli, "VideoEncodingManager"),
        patch.object(cli, "log_say"),
        patch.object(cli, "is_headless", return_value=True),
        patch.object(cli, "logger"),
    ):
        cli.record(cli.RecordConfig(robot=robot_cfg, teleop=teleop_cfg, dataset=dataset))
    return events, robot, teleop


def test_bimanual_arx5_drives_to_start_then_seeds_both_vr_controllers():
    events, robot, teleop = _run(BiARX5Config(), BiPico4Config(), bimanual=True)

    assert robot.connect.call_args.kwargs == {"go_to_start": True}
    np.testing.assert_allclose(teleop.connect.call_args.kwargs["left_tcp_pose_quat"], LEFT)
    np.testing.assert_allclose(teleop.connect.call_args.kwargs["right_tcp_pose_quat"], RIGHT)
    # The arms must have settled before the VR seed is taken from their pose.
    names = [name for name, _ in events]
    assert names.index("robot.connect") < names.index("teleop.connect")


def test_single_arm_arx5_seeds_from_one_pose():
    events, robot, teleop = _run(ARX5FollowerConfig(), Pico4Config(), bimanual=False)

    assert robot.connect.call_args.kwargs == {"go_to_start": True}
    np.testing.assert_allclose(teleop.connect.call_args.kwargs["current_tcp_pose_quat"], ONE)


@pytest.mark.parametrize("config_path", ["recipes/teleop/bi_arx5/template-taccap.yaml"])
def test_arx5_template_recipe_is_refused_at_parse(config_path):
    """The template carries FILL- placeholders, so it must never reach an arm."""
    import draccus
    from draccus.parsers.decoding import DecodingError

    from lerobot.scripts import lerobot_teleoperate

    path = pathlib.Path(__file__).resolve().parents[2] / config_path
    with pytest.raises(DecodingError):
        draccus.parse(lerobot_teleoperate.TeleoperateConfig, config_path=path, args=[])
