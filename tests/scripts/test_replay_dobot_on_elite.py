"""Unit tests for scripts/replay_dobot_on_elite.py."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "replay_dobot_on_elite.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("replay_dobot_on_elite", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


replay = _load_module()


def test_validate_offline_safety_enforces_ag95_tcp_z_guard():
    stats = {
        "ik_failed_frames": 0,
        "flange_z_min_m": 0.154,
        "tcp_xyz_min_m": [0.42, 0.16, -0.082],
    }
    # Bare flange (min_tcp_z=None) passes because flange_z_min_m >= 0.05.
    replay._validate_offline_safety(stats, min_tcp_z=None)

    # AG-95 guard rejects tcp_z = -0.082 < 0.02 and suggests --z-offset.
    with pytest.raises(RuntimeError, match="--z-offset 0.13"):
        replay._validate_offline_safety(stats, min_tcp_z=0.02)

    # Explicit lower min_tcp_z allows workspace below base_link z=0.
    replay._validate_offline_safety(stats, min_tcp_z=-0.10)

    # Disabling both guards (--no-z-guard) allows arbitrary Z heights.
    replay._validate_offline_safety(
        {"ik_failed_frames": 0, "flange_z_min_m": -0.05, "tcp_xyz_min_m": [0.42, 0.16, -0.20]},
        min_flange_z=None,
        min_tcp_z=None,
    )


def test_seed_for_alignment_preserves_zero_and_shifts_yaw():
    base = replay.DEFAULT_SEED_Q_RAD
    assert np.allclose(replay._seed_for_alignment(base, 0.0, 0.0), base)

    shifted = replay._seed_for_alignment(base, 0.0, 180.0)
    assert np.allclose(shifted[:5], base[:5])
    delta_j6 = ((shifted[5] - base[5] + np.pi) % (2 * np.pi)) - np.pi
    assert abs(abs(delta_j6) - np.pi) < 1e-9


def test_remap_targets_to_controller_tcp_preserves_flange_pose():
    desired_tool = replay._se3_from_xyz_yaw((0.00169, -0.04471, 0.21334), 0.0)
    controller_tool = replay._se3_from_xyz_yaw((0.0, 0.0, 0.0), 0.0)  # bare-flange pendant TCP
    T_flange = replay._se3_from_xyz_yaw((0.4, 0.2, 0.35), 30.0)
    targets = np.stack([T_flange @ desired_tool], axis=0)

    remapped = replay._remap_targets_to_controller_tcp(targets, desired_tool, controller_tool)
    assert np.allclose(remapped[0], T_flange @ controller_tool, atol=1e-12)

    left_pendant = replay._se3_from_xyz_yaw((-0.00037, -0.00049, 0.2368), 180.0)
    remapped_left = replay._remap_targets_to_controller_tcp(targets, desired_tool, left_pendant)
    assert np.allclose(remapped_left[0], T_flange @ left_pendant, atol=1e-12)
