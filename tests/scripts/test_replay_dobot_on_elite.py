"""Unit tests for scripts/replay_dobot_on_elite.py (bare flange and DH AG-95 modes)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from lerobot.grippers import DHAG95GripperConfig

SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "replay_dobot_on_elite.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("replay_dobot_on_elite", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


replay = _load_module()


def test_matrix_to_action_optional_gripper():
    T = np.eye(4, dtype=np.float64)
    T[:3, 3] = [0.4, 0.2, 0.15]

    bare = replay._matrix_to_action(T)
    assert "gripper.pos" not in bare
    assert bare["tcp.x"] == pytest.approx(0.4)
    assert bare["tcp.r1"] == pytest.approx(1.0)
    assert bare["tcp.r5"] == pytest.approx(1.0)

    with_gripper = replay._matrix_to_action(T, gripper_pos=0.75)
    assert with_gripper["gripper.pos"] == pytest.approx(0.75)


def test_extract_gripper_targets_binary_and_continuous():
    actions = np.zeros((6, 10), dtype=np.float64)
    actions[:, 9] = [1.0, 0.9, 0.4, 0.0, 0.6, 1.0]

    binary_cfg = DHAG95GripperConfig(binary_gripper_actions=True, gripper_open_threshold=0.5)
    raw, mapped = replay._extract_gripper_targets(actions, 9, binary_cfg)
    assert np.allclose(raw, [1.0, 0.9, 0.4, 0.0, 0.6, 1.0])
    assert mapped.tolist() == [1.0, 1.0, 0.0, 0.0, 1.0, 1.0]
    assert replay._count_gripper_transitions(mapped) == 2

    cont_cfg = DHAG95GripperConfig(binary_gripper_actions=False)
    _, cont_mapped = replay._extract_gripper_targets(actions, 9, cont_cfg)
    assert np.allclose(cont_mapped, raw)
    assert replay._count_gripper_transitions(cont_mapped) == 5


def test_extract_gripper_targets_rejects_missing_or_out_of_range():
    cfg = DHAG95GripperConfig()
    with pytest.raises(ValueError, match="no 'gripper.pos' column"):
        replay._extract_gripper_targets(np.zeros((2, 9)), None, cfg)

    bad = np.zeros((2, 10), dtype=np.float64)
    bad[1, 9] = 1.2
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        replay._extract_gripper_targets(bad, 9, cfg)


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


def test_ssh_password_uses_env_or_prompts_privately(monkeypatch):
    monkeypatch.setenv("TEST_REPLAY_SSH_PW", "from-env")
    with replay._ssh_password("TEST_REPLAY_SSH_PW", "192.0.2.1"):
        assert replay.os.environ["TEST_REPLAY_SSH_PW"] == "from-env"

    monkeypatch.delenv("TEST_REPLAY_SSH_PW", raising=False)
    monkeypatch.setattr(replay.sys, "stdin", SimpleNamespace(isatty=lambda: False))
    with pytest.raises(replay.PasswordInputError, match="TEST_REPLAY_SSH_PW is unset"):
        with replay._ssh_password("TEST_REPLAY_SSH_PW", "192.0.2.1"):
            pass

    monkeypatch.setattr(replay.sys, "stdin", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(replay.getpass, "getpass", lambda _prompt: "typed-secret")
    with replay._ssh_password("TEST_REPLAY_SSH_PW", "192.0.2.1"):
        assert replay.os.environ["TEST_REPLAY_SSH_PW"] == "typed-secret"
    assert "TEST_REPLAY_SSH_PW" not in replay.os.environ


def _make_fake_actions() -> tuple[np.ndarray, np.ndarray, float, int]:
    actions = np.zeros((3, 10), dtype=np.float64)
    # Identity rotation 6D: col1=[1,0,0], col2=[0,1,0]
    actions[:, 0] = 0.45
    actions[:, 1] = 0.20
    actions[:, 2] = 0.10
    actions[:, 3] = 1.0
    actions[:, 7] = 1.0
    actions[:, 9] = [1.0, 0.2, 0.9]
    timestamps = np.array([0.0, 0.01, 0.02], dtype=np.float64)
    return actions, timestamps, 30.0, 9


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


def test_main_dh_ag95_streams_gripper_and_syncs_frame0(monkeypatch, tmp_path):
    monkeypatch.setenv("ELITE_SSH_PASSWORD", "test-pw")
    monkeypatch.setattr(replay, "_load_episode", lambda _ds, _ep: _make_fake_actions())
    monkeypatch.setattr(replay, "precise_sleep", lambda _s: None)

    q0 = np.array([3.1, -1.4, 2.0, -1.9, -1.5, 0.2], dtype=np.float64)
    stats = {
        "frames": 3,
        "ik_failed_frames": 0,
        "max_ik_pos_err_mm": 0.05,
        "tcp_xyz_min_m": [0.45, 0.20, 0.10],
        "tcp_xyz_max_m": [0.45, 0.20, 0.10],
        "flange_z_min_m": 0.3368,
        "flange_z_max_m": 0.3368,
        "q0_deg": np.rad2deg(q0).tolist(),
        "q_min_deg": np.rad2deg(q0).tolist(),
        "q_max_deg": np.rad2deg(q0).tolist(),
        "lower_limits": np.full(6, -2 * np.pi),
        "upper_limits": np.full(6, 2 * np.pi),
    }
    captured_tool = {}

    def fake_precheck(targets, tool_4x4, seed_q):
        captured_tool["tool_4x4"] = tool_4x4.copy()
        return q0.copy(), stats

    monkeypatch.setattr(replay, "_offline_precheck", fake_precheck)

    sent_actions: list[dict[str, float]] = []
    call_order: list[str] = []

    class FakeGripper:
        def read_status(self):
            call_order.append("read_status")
            return {"initialized": 1, "grip_state": 1, "position": 1.0}

        def initialize_gripper_position(self, pos):
            call_order.append(f"init_gripper:{pos:.2f}")

    created = {}

    class FakeRobot:
        def __init__(self, config):
            self.config = config
            self._rtsi = SimpleNamespace(getActualJointPositions=lambda: q0.tolist())
            self._gripper = FakeGripper() if config.gripper is not None else None
            created["robot"] = self

        def connect(self, go_to_start=True):
            assert go_to_start is False
            call_order.append("connect")

        def _move_j_blocking(self, q, duration):
            call_order.append("movej")

        def send_action(self, action):
            sent_actions.append(dict(action))

        def disconnect(self):
            call_order.append("disconnect")

    monkeypatch.setattr(replay, "EliteCS66RT", FakeRobot)
    inputs = iter(["", ""])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(inputs))

    rc = replay.main(
        [
            str(tmp_path),
            "--gripper",
            "dh-ag95",
            "--gripper-force",
            "55",
            "--robot-ip",
            "192.168.111.102",
        ]
    )
    assert rc == 0
    assert np.allclose(captured_tool["tool_4x4"][:3, 3], replay.DEFAULT_TOOL_XYZ)
    cfg = created["robot"].config
    assert cfg.tool_transform is None
    assert isinstance(cfg.gripper, DHAG95GripperConfig)
    assert cfg.gripper.gripper_force == 55
    assert cfg.gripper.binary_gripper_actions is True
    assert cfg.tool_rs485.tcp_port == 54321
    assert call_order == ["connect", "read_status", "movej", "init_gripper:1.00", "read_status", "disconnect"]
    assert [a["gripper.pos"] for a in sent_actions] == [1.0, 0.2, 0.9]


def test_main_bare_flange_keeps_gripper_disabled(monkeypatch, tmp_path):
    monkeypatch.setattr(replay, "_load_episode", lambda _ds, _ep: _make_fake_actions())
    monkeypatch.setattr(replay, "precise_sleep", lambda _s: None)

    q0 = np.array([3.1, -1.4, 2.0, -1.9, -1.5, 0.2], dtype=np.float64)
    stats = {
        "frames": 3,
        "ik_failed_frames": 0,
        "max_ik_pos_err_mm": 0.05,
        "tcp_xyz_min_m": [0.45, 0.20, -0.08],
        "tcp_xyz_max_m": [0.45, 0.20, 0.10],
        "flange_z_min_m": 0.13,
        "flange_z_max_m": 0.31,
        "q0_deg": np.rad2deg(q0).tolist(),
        "q_min_deg": np.rad2deg(q0).tolist(),
        "q_max_deg": np.rad2deg(q0).tolist(),
        "lower_limits": np.full(6, -2 * np.pi),
        "upper_limits": np.full(6, 2 * np.pi),
    }
    monkeypatch.setattr(replay, "_offline_precheck", lambda *_a: (q0.copy(), stats))

    sent_actions: list[dict[str, float]] = []
    created = {}

    class FakeRobot:
        def __init__(self, config):
            self.config = config
            self._rtsi = SimpleNamespace(getActualJointPositions=lambda: q0.tolist())
            self._gripper = None
            created["robot"] = self

        def connect(self, go_to_start=True):
            pass

        def _move_j_blocking(self, q, duration):
            pass

        def send_action(self, action):
            sent_actions.append(dict(action))

        def disconnect(self):
            pass

    monkeypatch.setattr(replay, "EliteCS66RT", FakeRobot)
    inputs = iter(["", ""])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(inputs))

    rc = replay.main([str(tmp_path)])
    assert rc == 0
    assert created["robot"].config.gripper is None
    assert len(sent_actions) == 3
    assert all("gripper.pos" not in a for a in sent_actions)
