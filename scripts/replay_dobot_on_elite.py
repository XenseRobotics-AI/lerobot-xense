#!/usr/bin/env python3
"""Replay a Dobot Nova5 LeRobot v3 Cartesian TCP episode on a real single-arm Elite CS66.

Supports two end-effector modes:
- `--gripper none` (default): arm-only replay (never connects or probes gripper hardware).
- `--gripper dh-ag95`: real DH AG-95 control over the Elite controller's tool RS485
  bridge, streaming dataset `gripper.pos` alongside Cartesian TCP poses and syncing the
  jaws to frame 0 before playback.

Key safety design:
- Runs full-episode offline IK & Z-clearance report before touching hardware.
- Connects with `go_to_start=False`, auto-aligns with the controller's active pendant TCP,
  unwraps J1/J6 to the closest branch (preventing cable wrap), and asks for explicit Enter
  confirmation before both the initial MoveJ and trajectory streaming.
"""

from __future__ import annotations

import argparse
import getpass
import json
import math
import os
import sys
import time
import warnings
from contextlib import contextmanager, nullcontext
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from lerobot.grippers import DHAG95GripperConfig
from lerobot.robots.elite_cs66_rt import (
    EliteCS66RT,
    EliteCS66RTConfig,
    EliteCS66RTControlMode,
)
from lerobot.robots.elite_cs66_rt.config_tool_rs485 import EliteToolRS485Config
from lerobot.utils.robot_utils import precise_sleep

DEFAULT_DATASET = Path.home() / ".cache/huggingface/lerobot/Xense/loreal_returns_sorting_0929"
DEFAULT_ROBOT_IP = "192.168.111.102"
# Calibrated AG-95 TCP offset in flange/tool0 frame (237 mm along +Z, matching both Dobot & Elite pendants).
DEFAULT_TOOL_XYZ = (0.0, 0.0, 0.237)
DEFAULT_MIN_FLANGE_Z_M = 0.05
# Fallback seed branch matching the right arm's natural elbow-up configuration.
DEFAULT_SEED_Q_RAD = np.array([3.11362, -1.42725, 2.00239, -1.96193, -1.47410, 0.22052], dtype=np.float64)


class PasswordInputError(ValueError):
    """No usable controller SSH password could be read before opening tool RS485."""


@contextmanager
def _ssh_password(env_name: str, robot_ip: str):
    """Use an existing environment value, or prompt privately for this run only."""
    original = os.environ.get(env_name)
    if original:
        yield
        return
    if not sys.stdin.isatty():
        raise PasswordInputError(
            f"{env_name} is unset or empty. Set it before non-interactive runs, "
            "or run this script in a terminal to enter the controller SSH password."
        )

    print("SSH is used to start the controller's RS485-to-TCP bridge. Password input is hidden.", file=sys.stderr)
    while True:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", getpass.GetPassWarning)
                password = getpass.getpass(f"Elite controller root@{robot_ip} SSH password: ")
        except EOFError:
            raise PasswordInputError("SSH password input ended; no robot connection was opened.") from None
        except getpass.GetPassWarning:
            raise PasswordInputError(
                f"Cannot hide password input in this terminal. Set {env_name} before running the command."
            ) from None
        if password:
            break
        print("SSH password cannot be empty. Try again, or press Ctrl+C to cancel.", file=sys.stderr)

    os.environ[env_name] = password
    try:
        yield
    finally:
        if original is None:
            os.environ.pop(env_name, None)
        else:
            os.environ[env_name] = original


def _r6d_to_matrix(r6d: np.ndarray) -> np.ndarray:
    """Reconstruct SO(3) from 6D rotation [col1(3), col2(3)] via Gram-Schmidt."""
    a1 = np.asarray(r6d[:3], dtype=np.float64)
    a2 = np.asarray(r6d[3:6], dtype=np.float64)
    b1 = a1 / np.linalg.norm(a1)
    b2 = a2 - np.dot(b1, a2) * b1
    b2 = b2 / np.linalg.norm(b2)
    b3 = np.cross(b1, b2)
    return np.column_stack((b1, b2, b3))


def _se3_from_xyz_yaw(xyz: tuple[float, float, float], yaw_deg: float) -> np.ndarray:
    yaw = math.radians(yaw_deg)
    c, s = math.cos(yaw), math.sin(yaw)
    mat = np.eye(4, dtype=np.float64)
    mat[0, 0], mat[0, 1] = c, -s
    mat[1, 0], mat[1, 1] = s, c
    mat[:3, 3] = xyz
    return mat


def _matrix_to_action(T: np.ndarray, gripper_pos: float | None = None) -> dict[str, float]:
    action = {
        "tcp.x": float(T[0, 3]),
        "tcp.y": float(T[1, 3]),
        "tcp.z": float(T[2, 3]),
        "tcp.r1": float(T[0, 0]),
        "tcp.r2": float(T[1, 0]),
        "tcp.r3": float(T[2, 0]),
        "tcp.r4": float(T[0, 1]),
        "tcp.r5": float(T[1, 1]),
        "tcp.r6": float(T[2, 1]),
    }
    if gripper_pos is not None:
        action["gripper.pos"] = float(gripper_pos)
    return action


def _remap_targets_to_controller_tcp(
    targets: np.ndarray,
    desired_tool_4x4: np.ndarray,
    controller_tool_4x4: np.ndarray,
) -> np.ndarray:
    """Express desired-TCP targets in the controller's active pendant TCP frame.

    Enforces `T_flange @ controller_tool == T_stream` <=> `T_flange @ desired_tool == T_target`,
    so libpyelite's startServo() FK-vs-controller-TCP check stays strictly enabled even when
    the teach pendant has a different TCP (e.g. bare flange [0,0,0]) than `--tool-xyz`.
    """
    T_desired_to_controller = np.linalg.inv(desired_tool_4x4) @ controller_tool_4x4
    return targets @ T_desired_to_controller


def _rotation_angle_deg(R: np.ndarray) -> float:
    trace_val = float(np.clip((np.trace(R[:3, :3]) - 1.0) * 0.5, -1.0, 1.0))
    return math.degrees(math.acos(trace_val))


def _get_active_controller_tool(robot: EliteCS66RT, fallback_tool_4x4: np.ndarray) -> np.ndarray:
    """Recover the exact 4x4 tool0 <- controller TCP transform used by libpyelite."""
    driver = getattr(robot, "_driver", None)
    if driver is not None and hasattr(driver, "status"):
        st = driver.status()
        if hasattr(st, "commanded_q") and hasattr(st, "commanded_pose"):
            import libpyelite as cs

            T_fl = np.asarray(
                cs.PinkIKModel(cs.model_path(), np.eye(4)).fk(list(st.commanded_q)),
                dtype=np.float64,
            ).reshape(4, 4)
            T_cmd = np.asarray(st.commanded_pose, dtype=np.float64).reshape(4, 4)
            return np.linalg.inv(T_fl) @ T_cmd
    return fallback_tool_4x4.copy()


def _resolve_gripper_column(info: dict, action_dim: int) -> int | None:
    names = info.get("features", {}).get("action", {}).get("names")
    if isinstance(names, list) and "gripper.pos" in names:
        return names.index("gripper.pos")
    if action_dim >= 10:
        return 9
    return None


def _load_episode(dataset_root: Path, episode_index: int) -> tuple[np.ndarray, np.ndarray, float, int | None]:
    root = dataset_root.resolve(strict=True)
    info = json.loads((root / "meta/info.json").read_text(encoding="utf-8"))
    fps = float(info["fps"])

    matches = []
    for path in sorted((root / "meta/episodes").glob("chunk-*/*.parquet")):
        matches.extend(pq.read_table(path, filters=[("episode_index", "=", episode_index)]).to_pylist())
    if len(matches) != 1:
        raise ValueError(f"Expected 1 episode metadata row for episode {episode_index}, found {len(matches)}")
    meta = matches[0]
    data_rel = info["data_path"].format(
        chunk_index=meta["data/chunk_index"],
        file_index=meta["data/file_index"],
    )
    table = pq.read_table(
        root / data_rel,
        columns=["action", "timestamp", "episode_index"],
        filters=[("episode_index", "=", episode_index)],
    )
    actions = np.stack(table["action"].to_numpy()).astype(np.float64)
    timestamps = table["timestamp"].to_numpy().astype(np.float64)
    timestamps = timestamps - timestamps[0]
    gripper_col = _resolve_gripper_column(info, actions.shape[1])
    return actions, timestamps, fps, gripper_col


def _extract_gripper_targets(
    actions: np.ndarray,
    gripper_col: int | None,
    gripper_cfg: DHAG95GripperConfig,
) -> tuple[np.ndarray, np.ndarray]:
    if gripper_col is None or gripper_col >= actions.shape[1]:
        raise ValueError(
            f"Dataset action has shape {actions.shape} with no 'gripper.pos' column; cannot run with --gripper dh-ag95."
        )
    raw = np.asarray(actions[:, gripper_col], dtype=np.float64)
    mapped = np.array([gripper_cfg.normalize_position(float(v)) for v in raw], dtype=np.float64)
    return raw, mapped


def _count_gripper_transitions(mapped: np.ndarray) -> int:
    if len(mapped) <= 1:
        return 0
    quantized = np.rint(mapped * 1000.0).astype(np.int64)
    return int(np.count_nonzero(np.diff(quantized)))


def _seed_for_alignment(base_seed_q: np.ndarray, world_yaw_deg: float, tool_yaw_deg: float) -> np.ndarray:
    """Shift periodic base/wrist seed joints when yaw alignment is non-zero.

    CS66 J1 rotates around +Z_base and J6 rotates around +Z_flange. Without shifting
    the seed, a 180 deg tool_yaw can pull PinkIK onto an alternate shoulder/elbow branch.
    """
    seed = base_seed_q.astype(np.float64, copy=True)
    if world_yaw_deg:
        seed[0] = ((seed[0] + math.radians(world_yaw_deg) + math.pi) % (2.0 * math.pi)) - math.pi
    if tool_yaw_deg:
        seed[5] = ((seed[5] + math.radians(tool_yaw_deg) + math.pi) % (2.0 * math.pi)) - math.pi
    return seed


def _validate_offline_safety(
    stats: dict,
    *,
    min_flange_z: float | None = DEFAULT_MIN_FLANGE_Z_M,
    min_tcp_z: float | None = None,
) -> None:
    if stats["ik_failed_frames"] > 0:
        raise RuntimeError(f"Offline IK pre-check failed on {stats['ik_failed_frames']} frames; aborting for safety.")
    if min_flange_z is not None and stats["flange_z_min_m"] < min_flange_z:
        raise RuntimeError(
            f"Physical flange minimum height z={stats['flange_z_min_m']:.3f} m is dangerously low "
            f"(< {min_flange_z:.3f} m); aborting."
        )
    if min_tcp_z is not None and stats["tcp_xyz_min_m"][2] < min_tcp_z:
        tcp_z_min = stats["tcp_xyz_min_m"][2]
        suggested_z_offset = max(0.05, math.ceil((min_tcp_z - tcp_z_min + 0.02) * 100.0) / 100.0)
        raise RuntimeError(
            f"TCP minimum height z={tcp_z_min:.3f} m is below --min-tcp-z={min_tcp_z:.3f} m. "
            f"Pass --z-offset {suggested_z_offset:.2f} for an air test, or omit --min-tcp-z."
        )


def _unwrap_to_nearest(target_q: np.ndarray, current_q: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    """Shift periodic joints by multiples of 2*pi to stay closest to current_q within limits."""
    out = target_q.copy()
    two_pi = 2.0 * math.pi
    for i in range(len(out)):
        candidates = [out[i] + k * two_pi for k in (-2, -1, 0, 1, 2)]
        valid = [c for c in candidates if lower[i] <= c <= upper[i]]
        if valid:
            out[i] = min(valid, key=lambda c: abs(c - current_q[i]))
    return out


def _offline_precheck(
    targets: np.ndarray,
    tool_4x4: np.ndarray,
    seed_q: np.ndarray,
) -> tuple[np.ndarray, dict]:
    """Run PinkIK across the full episode offline and verify reachability & flange clearance."""
    import libpyelite as cs

    ik_tcp = cs.PinkIKModel(cs.model_path(), tool_4x4)
    ik_flange = cs.PinkIKModel(cs.model_path(), np.eye(4))

    q = seed_q.copy()
    qs = np.empty((len(targets), 6), dtype=np.float64)
    flange_zs = np.empty(len(targets), dtype=np.float64)
    pos_errs_mm = np.empty(len(targets), dtype=np.float64)
    failed = 0

    for i, T in enumerate(targets):
        q_sol, diag = ik_tcp.solve(T, q)
        q = np.asarray(q_sol, dtype=np.float64)
        qs[i] = q
        T_fk = np.asarray(ik_tcp.fk(q.tolist()), dtype=np.float64)
        T_fl = np.asarray(ik_flange.fk(q.tolist()), dtype=np.float64)
        flange_zs[i] = T_fl[2, 3]
        err_mm = float(np.linalg.norm(T_fk[:3, 3] - T[:3, 3]) * 1000.0)
        pos_errs_mm[i] = err_mm
        if (not getattr(diag, "success", True)) or err_mm > 2.0:
            failed += 1

    stats = {
        "frames": len(targets),
        "ik_failed_frames": failed,
        "max_ik_pos_err_mm": float(pos_errs_mm.max()),
        "tcp_xyz_min_m": np.round(targets[:, :3, 3].min(axis=0), 4).tolist(),
        "tcp_xyz_max_m": np.round(targets[:, :3, 3].max(axis=0), 4).tolist(),
        "flange_z_min_m": round(float(flange_zs.min()), 4),
        "flange_z_max_m": round(float(flange_zs.max()), 4),
        "q0_deg": np.round(np.rad2deg(qs[0]), 2).tolist(),
        "q_min_deg": np.round(np.rad2deg(qs.min(axis=0)), 2).tolist(),
        "q_max_deg": np.round(np.rad2deg(qs.max(axis=0)), 2).tolist(),
        "lower_limits": ik_tcp.lower_limits,
        "upper_limits": ik_tcp.upper_limits,
    }
    return qs[0].copy(), stats


def _format_gripper_label(value: float, binary: bool) -> str:
    if binary:
        return "OPEN (1.0)" if value >= 0.5 else "CLOSE (0.0)"
    return f"{value:.3f}"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Safe real-robot replay of Dobot Nova5 TCP episodes on Elite CS66 (bare flange or DH AG-95)."
    )
    parser.add_argument("dataset", nargs="?", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--robot-ip", type=str, default=DEFAULT_ROBOT_IP)
    parser.add_argument("--local-ip", type=str, default="", help="Optional local NIC IP on robot subnet")
    parser.add_argument(
        "--gripper",
        choices=("none", "dh-ag95"),
        default="none",
        help="End-effector mode: 'none' (arm only, default) or 'dh-ag95' (DH AG-95 over tool RS485).",
    )
    parser.add_argument(
        "--tool-xyz",
        type=float,
        nargs=3,
        default=DEFAULT_TOOL_XYZ,
        metavar=("X", "Y", "Z"),
        help=f"TCP offset in flange/tool0 frame (m). Default: {list(DEFAULT_TOOL_XYZ)} (237 mm AG-95 TCP).",
    )
    parser.add_argument(
        "--world-xyz",
        type=float,
        nargs=3,
        default=(0.0, 0.0, 0.0),
        metavar=("X", "Y", "Z"),
        help="Base frame translation T_elite_from_dobot (m)",
    )
    parser.add_argument("--world-yaw-deg", type=float, default=0.0, help="Base frame yaw rotation around +Z (deg)")
    parser.add_argument(
        "--tool-yaw-deg",
        type=float,
        default=0.0,
        help="Tool frame yaw around +Z_tool (deg; adjust by 90/-90/180 if jaw orientation differs from dataset)",
    )
    parser.add_argument(
        "--z-offset",
        type=float,
        default=0.0,
        help="Extra vertical offset in meters added to trajectory Z (e.g. 0.13 for an air test)",
    )
    parser.add_argument(
        "--min-tcp-z",
        type=float,
        default=None,
        help="Optional minimum allowed TCP Z relative to base_link z=0 (m). Disabled by default.",
    )
    parser.add_argument(
        "--speed-scale",
        type=float,
        default=0.5,
        help="Playback speed multiplier (e.g. 0.3 for slow check, 0.5 default, 1.0 real-time)",
    )
    parser.add_argument("--max-lin-speed", type=float, default=0.25, help="Native planner TCP linear speed cap (m/s)")
    parser.add_argument("--max-ang-speed", type=float, default=1.0, help="Native planner TCP angular speed cap (rad/s)")
    parser.add_argument("--servoj-gain", type=int, default=300, help="Elite servoj P gain [100..2000], default 300")
    parser.add_argument("--start-move-duration", type=float, default=5.0, help="Duration (s) for initial MoveJ to frame 0")
    parser.add_argument("--duration", type=float, default=None, help="Optional limit on replay duration (source seconds)")
    parser.add_argument("--payload-mass", type=float, default=None, help="Optional tool payload mass (kg); None keeps pendant payload")
    parser.add_argument(
        "--payload-cog",
        type=float,
        nargs=3,
        default=(0.0, 0.0, 0.19),
        metavar=("X", "Y", "Z"),
        help="Payload CoG in flange frame (m), used only when --payload-mass is set",
    )
    parser.add_argument(
        "--gripper-force",
        type=int,
        default=33,
        help="DH AG-95 grip force percent [20..100], default 33 (matches Dobot baseline)",
    )
    parser.add_argument("--gripper-slave-id", type=int, default=1, help="DH AG-95 Modbus slave ID [1..247]")
    parser.add_argument("--gripper-baudrate", type=int, default=115200, help="DH AG-95 RS485 baudrate")
    parser.add_argument(
        "--gripper-threshold",
        type=float,
        default=0.5,
        help="Open threshold [0..1] for binary AG-95 actions (default 0.5)",
    )
    parser.add_argument(
        "--gripper-continuous",
        action="store_true",
        help="Send continuous AG-95 targets instead of Dobot binary open/close (each distinct write pauses servoj briefly)",
    )
    parser.add_argument(
        "--no-gripper-init-open",
        action="store_true",
        help="Skip opening AG-95 jaws in connect(); still syncs to frame 0 before replay starts",
    )
    parser.add_argument("--tool-tcp-port", type=int, default=54321, help="Controller TCP port for Elite tool RS485 bridge")
    parser.add_argument(
        "--ssh-password-env",
        type=str,
        default="ELITE_SSH_PASSWORD",
        help="Env var holding controller root SSH password; prompts privately in an interactive terminal when unset",
    )
    parser.add_argument("--dry-run", action="store_true", help="Offline IK & clearance check only; do not connect to robot")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.speed_scale <= 0:
        raise ValueError("--speed-scale must be > 0")

    use_ag95 = args.gripper == "dh-ag95"
    tool_xyz = tuple(args.tool_xyz)
    min_tcp_z = args.min_tcp_z

    gripper_cfg: DHAG95GripperConfig | None = None
    tool_rs485_cfg = EliteToolRS485Config(tcp_port=args.tool_tcp_port, ssh_password_env=args.ssh_password_env)
    if use_ag95:
        gripper_cfg = DHAG95GripperConfig(
            slave_id=args.gripper_slave_id,
            baudrate=args.gripper_baudrate,
            gripper_force=args.gripper_force,
            init_open=not args.no_gripper_init_open,
            binary_gripper_actions=not args.gripper_continuous,
            gripper_open_threshold=args.gripper_threshold,
        )

    # 1. Load dataset & map Dobot TCP -> Elite TCP (+ optional AG-95 gripper.pos)
    actions, timestamps, fps, gripper_col = _load_episode(args.dataset, args.episode)
    if args.duration is not None:
        keep = timestamps <= float(args.duration)
        actions, timestamps = actions[keep], timestamps[keep]
    if len(actions) == 0:
        raise ValueError("Selected episode slice contains 0 frames.")

    gripper_raw: np.ndarray | None = None
    gripper_mapped: np.ndarray | None = None
    if gripper_cfg is not None:
        gripper_raw, gripper_mapped = _extract_gripper_targets(actions, gripper_col, gripper_cfg)

    world_xyz = (args.world_xyz[0], args.world_xyz[1], args.world_xyz[2] + args.z_offset)
    T_world_align = _se3_from_xyz_yaw(world_xyz, args.world_yaw_deg)
    T_tool_align = _se3_from_xyz_yaw((0.0, 0.0, 0.0), args.tool_yaw_deg)

    targets = np.empty((len(actions), 4, 4), dtype=np.float64)
    for i, row in enumerate(actions):
        T_dobot = np.eye(4, dtype=np.float64)
        T_dobot[:3, :3] = _r6d_to_matrix(row[3:9])
        T_dobot[:3, 3] = row[:3]
        targets[i] = T_world_align @ T_dobot @ T_tool_align

    tool_4x4 = np.eye(4, dtype=np.float64)
    tool_4x4[:3, 3] = tool_xyz

    # 2. Offline full-episode IK & clearance pre-check
    seed_q = _seed_for_alignment(DEFAULT_SEED_Q_RAD, args.world_yaw_deg, args.tool_yaw_deg)
    q0, stats = _offline_precheck(targets, tool_4x4, seed_q)
    mode_banner = "DH AG-95 Tool RS485" if use_ag95 else "Arm Only, Gripper Disabled"
    tcp_label = "AG-95 TCP" if use_ag95 else "Target TCP"
    print(f"=== Offline Pre-Check ({mode_banner}) ===")
    print(f"  Dataset:          {args.dataset} (episode {args.episode}, {stats['frames']} frames @ {fps:.0f} Hz)")
    print(f"  {tcp_label} tool:   xyz={list(tool_xyz)} m (flange stays ~{tool_xyz[2] * 100:.1f} cm above TCP)")
    print(f"  Alignment:        world_xyz={list(world_xyz)} m, world_yaw={args.world_yaw_deg} deg, tool_yaw={args.tool_yaw_deg} deg")
    print(f"  Playback:         speed_scale={args.speed_scale}x (real wall time ~{timestamps[-1] / args.speed_scale:.1f} s)")
    print(f"  Planner caps:     max_lin_speed={args.max_lin_speed} m/s, max_ang_speed={args.max_ang_speed} rad/s, gain={args.servoj_gain}")
    if gripper_cfg is not None and gripper_raw is not None and gripper_mapped is not None:
        mode_desc = f"binary (>= {gripper_cfg.gripper_open_threshold:g})" if gripper_cfg.binary_gripper_actions else "continuous"
        transitions = _count_gripper_transitions(gripper_mapped)
        print(
            f"  AG-95 gripper:    force={gripper_cfg.gripper_force}%, mode={mode_desc}, "
            f"slave_id={gripper_cfg.slave_id}, baud={gripper_cfg.baudrate}, port={tool_rs485_cfg.tcp_port}"
        )
        print(
            f"  AG-95 trajectory: raw=[{gripper_raw.min():.3f}, {gripper_raw.max():.3f}], "
            f"frame0={_format_gripper_label(float(gripper_mapped[0]), gripper_cfg.binary_gripper_actions)}, "
            f"transitions={transitions}"
        )
    print(f"  {tcp_label} xyz:    min={stats['tcp_xyz_min_m']} m, max={stats['tcp_xyz_max_m']} m")
    if min_tcp_z is not None:
        print(f"  TCP Z guard:      min_tcp_z >= {min_tcp_z:.3f} m (current min={stats['tcp_xyz_min_m'][2]:.4f} m)")
    print(f"  Physical flange Z:min={stats['flange_z_min_m']} m, max={stats['flange_z_max_m']} m (relative to base_link z=0)")
    print(f"  Offline IK:       failed={stats['ik_failed_frames']}/{stats['frames']}, max_err={stats['max_ik_pos_err_mm']:.3f} mm")
    print(f"  Frame-0 seed q0:  {stats['q0_deg']} deg")
    print(f"  Joint range:      min={stats['q_min_deg']} deg")
    print(f"                    max={stats['q_max_deg']} deg")

    _validate_offline_safety(stats, min_flange_z=DEFAULT_MIN_FLANGE_Z_M, min_tcp_z=min_tcp_z)
    if args.dry_run:
        print("\n[dry-run] Pre-check passed. No connection made to robot.")
        return 0

    # 3. Connect to real Elite CS66 (with optional DH AG-95 over tool RS485).
    # Leave tool_transform=None so EliteCS66RT derives the controller's active
    # pendant TCP and libpyelite's startServo() FK check passes; targets are then
    # remapped into that controller TCP frame so the physical flange and desired
    # `--tool-xyz` tip follow the exact offline-verified trajectory.
    config = EliteCS66RTConfig(
        robot_ip=args.robot_ip,
        local_ip=args.local_ip,
        control_mode=EliteCS66RTControlMode.CARTESIAN_SERVO,
        observe_tcp=False,
        observe_joints=False,
        gripper=gripper_cfg,
        tool_rs485=tool_rs485_cfg,
        cameras={},
        tool_transform=None,
        payload_mass=args.payload_mass,
        payload_cog=list(args.payload_cog),
        start_position_rad=q0.tolist(),
        home_position_rad=q0.tolist(),
        start_move_duration_s=args.start_move_duration,
        home_move_duration_s=args.start_move_duration,
        max_lin_speed=args.max_lin_speed,
        max_ang_speed=args.max_ang_speed,
        servoj_gain=args.servoj_gain,
        native_cartesian_motion_limits=True,
        native_max_linear_acceleration=3.0,
        native_max_angular_acceleration=6.0,
        native_joint_motion_limits=True,
        native_preserve_configuration=True,
        native_max_target_translation_jump=0.30,
        native_max_target_rotation_jump=1.0,
    )

    ssh_ctx = _ssh_password(tool_rs485_cfg.ssh_password_env, args.robot_ip) if use_ag95 else nullcontext()
    try:
        with ssh_ctx:
            robot = EliteCS66RT(config)
            if use_ag95:
                print(
                    f"\nConnecting to Elite CS66 at {args.robot_ip} + DH AG-95 tool RS485 "
                    "(powerOn + brakeRelease; uninitialized jaws will run full calibration, keep fingers clear; NO arm motion yet)..."
                )
            else:
                print(f"\nConnecting to Elite CS66 at {args.robot_ip} (powerOn + brakeRelease, NO motion yet)...")
            robot.connect(go_to_start=False)
            try:
                assert robot._rtsi is not None
                controller_tool_4x4 = _get_active_controller_tool(robot, tool_4x4)
                stream_targets = _remap_targets_to_controller_tcp(targets, tool_4x4, controller_tool_4x4)
                tcp_diff_mm = float(np.linalg.norm(controller_tool_4x4[:3, 3] - tool_4x4[:3, 3]) * 1000.0)
                tcp_rot_diff_deg = _rotation_angle_deg(tool_4x4[:3, :3].T @ controller_tool_4x4[:3, :3])

                q_cur = np.asarray(robot._rtsi.getActualJointPositions(), dtype=np.float64)
                q0_safe = _unwrap_to_nearest(q0, q_cur, stats["lower_limits"], stats["upper_limits"])
                # Default home to current pose so aborting before MoveJ never moves the arm.
                robot.config.home_position_rad = q_cur.tolist()

                dq_deg = np.rad2deg(q0_safe - q_cur)
                print("\n=== Live Robot Check ===")
                print(
                    f"  Controller active TCP: xyz={np.round(controller_tool_4x4[:3, 3] * 1000.0, 2).tolist()} mm, "
                    f"rot={_rotation_angle_deg(controller_tool_4x4[:3, :3]):.2f} deg"
                )
                print(f"  Replay desired TCP:    xyz={np.round(tool_4x4[:3, 3] * 1000.0, 2).tolist()} mm")
                if tcp_diff_mm > 5.0 or tcp_rot_diff_deg > 2.0:
                    print(
                        f"  TCP frame remap:       ACTIVE (delta={tcp_diff_mm:.1f} mm, {tcp_rot_diff_deg:.1f} deg; "
                        "streaming in controller TCP frame to match offline-checked flange/tip pose)"
                    )
                print(f"  Current joints (deg):  {np.round(np.rad2deg(q_cur), 2).tolist()}")
                print(f"  Target q0      (deg):  {np.round(np.rad2deg(q0_safe), 2).tolist()}")
                print(f"  MoveJ delta    (deg):  {np.round(dq_deg, 2).tolist()} (max |dq| = {np.max(np.abs(dq_deg)):.1f} deg)")
                if use_ag95 and robot._gripper is not None:
                    live_status = robot._gripper.read_status()
                    print(
                        f"  AG-95 live status:    initialized={live_status['initialized']}, "
                        f"grip_state={live_status['grip_state']}, position={live_status['position']:.3f}, "
                        f"force={args.gripper_force}%"
                    )

                ans = input(
                    f"\nConfirm workspace is clear & E-stop is in hand. Press Enter to MoveJ to frame 0 "
                    f"({args.start_move_duration:.1f}s), or type 'q' to abort: "
                ).strip().lower()
                if ans == "q":
                    robot.config.home_move_duration_s = 0.5
                    print("Aborted before MoveJ (holding current pose).")
                    return 0

                print(f"Moving to frame 0 over {args.start_move_duration:.1f}s...")
                robot._move_j_blocking(q0_safe.tolist(), args.start_move_duration)
                # After safely reaching frame 0, normal completion returns here on disconnect.
                robot.config.home_position_rad = q0_safe.tolist()

                if use_ag95 and robot._gripper is not None and gripper_raw is not None and gripper_mapped is not None:
                    assert gripper_cfg is not None
                    g0_label = _format_gripper_label(float(gripper_mapped[0]), gripper_cfg.binary_gripper_actions)
                    print(f"Syncing AG-95 to frame-0 target {g0_label} (raw={gripper_raw[0]:.3f})...")
                    robot._gripper.initialize_gripper_position(float(gripper_raw[0]))
                    synced_status = robot._gripper.read_status()
                    print(
                        f"  AG-95 synced: initialized={synced_status['initialized']}, "
                        f"grip_state={synced_status['grip_state']}, position={synced_status['position']:.3f}"
                    )

                replay_desc = "Cartesian + AG-95 replay" if use_ag95 else "Cartesian replay"
                ans = input(
                    f"\nAt frame 0. Press Enter to start {replay_desc} (Ctrl+C anytime to stop in place), or type 'q' to abort: "
                ).strip().lower()
                if ans == "q":
                    print("Aborted before streaming.")
                    return 0

                print("\nStreaming trajectory...")
                t_wall_start = time.perf_counter()
                last_print = -1.0
                last_gripper_q: int | None = (
                    int(round(float(gripper_mapped[0]) * 1000.0)) if gripper_mapped is not None else None
                )
                for idx in range(len(targets)):
                    target_wall = timestamps[idx] / args.speed_scale
                    wait = target_wall - (time.perf_counter() - t_wall_start)
                    if wait > 0:
                        precise_sleep(wait)

                    g_cmd = float(gripper_raw[idx]) if gripper_raw is not None else None
                    robot.send_action(_matrix_to_action(stream_targets[idx], gripper_pos=g_cmd))

                    elapsed = time.perf_counter() - t_wall_start
                    if gripper_mapped is not None and gripper_cfg is not None:
                        cur_q = int(round(float(gripper_mapped[idx]) * 1000.0))
                        if last_gripper_q is not None and cur_q != last_gripper_q:
                            label = _format_gripper_label(float(gripper_mapped[idx]), gripper_cfg.binary_gripper_actions)
                            print(
                                f"  [gripper] frame {idx + 1:4d}/{len(targets)}  t_src={timestamps[idx]:5.2f}s  "
                                f"t_wall={elapsed:5.2f}s  -> {label}"
                            )
                            last_gripper_q = cur_q

                    if elapsed - last_print >= 1.0 or idx == len(targets) - 1:
                        p = targets[idx, :3, 3]
                        gripper_suffix = ""
                        if gripper_mapped is not None and gripper_cfg is not None:
                            g_label = _format_gripper_label(
                                float(gripper_mapped[idx]), gripper_cfg.binary_gripper_actions
                            )
                            gripper_suffix = f"  gripper={g_label}"
                        print(
                            f"  frame {idx + 1:4d}/{len(targets)}  t_src={timestamps[idx]:5.2f}s  "
                            f"t_wall={elapsed:5.2f}s  target_tcp=[{p[0]:+.3f}, {p[1]:+.3f}, {p[2]:+.3f}] m"
                            f"{gripper_suffix}"
                        )
                        last_print = elapsed

                print("\nReplay completed cleanly. Returning to frame 0 pose on disconnect...")
            except KeyboardInterrupt:
                print("\nInterrupted by user (Ctrl+C). Holding current pose and disconnecting...")
                if robot._rtsi is not None:
                    robot.config.home_position_rad = list(robot._rtsi.getActualJointPositions())
                    robot.config.home_move_duration_s = 0.5
            finally:
                robot.disconnect()
    except PasswordInputError as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
