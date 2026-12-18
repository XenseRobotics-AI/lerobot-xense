"""Bind the Elite pair's final joint commands to the independent station guard."""

import json
import threading
import time
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

SIDES = ("left", "right")
_JOINTS = (
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
)


@contextmanager
def open_station(assembly, profile, tools, *, hardware_test_mode: bool = False):
    """Keep the effective collision profile available throughout the station session."""
    from xense_roboguard import Arm, Station, _native

    source = assembly.root / "collision.json" if profile == "auto" else Path(profile)
    settings = json.loads(source.read_text())
    profile_mode = settings.get("hardware_test_mode", False)
    if type(profile_mode) is not bool:
        raise ValueError("collision.json hardware_test_mode must be a boolean")
    if hardware_test_mode and not hasattr(_native, "HardwareTestScene"):
        raise RuntimeError("Rebuild xense-roboguard with ./setup_env.sh --install --elite for hardware test mode")
    with ExitStack() as resources:
        effective = source
        if profile_mode != hardware_test_mode:
            directory = resources.enter_context(TemporaryDirectory(prefix="elite-roboguard-"))
            effective = Path(directory) / "collision.json"
            settings["hardware_test_mode"] = hardware_test_mode
            effective.write_text(json.dumps(settings))
        yield Station(
            urdf=assembly.urdf,
            profile=effective,
            defaults=assembly.viewer_joint_defaults(),
            arms=tuple(
                Arm(side, tuple(f"{side}_{joint}" for joint in _JOINTS), f"{side}_base_link", f"{side}_tool0", tool)
                for side, tool in zip(SIDES, tools, strict=True)
            ),
        )


@dataclass(frozen=True)
class StationStatus:
    running: bool = False
    error: str = ""
    decision: str = ""
    ticks: int = 0
    overruns: int = 0
    max_tick_s: float = 0


class StationCoordinator:
    def __init__(self, station, pair, period, logger):
        from xense_roboguard import ArmInput, StepStatus

        self.guard = station.guard
        self._awaiting_test_start = station.collision.profile.get("hardware_test_mode") is True
        self._input_type = ArmInput
        self._decisions = StepStatus
        self._pair = pair
        self._period = period
        self._logger = logger
        self._status = StationStatus()
        self._stop = threading.Event()
        self._worker = None
        self._warned_target_gap = set()

    def start(self):
        if self._worker is not None and self._worker.is_alive():
            return
        self.guard.reset()
        self._warned_target_gap.clear()
        self._stop.clear()
        self._status = StationStatus(running=True)
        self._worker = threading.Thread(target=self._run, name="elite-paired-servo", daemon=True)
        self._worker.start()

    def stop(self):
        self._stop.set()
        if self._worker is not None:
            self._worker.join()
            self._worker = None

    def status(self):
        return self._status

    def _run(self):
        deadline = time.monotonic()
        try:
            while not self._stop.is_set():
                started = time.monotonic()
                self._pair.tick(self.filter_step)
                elapsed = time.monotonic() - started
                self._status = replace(
                    self._status,
                    ticks=self._status.ticks + 1,
                    overruns=self._status.overruns + (elapsed > self._period),
                    max_tick_s=max(elapsed, self._status.max_tick_s),
                )
                deadline = max(started, deadline) + self._period
                self._stop.wait(max(0, deadline - time.monotonic()))
        except Exception as exc:
            self._logger.warn(f"Elite paired servo stopped: {exc}")
            self._status = replace(self._status, error=str(exc) or type(exc).__name__)
        finally:
            self._status = replace(self._status, running=False)

    def filter_step(self, steps, period):
        """Return (paired joints, discard current target) to the native senders."""
        previous = [arm.previous for arm in steps]
        if self._status.error:
            return previous, True
        if self._awaiting_test_start:
            # Start MoveJ finishes independently per arm. Keep the first sender
            # at its measured seed until both TCPs have reached their servo start.
            if not all(arm.active for arm in steps):
                return previous, True
            self._awaiting_test_start = False
        try:
            arms = []
            for side, arm in zip(SIDES, steps, strict=True):
                gap = arm.intercepted_translation_gap
                if gap > 0 and side not in self._warned_target_gap:
                    self._logger.warn(
                        f"[{side}] Cartesian target is {gap * 1000:.1f} mm from the planned TCP after a "
                        "collision hold. During teleop, release and re-grip to re-anchor."
                    )
                    self._warned_target_gap.add(side)
                elif gap == 0:
                    self._warned_target_gap.discard(side)
                item = self._input_type()
                item.active = arm.active
                item.q = item.reference = arm.previous
                item.joint_mode = True  # certify the segment along the supplied joint step
                item.joint_lower, item.joint_upper = arm.lower, arm.upper
                item.max_velocity = arm.max_velocity
                item.joint_motion_limits = arm.joint_motion_limits
                item.max_acceleration, item.max_jerk = arm.max_acceleration, arm.max_jerk
                arms.append(item)
            context = self.guard.begin_tick(arms, period)
            result = self.guard.certify_step(context, arms, [arm.candidate for arm in steps])
            decision = result.status
            if not isinstance(decision, self._decisions) or decision not in (
                self._decisions.SAFE,
                self._decisions.INTERCEPTED_HOLD,
            ):
                reason = f"unsupported RoboGuard decision {decision!r}"
                if self._status.decision != reason:
                    self._logger.warn(f"{reason}; holding both arms")
                self._status = replace(self._status, decision=reason)
                self.guard.reset()
                return previous, True
            joints = np.asarray(result.q, dtype=float)
            if joints.shape != (2, 6) or not np.isfinite(joints).all():
                raise ValueError("RoboGuard returned invalid paired joints")
            hold = decision == self._decisions.INTERCEPTED_HOLD
            self._status = replace(self._status, decision=decision.name)
            if hold:
                self.guard.reset()  # both planners will start the next target at rest
            return joints.tolist(), hold
        except Exception as exc:
            reason = str(exc) or type(exc).__name__
            self._logger.warn(f"RoboGuard validation failed; holding both arms: {reason}")
            self._status = replace(self._status, error=reason)
            return previous, True
