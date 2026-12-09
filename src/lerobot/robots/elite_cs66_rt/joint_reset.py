"""Feedback-verified joint resets shared only by the Elite adapters.

The worker supplies low-rate joint references; native senders and the station
collision guard retain ownership of real-time planning and socket writes.
"""

import logging
import math
import threading
import time
from collections import deque
from collections.abc import Callable

import numpy as np


def validate_reset_config(config) -> None:
    for name in (
        "reset_duration_s",
        "reset_timeout_s",
        "reset_joint_tolerance_rad",
        "reset_velocity_tolerance_rad_s",
        "reset_stable_dwell_s",
        "reset_feedback_timeout_s",
        "native_max_start_joint_speed",
        "native_configuration_joint_span",
        "native_boundary_orientation_tolerance",
    ):
        value = getattr(config, name)
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    if config.reset_timeout_s <= config.reset_duration_s + config.reset_stable_dwell_s:
        raise ValueError("reset_timeout_s must exceed reset_duration_s + reset_stable_dwell_s")
    if type(config.native_preserve_configuration) is not bool:
        raise ValueError("native_preserve_configuration must be a bool")
    if not 0 < config.native_configuration_margin < math.pi / 2:
        raise ValueError("native_configuration_margin must be in (0, pi/2)")
    if config.native_configuration_joint_span >= math.pi:
        raise ValueError("native_configuration_joint_span must be less than pi")
    if config.native_preserve_configuration and not config.native_joint_motion_limits:
        raise ValueError("native_preserve_configuration requires native_joint_motion_limits")
    if config.native_joint_motion_limits:
        for name in ("native_max_joint_velocity", "native_max_joint_acceleration", "native_max_joint_jerk"):
            values = getattr(config, name)
            if values is None or len(values) != 6 or any(not math.isfinite(v) or v <= 0 for v in values):
                raise ValueError(f"{name} must contain six finite positive limits")


def joint_sample(rtsi) -> tuple[float, np.ndarray, np.ndarray]:
    """Read one coherent, valid sample; never wrap angles or substitute zeros."""
    for _ in range(5):
        stamp = rtsi.getTimestamp()
        q = np.asarray(rtsi.getActualJointPositions(), dtype=np.float64)
        velocity = np.asarray(rtsi.getActualJointVelocity(), dtype=np.float64)
        if stamp != rtsi.getTimestamp():
            continue
        if (
            not math.isfinite(stamp)
            or stamp <= 0
            or q.shape != (6,)
            or velocity.shape != (6,)
            or not np.isfinite(q).all()
            or not np.isfinite(velocity).all()
        ):
            raise RuntimeError("Invalid Elite joint feedback")
        return stamp, q.copy(), velocity.copy()
    raise RuntimeError("Could not obtain coherent Elite joint feedback")


class _SettlingWindow:
    """Check measured travel and signed velocity over fresh RTSI packets for one arm."""

    def __init__(self, config):
        self.config = config
        self.samples = deque()
        self.reason = "waiting for fresh feedback"

    def clear(self, reason):
        self.samples.clear()
        self.reason = reason

    def observe(self, now, stamp, q, velocity, goal):
        cfg = self.config
        if goal is not None:
            error = np.abs(q - goal)  # Unwrapped: another revolution is a different joint target.
            axis = int(error.argmax())
            if error[axis] > cfg.reset_joint_tolerance_rad:
                self.clear(f"J{axis + 1} target error {error[axis]:.5f} rad")
                return
        if self.samples:
            last_time, last_stamp, _, _ = self.samples[-1]
            if max(now - last_time, stamp - last_stamp) >= cfg.reset_feedback_timeout_s:
                self.clear("feedback gap")
        self.samples.append((now, stamp, q, velocity))
        dwell = cfg.reset_stable_dwell_s
        while len(self.samples) > 1 and min(now - self.samples[1][0], stamp - self.samples[1][1]) >= dwell:
            self.samples.popleft()
        if len(self.samples) < 3 or min(now - self.samples[0][0], stamp - self.samples[0][1]) < dwell:
            self.reason = "waiting for a full dwell of fresh feedback"
            return

        _, stamps, positions, speeds = zip(*self.samples, strict=True)
        span = np.ptp(positions, axis=0)
        axis = int(span.argmax())
        if span[axis] > cfg.reset_velocity_tolerance_rad_s * dwell:
            self.reason = f"J{axis + 1} position span {span[axis]:.5f} rad"
            return
        # RTSI velocity jitters in both directions at rest. Weight by packet
        # time so that a burst of closely spaced packets cannot hide motion.
        speeds = np.asarray(speeds)
        mean_speed = np.average((speeds[1:] + speeds[:-1]) / 2, axis=0, weights=np.diff(stamps))
        axis = int(np.abs(mean_speed).argmax())
        if abs(mean_speed[axis]) > cfg.reset_velocity_tolerance_rad_s:
            self.reason = f"J{axis + 1} mean velocity {mean_speed[axis]:.4f} rad/s"
            return
        # Require a quiet handoff frame under the same instantaneous limit as
        # native servo startup, even if the preceding window averaged to zero.
        axis = int(np.abs(velocity).argmax())
        if abs(velocity[axis]) > cfg.native_max_start_joint_speed:
            self.reason = f"J{axis + 1} instantaneous velocity {velocity[axis]:.4f} rad/s"
            return
        self.reason = None


class JointReset:
    """One reset transaction for one or both arms, including command exclusion.

    Callers hold ``lock`` across normal sends and lifecycle transitions. The
    worker never holds it while checking paths, waiting, or joining a thread.
    A failure is logged once and stays in ``status()`` until the next reset or
    connection; it does not block later commands, so a session can retry.
    ``generation`` counts finished transactions (any outcome) so control loops
    can re-sync their teleop target exactly once per reset, however often they
    poll ``moving()``.
    """

    def __init__(self, config, logger=None):
        self.config = config
        self.logger = logger or logging.getLogger(__name__)
        self.lock = threading.RLock()
        self._thread: threading.Thread | None = None
        self._cancel = threading.Event()
        self.active = False
        self.closing = False
        self.state = "idle"
        self.error: Exception | None = None
        self.generation = 0

    def prepare_connection(self) -> None:
        self.close()
        with self.lock:
            self.closing = False
            self.state = "idle"
            self.error = None

    def check_error(self) -> None:
        if self.error is not None:
            raise RuntimeError(f"Elite joint reset failed: {self.error}") from self.error

    def moving(self) -> bool:
        with self.lock:
            return self.active

    def status(self) -> dict:
        with self.lock:
            return {"state": self.state, "active": self.active, "error": str(self.error) if self.error else ""}

    def close(self) -> None:
        with self.lock:
            self.closing = True
            self._cancel.set()
            worker = self._thread
        if worker is not None and worker is not threading.current_thread():
            worker.join()

    def start(
        self,
        drivers,
        feedback,
        targets,
        preflight: Callable,
        clear_targets: Callable,
        *,
        check_ready: Callable | None = None,
    ) -> None:
        with self.lock:
            if self.closing:
                raise RuntimeError("Elite adapter is disconnecting")
            if check_ready is not None:
                check_ready()
            if self.active:
                return
            goals = {}
            for side, target in targets.items():
                if target is None:
                    raise RuntimeError("No measured startup joints saved; reconnect before reset")
                q = np.asarray(target, dtype=np.float64)
                if q.shape != (6,) or not np.isfinite(q).all():
                    raise RuntimeError(f"Invalid saved startup joints ({side})")
                goals[side] = q.copy()
            self.error = None
            self._cancel.clear()
            self.active = True
            self.state = "settling"
            clear_targets()
            self._thread = threading.Thread(
                target=self._run,
                args=(dict(drivers), dict(feedback), goals, preflight, clear_targets),
                name="elite-joint-reset",
                daemon=True,
            )
            try:
                self._thread.start()
            except Exception as exc:
                self._thread = None
                self.active = False
                self.state, self.error = "failed", exc
                raise
            worker = self._thread
        if not self.config.use_background_servo_loop:
            worker.join()
            self.check_error()

    def _run(self, drivers, feedback, goals, preflight, clear_targets) -> None:
        cfg = self.config
        begun = time.monotonic()
        deadline = begun + cfg.reset_timeout_s
        previous = dict.fromkeys(goals)
        changed_at = dict.fromkeys(goals, begun)
        windows = {side: _SettlingWindow(cfg) for side in goals}
        origin = None
        motion_start = None
        endpoint_sent = False
        outcome = "cancelled"
        error = None
        try:
            initial_interceptions = {
                side: getattr(driver.status(), "intercepted_steps", None) for side, driver in drivers.items()
            }
            # Cancel both stale Cartesian/joint targets before measuring the
            # stopped origin used for station preflight and interpolation.
            with self.lock:
                for driver in drivers.values():
                    driver.cancel()
            while not self._cancel.is_set():
                now = time.monotonic()
                if now >= deadline:
                    phase = "before station preflight"
                    if origin is not None:
                        phase = "at the return target" if endpoint_sent else "during the return trajectory"
                    details = ", ".join(f"{side}: {w.reason or 'settled'}" for side, w in windows.items())
                    raise TimeoutError(f"Joint reset timed out {phase} ({details})")
                samples = {}
                for side, driver in drivers.items():
                    driver.check_error()
                    status = driver.status()
                    if getattr(status, "intercepted_steps", None) != initial_interceptions[side]:
                        raise RuntimeError(f"{side} joint reset intercepted; holding the accepted position")
                    if status.error or not status.running:
                        raise RuntimeError(f"{side} native servo stopped during reset: {status.error}")
                    if not driver.isRobotConnected() or not feedback[side].isConnected():
                        raise ConnectionError(f"{side} disconnected during joint reset")
                    stamp, q, velocity = joint_sample(feedback[side])
                    if previous[side] is not None and stamp < previous[side]:
                        raise RuntimeError(f"{side} RTSI timestamp moved backwards during reset")
                    if stamp != previous[side]:
                        previous[side] = stamp
                        changed_at[side] = now
                        if origin is None or endpoint_sent:
                            windows[side].observe(now, stamp, q, velocity, None if origin is None else goals[side])
                    if now - changed_at[side] >= cfg.reset_feedback_timeout_s:
                        raise TimeoutError(f"{side} RTSI feedback stale during joint reset")
                    samples[side] = q
                if all(window.reason is None for window in windows.values()):
                    if origin is None:
                        preflight({side: q.tolist() for side, q in goals.items()})
                        if self._cancel.is_set():
                            break
                        if time.monotonic() >= deadline:
                            raise TimeoutError("Joint reset timed out during station preflight")
                        origin = samples
                        motion_start = time.monotonic()
                        for window in windows.values():
                            window.clear("waiting for return target")
                        with self.lock:
                            self.state = "moving"
                    elif endpoint_sent:
                        outcome = "succeeded"
                        break
                if origin is not None:
                    alpha = min(1.0, max(0.0, (time.monotonic() - motion_start) / cfg.reset_duration_s))
                    blend = alpha**3 * (10.0 - 15.0 * alpha + 6.0 * alpha**2)
                    with self.lock:
                        if self._cancel.is_set():
                            break
                        for side, driver in drivers.items():
                            # Use an exact copy at the endpoint (no floating
                            # interpolation residue), refreshed until measured
                            # dwell completes. Native velocity/accel/jerk and
                            # station collision constraints still apply.
                            target = (
                                goals[side] if alpha == 1.0 else origin[side] + blend * (goals[side] - origin[side])
                            )
                            count = initial_interceptions[side]
                            if count is None:
                                driver.submit_joints(target.tolist())
                            else:
                                driver.submit_joints(target.tolist(), expected_interceptions=count)
                        endpoint_sent = alpha == 1.0
                self._cancel.wait(min(0.01, cfg.command_stale_timeout_s / 4, cfg.reset_feedback_timeout_s / 4))
        except Exception as exc:
            outcome, error = "failed", exc
        finally:
            with self.lock:
                # Stop target refresh on success, cancellation and failure.
                # No previous teleop target may resume after this transaction.
                for driver in drivers.values():
                    try:
                        driver.cancel()
                    except Exception as exc:
                        outcome, error = "failed", error or exc
                clear_targets()
                self.state, self.error = outcome, error
                self.active = False
                self.generation += 1
            if error is not None:
                self.logger.error(f"Elite joint reset failed: {error}")
