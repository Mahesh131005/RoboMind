"""Position actuator controller executing joint trajectories in MuJoCo."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Callable, Sequence

import mujoco
import numpy as np

from robotics.robot_state import RobotKinematicsInfo, inspect_robot_kinematics, read_robot_state
from robotics.safety_monitor import ContactEvent, SafetyMonitor
from robotics.trajectory import JointTrajectory

logger = logging.getLogger("robomind.robotics.controller")


@dataclass(frozen=True)
class ControllerResult:
    """Structured outcome of executing a joint trajectory on the Panda arm."""

    success: bool
    status: str  # COMPLETED, CANCELLED, SAFETY_STOP, NUMERICAL_ERROR, VALIDATION_ERROR
    steps_executed: int
    duration_executed_s: float
    max_tracking_error_rad: float
    final_tracking_error_rad: float
    saturated_steps: int
    safety_events: list[ContactEvent] = field(default_factory=list)
    stop_reason: str | None = None
    warnings: list[str] = field(default_factory=list)


class RobotController:
    """Executes smooth joint-space trajectories on Panda arm position actuators."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        kinematics: RobotKinematicsInfo | None = None,
        safety_monitor: SafetyMonitor | None = None,
        max_tracking_error_rad: float = 0.50,
        gravity_compensation: bool = True,
    ) -> None:
        self.model = model
        self.data = data
        self.kinematics = kinematics or inspect_robot_kinematics(model)
        self.safety_monitor = safety_monitor or SafetyMonitor(model, kinematics=self.kinematics)
        self.max_tracking_error_rad = float(max_tracking_error_rad)
        self.gravity_compensation = bool(gravity_compensation)

    def set_arm_targets(
        self,
        joint_targets: Sequence[float] | np.ndarray,
        clamp: bool = True,
        compensate_gravity: bool | None = None,
    ) -> tuple[np.ndarray, bool]:
        """Write targets ONLY to the 7 arm actuators (never touches gripper actuator8).

        When ``compensate_gravity`` is enabled, adds ``qfrc_bias / kp`` feedforward
        to cancel static gravitational sag across the Panda PD position actuators.
        """
        q_cmd = np.asarray(joint_targets, dtype=np.float64)
        if q_cmd.shape != (7,):
            raise ValueError(f"Expected 7 arm actuator targets, got shape {q_cmd.shape}")
        if not np.isfinite(q_cmd).all():
            raise ValueError(f"Arm actuator targets must be finite, got {joint_targets!r}")

        use_grav = self.gravity_compensation if compensate_gravity is None else compensate_gravity
        ctrl_target = q_cmd.copy()
        if use_grav:
            gains = self.kinematics.arm_actuator_gains
            bias = np.array(
                [float(self.data.qfrc_bias[idx]) for idx in self.kinematics.arm_dof_indices],
                dtype=np.float64,
            )
            safe_gains = np.where(np.abs(gains) > 1e-6, gains, 1.0)
            ctrl_target = ctrl_target + (bias / safe_gains)

        low = self.kinematics.arm_ctrl_ranges[:, 0]
        high = self.kinematics.arm_ctrl_ranges[:, 1]

        if clamp:
            clipped = np.clip(ctrl_target, low, high)
            saturated = bool(
                np.any(clipped != ctrl_target)
                or np.any(np.isclose(clipped, low, atol=1e-6))
                or np.any(np.isclose(clipped, high, atol=1e-6))
            )
        else:
            if np.any(ctrl_target < low) or np.any(ctrl_target > high):
                raise ValueError("Arm actuator targets exceed actuator ctrlrange")
            clipped = ctrl_target
            saturated = bool(
                np.any(np.isclose(clipped, low, atol=1e-6))
                or np.any(np.isclose(clipped, high, atol=1e-6))
            )

        for aid, val in zip(self.kinematics.arm_actuator_ids, clipped):
            self.data.ctrl[aid] = float(val)

        return q_cmd, saturated

    def hold_current_position(self) -> None:
        """Hold the arm's current joint positions safely on cancel or safety stop."""
        current_q = np.array(
            [self.data.qpos[idx] for idx in self.kinematics.arm_qpos_indices],
            dtype=np.float64,
        )
        if np.isfinite(current_q).all():
            self.set_arm_targets(current_q, clamp=True)

    def execute_trajectory(
        self,
        trajectory: JointTrajectory,
        clamp_ctrl: bool = True,
        cancel_check: Callable[[], bool] | None = None,
        step_callback: Callable[[int, mujoco.MjData], None] | None = None,
        settle_steps: int = 50,
        realtime: bool = False,
    ) -> ControllerResult:
        """Step MuJoCo physics along ``trajectory`` with tracking, finite, and contact checks."""
        pre_check = self.safety_monitor.validate_pre_execution(trajectory)
        if not pre_check.safe:
            return ControllerResult(
                success=False,
                status="VALIDATION_ERROR",
                steps_executed=0,
                duration_executed_s=0.0,
                max_tracking_error_rad=0.0,
                final_tracking_error_rad=0.0,
                saturated_steps=0,
                stop_reason=pre_check.reason,
            )

        dt = float(self.model.opt.timestep)
        arm_q_idx = self.kinematics.arm_qpos_indices
        max_track_err = 0.0
        final_track_err = 0.0
        saturated_count = 0
        steps_done = 0
        warnings: list[str] = []
        observed_events: list[ContactEvent] = []

        # Append final settle frames holding the end target so PD tracking converges cleanly.
        final_target = trajectory.positions[-1]
        total_targets = list(trajectory.positions) + [final_target] * max(0, settle_steps)

        for step_idx, q_cmd in enumerate(total_targets):
            if cancel_check is not None and cancel_check():
                self.hold_current_position()
                return ControllerResult(
                    success=False,
                    status="CANCELLED",
                    steps_executed=steps_done,
                    duration_executed_s=steps_done * dt,
                    max_tracking_error_rad=max_track_err,
                    final_tracking_error_rad=final_track_err,
                    saturated_steps=saturated_count,
                    safety_events=observed_events,
                    stop_reason="Execution cancelled by caller.",
                    warnings=warnings,
                )

            loop_t0 = time.perf_counter()
            desired_q_cmd, saturated = self.set_arm_targets(q_cmd, clamp=clamp_ctrl)
            if saturated:
                saturated_count += 1

            mujoco.mj_step(self.model, self.data)
            steps_done += 1

            if not (
                np.isfinite(self.data.qpos).all()
                and np.isfinite(self.data.qvel).all()
                and np.isfinite(self.data.ctrl).all()
            ):
                return ControllerResult(
                    success=False,
                    status="NUMERICAL_ERROR",
                    steps_executed=steps_done,
                    duration_executed_s=steps_done * dt,
                    max_tracking_error_rad=max_track_err,
                    final_tracking_error_rad=final_track_err,
                    saturated_steps=saturated_count,
                    safety_events=observed_events,
                    stop_reason="Non-finite numerical state encountered during simulation step.",
                    warnings=warnings,
                )

            q_actual = np.array([self.data.qpos[idx] for idx in arm_q_idx], dtype=np.float64)
            track_err = float(np.max(np.abs(desired_q_cmd - q_actual)))
            final_track_err = track_err
            if track_err > max_track_err:
                max_track_err = track_err

            if track_err > self.max_tracking_error_rad:
                self.hold_current_position()
                return ControllerResult(
                    success=False,
                    status="SAFETY_STOP",
                    steps_executed=steps_done,
                    duration_executed_s=steps_done * dt,
                    max_tracking_error_rad=max_track_err,
                    final_tracking_error_rad=final_track_err,
                    saturated_steps=saturated_count,
                    safety_events=observed_events,
                    stop_reason=(
                        f"Joint tracking error {track_err:.4f} rad exceeded limit "
                        f"{self.max_tracking_error_rad:.4f} rad."
                    ),
                    warnings=warnings,
                )

            contact_res = self.safety_monitor.check_contacts(self.data)
            if not contact_res.safe:
                observed_events.extend(contact_res.contacts)
                self.hold_current_position()
                return ControllerResult(
                    success=False,
                    status="SAFETY_STOP",
                    steps_executed=steps_done,
                    duration_executed_s=steps_done * dt,
                    max_tracking_error_rad=max_track_err,
                    final_tracking_error_rad=final_track_err,
                    saturated_steps=saturated_count,
                    safety_events=observed_events,
                    stop_reason=contact_res.reason,
                    warnings=warnings,
                )

            if step_callback is not None:
                step_callback(step_idx, self.data)

            if realtime:
                remain = dt - (time.perf_counter() - loop_t0)
                if remain > 0.0:
                    time.sleep(remain)

        # Ensure final robot state is readable and finite.
        read_robot_state(self.model, self.data, kinematics=self.kinematics)
        if saturated_count > 0:
            warnings.append(f"Actuator limit saturation observed on {saturated_count} steps.")

        return ControllerResult(
            success=True,
            status="COMPLETED",
            steps_executed=steps_done,
            duration_executed_s=steps_done * dt,
            max_tracking_error_rad=max_track_err,
            final_tracking_error_rad=final_track_err,
            saturated_steps=saturated_count,
            safety_events=observed_events,
            stop_reason=None,
            warnings=warnings,
        )
