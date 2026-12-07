"""High-level motion execution service coordinating state, IK, trajectory, control, and safety."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Callable, Sequence

import mujoco
import numpy as np

from robotics.ik_solver import (
    DampedLeastSquaresIKSolver,
    IKConfig,
    IKResult,
    compute_orientation_error_vector,
)
from robotics.robot_controller import ControllerResult, RobotController
from robotics.robot_state import RobotKinematicsInfo, inspect_robot_kinematics, read_robot_state
from robotics.safety_monitor import ContactEvent, SafetyMonitor
from robotics.trajectory import (
    TrajectoryConfig,
    TrajectoryGenerationError,
    generate_cartesian_trajectory,
)

logger = logging.getLogger("robomind.robotics.execution_service")


@dataclass(frozen=True)
class ExecutionResult:
    """Structured result of a Stage 5A end-effector motion request."""

    success: bool
    status: str
    target_position: tuple[float, float, float]
    initial_position: tuple[float, float, float]
    final_position: tuple[float, float, float]
    position_error_m: float
    orientation_error_rad: float
    ik_result: IKResult | None = None
    controller_result: ControllerResult | None = None
    safety_events: list[ContactEvent] = field(default_factory=list)
    stop_reason: str | None = None
    warnings: list[str] = field(default_factory=list)


class MotionExecutionService:
    """Coordinates isolated IK, smooth trajectory generation, and safe MuJoCo execution."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        kinematics: RobotKinematicsInfo | None = None,
        ik_config: IKConfig | None = None,
        trajectory_config: TrajectoryConfig | None = None,
        safety_monitor: SafetyMonitor | None = None,
    ) -> None:
        self.model = model
        self.data = data
        self.kinematics = kinematics or inspect_robot_kinematics(model)
        self.ik_solver = DampedLeastSquaresIKSolver(
            model, kinematics=self.kinematics, config=ik_config
        )
        self.trajectory_config = trajectory_config or TrajectoryConfig(dt=float(model.opt.timestep))
        self.safety_monitor = safety_monitor or SafetyMonitor(model, kinematics=self.kinematics)
        self.controller = RobotController(
            model, data, kinematics=self.kinematics, safety_monitor=self.safety_monitor
        )

    def move_to_pose(
        self,
        target_position: Sequence[float] | np.ndarray,
        target_orientation: Sequence[Sequence[float]] | np.ndarray | None = None,
        preserve_orientation: bool = True,
        duration: float | None = None,
        cancel_check: Callable[[], bool] | None = None,
        step_callback: Callable[[int, mujoco.MjData], None] | None = None,
        settle_steps: int = 80,
        realtime: bool = False,
    ) -> ExecutionResult:
        """Validate target, solve IK, plan smooth trajectory, and execute in MuJoCo."""
        initial_state = read_robot_state(self.model, self.data, kinematics=self.kinematics)
        init_pos = tuple(float(v) for v in initial_state.end_effector_position)

        t_pos = np.asarray(target_position, dtype=np.float64)
        if t_pos.shape != (3,) or not np.isfinite(t_pos).all():
            return ExecutionResult(
                success=False,
                status="INVALID_TARGET",
                target_position=(0.0, 0.0, 0.0),
                initial_position=init_pos,
                final_position=init_pos,
                position_error_m=float("inf"),
                orientation_error_rad=float("inf"),
                stop_reason=f"Target position must be a finite 3D vector, got {target_position!r}.",
            )
        t_pos_tuple = (float(t_pos[0]), float(t_pos[1]), float(t_pos[2]))

        ws_check = self.safety_monitor.validate_target_workspace(t_pos)
        if not ws_check.safe:
            return ExecutionResult(
                success=False,
                status="INVALID_TARGET",
                target_position=t_pos_tuple,
                initial_position=init_pos,
                final_position=init_pos,
                position_error_m=float(np.linalg.norm(t_pos - initial_state.end_effector_position)),
                orientation_error_rad=0.0,
                stop_reason=ws_check.reason,
            )

        desired_rot: np.ndarray | None = None
        if target_orientation is not None:
            desired_rot = np.asarray(target_orientation, dtype=np.float64)
            if desired_rot.shape != (3, 3) or not np.isfinite(desired_rot).all():
                return ExecutionResult(
                    success=False,
                    status="INVALID_TARGET",
                    target_position=t_pos_tuple,
                    initial_position=init_pos,
                    final_position=init_pos,
                    position_error_m=float(
                        np.linalg.norm(t_pos - initial_state.end_effector_position)
                    ),
                    orientation_error_rad=float("inf"),
                    stop_reason="target_orientation must be a finite 3x3 rotation matrix.",
                )
        elif preserve_orientation:
            desired_rot = initial_state.end_effector_orientation.copy()

        # Solve endpoint IK first; never pass a failed IK solution to the controller.
        ik_res = self.ik_solver.solve(
            target_position=t_pos,
            initial_qpos=initial_state.joint_positions,
            target_orientation=desired_rot,
        )
        if not ik_res.success:
            return ExecutionResult(
                success=False,
                status="IK_FAILED",
                target_position=t_pos_tuple,
                initial_position=init_pos,
                final_position=init_pos,
                position_error_m=ik_res.position_error_m,
                orientation_error_rad=ik_res.orientation_error_rad,
                ik_result=ik_res,
                stop_reason=ik_res.convergence_reason,
                warnings=list(ik_res.warnings),
            )

        # Plan smooth Cartesian-waypoint trajectory through IK-verified intermediate poses.
        try:
            trajectory, wp_ik_results = generate_cartesian_trajectory(
                start_position=initial_state.end_effector_position,
                target_position=t_pos,
                start_qpos=initial_state.joint_positions,
                ik_solver=self.ik_solver,
                target_orientation=desired_rot,
                config=self.trajectory_config,
                duration=duration,
            )
        except TrajectoryGenerationError as exc:
            return ExecutionResult(
                success=False,
                status="TRAJECTORY_FAILED",
                target_position=t_pos_tuple,
                initial_position=init_pos,
                final_position=init_pos,
                position_error_m=ik_res.position_error_m,
                orientation_error_rad=ik_res.orientation_error_rad,
                ik_result=ik_res,
                stop_reason=str(exc),
                warnings=list(ik_res.warnings),
            )

        final_wp_ik = wp_ik_results[-1] if wp_ik_results else ik_res
        ctrl_res = self.controller.execute_trajectory(
            trajectory=trajectory,
            clamp_ctrl=True,
            cancel_check=cancel_check,
            step_callback=step_callback,
            settle_steps=settle_steps,
            realtime=realtime,
        )

        final_state = read_robot_state(self.model, self.data, kinematics=self.kinematics)
        final_pos = tuple(float(v) for v in final_state.end_effector_position)
        pos_err = float(np.linalg.norm(t_pos - final_state.end_effector_position))
        rot_err = (
            float(
                np.linalg.norm(
                    compute_orientation_error_vector(
                        final_state.end_effector_orientation, desired_rot
                    )
                )
            )
            if desired_rot is not None
            else 0.0
        )

        combined_warnings = list(final_wp_ik.warnings) + list(ctrl_res.warnings)
        return ExecutionResult(
            success=ctrl_res.success,
            status=ctrl_res.status,
            target_position=t_pos_tuple,
            initial_position=init_pos,
            final_position=final_pos,
            position_error_m=pos_err,
            orientation_error_rad=rot_err,
            ik_result=final_wp_ik,
            controller_result=ctrl_res,
            safety_events=list(ctrl_res.safety_events),
            stop_reason=ctrl_res.stop_reason,
            warnings=combined_warnings,
        )
