"""Numerical Damped Least Squares (DLS) Inverse Kinematics for the 7-DoF Franka Panda."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

import mujoco
import numpy as np

from robotics.robot_state import RobotKinematicsInfo, inspect_robot_kinematics


@dataclass(frozen=True)
class IKConfig:
    """Numerical parameters for the Damped Least Squares IK solver."""

    max_iterations: int = 200
    position_tolerance_m: float = 0.001
    orientation_tolerance_rad: float = 0.01
    damping: float = 0.05
    max_adaptive_damping: float = 0.25
    min_sigma_threshold: float = 0.02
    max_step_rad: float = 0.20
    nullspace_gain: float = 0.04


@dataclass(frozen=True)
class IKResult:
    """Structured output from the DLS inverse-kinematics solver."""

    success: bool
    joint_positions: np.ndarray
    position_error_m: float
    orientation_error_rad: float
    iterations: int
    convergence_reason: str
    warnings: list[str] = field(default_factory=list)


def compute_orientation_error_vector(
    current_rot: np.ndarray,
    target_rot: np.ndarray,
) -> np.ndarray:
    """Compute 3D axis-angle orientation error vector ``theta * axis`` in world frame.

    Uses ``R_err = R_target @ R_current.T``, converts to shortest-arc unit quaternion
    via ``mujoco.mju_mat2Quat``, and extracts ``2 * atan2(||v||, w) * v / ||v||``.
    """
    r_cur = np.asarray(current_rot, dtype=np.float64).reshape(3, 3)
    r_tgt = np.asarray(target_rot, dtype=np.float64).reshape(3, 3)
    r_err = r_tgt @ r_cur.T

    quat = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(quat, r_err.ravel())
    if quat[0] < 0.0:
        quat = -quat

    vec = quat[1:4]
    vec_norm = float(np.linalg.norm(vec))
    if vec_norm < 1e-12:
        return np.zeros(3, dtype=np.float64)

    angle = 2.0 * math.atan2(vec_norm, float(np.clip(quat[0], -1.0, 1.0)))
    return (angle / vec_norm) * vec


class DampedLeastSquaresIKSolver:
    """Isolated 7-DoF Damped Least Squares IK solver using MuJoCo Jacobians."""

    def __init__(
        self,
        model: mujoco.MjModel,
        kinematics: RobotKinematicsInfo | None = None,
        config: IKConfig | None = None,
    ) -> None:
        self.model: mujoco.MjModel = model
        self.kinematics: RobotKinematicsInfo = kinematics or inspect_robot_kinematics(model)
        self.config: IKConfig = config or IKConfig()
        # Isolated MjData ensures iterative IK never touches live simulation state.
        self._scratch_data: mujoco.MjData = mujoco.MjData(model)
        self._jacp: np.ndarray = np.zeros((3, model.nv), dtype=np.float64)
        self._jacr: np.ndarray = np.zeros((3, model.nv), dtype=np.float64)

    def _clamp_to_joint_limits(self, q: np.ndarray) -> tuple[np.ndarray, bool]:
        low = self.kinematics.arm_joint_limits[:, 0]
        high = self.kinematics.arm_joint_limits[:, 1]
        clipped = np.clip(q, low, high)
        was_clamped = bool(np.any(clipped != q))
        return clipped, was_clamped

    def _solve_from_seed(
        self,
        target_pos: np.ndarray,
        target_rot: np.ndarray | None,
        seed_q: np.ndarray,
    ) -> IKResult:
        q, _ = self._clamp_to_joint_limits(seed_q.copy())
        warnings: list[str] = []
        clamped_any = False

        # Sync non-arm qpos from default qpos0 once, then iterate only over arm joints.
        mujoco.mj_resetData(self.model, self._scratch_data)
        arm_q_idx = self.kinematics.arm_qpos_indices
        arm_d_idx = self.kinematics.arm_dof_indices
        ee_id = self.kinematics.end_effector_body_id

        pos_err_norm = float("inf")
        rot_err_norm = 0.0
        iters_used = 0

        for it in range(1, self.config.max_iterations + 1):
            iters_used = it
            for q_idx, val in zip(arm_q_idx, q):
                self._scratch_data.qpos[q_idx] = float(val)

            mujoco.mj_kinematics(self.model, self._scratch_data)
            mujoco.mj_comPos(self.model, self._scratch_data)
            cur_pos = self._scratch_data.xpos[ee_id].copy()
            cur_rot = self._scratch_data.xmat[ee_id].reshape(3, 3).copy()

            e_pos = target_pos - cur_pos
            pos_err_norm = float(np.linalg.norm(e_pos))

            if target_rot is not None:
                e_rot = compute_orientation_error_vector(cur_rot, target_rot)
                rot_err_norm = float(np.linalg.norm(e_rot))
                err = np.concatenate([e_pos, e_rot])
                rot_converged = rot_err_norm <= self.config.orientation_tolerance_rad
            else:
                rot_err_norm = 0.0
                err = e_pos
                rot_converged = True

            if pos_err_norm <= self.config.position_tolerance_m and rot_converged:
                if clamped_any:
                    warnings.append("Joint-limit clamping was active during IK iterations.")
                return IKResult(
                    success=True,
                    joint_positions=q.copy(),
                    position_error_m=pos_err_norm,
                    orientation_error_rad=rot_err_norm,
                    iterations=iters_used - 1,
                    convergence_reason="Converged within position and orientation tolerances.",
                    warnings=warnings,
                )

            mujoco.mj_jacBody(self.model, self._scratch_data, self._jacp, self._jacr, ee_id)
            j_pos = self._jacp[:, arm_d_idx]
            if target_rot is not None:
                j_rot = self._jacr[:, arm_d_idx]
                jac = np.vstack([j_pos, j_rot])
            else:
                jac = j_pos

            # Adaptive damping near kinematic singularities based on smallest singular value.
            sigma_min = float(np.linalg.svd(jac, compute_uv=False)[-1])
            lam = self.config.damping
            if sigma_min < self.config.min_sigma_threshold:
                ratio = 1.0 - (sigma_min / self.config.min_sigma_threshold)
                lam = lam + (self.config.max_adaptive_damping - lam) * (ratio * ratio)

            jjt = jac @ jac.T + (lam * lam) * np.eye(jac.shape[0], dtype=np.float64)
            y = np.linalg.solve(jjt, err)
            dq = jac.T @ y

            # Subtle nullspace bias toward seed posture to avoid joint drift.
            if self.config.nullspace_gain > 0.0:
                j_pinv = np.linalg.solve(jjt, jac).T
                null_proj = np.eye(len(q), dtype=np.float64) - j_pinv @ jac
                dq = dq + null_proj @ (self.config.nullspace_gain * (seed_q - q))

            max_dq = float(np.max(np.abs(dq)))
            if max_dq > self.config.max_step_rad:
                dq = dq * (self.config.max_step_rad / max_dq)

            q_next, was_clamped = self._clamp_to_joint_limits(q + dq)
            if was_clamped:
                clamped_any = True

            if float(np.linalg.norm(q_next - q)) < 1e-8 and it > 5:
                q = q_next
                break
            q = q_next

        # Final verification at returned joint positions.
        for q_idx, val in zip(arm_q_idx, q):
            self._scratch_data.qpos[q_idx] = float(val)
        mujoco.mj_kinematics(self.model, self._scratch_data)
        final_pos = self._scratch_data.xpos[ee_id].copy()
        final_rot = self._scratch_data.xmat[ee_id].reshape(3, 3).copy()
        pos_err_norm = float(np.linalg.norm(target_pos - final_pos))
        if target_rot is not None:
            rot_err_norm = float(np.linalg.norm(compute_orientation_error_vector(final_rot, target_rot)))
            rot_ok = rot_err_norm <= self.config.orientation_tolerance_rad
        else:
            rot_err_norm = 0.0
            rot_ok = True

        converged = (
            np.isfinite(q).all()
            and pos_err_norm <= self.config.position_tolerance_m
            and rot_ok
        )
        if clamped_any:
            warnings.append("Joint-limit clamping was active during IK iterations.")
        reason = (
            "Converged within position and orientation tolerances."
            if converged
            else f"Did not converge within {iters_used} iterations "
            f"(pos_err={pos_err_norm:.4f} m, rot_err={rot_err_norm:.4f} rad)."
        )
        return IKResult(
            success=bool(converged),
            joint_positions=q.copy(),
            position_error_m=pos_err_norm,
            orientation_error_rad=rot_err_norm,
            iterations=iters_used,
            convergence_reason=reason,
            warnings=warnings,
        )

    def solve(
        self,
        target_position: Sequence[float] | np.ndarray,
        initial_qpos: Sequence[float] | np.ndarray,
        target_orientation: Sequence[Sequence[float]] | np.ndarray | None = None,
        fallback_seeds: Sequence[Sequence[float] | np.ndarray] = (),
    ) -> IKResult:
        """Solve position or 6-DoF pose IK without mutating live simulation state."""
        t_pos = np.asarray(target_position, dtype=np.float64)
        if t_pos.shape != (3,) or not np.isfinite(t_pos).all():
            raise ValueError(f"target_position must be a finite 3D vector, got {target_position!r}")

        t_rot: np.ndarray | None = None
        if target_orientation is not None:
            t_rot = np.asarray(target_orientation, dtype=np.float64)
            if t_rot.shape != (3, 3) or not np.isfinite(t_rot).all():
                raise ValueError("target_orientation must be a finite 3x3 rotation matrix")

        q_seed = np.asarray(initial_qpos, dtype=np.float64)
        if q_seed.shape != (7,) or not np.isfinite(q_seed).all():
            raise ValueError(f"initial_qpos must be a finite 7-element vector, got {initial_qpos!r}")

        best = self._solve_from_seed(t_pos, t_rot, q_seed)
        if best.success:
            return best

        for extra_seed in fallback_seeds:
            candidate = self._solve_from_seed(t_pos, t_rot, np.asarray(extra_seed, dtype=np.float64))
            if candidate.success:
                return candidate
            if candidate.position_error_m < best.position_error_m:
                best = candidate

        return best
