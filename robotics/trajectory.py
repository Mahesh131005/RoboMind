"""Smooth joint-space and Cartesian-waypoint trajectory generation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from robotics.ik_solver import DampedLeastSquaresIKSolver, IKResult


class TrajectoryGenerationError(RuntimeError):
    """Raised when trajectory generation fails validation or waypoint IK."""


@dataclass(frozen=True)
class TrajectoryConfig:
    """Parameters governing smooth time-parameterized trajectory generation."""

    dt: float = 0.002
    default_duration_s: float = 2.0
    min_duration_s: float = 0.4
    max_joint_velocity_rad_s: float = 1.2
    max_cartesian_step_m: float = 0.03
    min_waypoints: int = 8
    continuity_step_tolerance_rad: float = 0.05


@dataclass(frozen=True)
class JointTrajectory:
    """Time-parameterized joint-space trajectory for the 7-DoF arm."""

    timestamps: np.ndarray  # (N,)
    positions: np.ndarray  # (N, 7)
    velocities: np.ndarray  # (N, 7)
    accelerations: np.ndarray  # (N, 7)
    duration: float
    dt: float
    cartesian_waypoints: np.ndarray | None = None

    @property
    def num_steps(self) -> int:
        return int(self.positions.shape[0])


def _quintic_time_scaling(tau: np.ndarray, duration: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return quintic polynomial (s, ds/dt, d2s/dt2) for normalized tau in [0, 1]."""
    t2 = tau * tau
    t3 = t2 * tau
    t4 = t3 * tau
    t5 = t4 * tau

    s = 10.0 * t3 - 15.0 * t4 + 6.0 * t5
    ds_dtau = 30.0 * t2 - 60.0 * t3 + 30.0 * t4
    d2s_dtau2 = 60.0 * tau - 180.0 * t2 + 120.0 * t3

    inv_t = 1.0 / duration
    return s, ds_dtau * inv_t, d2s_dtau2 * (inv_t * inv_t)


def validate_trajectory(
    trajectory: JointTrajectory,
    joint_limits: np.ndarray,
    max_joint_velocity: float,
    continuity_tol_rad: float = 0.05,
) -> None:
    """Validate finiteness, joint limits, velocity limits, and continuity."""
    if trajectory.num_steps < 2:
        raise TrajectoryGenerationError("Trajectory must contain at least 2 steps")
    if not (
        np.isfinite(trajectory.timestamps).all()
        and np.isfinite(trajectory.positions).all()
        and np.isfinite(trajectory.velocities).all()
        and np.isfinite(trajectory.accelerations).all()
    ):
        raise TrajectoryGenerationError("Trajectory contains NaN or Inf values")

    low = joint_limits[:, 0]
    high = joint_limits[:, 1]
    if np.any(trajectory.positions < low - 1e-5) or np.any(trajectory.positions > high + 1e-5):
        raise TrajectoryGenerationError("Trajectory violates Panda joint position limits")

    peak_vel = float(np.max(np.abs(trajectory.velocities)))
    if peak_vel > max_joint_velocity + 1e-3:
        raise TrajectoryGenerationError(
            f"Trajectory peak velocity {peak_vel:.4f} rad/s exceeds limit {max_joint_velocity:.4f} rad/s"
        )

    step_diffs = np.abs(np.diff(trajectory.positions, axis=0))
    max_step = float(np.max(step_diffs))
    if max_step > continuity_tol_rad:
        raise TrajectoryGenerationError(
            f"Discontinuous joint step {max_step:.4f} rad exceeds tolerance {continuity_tol_rad:.4f} rad"
        )


def generate_joint_trajectory(
    q_start: Sequence[float] | np.ndarray,
    q_end: Sequence[float] | np.ndarray,
    joint_limits: np.ndarray,
    config: TrajectoryConfig | None = None,
    duration: float | None = None,
) -> JointTrajectory:
    """Generate a smooth quintic joint-space trajectory between two 7-DoF configurations."""
    cfg = config or TrajectoryConfig()
    qs = np.asarray(q_start, dtype=np.float64)
    qe = np.asarray(q_end, dtype=np.float64)
    if qs.shape != (7,) or qe.shape != (7,):
        raise TrajectoryGenerationError("q_start and q_end must be 7-element joint vectors")
    if not (np.isfinite(qs).all() and np.isfinite(qe).all()):
        raise TrajectoryGenerationError("q_start and q_end must be finite")

    low = joint_limits[:, 0]
    high = joint_limits[:, 1]
    if np.any(qs < low - 1e-5) or np.any(qs > high + 1e-5):
        raise TrajectoryGenerationError("q_start violates joint limits")
    if np.any(qe < low - 1e-5) or np.any(qe > high + 1e-5):
        raise TrajectoryGenerationError("q_end violates joint limits")

    dq = qe - qs
    max_dq = float(np.max(np.abs(dq)))
    # Quintic peak velocity = 1.875 * max(|dq|) / T.
    min_vel_duration = (1.875 * max_dq / cfg.max_joint_velocity_rad_s) if max_dq > 0.0 else 0.0
    req_duration = cfg.default_duration_s if duration is None else float(duration)
    if req_duration <= 0.0:
        raise TrajectoryGenerationError(f"duration must be positive, got {req_duration}")

    total_duration = max(cfg.min_duration_s, min_vel_duration, req_duration)
    n_steps = max(2, int(math.ceil(total_duration / cfg.dt)) + 1)
    timestamps = np.linspace(0.0, total_duration, n_steps, dtype=np.float64)
    tau = timestamps / total_duration

    s, ds_dt, d2s_dt2 = _quintic_time_scaling(tau, total_duration)
    positions = qs[None, :] + s[:, None] * dq[None, :]
    velocities = ds_dt[:, None] * dq[None, :]
    accelerations = d2s_dt2[:, None] * dq[None, :]

    traj = JointTrajectory(
        timestamps=timestamps,
        positions=positions,
        velocities=velocities,
        accelerations=accelerations,
        duration=total_duration,
        dt=cfg.dt,
    )
    validate_trajectory(
        traj,
        joint_limits=joint_limits,
        max_joint_velocity=cfg.max_joint_velocity_rad_s,
        continuity_tol_rad=cfg.continuity_step_tolerance_rad,
    )
    return traj


def _eval_cubic_hermite_path(
    waypoints_q: np.ndarray,
    u_samples: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate smooth C1 piecewise cubic Hermite path ``q(u)`` and ``dq/du`` for ``u in [0, 1]``."""
    m = waypoints_q.shape[0]
    u_knots = np.linspace(0.0, 1.0, m, dtype=np.float64)
    h = 1.0 / (m - 1)

    # Compute smooth finite-difference tangents at interior knots, zero at endpoints?
    # Note: u(t) already has zero derivative at endpoints, so central-diff tangents keep smooth path velocity.
    tangents = np.zeros_like(waypoints_q)
    if m == 2:
        tangents[0] = waypoints_q[1] - waypoints_q[0]
        tangents[1] = waypoints_q[1] - waypoints_q[0]
    else:
        tangents[0] = (waypoints_q[1] - waypoints_q[0]) / h
        tangents[-1] = (waypoints_q[-1] - waypoints_q[-2]) / h
        for k in range(1, m - 1):
            tangents[k] = (waypoints_q[k + 1] - waypoints_q[k - 1]) / (2.0 * h)

    q_out = np.empty((len(u_samples), 7), dtype=np.float64)
    dq_du_out = np.empty((len(u_samples), 7), dtype=np.float64)

    for idx, u in enumerate(u_samples):
        u_clamped = float(np.clip(u, 0.0, 1.0))
        seg = min(m - 2, int(u_clamped / h))
        t = (u_clamped - u_knots[seg]) / h
        t2 = t * t
        t3 = t2 * t

        h00 = 2.0 * t3 - 3.0 * t2 + 1.0
        h10 = t3 - 2.0 * t2 + t
        h01 = -2.0 * t3 + 3.0 * t2
        h11 = t3 - t2

        dh00 = (6.0 * t2 - 6.0 * t) / h
        dh10 = (3.0 * t2 - 4.0 * t + 1.0) / h
        dh01 = (-6.0 * t2 + 6.0 * t) / h
        dh11 = (3.0 * t2 - 2.0 * t) / h

        p0, p1 = waypoints_q[seg], waypoints_q[seg + 1]
        m0, m1 = tangents[seg], tangents[seg + 1]

        q_out[idx] = h00 * p0 + h10 * h * m0 + h01 * p1 + h11 * h * m1
        dq_du_out[idx] = dh00 * p0 + dh10 * h * m0 + dh01 * p1 + dh11 * h * m1

    return q_out, dq_du_out


def generate_cartesian_trajectory(
    start_position: Sequence[float] | np.ndarray,
    target_position: Sequence[float] | np.ndarray,
    start_qpos: Sequence[float] | np.ndarray,
    ik_solver: DampedLeastSquaresIKSolver,
    target_orientation: Sequence[Sequence[float]] | np.ndarray | None = None,
    config: TrajectoryConfig | None = None,
    duration: float | None = None,
) -> tuple[JointTrajectory, list[IKResult]]:
    """Generate intermediate Cartesian waypoints, solve sequential IK, and build smooth joint trajectory."""
    cfg = config or TrajectoryConfig()
    p_start = np.asarray(start_position, dtype=np.float64)
    p_target = np.asarray(target_position, dtype=np.float64)
    q0 = np.asarray(start_qpos, dtype=np.float64)

    if p_start.shape != (3,) or p_target.shape != (3,):
        raise TrajectoryGenerationError("Cartesian start and target positions must be 3D vectors")
    if not (np.isfinite(p_start).all() and np.isfinite(p_target).all() and np.isfinite(q0).all()):
        raise TrajectoryGenerationError("Inputs to generate_cartesian_trajectory must be finite")

    dist = float(np.linalg.norm(p_target - p_start))
    num_waypoints = max(cfg.min_waypoints, int(math.ceil(dist / cfg.max_cartesian_step_m)) + 1)
    alphas = np.linspace(0.0, 1.0, num_waypoints, dtype=np.float64)
    cart_waypoints = (1.0 - alphas[:, None]) * p_start[None, :] + alphas[:, None] * p_target[None, :]

    joint_waypoints: list[np.ndarray] = [q0.copy()]
    ik_results: list[IKResult] = []
    seed_q = q0.copy()

    for k in range(1, num_waypoints):
        res = ik_solver.solve(
            target_position=cart_waypoints[k],
            initial_qpos=seed_q,
            target_orientation=target_orientation,
        )
        ik_results.append(res)
        if not res.success:
            raise TrajectoryGenerationError(
                f"Waypoint {k}/{num_waypoints - 1} at {np.round(cart_waypoints[k], 4)} "
                f"is unreachable: {res.convergence_reason}"
            )
        joint_waypoints.append(res.joint_positions.copy())
        seed_q = res.joint_positions.copy()

    wp_arr = np.vstack(joint_waypoints)
    # Estimate minimum duration from maximum joint path velocity.
    req_duration = cfg.default_duration_s if duration is None else float(duration)
    if req_duration <= 0.0:
        raise TrajectoryGenerationError(f"duration must be positive, got {req_duration}")

    total_duration = max(cfg.min_duration_s, req_duration)
    # Iteratively refine duration so quintic-warped Hermite velocity stays within limit.
    for _ in range(3):
        n_steps = max(2, int(math.ceil(total_duration / cfg.dt)) + 1)
        timestamps = np.linspace(0.0, total_duration, n_steps, dtype=np.float64)
        tau = timestamps / total_duration
        s, ds_dt, _ = _quintic_time_scaling(tau, total_duration)
        positions, dq_ds = _eval_cubic_hermite_path(wp_arr, s)
        velocities = dq_ds * ds_dt[:, None]
        peak_vel = float(np.max(np.abs(velocities)))
        if peak_vel <= cfg.max_joint_velocity_rad_s * 0.98:
            break
        scale = peak_vel / (cfg.max_joint_velocity_rad_s * 0.90)
        total_duration = max(total_duration * scale, total_duration + 0.1)

    n_steps = max(2, int(math.ceil(total_duration / cfg.dt)) + 1)
    timestamps = np.linspace(0.0, total_duration, n_steps, dtype=np.float64)
    tau = timestamps / total_duration
    s, ds_dt, _ = _quintic_time_scaling(tau, total_duration)
    positions, dq_ds = _eval_cubic_hermite_path(wp_arr, s)
    positions = np.clip(
        positions,
        ik_solver.kinematics.arm_joint_limits[:, 0],
        ik_solver.kinematics.arm_joint_limits[:, 1],
    )
    velocities = dq_ds * ds_dt[:, None]
    accelerations = np.gradient(velocities, cfg.dt, axis=0)

    traj = JointTrajectory(
        timestamps=timestamps,
        positions=positions,
        velocities=velocities,
        accelerations=accelerations,
        duration=total_duration,
        dt=cfg.dt,
        cartesian_waypoints=cart_waypoints,
    )
    validate_trajectory(
        traj,
        joint_limits=ik_solver.kinematics.arm_joint_limits,
        max_joint_velocity=cfg.max_joint_velocity_rad_s,
        continuity_tol_rad=cfg.continuity_step_tolerance_rad,
    )
    return traj, ik_results
