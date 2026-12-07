# Stage 5A — Robot Motion Control and Inverse Kinematics

## Overview

Stage 5A establishes closed-loop kinematics, smooth trajectory generation, position actuator control, and collision monitoring for the 7-DoF Franka Emika Panda arm inside MuJoCo 4.1.0.

> **Stage 5A Scope:** Moves the end-effector (`hand`) to reachable 3D positions (optionally preserving `home` orientation) and returns cleanly to `home`. Gripper actuation, object grasping, and pick-and-place execution are **not** included yet (deferred to Stage 5B).

## Robot Kinematic Model & Actuator Mapping (`panda.xml`)

Introspected directly via `inspect_robot_kinematics(model)` (`robotics/robot_state.py`):

- **Base body**: `link0` (`body_id = 1`)
- **End-effector body**: `hand` (`body_id = 9`), home pose `[0.55456, 0.0, 0.62419]` m pointing straight down (`-Z_world`)
- **Arm joints & actuators**:
  - `joint1`..`joint7` (`qposadr 0..6`, `dofadr 0..6`) mapped 1:1 via `mjTRN_JOINT` to `actuator1`..`actuator7`
  - PD position servo formulation in `panda.xml`: `force = kp * (ctrl - q) - kv * qdot` (`kp = 4500, 4500, 3500, 3500, 2000, 2000, 2000`)
- **Gripper**: `finger_joint1`, `finger_joint2` via `actuator8` (untouched in Stage 5A)

## Inverse Kinematics (`robotics/ik_solver.py`)

- **Algorithm**: Numerical **Damped Least Squares (DLS)** solved in an isolated temporary `MjData` (running `mj_kinematics` + `mj_comPos` + `mj_jacBody` so live simulation state is never mutated).
- **Update Law**:
  - Solve `(J J^T + lambda^2 I) y = err` via `np.linalg.solve`, then `dq = J^T y` + nullspace posture projection toward seed `q_seed`.
  - Adaptive damping boosts `lambda` from `0.05` up to `0.25` when the smallest singular value `sigma_min < 0.02`.
  - Joint angles are clamped strictly to Panda's `jnt_range` limits at every step.
- **Orientation Error**: `R_err = R_target @ R_current.T`, converted via `mujoco.mju_mat2Quat` into shortest-arc axis-angle error `theta * axis` in world frame.

## Trajectory Generation & Control (`robotics/trajectory.py`, `robotics/robot_controller.py`)

- **Cartesian-to-Joint Motion**: Linearly interpolates intermediate Cartesian waypoints (`<= 3 cm` spacing), solves sequential IK along the path (rejecting immediately if any waypoint is unreachable), and fits a C1 piecewise cubic Hermite path time-scaled by a quintic polynomial `s(tau) = 10 tau^3 - 15 tau^4 + 6 tau^5`.
- **Gravity-Compensated Position Control**: `RobotController` writes ONLY the 7 arm actuators (`actuator1`..`actuator7`) using `ctrl = q_cmd + qfrc_bias / kp` (clamped to `ctrlrange`) to cancel static gravitational sag across the Panda's PD servos.

## Safety Monitoring (`robotics/safety_monitor.py`)

- Pre-flight checks: target workspace bounds, finite values, joint limits, and actuator `ctrlrange`.
- Runtime contact classification (`data.contact`): allows cube/table/container physics contacts and static `link0 <-> table`, while triggering `SAFETY_STOP` on any unexpected `ROBOT_CUBE`, `ROBOT_TABLE`, `ROBOT_ENV`, or `SELF_COLLISION` contact or excessive tracking error (`> 0.50 rad`).

## Measured Performance (`[0.55456, 0, 0.62419]` -> `[0.48, 0.12, 0.48]` -> home)

- **Isolated IK (`scripts/run_ik_demo.py`)**: converged in `4` iterations (`0.194 mm` position error, `0.00012 rad` orientation error).
- **Closed-Loop Outbound Motion**: `pos_error = 1.144 mm`, `rot_error = 0.00055 rad`.
- **Closed-Loop Return Home**: `pos_error = 0.496 mm`, `rot_error = 0.00012 rad`.

## Known Limitations

- Stage 5A does not actuate the gripper (`actuator8`) or execute pick-and-place tasks (Stage 5B).
- DLS is a local Jacobian solver without global joint-space RRT obstacle avoidance; straight-line Cartesian paths around obstacles require intermediate via-points or Stage 5B planning.
