"""Demonstrate isolated Damped Least Squares IK on the Franka Panda (no execution)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs import configure_logging
from robotics import DampedLeastSquaresIKSolver, read_robot_state
from simulation import SimulationRunner, load_stage1_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Solve Damped Least Squares IK for a 3D target without moving the robot."
    )
    parser.add_argument(
        "--target",
        type=float,
        nargs=3,
        default=[0.48, 0.12, 0.48],
        metavar=("X", "Y", "Z"),
        help="Target end-effector XYZ position in world coordinates (default: 0.48 0.12 0.48).",
    )
    parser.add_argument(
        "--position-only",
        action="store_true",
        help="Solve 3-DoF position IK instead of preserving initial home orientation.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_stage1_config(root_dir=PROJECT_ROOT)
    configure_logging(config.logging, paths=config.paths)

    runner = SimulationRunner(config=config)
    state = read_robot_state(runner.model, runner.data)
    solver = DampedLeastSquaresIKSolver(runner.model)

    target_pos = np.array(args.target, dtype=np.float64)
    target_rot = None if args.position_only else state.end_effector_orientation

    ik_res = solver.solve(
        target_position=target_pos,
        initial_qpos=state.joint_positions,
        target_orientation=target_rot,
    )

    print("=== RoboMind AI Stage 5A IK Demo (No Robot Execution) ===")
    print(f"Initial EE pos    : {np.round(state.end_effector_position, 5)}")
    print(f"Target EE pos     : {np.round(target_pos, 5)}")
    print(f"Preserve orient   : {not args.position_only}")
    print(f"Success           : {ik_res.success}")
    print(f"Iterations        : {ik_res.iterations}")
    print(f"Position error    : {ik_res.position_error_m * 1000.0:.4f} mm")
    print(f"Orientation error : {ik_res.orientation_error_rad:.6f} rad")
    print(f"Solved qpos (rad) : {np.round(ik_res.joint_positions, 5)}")
    print(f"Reason            : {ik_res.convergence_reason}")
    if ik_res.warnings:
        print(f"Warnings          : {ik_res.warnings}")

    return 0 if ik_res.success else 1


if __name__ == "__main__":
    raise SystemExit(main())
