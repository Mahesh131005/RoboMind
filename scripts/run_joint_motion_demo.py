"""Demonstrate a small, smooth, limit-safe single-joint motion on the Franka Panda."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs import configure_logging
from simulation import SimulationRunner, load_stage1_config


def compute_smooth_joint_target(
    elapsed_s: float,
    home_angle: float,
    amplitude_rad: float,
    motion_duration_s: float,
    low_limit: float,
    high_limit: float,
) -> float:
    """Compute a smooth sinusoidal displacement returning cleanly to ``home_angle``."""
    if elapsed_s <= 0.0 or elapsed_s >= motion_duration_s:
        target = home_angle
    else:
        phase = 2.0 * math.pi * (elapsed_s / motion_duration_s)
        # Windowed sine profile: smooth velocity start/end at 0 and full cycle back to home.
        envelope = 0.5 * (1.0 - math.cos(phase))
        target = home_angle + amplitude_rad * envelope * math.sin(phase)
    return max(low_limit, min(high_limit, target))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a smooth single-joint motion demo and return to home."
    )
    parser.add_argument(
        "--joint-index",
        type=int,
        default=0,
        choices=range(7),
        help="0-based arm joint index to move (default: 0 for joint1).",
    )
    parser.add_argument(
        "--amplitude",
        type=float,
        default=0.35,
        help="Peak angular excursion in radians (default: 0.35).",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=4.0,
        help="Active motion duration in seconds (default: 4.0).",
    )
    parser.add_argument(
        "--settle",
        type=float,
        default=1.0,
        help="Post-motion settle time at home in seconds (default: 1.0).",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without opening the 3D viewer and print joint diagnostics.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_stage1_config(root_dir=PROJECT_ROOT)
    logger = configure_logging(config.logging, paths=config.paths)

    runner = SimulationRunner(config=config)
    runner.hold_home_position()

    joint_idx = int(args.joint_index)
    joint_name = runner.env.robot.arm_joint_names[joint_idx]
    home_angle = runner.env.robot.home_arm_qpos[joint_idx]
    low_limit, high_limit = runner.env.robot.arm_ctrl_ranges[joint_idx]

    logger.info(
        "Starting joint motion demo on %s (home=%.4f rad, limits=[%.4f, %.4f])",
        joint_name,
        home_angle,
        low_limit,
        high_limit,
    )

    def apply_motion_step(active_runner: SimulationRunner) -> None:
        target = compute_smooth_joint_target(
            elapsed_s=active_runner.simulation_time,
            home_angle=home_angle,
            amplitude_rad=args.amplitude,
            motion_duration_s=args.duration,
            low_limit=low_limit,
            high_limit=high_limit,
        )
        active_runner.set_single_arm_joint_target(joint_idx, target, clamp=True)

    if args.headless:
        total_seconds = args.duration + args.settle
        total_steps = max(1, int(round(total_seconds / runner.timestep)))
        max_deviation = 0.0

        for _ in range(total_steps):
            apply_motion_step(runner)
            state = runner.step(num_steps=1)
            deviation = abs(float(state.arm_qpos[joint_idx]) - home_angle)
            if deviation > max_deviation:
                max_deviation = deviation

        final_state = runner.env.get_state()
        final_angle = float(final_state.arm_qpos[joint_idx])
        return_error = abs(final_angle - home_angle)
        print(
            f"Joint={joint_name} | home={home_angle:.4f} rad | "
            f"peak_excursion={max_deviation:.4f} rad | "
            f"final={final_angle:.4f} rad | return_error={return_error:.5f} rad"
        )
    else:
        runner.launch_viewer(
            on_step=apply_motion_step,
            camera_name=config.camera.camera_name,
            realtime=True,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
