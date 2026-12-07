"""Demonstrate smooth Franka Panda end-effector motion to a 3D target and back home."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs import configure_logging
from robotics import MotionExecutionService, read_robot_state
from simulation import SimulationRunner, load_stage1_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Move the Panda end-effector smoothly to a target XYZ and return home."
    )
    parser.add_argument(
        "--target",
        type=float,
        nargs=3,
        default=[0.48, 0.12, 0.48],
        metavar=("X", "Y", "Z"),
        help="Target end-effector XYZ position in world metres (default: 0.48 0.12 0.48).",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=2.0,
        help="Duration in seconds for each leg (default: 2.0).",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Execute headlessly without opening the MuJoCo 3D viewer.",
    )
    parser.add_argument(
        "--auto-close",
        action="store_true",
        help="Close the interactive viewer automatically once the motion finishes.",
    )
    return parser.parse_args()


def _print_result(label: str, res) -> None:
    print(f"\n[{label}] status={res.status} | success={res.success}")
    print(f"  initial_pos : {np.round(res.initial_position, 5)}")
    print(f"  target_pos  : {np.round(res.target_position, 5)}")
    print(f"  final_pos   : {np.round(res.final_position, 5)}")
    print(f"  pos_error   : {res.position_error_m * 1000.0:.3f} mm")
    print(f"  rot_error   : {res.orientation_error_rad:.5f} rad")
    if res.controller_result is not None:
        print(
            f"  tracking_err: max={res.controller_result.max_tracking_error_rad:.5f} rad, "
            f"final={res.controller_result.final_tracking_error_rad:.5f} rad, "
            f"steps={res.controller_result.steps_executed}"
        )
    if res.stop_reason:
        print(f"  stop_reason : {res.stop_reason}")


def main() -> int:
    args = parse_args()
    config = load_stage1_config(root_dir=PROJECT_ROOT)
    configure_logging(config.logging, paths=config.paths)

    runner = SimulationRunner(config=config)
    service = MotionExecutionService(runner.model, runner.data)

    home_state = read_robot_state(runner.model, runner.data)
    home_pos = home_state.end_effector_position.copy()
    home_rot = home_state.end_effector_orientation.copy()
    target_pos = np.array(args.target, dtype=np.float64)

    if args.headless:
        res_out = service.move_to_pose(
            target_position=target_pos,
            target_orientation=home_rot,
            duration=args.duration,
            realtime=False,
        )
        _print_result("Outbound Move", res_out)
        if not res_out.success:
            return 1

        res_home = service.move_to_pose(
            target_position=home_pos,
            target_orientation=home_rot,
            duration=args.duration,
            realtime=False,
        )
        _print_result("Return Home", res_home)
        return 0 if res_home.success else 1

    try:
        with mujoco.viewer.launch_passive(runner.model, runner.data) as viewer:
            with viewer.lock():
                viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
                viewer.cam.lookat[:] = [0.35, 0.02, 0.30]
                viewer.cam.distance = 1.97
                viewer.cam.azimuth = -40.9
                viewer.cam.elevation = -24.6

            def sync_step(step_idx: int, _data: mujoco.MjData) -> None:
                if step_idx % 4 == 0:
                    viewer.sync()

            res_out = service.move_to_pose(
                target_position=target_pos,
                target_orientation=home_rot,
                duration=args.duration,
                cancel_check=lambda: not viewer.is_running(),
                step_callback=sync_step,
                realtime=True,
            )
            _print_result("Outbound Move", res_out)

            if res_out.success and viewer.is_running():
                time.sleep(0.3)
                res_home = service.move_to_pose(
                    target_position=home_pos,
                    target_orientation=home_rot,
                    duration=args.duration,
                    cancel_check=lambda: not viewer.is_running(),
                    step_callback=sync_step,
                    realtime=True,
                )
                _print_result("Return Home", res_home)

            if not args.auto_close:
                while viewer.is_running():
                    mujoco.mj_step(runner.model, runner.data)
                    viewer.sync()
                    time.sleep(runner.timestep)
    except KeyboardInterrupt:
        print("\nMotion demo interrupted by user.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
