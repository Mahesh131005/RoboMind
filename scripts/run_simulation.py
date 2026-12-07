"""Launch the interactive 3D MuJoCo simulator for RoboMind AI."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs import configure_logging
from simulation import SimulationRunner, load_stage1_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Launch the RoboMind AI 3D MuJoCo tabletop simulation."
    )
    parser.add_argument(
        "--fixed-camera",
        action="store_true",
        help="Start locked to the named 'overview' camera instead of free mouse orbit.",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Optional maximum wall-clock duration in seconds before closing.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_stage1_config(root_dir=PROJECT_ROOT)
    configure_logging(config.logging, paths=config.paths)

    runner = SimulationRunner(config=config)
    runner.launch_viewer(
        camera_name=config.camera.camera_name,
        use_fixed_camera=args.fixed_camera,
        realtime=True,
        max_duration_seconds=args.duration,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
