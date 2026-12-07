"""End-to-end Stage 7 Model-Based Planning & Closed-Loop Robot Manipulation Demo."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs import PathConfig, configure_logging
from perception import MuJoCoCamera, SceneUnderstanding, load_perception_settings
from robotics import ManipulationService
from robotics.decision_execution_service import DecisionExecutionService
from simulation import SimulationRunner, load_stage1_config
from world_model.visualization import save_stage7_decision_visualization


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Execute Stage 7 model-based closed-loop manipulation.")
    parser.add_argument(
        "--instruction",
        type=str,
        default="Move the red cube next to the blue cube",
        help="Natural-language manipulation command.",
    )
    parser.add_argument("--headless", action="store_true", help="Run without opening interactive MuJoCo viewer.")
    parser.add_argument("--auto-close", action="store_true", help="Close interactive viewer on completion.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    sim_cfg = load_stage1_config(root_dir=PROJECT_ROOT)
    configure_logging(sim_cfg.logging, paths=sim_cfg.paths)

    runner = SimulationRunner(config=sim_cfg)
    runner.run_headless(num_steps=100)

    _, _, perc_payload = load_perception_settings(PROJECT_ROOT / "configs" / "perception_config.json")
    cam_cfg = perc_payload.get("camera", {})
    camera = MuJoCoCamera(
        runner.model,
        runner.data,
        camera_name=str(cam_cfg.get("camera_name", "overview")),
        width=int(cam_cfg.get("width", 640)),
        height=int(cam_cfg.get("height", 480)),
    )
    scene_model = SceneUnderstanding(config_path=PROJECT_ROOT / "configs" / "perception_config.json")
    manip = ManipulationService(
        runner.model,
        runner.data,
        camera=camera,
        scene_understanding=scene_model,
        config_path=PROJECT_ROOT / "configs" / "robotics_config.json",
    )
    service = DecisionExecutionService(manip)

    try:
        cam_obs = camera.capture_observation()
        init_scene = scene_model.detect_scene(cam_obs.rgb, cam_obs.depth, cam_obs.camera_params, cam_obs.timestamp)

        if args.headless:
            report = service.execute_instruction(args.instruction, initial_observation=init_scene)
        else:
            with mujoco.viewer.launch_passive(runner.model, runner.data) as viewer:
                viewer.sync()
                report = service.execute_instruction(
                    args.instruction,
                    initial_observation=init_scene,
                    realtime=True,
                )
                viewer.sync()
                if not args.auto_close:
                    while viewer.is_running():
                        viewer.sync()
                        time.sleep(0.03)

        out_dir = PathConfig().root_dir / "artifacts" / "stage7"
        final_obs = report.execution_result.final_observation if report.execution_result else init_scene
        viz_path = save_stage7_decision_visualization(
            out_dir / "decision_preview.png",
            rgb=cam_obs.rgb,
            camera_params=cam_obs.camera_params,
            ranked_candidates=report.planning_result.ranked_candidates,
            final_observation=final_obs,
        )
        out_payload = report.to_dict()
        out_payload["visualization_path"] = str(viz_path)
        print(json.dumps(out_payload, indent=2))
        return 0 if report.success else 1
    finally:
        manip.close()
        camera.close()


if __name__ == "__main__":
    raise SystemExit(main())
