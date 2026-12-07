"""Run Stage 4 Task Planning & Spatial Reasoning demo (non-executing)."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs import configure_logging
from language import CommandService
from perception import MuJoCoCamera, SceneUnderstanding, load_perception_settings
from planning import PlanningConfig, RobotPlanningState, create_plan
from simulation import SimulationRunner, load_stage1_config


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return slug[:48] or "plan"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a Stage 4 manipulation ActionPlan from camera RGB-D and natural language."
    )
    parser.add_argument(
        "--instruction",
        type=str,
        default="Move the blue cube next to the green cube",
        help="Natural-language instruction to plan.",
    )
    parser.add_argument(
        "--settle-steps",
        type=int,
        default=100,
        help="Physics settle steps before camera capture (default: 100).",
    )
    parser.add_argument(
        "--save-individual",
        action="store_true",
        help="Also save an individual slugged plan JSON file alongside latest_plan.json.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    sim_config = load_stage1_config(root_dir=PROJECT_ROOT)
    configure_logging(sim_config.logging, paths=sim_config.paths)

    _, _, perception_payload = load_perception_settings(
        PROJECT_ROOT / "configs" / "perception_config.json"
    )
    cam_cfg = perception_payload.get("camera", {})
    camera_name = str(cam_cfg.get("camera_name", "overview"))
    width = int(cam_cfg.get("width", 640))
    height = int(cam_cfg.get("height", 480))

    # 1-2. Load MuJoCo environment at home and let cubes settle (no robot actuation).
    runner = SimulationRunner(config=sim_config)
    runner.run_headless(num_steps=max(1, args.settle_steps))

    # 3-4. Capture RGB-D observation and run Stage 2 perception.
    with MuJoCoCamera(
        runner.model,
        runner.data,
        camera_name=camera_name,
        width=width,
        height=height,
    ) as camera:
        cam_obs = camera.capture_observation()

    scene_model = SceneUnderstanding(config_path=PROJECT_ROOT / "configs" / "perception_config.json")
    scene_obs = scene_model.detect_scene(
        rgb=cam_obs.rgb,
        depth=cam_obs.depth,
        camera_parameters=cam_obs.camera_params,
        timestamp=cam_obs.timestamp,
    )

    # 5-6. Run Stage 3 NLU & entity resolution against SceneObservation.
    cmd_service = CommandService(config_path=PROJECT_ROOT / "configs" / "language_config.json")
    parse_result = cmd_service.process_instruction(args.instruction, scene_observation=scene_obs)

    # 7. Read only robot end-effector pose and camera extrinsics (never cube ground truth).
    ee_pos = runner.env.get_end_effector_position()
    robot_state = RobotPlanningState(
        end_effector_position=(float(ee_pos[0]), float(ee_pos[1]), float(ee_pos[2])),
        camera_params=cam_obs.camera_params,
    )

    # 8. Generate Stage 4 ActionPlan.
    planning_cfg = PlanningConfig.from_json(PROJECT_ROOT / "configs" / "planning_config.json")
    plan = create_plan(
        parse_result=parse_result,
        scene_observation=scene_obs,
        robot_state=robot_state,
        environment_config=planning_cfg,
    )

    # 9-10. Print plan JSON, explicit non-execution warning, and save artifacts.
    out_dir = PROJECT_ROOT / "artifacts" / "stage4"
    out_dir.mkdir(parents=True, exist_ok=True)
    latest_path = out_dir / "latest_plan.json"
    plan_json = plan.to_json(indent=2)
    latest_path.write_text(plan_json, encoding="utf-8")

    if args.save_individual:
        indiv_path = out_dir / f"{_slugify(args.instruction)}.json"
        indiv_path.write_text(plan_json, encoding="utf-8")

    print(plan_json)
    print("\nWARNING: Plan generated only. Robot movements have not been executed.")
    print(f"Saved plan to: {latest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
